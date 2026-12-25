"""Comprehensive unit & FFmpeg integration tests for all 8 dubbing modules."""

from __future__ import annotations

import array
import json
import math
from pathlib import Path
import subprocess
from typing import Sequence

import pytest

from dubbing_pipeline.batch_planner import plan_batches
from dubbing_pipeline.cli import main as cli_main
from dubbing_pipeline.mix_ducking import (
    PlacedClip,
    assemble_voice_track_wav,
    build_ffmpeg_adelay_amix_cmd,
    mix_voice_with_bgm_ducking,
    mux_audio_to_mp4,
)
from dubbing_pipeline.pipeline import DubbingConfig, run_dubbing_pipeline
from dubbing_pipeline.retry_gate import (
    ErrorCategory,
    IncompleteAudioError,
    check_success_gate,
    classify_tts_error,
)
from dubbing_pipeline.rhythm_tempo import compute_slot_atempo_factor, fit_wav_to_slot
from dubbing_pipeline.silence_split import (
    ClipCountMismatchError,
    TARGET_SAMPLE_RATE,
    read_wav_samples,
    split_wav_by_silence,
    write_wav_samples,
)
from dubbing_pipeline.srt_parser import parse_srt_text
from dubbing_pipeline.ssml_builder import build_batch_ssml, build_ssml, escape_xml_for_ssml, speed_to_rate_percent
from dubbing_pipeline.voice_lock import StrictVoiceLock, VOICE_CATALOG, get_voice_profile
from dubbing_pipeline.ws_client import (
    TTSEngine,
    build_speech_config_message,
    build_ssml_message,
    validate_audio_bytes,
)


def _tone_samples(duration_sec: float, freq: float = 440.0, amp: int = 12000, sr: int = TARGET_SAMPLE_RATE) -> array.array:
    count = int(duration_sec * sr)
    return array.array("h", (int(amp * math.sin(2 * math.pi * freq * i / sr)) for i in range(count)))


def _silence_samples(duration_sec: float, sr: int = TARGET_SAMPLE_RATE) -> array.array:
    return array.array("h", [0] * int(duration_sec * sr))


def _wav_bytes_to_mp3(wav_path: Path, mp3_path: Path) -> bytes:
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(wav_path), "-b:a", "48k", str(mp3_path)],
        check=True,
    )
    return mp3_path.read_bytes()


# --- Module 01: Voice Lock ---
def test_strict_voice_lock_is_immutable() -> None:
    lock = StrictVoiceLock("km_male", speed=1.10, speaker_map={"hero": "en_aria"})
    assert lock.voice_id == "km-KH-PisethNeural"
    assert lock.resolve_speaker("hero") == "en-US-AriaNeural"
    assert lock.resolve_speaker("unknown") == "km-KH-PisethNeural"

    with pytest.raises(AttributeError, match="Locked"):
        lock.voice_id = "en-US-JennyNeural"
    with pytest.raises(AttributeError, match="Locked"):
        del lock.voice_id

    assert get_voice_profile("km-KH-SreymomNeural").voice_id == VOICE_CATALOG["km_female"].voice_id


# --- Module 02: WS Client helpers & validation ---
def test_ws_protocol_messages_and_audio_validation() -> None:
    cfg_msg = build_speech_config_message()
    assert "Path:speech.config" in cfg_msg
    assert "audio-24khz-48kbitrate-mono-mp3" in cfg_msg

    ssml_msg = build_ssml_message("<speak/>", request_id="abc123")
    assert "Path:ssml" in ssml_msg
    assert "Content-Type:application/ssml+xml" in ssml_msg
    assert "X-RequestId:abc123" in ssml_msg

    assert len(validate_audio_bytes(b"x" * 101)) == 101
    with pytest.raises(IncompleteAudioError):
        validate_audio_bytes(b"")
    with pytest.raises(IncompleteAudioError):
        validate_audio_bytes(b"x" * 100)


# --- Module 03: SSML Builder ---
def test_ssml_escape_and_layers() -> None:
    assert speed_to_rate_percent(1.10) == "+10%"
    assert speed_to_rate_percent(0.85) == "-15%"
    escaped = escape_xml_for_ssml("A\x00 & B < C > 'D' \"E\"")
    assert escaped == "A &amp; B &lt; C &gt; &apos;D&apos; &quot;E&quot;"

    ssml = build_ssml("Hello & <world>", voice_id="km-KH-PisethNeural", locale="km-KH", speed=1.10)
    assert ssml.startswith('<speak version="1.0"')
    assert '<voice name="km-KH-PisethNeural">' in ssml
    assert 'rate="+10%"' in ssml
    assert "Hello &amp; &lt;world&gt;" in ssml

    batch_ssml = build_batch_ssml(["One", "Two"], voice_id="km-KH-PisethNeural", break_ms=600)
    assert 'One<break time="600ms"/>Two' in batch_ssml


# --- SRT Parser & Module 04: Batch Planner ---
def test_srt_parser_and_batch_planner() -> None:
    srt_text = """\ufeff1
00:00:00,000 --> 00:00:02,000
[narrator]: Line one.

2
00:00:02,100 --> 00:00:04,000
[narrator]: Line two.

3
00:00:04,100 --> 00:00:06,000
[hero]: Line three switches speaker.

4
00:00:06,100 --> 00:00:08,000
[narrator]: """ + ("A" * 200) + """

5
00:00:08,100 --> 00:00:10,000
[narrator]: """ + ("B" * 200)

    entries = parse_srt_text(srt_text)
    assert len(entries) == 5
    assert entries[2].speaker == "hero"

    lock = StrictVoiceLock("en_andrew", speaker_map={"hero": "en_aria"})
    batches = plan_batches(entries, lock, batch_size=4, max_chars=350)
    # Batch 1: lines 1-2 (narrator), Batch 2: line 3 (hero), Batch 3: line 4 (200 chars), Batch 4: line 5 (200 chars)
    assert [len(b.entries) for b in batches] == [2, 1, 1, 1]
    assert batches[1].voice_id == "en-US-AriaNeural"


# --- Module 05: Silence Split & Safety Guard ---
def test_silence_split_and_mismatch_guard(tmp_path: Path) -> None:
    combined = array.array("h")
    combined.extend(_tone_samples(0.45))
    combined.extend(_silence_samples(0.60))
    combined.extend(_tone_samples(0.35, freq=520.0))
    combined.extend(_silence_samples(0.60))
    combined.extend(_tone_samples(0.40, freq=600.0))

    wav_path = tmp_path / "three_lines.wav"
    write_wav_samples(wav_path, combined)

    clips = split_wav_by_silence(wav_path, tmp_path / "clips", expected_count=3)
    assert len(clips) == 3
    assert all(c.peak >= 100 for c in clips)

    with pytest.raises(ClipCountMismatchError):
        split_wav_by_silence(wav_path, tmp_path / "bad_clips", expected_count=4)


# --- Module 06: Rhythm & Tempo ---
def test_tempo_factor_and_ffmpeg_fit(tmp_path: Path) -> None:
    assert compute_slot_atempo_factor(1000, 2000) == 1.0  # never slows down
    assert compute_slot_atempo_factor(3000, 2000) == pytest.approx(3000 / 1960, rel=1e-3)
    assert compute_slot_atempo_factor(10000, 1000, max_tempo=1.8) == 1.8

    in_wav = tmp_path / "long.wav"
    out_wav = tmp_path / "fitted.wav"
    write_wav_samples(in_wav, _tone_samples(2.0))
    factor = fit_wav_to_slot(in_wav, out_wav, clip_duration_ms=2000, slot_duration_ms=1300)
    assert 1.4 <= factor <= 1.8
    fitted_samples, sr = read_wav_samples(out_wav)
    fitted_ms = (len(fitted_samples) / sr) * 1000.0
    assert fitted_ms < 1400


# --- Module 07: Error Classification & Gate ---
def test_error_classifier_and_gate() -> None:
    assert classify_tts_error(RuntimeError("HTTP 429 too many requests")) == ErrorCategory.RATE_LIMIT
    assert classify_tts_error(RuntimeError("503 Service Unavailable")) == ErrorCategory.RATE_LIMIT
    assert classify_tts_error(RuntimeError("403 Invalid response status")) == ErrorCategory.HANDSHAKE
    assert classify_tts_error(TimeoutError("timed out")) == ErrorCategory.CONNECTION
    assert classify_tts_error(IncompleteAudioError("too small")) == ErrorCategory.INCOMPLETE_AUDIO

    assert check_success_gate(20, 19).passed is True
    assert check_success_gate(20, 18).passed is False


# --- End-to-End Integration Test (Mock TTS + Real FFmpeg + Fallback + Ducking + MP4 Mux) ---
class FakeTTSEngine(TTSEngine):
    def __init__(self, tmp_path: Path, fail_batch_once: bool = True) -> None:
        self.tmp_path = tmp_path
        self.fail_batch_once = fail_batch_once
        self.single_calls = 0
        self.batch_calls = 0

    async def synthesize_line(self, text: str, *, voice_id: str, locale: str = "km-KH", speed: float = 1.0, pitch: str = "+0Hz") -> bytes:
        self.single_calls += 1
        wav = self.tmp_path / f"fake_s_{self.single_calls}.wav"
        mp3 = self.tmp_path / f"fake_s_{self.single_calls}.mp3"
        write_wav_samples(wav, _tone_samples(0.6, freq=440 + self.single_calls * 30))
        return _wav_bytes_to_mp3(wav, mp3)

    async def synthesize_batch(
        self, lines: Sequence[str], *, voice_id: str, locale: str = "km-KH", speed: float = 1.0, pitch: str = "+0Hz", break_ms: int = 600
    ) -> bytes:
        self.batch_calls += 1
        wav = self.tmp_path / f"fake_b_{self.batch_calls}.wav"
        mp3 = self.tmp_path / f"fake_b_{self.batch_calls}.mp3"
        if self.fail_batch_once and self.batch_calls == 1:
            # Return only 1 tone segment for a multi-line batch to trigger Mismatch Safety Guard!
            write_wav_samples(wav, _tone_samples(0.6))
            return _wav_bytes_to_mp3(wav, mp3)

        combined = array.array("h")
        for i in range(len(lines)):
            if i > 0:
                combined.extend(_silence_samples(0.65))
            combined.extend(_tone_samples(0.45, freq=400 + i * 50))
        write_wav_samples(wav, combined)
        return _wav_bytes_to_mp3(wav, mp3)


def test_end_to_end_pipeline_with_fallback_ducking_and_mp4(tmp_path: Path) -> None:
    srt_path = tmp_path / "EP001.srt"
    srt_path.write_text(
        """1
00:00:00,200 --> 00:00:01,500
Line one.

2
00:00:01,700 --> 00:00:03,000
Line two.

3
00:00:03,200 --> 00:00:04,500
Line three.

4
00:00:04,700 --> 00:00:06,000
Line four.
""",
        encoding="utf-8",
    )

    bgm_wav = tmp_path / "bgm.wav"
    write_wav_samples(bgm_wav, _tone_samples(3.0, freq=180.0, amp=6000))

    # Create a tiny synthetic 7s video file for MP4 mux test.
    src_video = tmp_path / "source.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x240:d=7:r=15",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(src_video),
        ],
        check=True,
    )

    engine = FakeTTSEngine(tmp_path / "fake_media", fail_batch_once=True)
    engine.tmp_path.mkdir(parents=True, exist_ok=True)
    out_dir = tmp_path / "out"

    report = run_dubbing_pipeline(
        DubbingConfig(
            srt_path=srt_path,
            output_dir=out_dir,
            voice="km_male",
            speed=1.10,
            bgm_path=bgm_wav,
            video_path=src_video,
            concurrency=2,
            pacing_ms=0,
        ),
        engine=engine,
    )

    assert report.gate.passed is True
    assert report.total_lines == 4
    assert report.succeeded_lines == 4
    assert report.batch_fallbacks == 1
    assert engine.single_calls == 4  # Mismatch guard fell back cleanly to 1-by-1
    assert report.voice_wav and Path(report.voice_wav).exists()
    assert report.final_audio and Path(report.final_audio).exists()
    assert report.final_mp4 and Path(report.final_mp4).exists()

    report_json = json.loads((out_dir / "EP001_report.json").read_text(encoding="utf-8"))
    assert report_json["gate"]["passed"] is True

    # Also verify CLI --list-voices exits cleanly.
    assert cli_main(["--list-voices"]) == 0

    # Verify adelay+amix command builder works with real clips.
    cmd = build_ffmpeg_adelay_amix_cmd(
        [PlacedClip(Path(report.voice_wav), 0, 1000)],
        tmp_path / "amix_test.wav",
    )
    assert "adelay=0|0" in " ".join(cmd)
    assert "amix=inputs=1" in " ".join(cmd)

    # Verify direct helper functions.
    ducked = mix_voice_with_bgm_ducking(report.voice_wav, tmp_path / "ducked.mp3", bgm_path=bgm_wav)
    assert ducked.exists() and ducked.stat().st_size > 1000
    muxed = mux_audio_to_mp4(src_video, ducked, tmp_path / "muxed.mp4")
    assert muxed.exists() and muxed.stat().st_size > 1000

    # Verify timeline assembly handles empty/minimal clip duration safely.
    assembled = assemble_voice_track_wav([], tmp_path / "empty_timeline.wav", min_duration_ms=500)
    assert assembled.exists()
