"""Module 08: SRT Timeline Alignment, BGM Auto-Ducking, Loudness Normalization & MP4 Mux.

Filter defaults from the 8-prompt blueprint:
  - Voice placement: exact SRT `start_ms` (`adelay` + `amix` or sample-accurate WAV mixing)
  - Sidechain ducking: `sidechaincompress=threshold=0.04:ratio=6:attack=25:release=260`
  - Loudness normalization: `loudnorm=I=-16:TP=-1.5:LRA=11`
  - MP4 mux: `-movflags +faststart`
"""

from __future__ import annotations

import array
from dataclasses import dataclass
from pathlib import Path
import subprocess
from typing import Sequence

from .silence_split import TARGET_SAMPLE_RATE, read_wav_samples, write_wav_samples

DEFAULT_SIDECHAIN_FILTER = "sidechaincompress=threshold=0.04:ratio=6:attack=25:release=260"
DEFAULT_LOUDNORM_FILTER = "loudnorm=I=-16:TP=-1.5:LRA=11"


@dataclass(frozen=True)
class PlacedClip:
    """A single fitted WAV clip positioned at its SRT start_ms."""

    wav_path: Path
    start_ms: int
    end_ms: int


def assemble_voice_track_wav(
    clips: Sequence[PlacedClip],
    output_wav: str | Path,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
    min_duration_ms: int = 0,
) -> Path:
    """Mix all aligned WAV clips onto one 44.1kHz mono timeline at exact start_ms.

    Sample-accurate and safe for hundreds/thousands of lines (avoids OS command-line limits).
    """
    loaded: list[tuple[int, array.array]] = []
    max_samples = int(sample_rate * max(0, min_duration_ms) / 1000.0)

    for clip in clips:
        samples, sr = read_wav_samples(clip.wav_path)
        if sr != sample_rate:
            raise ValueError(
                f"Expected sample rate {sample_rate}Hz for {clip.wav_path}, got {sr}Hz"
            )
        offset = max(0, int(round(sample_rate * clip.start_ms / 1000.0)))
        end_pos = offset + len(samples)
        if end_pos > max_samples:
            max_samples = end_pos
        loaded.append((offset, samples))

    if max_samples == 0:
        max_samples = sample_rate  # 1s silence floor

    timeline = array.array("h", [0] * max_samples)
    for offset, samples in loaded:
        for i, val in enumerate(samples):
            pos = offset + i
            mixed = timeline[pos] + val
            if mixed > 32767:
                mixed = 32767
            elif mixed < -32768:
                mixed = -32768
            timeline[pos] = mixed

    return write_wav_samples(output_wav, timeline, sample_rate)


def build_ffmpeg_adelay_amix_cmd(
    clips: Sequence[PlacedClip],
    output_wav: str | Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
) -> list[str]:
    """Build an FFmpeg `adelay` + `amix` command for small clip sets."""
    if not clips:
        raise ValueError("clips cannot be empty")
    cmd = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error"]
    filter_parts: list[str] = []
    labels: list[str] = []

    for idx, clip in enumerate(clips):
        cmd.extend(["-i", str(clip.wav_path)])
        delay = max(0, int(clip.start_ms))
        label = f"a{idx}"
        filter_parts.append(f"[{idx}:a]adelay={delay}|{delay}[{label}]")
        labels.append(f"[{label}]")

    mix_inputs = "".join(labels)
    filter_parts.append(f"{mix_inputs}amix=inputs={len(clips)}:normalize=0:dropout_transition=0[out]")
    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[out]",
            "-ar",
            str(TARGET_SAMPLE_RATE),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(output_wav),
        ]
    )
    return cmd


def mix_voice_with_bgm_ducking(
    voice_wav: str | Path,
    output_audio: str | Path,
    *,
    bgm_path: str | Path | None = None,
    bgm_volume: float = 0.25,
    sidechain_filter: str = DEFAULT_SIDECHAIN_FILTER,
    loudnorm_filter: str = DEFAULT_LOUDNORM_FILTER,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Normalize voiceover and optionally duck background music under speech."""
    voice = Path(voice_wav)
    out = Path(output_audio)
    out.parent.mkdir(parents=True, exist_ok=True)

    if bgm_path is None:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(voice),
            "-af",
            loudnorm_filter,
            "-ar",
            str(TARGET_SAMPLE_RATE),
            "-ac",
            "2",
            str(out),
        ]
        subprocess.run(cmd, check=True)
        return out

    bgm = Path(bgm_path)
    filter_complex = (
        f"[0:a]aresample={TARGET_SAMPLE_RATE},aformat=channel_layouts=stereo,asplit=2[vo_sc][vo_mix];"
        f"[1:a]aresample={TARGET_SAMPLE_RATE},aformat=channel_layouts=stereo,volume={bgm_volume:.3f}[bgm_in];"
        f"[bgm_in][vo_sc]{sidechain_filter}[bgm_ducked];"
        f"[vo_mix][bgm_ducked]amix=inputs=2:duration=first:normalize=0,{loudnorm_filter}[out]"
    )
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(voice),
        "-stream_loop",
        "-1",
        "-i",
        str(bgm),
        "-filter_complex",
        filter_complex,
        "-map",
        "[out]",
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-ac",
        "2",
        str(out),
    ]
    subprocess.run(cmd, check=True)
    return out


def mux_audio_to_mp4(
    video_path: str | Path,
    audio_path: str | Path,
    output_mp4: str | Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Mux dubbed audio onto source video with `-movflags +faststart`."""
    video = Path(video_path)
    audio = Path(audio_path)
    out = Path(output_mp4)
    out.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video),
        "-i",
        str(audio),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(out),
    ]
    subprocess.run(cmd, check=True)
    return out
