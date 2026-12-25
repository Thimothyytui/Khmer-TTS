"""Module 05: Convert MP3 -> 44.1kHz WAV, silence splitting, and Mismatch Safety Guard.

Specs from the 8-prompt blueprint:
  - Target format: 44.1kHz, mono, 16-bit PCM WAV
  - Silence threshold: -42 dB
  - Minimum silence duration: 0.40s
  - Clip padding: 25ms on each side
  - Minimum peak amplitude: >= 100 (int16)
  - Mismatch Safety Guard: if len(clips) != expected_count, discard batch so
    the pipeline falls back to generating 1 line at a time (never drifts sync).
"""

from __future__ import annotations

import array
from dataclasses import dataclass
import math
from pathlib import Path
import subprocess
import wave

TARGET_SAMPLE_RATE = 44_100
DEFAULT_SILENCE_DB = -42.0
DEFAULT_MIN_SILENCE_SEC = 0.40
DEFAULT_PAD_MS = 25
DEFAULT_MIN_PEAK = 100


class ClipCountMismatchError(RuntimeError):
    """Raised by the Mismatch Safety Guard when split clip count != expected lines."""

    def __init__(self, expected: int, actual: int) -> None:
        super().__init__(f"Batch split mismatch: expected {expected} clips, got {actual}")
        self.expected = expected
        self.actual = actual


@dataclass(frozen=True)
class AudioClip:
    """In-memory mono 16-bit PCM WAV clip metadata + path."""

    path: Path
    duration_ms: float
    peak: int
    sample_rate: int = TARGET_SAMPLE_RATE


def mp3_to_wav_44k(
    input_audio: str | Path,
    output_wav: str | Path,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Convert any input audio (e.g. Edge TTS MP3) into 44.1kHz mono PCM s16le WAV."""
    in_path = Path(input_audio)
    out_path = Path(output_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(in_path),
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)
    return out_path


def read_wav_samples(wav_path: str | Path) -> tuple[array.array, int]:
    """Read mono 16-bit PCM samples from a WAV file."""
    with wave.open(str(wav_path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError(
                f"Expected mono 16-bit WAV at {wav_path}, got "
                f"{wf.getnchannels()}ch, {wf.getsampwidth() * 8}-bit"
            )
        sample_rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    samples = array.array("h")
    samples.frombytes(raw)
    return samples, sample_rate


def write_wav_samples(
    wav_path: str | Path,
    samples: array.array,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> Path:
    """Write mono 16-bit PCM samples to a WAV file."""
    out_path = Path(wav_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return out_path


def compute_peak(samples: array.array) -> int:
    if not samples:
        return 0
    return max(abs(min(samples)), abs(max(samples)))


def db_to_amplitude(db: float) -> float:
    """Convert dBFS (e.g. -42.0) to int16 amplitude threshold."""
    return 32767.0 * (10.0 ** (db / 20.0))


def _trim_silence(
    samples: array.array,
    sample_rate: int,
    *,
    threshold_amp: float,
    pad_samples: int,
) -> array.array:
    first = None
    last = None
    for i, s in enumerate(samples):
        if abs(s) > threshold_amp:
            if first is None:
                first = i
            last = i
    if first is None or last is None:
        return array.array("h")
    start = max(0, first - pad_samples)
    end = min(len(samples), last + 1 + pad_samples)
    return array.array("h", samples[start:end])


def split_wav_by_silence(
    input_wav: str | Path,
    output_dir: str | Path,
    *,
    prefix: str = "clip",
    expected_count: int | None = None,
    silence_db: float = DEFAULT_SILENCE_DB,
    min_silence_sec: float = DEFAULT_MIN_SILENCE_SEC,
    pad_ms: int = DEFAULT_PAD_MS,
    min_peak: int = DEFAULT_MIN_PEAK,
    frame_ms: int = 10,
) -> list[AudioClip]:
    """Split a mono 16-bit WAV on silence gaps and enforce Mismatch Safety Guard."""
    samples, sample_rate = read_wav_samples(input_wav)
    if not samples:
        if expected_count and expected_count > 0:
            raise ClipCountMismatchError(expected_count, 0)
        return []

    threshold_amp = db_to_amplitude(silence_db)
    frame_size = max(1, int(sample_rate * frame_ms / 1000))
    min_silent_frames = max(1, math.ceil((min_silence_sec * 1000.0) / frame_ms))
    pad_samples = max(0, int(sample_rate * pad_ms / 1000))

    # Fast single-line path: just trim outer silence and check peak.
    if expected_count == 1:
        trimmed = _trim_silence(samples, sample_rate, threshold_amp=threshold_amp, pad_samples=pad_samples)
        peak = compute_peak(trimmed)
        if not trimmed or peak < min_peak:
            raise ClipCountMismatchError(1, 0)
        out_path = Path(output_dir) / f"{prefix}_01.wav"
        write_wav_samples(out_path, trimmed, sample_rate)
        return [
            AudioClip(
                path=out_path,
                duration_ms=(len(trimmed) / sample_rate) * 1000.0,
                peak=peak,
                sample_rate=sample_rate,
            )
        ]

    # Classify each 10ms frame as silent or active.
    total_frames = (len(samples) + frame_size - 1) // frame_size
    is_silent: list[bool] = []
    for f in range(total_frames):
        s_idx = f * frame_size
        e_idx = min(len(samples), s_idx + frame_size)
        chunk = samples[s_idx:e_idx]
        # Compute peak amplitude per frame (faster and matches peak guard).
        frame_peak = max(abs(min(chunk)), abs(max(chunk))) if chunk else 0
        is_silent.append(frame_peak <= threshold_amp)

    # Find contiguous silent runs >= min_silent_frames to use as split boundaries.
    split_ranges: list[tuple[int, int]] = []
    run_start: int | None = None
    for f, silent in enumerate(is_silent):
        if silent and run_start is None:
            run_start = f
        elif not silent and run_start is not None:
            if f - run_start >= min_silent_frames:
                split_ranges.append((run_start * frame_size, f * frame_size))
            run_start = None
    if run_start is not None and total_frames - run_start >= min_silent_frames:
        split_ranges.append((run_start * frame_size, len(samples)))

    # Build raw non-silent segments between long silent gaps.
    raw_segments: list[tuple[int, int]] = []
    cursor = 0
    for gap_start, gap_end in split_ranges:
        if gap_start > cursor:
            raw_segments.append((cursor, gap_start))
        cursor = gap_end
    if cursor < len(samples):
        raw_segments.append((cursor, len(samples)))

    # Trim, pad, and filter out noise segments below min_peak.
    valid_segments: list[tuple[array.array, int]] = []
    for seg_start, seg_end in raw_segments:
        sub = array.array("h", samples[seg_start:seg_end])
        trimmed = _trim_silence(sub, sample_rate, threshold_amp=threshold_amp, pad_samples=pad_samples)
        if not trimmed:
            continue
        peak = compute_peak(trimmed)
        if peak < min_peak:
            continue
        valid_segments.append((trimmed, peak))

    # Mismatch Safety Guard: discard batch instead of misaligning lines.
    if expected_count is not None and len(valid_segments) != expected_count:
        raise ClipCountMismatchError(expected_count, len(valid_segments))

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clips: list[AudioClip] = []
    for i, (seg_samples, peak) in enumerate(valid_segments, start=1):
        out_path = out_dir / f"{prefix}_{i:02d}.wav"
        write_wav_samples(out_path, seg_samples, sample_rate)
        clips.append(
            AudioClip(
                path=out_path,
                duration_ms=(len(seg_samples) / sample_rate) * 1000.0,
                peak=peak,
                sample_rate=sample_rate,
            )
        )
    return clips
