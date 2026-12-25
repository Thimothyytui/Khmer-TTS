"""Module 06: Rhythm & Tempo Fitting for Khmer/multilingual AI storytelling.

Rules from the 8-prompt blueprint:
  - Normal/short clips stay at 1.00x (never slow down < 1.0x).
  - Clips exceeding their SRT slot use FFmpeg `atempo` capped at <= 1.8x
    (preserving breathing room instead of cutting off words).
  - Recommended base narration speed for Khmer AI storytelling: 1.05x–1.15x.
"""

from __future__ import annotations

from pathlib import Path
import subprocess

DEFAULT_MIN_TEMPO = 1.0
DEFAULT_MAX_TEMPO = 1.8
DEFAULT_BREATHING_ROOM_MS = 40
DEFAULT_KHMER_BASE_SPEED = 1.10


def compute_slot_atempo_factor(
    clip_duration_ms: float,
    slot_duration_ms: float,
    *,
    min_tempo: float = DEFAULT_MIN_TEMPO,
    max_tempo: float = DEFAULT_MAX_TEMPO,
    breathing_room_ms: float = DEFAULT_BREATHING_ROOM_MS,
) -> float:
    """Compute FFmpeg atempo multiplier to fit a clip inside an SRT time slot."""
    if clip_duration_ms <= 0 or slot_duration_ms <= 0:
        return min_tempo

    target_ms = max(120.0, slot_duration_ms - breathing_room_ms)
    if clip_duration_ms <= target_ms:
        return min_tempo

    raw_factor = clip_duration_ms / target_ms
    return round(min(max_tempo, max(min_tempo, raw_factor)), 4)


def build_atempo_filter_chain(factor: float) -> str:
    """Build a valid FFmpeg atempo filter expression for any positive factor."""
    if factor <= 0:
        raise ValueError(f"atempo factor must be positive, got {factor}")

    parts: list[str] = []
    remaining = float(factor)
    while remaining > 2.0:
        parts.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        parts.append("atempo=0.5")
        remaining /= 0.5
    parts.append(f"atempo={remaining:.4f}")
    return ",".join(parts)


def fit_wav_to_slot(
    input_wav: str | Path,
    output_wav: str | Path,
    *,
    clip_duration_ms: float,
    slot_duration_ms: float,
    max_tempo: float = DEFAULT_MAX_TEMPO,
    breathing_room_ms: float = DEFAULT_BREATHING_ROOM_MS,
    ffmpeg_bin: str = "ffmpeg",
) -> float:
    """Apply FFmpeg atempo if clip exceeds its slot; otherwise copy unchanged."""
    in_path = Path(input_wav)
    out_path = Path(output_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    factor = compute_slot_atempo_factor(
        clip_duration_ms,
        slot_duration_ms,
        max_tempo=max_tempo,
        breathing_room_ms=breathing_room_ms,
    )

    if abs(factor - 1.0) < 0.01:
        if in_path.resolve() != out_path.resolve():
            out_path.write_bytes(in_path.read_bytes())
        return 1.0

    filter_expr = build_atempo_filter_chain(factor)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(in_path),
        "-filter:a",
        filter_expr,
        "-ar",
        "44100",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)
    return factor
