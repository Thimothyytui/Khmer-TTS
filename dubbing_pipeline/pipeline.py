"""End-to-end orchestrator wiring modules 01–08 together."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
from pathlib import Path
import shutil
import time
from typing import Mapping

from .batch_planner import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_BREAK_MS,
    DEFAULT_CONCURRENCY,
    DEFAULT_MAX_CHARS,
    DEFAULT_PACING_MS,
    TTSBatch,
    plan_batches,
    run_with_semaphore_and_pacing,
)
from .mix_ducking import (
    PlacedClip,
    assemble_voice_track_wav,
    mix_voice_with_bgm_ducking,
    mux_audio_to_mp4,
)
from .retry_gate import (
    DEFAULT_BATCH_TIMEOUT_SEC,
    DEFAULT_GATE_THRESHOLD,
    DEFAULT_MAX_RETRIES,
    GateResult,
    check_success_gate,
    classify_tts_error,
    execute_with_retry,
)
from .rhythm_tempo import DEFAULT_MAX_TEMPO, fit_wav_to_slot
from .silence_split import (
    AudioClip,
    ClipCountMismatchError,
    DEFAULT_MIN_PEAK,
    DEFAULT_MIN_SILENCE_SEC,
    DEFAULT_PAD_MS,
    DEFAULT_SILENCE_DB,
    mp3_to_wav_44k,
    split_wav_by_silence,
)
from .srt_parser import SRTEntry, parse_srt_file
from .voice_lock import StrictVoiceLock
from .ws_client import TTSEngine, create_tts_engine


@dataclass
class DubbingConfig:
    """Configuration for a single episode dubbing run."""

    srt_path: Path
    output_dir: Path
    voice: str = "km_male"
    speed: float = 1.10
    pitch: str = "+0Hz"
    speaker_map: Mapping[str, str] = field(default_factory=dict)
    allow_custom_voice: bool = False
    backend: str = "edge-tts"
    proxy: str | None = None
    batch_size: int = DEFAULT_BATCH_SIZE
    max_chars: int = DEFAULT_MAX_CHARS
    break_ms: int = DEFAULT_BREAK_MS
    concurrency: int = DEFAULT_CONCURRENCY
    pacing_ms: int = DEFAULT_PACING_MS
    silence_db: float = DEFAULT_SILENCE_DB
    min_silence_sec: float = DEFAULT_MIN_SILENCE_SEC
    pad_ms: int = DEFAULT_PAD_MS
    min_peak: int = DEFAULT_MIN_PEAK
    max_tempo: float = DEFAULT_MAX_TEMPO
    timeout_sec: float = DEFAULT_BATCH_TIMEOUT_SEC
    max_retries: int = DEFAULT_MAX_RETRIES
    gate_threshold: float = DEFAULT_GATE_THRESHOLD
    bgm_path: Path | None = None
    bgm_volume: float = 0.25
    video_path: Path | None = None
    ffmpeg_bin: str = "ffmpeg"
    keep_temp: bool = False
    force_output: bool = False


@dataclass
class LineFailure:
    index: int
    text: str
    error_category: str
    message: str


@dataclass
class DubbingReport:
    """Structured run report saved as JSON alongside outputs."""

    srt_path: str
    voice_lock: dict[str, object]
    total_lines: int
    total_batches: int
    batch_fallbacks: int
    succeeded_lines: int
    failed_lines: int
    gate: GateResult
    elapsed_sec: float
    voice_wav: str | None
    final_audio: str | None
    final_mp4: str | None
    failures: list[LineFailure] = field(default_factory=list)


async def _synthesize_single_entry(
    entry: SRTEntry,
    voice_id: str,
    voice_lock: StrictVoiceLock,
    engine: TTSEngine,
    work_dir: Path,
    cfg: DubbingConfig,
) -> tuple[SRTEntry, AudioClip | None, LineFailure | None]:
    mp3_path = work_dir / f"line_{entry.index:05d}.mp3"
    wav_path = work_dir / f"line_{entry.index:05d}.wav"
    out_dir = work_dir / "clips"

    async def _call() -> bytes:
        return await engine.synthesize_line(
            entry.text,
            voice_id=voice_id,
            locale=voice_lock.locale,
            speed=voice_lock.speed,
            pitch=voice_lock.pitch,
        )

    try:
        audio_bytes = await execute_with_retry(
            _call,
            timeout_sec=cfg.timeout_sec,
            max_retries=cfg.max_retries,
        )
        mp3_path.write_bytes(audio_bytes)
        mp3_to_wav_44k(mp3_path, wav_path, ffmpeg_bin=cfg.ffmpeg_bin)
        clips = split_wav_by_silence(
            wav_path,
            out_dir,
            prefix=f"line_{entry.index:05d}",
            expected_count=1,
            silence_db=cfg.silence_db,
            min_silence_sec=cfg.min_silence_sec,
            pad_ms=cfg.pad_ms,
            min_peak=cfg.min_peak,
        )
        return entry, clips[0], None
    except Exception as exc:  # noqa: BLE001
        cat = classify_tts_error(exc)
        return (
            entry,
            None,
            LineFailure(
                index=entry.index,
                text=entry.text,
                error_category=cat.value,
                message=str(exc),
            ),
        )


async def _process_batch(
    batch: TTSBatch,
    voice_lock: StrictVoiceLock,
    engine: TTSEngine,
    work_dir: Path,
    cfg: DubbingConfig,
) -> tuple[list[tuple[SRTEntry, AudioClip]], list[LineFailure], bool]:
    """Try synthesizing a batch; fall back to single-line mode on error or mismatch."""
    batch_dir = work_dir / f"batch_{batch.batch_id:04d}"
    batch_dir.mkdir(parents=True, exist_ok=True)
    mp3_path = batch_dir / "batch.mp3"
    wav_path = batch_dir / "batch.wav"

    if len(batch.entries) == 1:
        entry, clip, fail = await _synthesize_single_entry(
            batch.entries[0], batch.voice_id, voice_lock, engine, batch_dir, cfg
        )
        if clip is not None:
            return [(entry, clip)], [], False
        return [], [fail] if fail else [], False

    async def _call_batch() -> bytes:
        return await engine.synthesize_batch(
            batch.lines,
            voice_id=batch.voice_id,
            locale=voice_lock.locale,
            speed=voice_lock.speed,
            pitch=voice_lock.pitch,
            break_ms=batch.break_ms,
        )

    fallback_used = False
    try:
        audio_bytes = await execute_with_retry(
            _call_batch,
            timeout_sec=cfg.timeout_sec,
            max_retries=cfg.max_retries,
        )
        mp3_path.write_bytes(audio_bytes)
        mp3_to_wav_44k(mp3_path, wav_path, ffmpeg_bin=cfg.ffmpeg_bin)
        clips = split_wav_by_silence(
            wav_path,
            batch_dir / "clips",
            prefix=f"b{batch.batch_id:04d}",
            expected_count=len(batch.entries),
            silence_db=cfg.silence_db,
            min_silence_sec=cfg.min_silence_sec,
            pad_ms=cfg.pad_ms,
            min_peak=cfg.min_peak,
        )
        return list(zip(batch.entries, clips)), [], False
    except (ClipCountMismatchError, Exception):  # noqa: BLE001
        fallback_used = True

    # Fallback: synthesize each line in the batch individually to guarantee sync.
    successes: list[tuple[SRTEntry, AudioClip]] = []
    failures: list[LineFailure] = []
    for entry in batch.entries:
        ent, clip, fail = await _synthesize_single_entry(
            entry, batch.voice_id, voice_lock, engine, batch_dir, cfg
        )
        if clip is not None:
            successes.append((ent, clip))
        elif fail is not None:
            failures.append(fail)
    return successes, failures, fallback_used


async def run_dubbing_pipeline_async(
    cfg: DubbingConfig,
    *,
    engine: TTSEngine | None = None,
) -> DubbingReport:
    """Run the full 8-step Edge TTS dubbing pipeline asynchronously."""
    t0 = time.perf_counter()
    if shutil.which(cfg.ffmpeg_bin) is None:
        raise RuntimeError(
            f"FFmpeg binary {cfg.ffmpeg_bin!r} not found on PATH. Install FFmpeg first."
        )

    entries = parse_srt_file(cfg.srt_path)
    if not entries:
        raise ValueError(f"No valid subtitle entries found in {cfg.srt_path}")

    voice_lock = StrictVoiceLock(
        cfg.voice,
        speed=cfg.speed,
        pitch=cfg.pitch,
        speaker_map=cfg.speaker_map,
        allow_custom_voice=cfg.allow_custom_voice,
    )
    tts_engine = engine or create_tts_engine(backend=cfg.backend, proxy=cfg.proxy)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    batches = plan_batches(
        entries,
        voice_lock,
        batch_size=cfg.batch_size,
        max_chars=cfg.max_chars,
        break_ms=cfg.break_ms,
    )

    async def _worker(batch: TTSBatch):
        return await _process_batch(batch, voice_lock, tts_engine, work_dir, cfg)

    results = await run_with_semaphore_and_pacing(
        batches,
        _worker,
        concurrency=cfg.concurrency,
        pacing_ms=cfg.pacing_ms,
    )

    clip_pairs: list[tuple[SRTEntry, AudioClip]] = []
    failures: list[LineFailure] = []
    batch_fallbacks = 0
    for res in results:
        succ, fail, used_fallback = res  # type: ignore[misc]
        clip_pairs.extend(succ)
        failures.extend(fail)
        if used_fallback:
            batch_fallbacks += 1

    clip_pairs.sort(key=lambda pair: (pair[0].start_ms, pair[0].index))
    gate = check_success_gate(
        total_lines=len(entries),
        succeeded_lines=len(clip_pairs),
        threshold=cfg.gate_threshold,
    )

    stem = Path(cfg.srt_path).stem
    voice_wav_path: Path | None = None
    final_audio_path: Path | None = None
    final_mp4_path: Path | None = None

    if gate.passed or cfg.force_output:
        fitted_dir = work_dir / "fitted"
        fitted_dir.mkdir(parents=True, exist_ok=True)
        placed: list[PlacedClip] = []

        for entry, clip in clip_pairs:
            fitted_wav = fitted_dir / f"line_{entry.index:05d}.wav"
            fit_wav_to_slot(
                clip.path,
                fitted_wav,
                clip_duration_ms=clip.duration_ms,
                slot_duration_ms=entry.duration_ms,
                max_tempo=cfg.max_tempo,
                ffmpeg_bin=cfg.ffmpeg_bin,
            )
            placed.append(
                PlacedClip(wav_path=fitted_wav, start_ms=entry.start_ms, end_ms=entry.end_ms)
            )

        voice_wav_path = out_dir / f"{stem}_voice.wav"
        min_duration_ms = max(e.end_ms for e in entries)
        assemble_voice_track_wav(placed, voice_wav_path, min_duration_ms=min_duration_ms)

        final_audio_path = out_dir / f"{stem}_dubbed.mp3"
        mix_voice_with_bgm_ducking(
            voice_wav_path,
            final_audio_path,
            bgm_path=cfg.bgm_path,
            bgm_volume=cfg.bgm_volume,
            ffmpeg_bin=cfg.ffmpeg_bin,
        )

        if cfg.video_path is not None:
            final_mp4_path = out_dir / f"{stem}_dubbed.mp4"
            mux_audio_to_mp4(
                cfg.video_path,
                final_audio_path,
                final_mp4_path,
                ffmpeg_bin=cfg.ffmpeg_bin,
            )

    if not cfg.keep_temp and work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)

    elapsed = round(time.perf_counter() - t0, 3)
    report = DubbingReport(
        srt_path=str(cfg.srt_path),
        voice_lock=voice_lock.as_dict(),
        total_lines=len(entries),
        total_batches=len(batches),
        batch_fallbacks=batch_fallbacks,
        succeeded_lines=len(clip_pairs),
        failed_lines=len(failures),
        gate=gate,
        elapsed_sec=elapsed,
        voice_wav=str(voice_wav_path) if voice_wav_path else None,
        final_audio=str(final_audio_path) if final_audio_path else None,
        final_mp4=str(final_mp4_path) if final_mp4_path else None,
        failures=failures,
    )

    report_path = out_dir / f"{stem}_report.json"
    report_path.write_text(
        json.dumps(
            {
                "srt_path": report.srt_path,
                "voice_lock": report.voice_lock,
                "total_lines": report.total_lines,
                "total_batches": report.total_batches,
                "batch_fallbacks": report.batch_fallbacks,
                "succeeded_lines": report.succeeded_lines,
                "failed_lines": report.failed_lines,
                "gate": {
                    "success_rate": report.gate.success_rate,
                    "threshold": report.gate.threshold,
                    "passed": report.gate.passed,
                },
                "elapsed_sec": report.elapsed_sec,
                "voice_wav": report.voice_wav,
                "final_audio": report.final_audio,
                "final_mp4": report.final_mp4,
                "failures": [f.__dict__ for f in report.failures],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return report


def run_dubbing_pipeline(
    cfg: DubbingConfig,
    *,
    engine: TTSEngine | None = None,
) -> DubbingReport:
    """Synchronous entry point for running the dubbing pipeline."""
    return asyncio.run(run_dubbing_pipeline_async(cfg, engine=engine))
