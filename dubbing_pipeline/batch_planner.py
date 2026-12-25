"""Module 04: Batch Planner (3-5 lines default 4, <break 600ms>, >350 char / speaker split).

Reduces Edge TTS request count ~4x while throttling concurrency with Semaphore(12) + 20ms pacing.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Awaitable, Callable, Sequence, TypeVar

from .srt_parser import SRTEntry
from .voice_lock import StrictVoiceLock

T = TypeVar("T")

DEFAULT_BATCH_SIZE = 4
MIN_BATCH_SIZE = 1
MAX_BATCH_SIZE = 5
DEFAULT_MAX_CHARS = 350
DEFAULT_BREAK_MS = 600
DEFAULT_CONCURRENCY = 12
DEFAULT_PACING_MS = 20


@dataclass(frozen=True)
class TTSBatch:
    """Group of consecutive SRT entries synthesized in one request."""

    batch_id: int
    entries: tuple[SRTEntry, ...]
    voice_id: str
    speaker: str | None
    break_ms: int = DEFAULT_BREAK_MS

    @property
    def total_chars(self) -> int:
        return sum(len(e.text) for e in self.entries)

    @property
    def lines(self) -> list[str]:
        return [e.text for e in self.entries]


def plan_batches(
    entries: Sequence[SRTEntry],
    voice_lock: StrictVoiceLock,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_chars: int = DEFAULT_MAX_CHARS,
    break_ms: int = DEFAULT_BREAK_MS,
) -> list[TTSBatch]:
    """Group consecutive subtitle lines into TTS batches.

    Starts a new batch when:
      - batch reaches `batch_size` (default 4, capped to 1..5)
      - adding the next line would exceed `max_chars` (default 350)
      - speaker/voice changes (Dual Voice safety)
    """
    if not (MIN_BATCH_SIZE <= batch_size <= MAX_BATCH_SIZE):
        raise ValueError(
            f"batch_size must be between {MIN_BATCH_SIZE} and {MAX_BATCH_SIZE}, got {batch_size}"
        )

    batches: list[TTSBatch] = []
    current: list[SRTEntry] = []
    current_voice: str | None = None
    current_speaker: str | None = None
    current_chars = 0

    def flush() -> None:
        nonlocal current, current_voice, current_speaker, current_chars
        if not current or current_voice is None:
            return
        batches.append(
            TTSBatch(
                batch_id=len(batches) + 1,
                entries=tuple(current),
                voice_id=current_voice,
                speaker=current_speaker,
                break_ms=break_ms,
            )
        )
        current = []
        current_voice = None
        current_speaker = None
        current_chars = 0

    for entry in entries:
        entry_voice = voice_lock.resolve_speaker(entry.speaker)
        entry_len = len(entry.text)

        if current:
            voice_changed = entry_voice != current_voice
            batch_full = len(current) >= batch_size
            too_long = (current_chars + entry_len) > max_chars
            if voice_changed or batch_full or too_long:
                flush()

        current.append(entry)
        current_voice = entry_voice
        current_speaker = entry.speaker
        current_chars += entry_len

    flush()
    return batches


async def run_with_semaphore_and_pacing(
    items: Sequence[T],
    worker: Callable[[T], Awaitable[object]],
    *,
    concurrency: int = DEFAULT_CONCURRENCY,
    pacing_ms: int = DEFAULT_PACING_MS,
) -> list[object]:
    """Execute async workers with bounded concurrency and request pacing."""
    semaphore = asyncio.Semaphore(max(1, concurrency))
    pacing_sec = max(0.0, pacing_ms / 1000.0)
    results: list[object] = [None] * len(items)

    async def _run_one(idx: int, item: T) -> None:
        async with semaphore:
            if pacing_sec > 0 and idx > 0:
                await asyncio.sleep(pacing_sec)
            results[idx] = await worker(item)

    await asyncio.gather(*(_run_one(i, item) for i, item in enumerate(items)))
    return results
