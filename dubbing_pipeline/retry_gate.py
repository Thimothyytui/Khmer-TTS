"""Module 07: Error Classifier, Retry with Jitter & >=95% Success Gate."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import Enum
import random
from typing import Awaitable, Callable, TypeVar

T = TypeVar("T")

DEFAULT_BATCH_TIMEOUT_SEC = 8.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_GATE_THRESHOLD = 0.95


class ErrorCategory(str, Enum):
    RATE_LIMIT = "rate_limit"
    HANDSHAKE = "handshake"
    CONNECTION = "connection"
    INCOMPLETE_AUDIO = "incomplete_audio"
    UNKNOWN = "unknown"


class IncompleteAudioError(RuntimeError):
    """Raised when synthesized audio is empty, truncated, or <= 100 bytes."""


def classify_tts_error(exc: BaseException) -> ErrorCategory:
    """Categorize TTS failures for appropriate retry/backoff handling."""
    if isinstance(exc, IncompleteAudioError):
        return ErrorCategory.INCOMPLETE_AUDIO
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, ConnectionError, OSError)):
        return ErrorCategory.CONNECTION

    msg = str(exc).lower()
    if any(tok in msg for tok in ("429", "503", "rate limit", "too many requests", "throttle")):
        return ErrorCategory.RATE_LIMIT
    if any(tok in msg for tok in ("401", "403", "handshake", "unauthorized", "forbidden", "invalid response status")):
        return ErrorCategory.HANDSHAKE
    if any(tok in msg for tok in ("timeout", "timed out", "connection", "disconnect", "closed", "reset by peer")):
        return ErrorCategory.CONNECTION
    if any(tok in msg for tok in ("incomplete", "no audio", "empty audio", "0-byte", "too small", "no audio was received")):
        return ErrorCategory.INCOMPLETE_AUDIO
    return ErrorCategory.UNKNOWN


def compute_retry_delay_sec(category: ErrorCategory, attempt: int) -> float:
    """Compute jittered backoff delay in seconds based on error category."""
    base_map = {
        ErrorCategory.RATE_LIMIT: 1.5,
        ErrorCategory.HANDSHAKE: 0.9,
        ErrorCategory.CONNECTION: 0.6,
        ErrorCategory.INCOMPLETE_AUDIO: 0.4,
        ErrorCategory.UNKNOWN: 0.7,
    }
    base = base_map[category] * (2 ** max(0, attempt - 1))
    jitter = random.uniform(0.05, 0.35)
    return base + jitter


async def execute_with_retry(
    coro_factory: Callable[[], Awaitable[T]],
    *,
    timeout_sec: float = DEFAULT_BATCH_TIMEOUT_SEC,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> T:
    """Run an async TTS operation with timeout and jittered failover retries."""
    last_exc: BaseException | None = None
    attempts = 1 + max(0, max_retries)
    for attempt in range(1, attempts + 1):
        try:
            return await asyncio.wait_for(coro_factory(), timeout=timeout_sec)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt >= attempts:
                break
            category = classify_tts_error(exc)
            delay = compute_retry_delay_sec(category, attempt)
            await asyncio.sleep(delay)

    assert last_exc is not None
    raise last_exc


@dataclass(frozen=True)
class GateResult:
    """Summary of the >=95% audio completeness gate before final muxing."""

    total_lines: int
    succeeded_lines: int
    failed_lines: int
    success_rate: float
    threshold: float
    passed: bool


def check_success_gate(
    total_lines: int,
    succeeded_lines: int,
    *,
    threshold: float = DEFAULT_GATE_THRESHOLD,
) -> GateResult:
    """Evaluate whether enough subtitle lines synthesized to proceed to mux."""
    if total_lines <= 0:
        return GateResult(
            total_lines=0,
            succeeded_lines=0,
            failed_lines=0,
            success_rate=0.0,
            threshold=threshold,
            passed=False,
        )
    rate = succeeded_lines / total_lines
    return GateResult(
        total_lines=total_lines,
        succeeded_lines=succeeded_lines,
        failed_lines=max(0, total_lines - succeeded_lines),
        success_rate=round(rate, 4),
        threshold=threshold,
        passed=rate >= threshold,
    )
