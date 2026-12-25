"""SRT subtitle parser with UTF-8/BOM handling and optional speaker tags."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Optional

_TIME_RE = re.compile(
    r"^\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
)
_SPEAKER_RE = re.compile(r"^\s*\[([^\[\]]{1,40})\]\s*:\s*(.+)$", re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class SRTEntry:
    """Single subtitle cue parsed from an .srt file."""

    index: int
    start_ms: int
    end_ms: int
    text: str
    speaker: Optional[str] = None

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_ms - self.start_ms)

    @property
    def duration_sec(self) -> float:
        return self.duration_ms / 1000.0


def _to_ms(hours: str, minutes: str, seconds: str, millis: str) -> int:
    return (
        int(hours) * 3_600_000
        + int(minutes) * 60_000
        + int(seconds) * 1_000
        + int(millis)
    )


def parse_srt_text(content: str, default_speaker: str = "narrator") -> list[SRTEntry]:
    """Parse raw SRT content into ordered SRTEntry objects.

    Supports optional `[speaker]: dialogue` prefixes for Dual Voice scripts.
    """
    normalized = content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n{2,}", normalized.strip())
    entries: list[SRTEntry] = []

    for fallback_idx, block in enumerate(blocks, start=1):
        lines = [ln for ln in block.split("\n") if ln.strip() != ""]
        if not lines:
            continue

        time_line_idx = 0
        index = fallback_idx
        if len(lines) >= 2 and lines[0].strip().isdigit() and _TIME_RE.match(lines[1]):
            index = int(lines[0].strip())
            time_line_idx = 1

        match = _TIME_RE.match(lines[time_line_idx])
        if not match:
            continue

        start_ms = _to_ms(*match.groups()[:4])
        end_ms = _to_ms(*match.groups()[4:])
        if end_ms < start_ms:
            end_ms = start_ms

        raw_text = " ".join(ln.strip() for ln in lines[time_line_idx + 1 :])
        clean_text = _HTML_TAG_RE.sub("", raw_text).strip()
        if not clean_text:
            continue

        speaker = default_speaker
        sp_match = _SPEAKER_RE.match(clean_text)
        if sp_match:
            speaker = sp_match.group(1).strip().lower()
            clean_text = sp_match.group(2).strip()
            if not clean_text:
                continue

        entries.append(
            SRTEntry(
                index=index,
                start_ms=start_ms,
                end_ms=end_ms,
                text=clean_text,
                speaker=speaker,
            )
        )

    entries.sort(key=lambda e: (e.start_ms, e.index))
    return entries


def parse_srt_file(path: str | Path, default_speaker: str = "narrator") -> list[SRTEntry]:
    """Read and parse an SRT file from disk."""
    p = Path(path)
    content = p.read_text(encoding="utf-8-sig")
    return parse_srt_text(content, default_speaker=default_speaker)
