"""Module 03: 3-Layer SSML Builder & XML Escape.

Layers:
  1. <speak version="1.0" xmlns="..." xml:lang="...">
  2. <voice name="...">
  3. <prosody rate="+10%" pitch="+0Hz">
"""

from __future__ import annotations

import re
from typing import Sequence

# Strip ASCII control characters invalid in XML 1.0 (keep tab, LF, CR).
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def escape_xml_for_ssml(text: str) -> str:
    """Strip invalid XML control characters and escape XML special chars."""
    cleaned = _CONTROL_CHARS_RE.sub("", text)
    return (
        cleaned.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("'", "&apos;")
        .replace('"', "&quot;")
    )


def speed_to_rate_percent(speed: float) -> str:
    """Convert multiplicative speed (e.g. 1.1) into SSML rate (e.g. '+10%')."""
    pct = round((float(speed) - 1.0) * 100)
    return f"{pct:+d}%"


def build_ssml(
    text: str,
    *,
    voice_id: str,
    locale: str = "km-KH",
    speed: float = 1.0,
    pitch: str = "+0Hz",
    volume: str = "+0%",
) -> str:
    """Build 3-layer SSML for a single utterance."""
    rate = speed_to_rate_percent(speed)
    safe_text = escape_xml_for_ssml(text.strip())
    return (
        f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="{escape_xml_for_ssml(locale)}">'
        f'<voice name="{escape_xml_for_ssml(voice_id)}">'
        f'<prosody pitch="{escape_xml_for_ssml(pitch)}" rate="{rate}" volume="{escape_xml_for_ssml(volume)}">'
        f"{safe_text}"
        f"</prosody>"
        f"</voice>"
        f"</speak>"
    )


def build_batch_ssml(
    lines: Sequence[str],
    *,
    voice_id: str,
    locale: str = "km-KH",
    speed: float = 1.0,
    pitch: str = "+0Hz",
    volume: str = "+0%",
    break_ms: int = 600,
) -> str:
    """Build 3-layer SSML joining multiple lines with <break time="600ms"/>."""
    rate = speed_to_rate_percent(speed)
    break_tag = f'<break time="{int(break_ms)}ms"/>'
    body = break_tag.join(escape_xml_for_ssml(line.strip()) for line in lines)
    return (
        f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="{escape_xml_for_ssml(locale)}">'
        f'<voice name="{escape_xml_for_ssml(voice_id)}">'
        f'<prosody pitch="{escape_xml_for_ssml(pitch)}" rate="{rate}" volume="{escape_xml_for_ssml(volume)}">'
        f"{body}"
        f"</prosody>"
        f"</voice>"
        f"</speak>"
    )
