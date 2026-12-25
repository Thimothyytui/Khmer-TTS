"""Module 02: Direct WebSocket Edge TTS client & swappable TTSEngine interface.

Supports:
  - `EdgeTTSClient`: uses the maintained `edge-tts` package (handles DRM/Sec-MS-GEC automatically).
  - `EdgeDirectWSClient`: raw `aiohttp` WebSocket sending `Path:speech.config` and
    `Path:ssml` (`application/ssml+xml`), collecting `Path:audio` frames until `Path:turn.end`.
  - Audio validation: enforces `len(audio) > 100` bytes so 0-byte/truncated MP3s fail loudly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
import re
from typing import Sequence
import uuid

from .retry_gate import IncompleteAudioError
from .ssml_builder import build_batch_ssml, build_ssml, speed_to_rate_percent

OUTPUT_FORMAT = "audio-24khz-48kbitrate-mono-mp3"
MIN_VALID_AUDIO_BYTES = 101  # strict `len(audio) > 100`

EDGE_WS_URL = (
    "wss://speech.platform.bing.com/consumer/speech/synthesize/readaloud/edge/v1"
    "?TrustedClientToken=6A5AA1D4EAFF4E9FB37E23D68491D6F4"
)
_HEADER_RE = re.compile(r"Path:([^\r\n]+)")


def validate_audio_bytes(audio: bytes, min_bytes: int = MIN_VALID_AUDIO_BYTES) -> bytes:
    """Reject empty or suspiciously tiny audio payloads."""
    if not audio or len(audio) < min_bytes:
        raise IncompleteAudioError(
            f"Incomplete audio received: {len(audio) if audio else 0} bytes (expected > {min_bytes - 1})"
        )
    return audio


def _rfc1123_now() -> str:
    return datetime.now(timezone.utc).strftime("%a %b %d %Y %H:%M:%S GMT+0000 (Coordinated Universal Time)")


def build_speech_config_message(output_format: str = OUTPUT_FORMAT) -> str:
    """Build Edge TTS `Path:speech.config` frame."""
    return (
        f"X-Timestamp:{_rfc1123_now()}\r\n"
        "Content-Type:application/json; charset=utf-8\r\n"
        "Path:speech.config\r\n\r\n"
        "{"
        '"context":{'
        '"synthesis":{'
        '"audio":{'
        '"metadataoptions":{"sentenceBoundaryEnabled":"false","wordBoundaryEnabled":"false"},'
        f'"outputFormat":"{output_format}"'
        "}"
        "}"
        "}"
        "}\r\n"
    )


def build_ssml_message(ssml: str, request_id: str | None = None) -> str:
    """Build Edge TTS `Path:ssml` frame."""
    req_id = request_id or uuid.uuid4().hex
    return (
        f"X-RequestId:{req_id}\r\n"
        "Content-Type:application/ssml+xml\r\n"
        f"X-Timestamp:{_rfc1123_now()}Z\r\n"
        "Path:ssml\r\n\r\n"
        f"{ssml}"
    )


class TTSEngine(ABC):
    """Swappable TTS engine interface so backup engines can replace Edge TTS."""

    @abstractmethod
    async def synthesize_line(
        self,
        text: str,
        *,
        voice_id: str,
        locale: str = "km-KH",
        speed: float = 1.0,
        pitch: str = "+0Hz",
    ) -> bytes:
        """Synthesize a single line into MP3 bytes."""

    async def synthesize_batch(
        self,
        lines: Sequence[str],
        *,
        voice_id: str,
        locale: str = "km-KH",
        speed: float = 1.0,
        pitch: str = "+0Hz",
        break_ms: int = 600,
    ) -> bytes:
        """Synthesize multiple lines separated by silence pause into MP3 bytes."""
        if len(lines) == 1:
            return await self.synthesize_line(
                lines[0], voice_id=voice_id, locale=locale, speed=speed, pitch=pitch
            )
        joined = "\n\n...\n\n".join(ln.strip() for ln in lines)
        return await self.synthesize_line(
            joined, voice_id=voice_id, locale=locale, speed=speed, pitch=pitch
        )


class EdgeTTSClient(TTSEngine):
    """Default reliable client backed by the `edge-tts` library."""

    def __init__(self, proxy: str | None = None) -> None:
        self.proxy = proxy

    async def synthesize_line(
        self,
        text: str,
        *,
        voice_id: str,
        locale: str = "km-KH",
        speed: float = 1.0,
        pitch: str = "+0Hz",
    ) -> bytes:
        try:
            import edge_tts
        except ImportError as exc:
            raise RuntimeError(
                "edge-tts is not installed. Run: pip install -r requirements.txt"
            ) from exc

        rate = speed_to_rate_percent(speed)
        kwargs: dict[str, object] = {
            "text": text.strip(),
            "voice": voice_id,
            "rate": rate,
            "pitch": pitch,
        }
        if self.proxy:
            kwargs["proxy"] = self.proxy

        communicate = edge_tts.Communicate(**kwargs)
        chunks: list[bytes] = []
        async for msg in communicate.stream():
            if msg.get("type") == "audio":
                data = msg.get("data")
                if isinstance(data, (bytes, bytearray)):
                    chunks.append(bytes(data))

        return validate_audio_bytes(b"".join(chunks))

    async def synthesize_batch(
        self,
        lines: Sequence[str],
        *,
        voice_id: str,
        locale: str = "km-KH",
        speed: float = 1.0,
        pitch: str = "+0Hz",
        break_ms: int = 600,
    ) -> bytes:
        if len(lines) == 1:
            return await self.synthesize_line(
                lines[0], voice_id=voice_id, locale=locale, speed=speed, pitch=pitch
            )
        # Note: edge-tts escapes XML tags inside plain text, so for multi-line
        # batches we insert explicit pause punctuation that splits cleanly at silence,
        # and the Mismatch Safety Guard automatically retries line-by-line if needed.
        pause_text = " ... ... ".join(line.strip() for line in lines)
        return await self.synthesize_line(
            pause_text, voice_id=voice_id, locale=locale, speed=speed, pitch=pitch
        )


class EdgeDirectWSClient(TTSEngine):
    """Direct WebSocket client sending speech.config + 3-layer SSML via aiohttp."""

    def __init__(
        self,
        output_format: str = OUTPUT_FORMAT,
        proxy: str | None = None,
        ws_url: str = EDGE_WS_URL,
    ) -> None:
        self.output_format = output_format
        self.proxy = proxy
        self.ws_url = ws_url

    def _build_url_and_headers(self) -> tuple[str, dict[str, str]]:
        conn_id = uuid.uuid4().hex
        url = f"{self.ws_url}&ConnectionId={conn_id}"
        headers = {
            "Pragma": "no-cache",
            "Cache-Control": "no-cache",
            "Origin": "chrome-extension://jdiccldimpdaibmpdkjnbmckianbfold",
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/130.0.0.0 Safari/537.36 Edg/130.0.0.0"
            ),
        }
        # Attach Sec-MS-GEC token automatically when edge-tts DRM helper is available.
        try:
            from edge_tts.drm import DRM  # type: ignore[import-untyped]

            url += (
                f"&Sec-MS-GEC={DRM.generate_sec_ms_gec()}"
                f"&Sec-MS-GEC-Version={getattr(DRM, 'SEC_MS_GEC_VERSION', '1-130.0.2849.68')}"
            )
            muid = getattr(DRM, "generate_muid", None)
            if callable(muid):
                headers["Cookie"] = f"muid={muid()};"
        except Exception:  # noqa: BLE001
            pass
        return url, headers

    async def _send_ssml(self, ssml: str) -> bytes:
        try:
            import aiohttp
        except ImportError as exc:
            raise RuntimeError(
                "aiohttp is not installed. Run: pip install -r requirements.txt"
            ) from exc

        url, headers = self._build_url_and_headers()
        audio_chunks: list[bytes] = []
        turn_ended = False

        async with aiohttp.ClientSession(headers=headers) as session:
            async with session.ws_connect(url, proxy=self.proxy, heartbeat=20) as ws:
                await ws.send_str(build_speech_config_message(self.output_format))
                await ws.send_str(build_ssml_message(ssml))

                async for msg in ws:
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        match = _HEADER_RE.search(msg.data)
                        if match and match.group(1).strip() == "turn.end":
                            turn_ended = True
                            break
                    elif msg.type == aiohttp.WSMsgType.BINARY:
                        raw = msg.data
                        if len(raw) < 2:
                            continue
                        header_len = int.from_bytes(raw[:2], "big")
                        header_end = 2 + header_len
                        if header_end > len(raw):
                            continue
                        header_text = raw[2:header_end].decode("utf-8", errors="ignore")
                        if "Path:audio" in header_text:
                            payload = raw[header_end:]
                            if payload:
                                audio_chunks.append(payload)
                    elif msg.type in (aiohttp.WSMsgType.ERROR, aiohttp.WSMsgType.CLOSED):
                        break

        if not turn_ended and not audio_chunks:
            raise IncompleteAudioError("WebSocket closed before Path:turn.end with no audio")
        return validate_audio_bytes(b"".join(audio_chunks))

    async def synthesize_line(
        self,
        text: str,
        *,
        voice_id: str,
        locale: str = "km-KH",
        speed: float = 1.0,
        pitch: str = "+0Hz",
    ) -> bytes:
        ssml = build_ssml(text, voice_id=voice_id, locale=locale, speed=speed, pitch=pitch)
        return await self._send_ssml(ssml)

    async def synthesize_batch(
        self,
        lines: Sequence[str],
        *,
        voice_id: str,
        locale: str = "km-KH",
        speed: float = 1.0,
        pitch: str = "+0Hz",
        break_ms: int = 600,
    ) -> bytes:
        if len(lines) == 1:
            return await self.synthesize_line(
                lines[0], voice_id=voice_id, locale=locale, speed=speed, pitch=pitch
            )
        ssml = build_batch_ssml(
            lines,
            voice_id=voice_id,
            locale=locale,
            speed=speed,
            pitch=pitch,
            break_ms=break_ms,
        )
        return await self._send_ssml(ssml)


def create_tts_engine(backend: str = "edge-tts", proxy: str | None = None) -> TTSEngine:
    """Factory creating the configured TTS backend."""
    normalized = backend.strip().lower()
    if normalized == "edge-tts":
        return EdgeTTSClient(proxy=proxy)
    if normalized == "direct-ws":
        return EdgeDirectWSClient(proxy=proxy)
    raise ValueError(f"Unknown backend {backend!r}. Use 'edge-tts' or 'direct-ws'.")
