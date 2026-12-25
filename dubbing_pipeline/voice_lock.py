"""Module 01: Voice Catalog & immutable StrictVoiceLock.

Prevents voice drift or accidental mutation mid-story.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class VoiceProfile:
    """Metadata describing an approved Edge TTS neural voice."""

    voice_id: str
    locale: str
    gender: str
    label: str
    default_speed: float = 1.0
    default_pitch: str = "+0Hz"


VOICE_CATALOG: dict[str, VoiceProfile] = {
    # Khmer voices
    "km_male": VoiceProfile(
        voice_id="km-KH-PisethNeural",
        locale="km-KH",
        gender="Male",
        label="Piseth (Khmer Male)",
        default_speed=1.10,
    ),
    "km_female": VoiceProfile(
        voice_id="km-KH-SreymomNeural",
        locale="km-KH",
        gender="Female",
        label="Sreymom (Khmer Female)",
        default_speed=1.10,
    ),
    # English voices
    "en_andrew": VoiceProfile(
        voice_id="en-US-AndrewMultilingualNeural",
        locale="en-US",
        gender="Male",
        label="Andrew (English Male)",
        default_speed=1.0,
    ),
    "en_brian": VoiceProfile(
        voice_id="en-US-BrianMultilingualNeural",
        locale="en-US",
        gender="Male",
        label="Brian (English Male)",
        default_speed=1.0,
    ),
    "en_jenny": VoiceProfile(
        voice_id="en-US-JennyNeural",
        locale="en-US",
        gender="Female",
        label="Jenny (English Female)",
        default_speed=1.0,
    ),
    "en_aria": VoiceProfile(
        voice_id="en-US-AriaNeural",
        locale="en-US",
        gender="Female",
        label="Aria (English Female)",
        default_speed=1.0,
    ),
}

# Build reverse lookup by exact Edge voice short name too.
_BY_VOICE_ID: dict[str, VoiceProfile] = {
    profile.voice_id.lower(): profile for profile in VOICE_CATALOG.values()
}


def get_voice_profile(voice_or_alias: str) -> VoiceProfile:
    """Resolve a catalog alias (e.g. 'km_male') or exact voice ID."""
    key = voice_or_alias.strip()
    if key in VOICE_CATALOG:
        return VOICE_CATALOG[key]
    lower = key.lower()
    if lower in _BY_VOICE_ID:
        return _BY_VOICE_ID[lower]
    # Support short aliases matching the reel examples.
    short_aliases = {
        "en-us-andrew": "en_andrew",
        "en-us-brian": "en_brian",
        "en-us-jenny": "en_jenny",
        "en-us-aria": "en_aria",
        "piseth": "km_male",
        "sreymom": "km_female",
    }
    if lower in short_aliases:
        return VOICE_CATALOG[short_aliases[lower]]
    raise ValueError(
        f"Unknown voice {voice_or_alias!r}. Available aliases: {', '.join(VOICE_CATALOG)}"
    )


class StrictVoiceLock:
    """Immutable voice lock object to guarantee consistent narration.

    Any attempt to mutate attributes after initialization raises AttributeError.
    """

    __slots__ = ("voice_id", "locale", "speed", "pitch", "speaker_map", "_locked")

    def __init__(
        self,
        voice_id: str,
        *,
        locale: str | None = None,
        speed: float = 1.0,
        pitch: str = "+0Hz",
        speaker_map: Mapping[str, str] | None = None,
        allow_custom_voice: bool = False,
    ) -> None:
        if allow_custom_voice:
            resolved_id = voice_id.strip()
            resolved_locale = locale or "-".join(resolved_id.split("-")[:2]) or "en-US"
        else:
            profile = get_voice_profile(voice_id)
            resolved_id = profile.voice_id
            resolved_locale = locale or profile.locale

        if not (0.5 <= speed <= 2.0):
            raise ValueError(f"speed must be between 0.5 and 2.0, got {speed}")

        resolved_speakers: dict[str, str] = {}
        if speaker_map:
            for speaker, sp_voice in speaker_map.items():
                sp_key = speaker.strip().lower()
                if allow_custom_voice:
                    resolved_speakers[sp_key] = sp_voice.strip()
                else:
                    resolved_speakers[sp_key] = get_voice_profile(sp_voice).voice_id

        object.__setattr__(self, "voice_id", resolved_id)
        object.__setattr__(self, "locale", resolved_locale)
        object.__setattr__(self, "speed", float(speed))
        object.__setattr__(self, "pitch", pitch.strip())
        # Store as immutable tuple-of-pairs to prevent external dict mutation.
        object.__setattr__(self, "speaker_map", tuple(sorted(resolved_speakers.items())))
        object.__setattr__(self, "_locked", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_locked", False):
            raise AttributeError("Locked! StrictVoiceLock cannot be modified.")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        raise AttributeError("Locked! StrictVoiceLock attributes cannot be deleted.")

    def resolve_speaker(self, speaker: str | None) -> str:
        """Return the locked voice ID for the given speaker label."""
        if not speaker:
            return self.voice_id
        sp_key = speaker.strip().lower()
        for key, vid in self.speaker_map:
            if key == sp_key:
                return vid
        return self.voice_id

    def as_dict(self) -> dict[str, Any]:
        return {
            "voice_id": self.voice_id,
            "locale": self.locale,
            "speed": self.speed,
            "pitch": self.pitch,
            "speaker_map": dict(self.speaker_map),
        }

    def __repr__(self) -> str:
        return (
            f"StrictVoiceLock(voice_id={self.voice_id!r}, locale={self.locale!r}, "
            f"speed={self.speed!r}, pitch={self.pitch!r}, speakers={dict(self.speaker_map)!r})"
        )
