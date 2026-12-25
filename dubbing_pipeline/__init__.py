"""8-step production-style local Edge TTS dubbing pipeline."""

from .voice_lock import StrictVoiceLock, VOICE_CATALOG, VoiceProfile, get_voice_profile
from .ssml_builder import build_ssml, escape_xml_for_ssml, speed_to_rate_percent
from .batch_planner import TTSBatch, plan_batches
from .rhythm_tempo import compute_slot_atempo_factor, fit_wav_to_slot
from .retry_gate import (
    ErrorCategory,
    classify_tts_error,
    check_success_gate,
)
from .pipeline import DubbingConfig, DubbingReport, run_dubbing_pipeline

__all__ = [
    "StrictVoiceLock",
    "VOICE_CATALOG",
    "VoiceProfile",
    "get_voice_profile",
    "build_ssml",
    "escape_xml_for_ssml",
    "speed_to_rate_percent",
    "TTSBatch",
    "plan_batches",
    "compute_slot_atempo_factor",
    "fit_wav_to_slot",
    "ErrorCategory",
    "classify_tts_error",
    "check_success_gate",
    "DubbingConfig",
    "DubbingReport",
    "run_dubbing_pipeline",
]
