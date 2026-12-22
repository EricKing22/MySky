"""Anti-noise streaming audio gating and pluggable ASR backends."""

from .asr import (
    ASRBackend,
    HttpASRBackend,
    MockASRBackend,
    SenseVoiceLocalASRBackend,
    probe_local_asr_status,
    resolve_local_sensevoice_files,
    strip_sensevoice_tags,
)
from .pipeline import (
    AudioEvent,
    AudioGatePipeline,
    DenoiserHook,
    HighPassFilter,
    VadHook,
    is_asr_hallucination,
    is_stop_phrase,
    should_suppress_transcript,
)
from .session import AudioStreamSession

__all__ = [
    "ASRBackend",
    "AudioEvent",
    "AudioGatePipeline",
    "AudioStreamSession",
    "DenoiserHook",
    "HighPassFilter",
    "HttpASRBackend",
    "MockASRBackend",
    "SenseVoiceLocalASRBackend",
    "VadHook",
    "is_asr_hallucination",
    "is_stop_phrase",
    "probe_local_asr_status",
    "resolve_local_sensevoice_files",
    "should_suppress_transcript",
    "strip_sensevoice_tags",
]
