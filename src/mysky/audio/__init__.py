"""Anti-noise streaming audio gating and pluggable ASR backends."""

from .asr import ASRBackend, HttpASRBackend, MockASRBackend
from .pipeline import (
    AudioEvent,
    AudioGatePipeline,
    DenoiserHook,
    HighPassFilter,
    VadHook,
    is_stop_phrase,
    should_suppress_transcript,
)

__all__ = [
    "ASRBackend",
    "AudioEvent",
    "AudioGatePipeline",
    "DenoiserHook",
    "HighPassFilter",
    "HttpASRBackend",
    "MockASRBackend",
    "VadHook",
    "is_stop_phrase",
    "should_suppress_transcript",
]
