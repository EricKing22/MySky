"""Tests for the 5-layer anti-noise audio gate and stop-phrase filter."""

from __future__ import annotations

import numpy as np

from mysky.audio import AudioGatePipeline, is_stop_phrase, should_suppress_transcript
from mysky.config import AudioSettings


def _pcm_from_float(sig: np.ndarray) -> bytes:
    return np.clip(sig * 32767.0, -32768, 32767).astype(np.int16).tobytes()


def _sine_wave(freq_hz: float, duration_s: float, amplitude: float, sr: int = 16000) -> bytes:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / sr
    return _pcm_from_float(amplitude * np.sin(2.0 * np.pi * freq_hz * t))


def test_low_freq_rumble_and_far_field_noise_do_not_trigger() -> None:
    pipe = AudioGatePipeline(AudioSettings(), active=True)
    # 40 Hz HVAC hum attenuated by 80 Hz HPF.
    hum_events = pipe.push_pcm16(_sine_wave(40.0, 0.5, 0.03))
    assert hum_events == []

    # Quiet far-field voice (RMS ~0.008 < active threshold ~0.036).
    far_events = pipe.push_pcm16(_sine_wave(440.0, 0.5, 0.011))
    assert far_events == []


def test_near_field_speech_triggers_barge_in_and_utterance_end() -> None:
    pipe = AudioGatePipeline(AudioSettings(), active=True)
    speech_events = pipe.push_pcm16(_sine_wave(440.0, 0.35, 0.18))
    assert any(ev.kind == "barge_in" for ev in speech_events)

    silence = bytes(2 * 16000)  # 1.0s silence triggers release
    end_events = pipe.push_pcm16(silence)
    assert any(ev.kind == "utterance_end" and len(ev.pcm16) > 0 for ev in end_events)


def test_stop_phrase_and_single_char_suppression() -> None:
    assert is_stop_phrase("停下！")
    assert is_stop_phrase("哦，不对。")
    assert is_stop_phrase("STOP")
    assert not should_suppress_transcript("停", active=True)
    assert should_suppress_transcript("啊", active=True)
    assert not should_suppress_transcript("打开浏览器", active=True)
