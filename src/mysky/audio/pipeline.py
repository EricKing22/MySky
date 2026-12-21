"""5-layer streaming audio gate: 80Hz HPF, optional denoiser, VAD, near-field SNR, multi-frame onset."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import deque
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..config import AudioSettings

STOP_PHRASES: frozenset[str] = frozenset(
    {
        "stop",
        "cancel",
        "halt",
        "abort",
        "wait",
        "停",
        "停下",
        "停止",
        "取消",
        "不对",
        "哦不对",
        "等等",
    }
)
FILLER_NOISE_PHRASES: frozenset[str] = frozenset(
    {
        "啊",
        "嗯",
        "呃",
        "哦",
        "唉",
        "哎",
        "呀",
        "哇",
        "哈",
        "哼",
        "呵",
        "唔",
        "uh",
        "um",
        "ah",
        "eh",
        "oh",
        "hm",
        "hmm",
        "mm",
        "mhm",
        "erm",
        "er",
        "ん",
        "うん",
        "うーん",
        "えー",
        "あー",
        "응",
        "음",
        "으음",
        "เอ็น",
        "เอ่อ",
        "อืม",
        "อือ",
        "อ่า",
        "эм",
        "мм",
        "хм",
        "إم",
        "هم",
        "हम्म",
    }
)
_STRIP_UNICODE_CATEGORIES: frozenset[str] = frozenset({"P", "S", "Z", "C"})
_KEEP_SYMBOL_CHARS: frozenset[str] = frozenset("&@#+/%$¥€£")
_REPEAT_CHAR_RE = re.compile(r"(.)\1+")
_TRIPLE_REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")
MIN_PARTIAL_INTERVAL_MS = 250


def normalize_phrase(text: str) -> str:
    return "".join(
        ch
        for ch in unicodedata.normalize("NFKC", text or "").lower()
        if ch in _KEEP_SYMBOL_CHARS or unicodedata.category(ch)[0] not in _STRIP_UNICODE_CATEGORIES
    )


def is_stop_phrase(text: str) -> bool:
    norm = normalize_phrase(text)
    if not norm:
        return False
    return norm in STOP_PHRASES


def should_suppress_transcript(text: str, *, active: bool) -> bool:
    """Suppress empty or pure filler-noise transcripts while preserving short steering commands."""
    norm = normalize_phrase(text)
    if not norm:
        return True
    if is_stop_phrase(norm):
        return False
    if not active:
        return False
    return (
        norm in FILLER_NOISE_PHRASES
        or _REPEAT_CHAR_RE.sub(r"\1", norm) in FILLER_NOISE_PHRASES
        or _TRIPLE_REPEAT_CHAR_RE.sub(r"\1\1", norm) in FILLER_NOISE_PHRASES
    )


class DenoiserHook(Protocol):
    def enhance(self, frame_f32: np.ndarray) -> np.ndarray: ...


class VadHook(Protocol):
    def probability(self, frame_f32: np.ndarray) -> float: ...


class HighPassFilter:
    """First-order recursive high-pass filter (default 80 Hz) to attenuate fan/HVAC rumble."""

    def __init__(self, cutoff_hz: float = 80.0, sample_rate: int = 16000) -> None:
        rc = 1.0 / (2.0 * math.pi * max(1.0, cutoff_hz))
        dt = 1.0 / max(1, sample_rate)
        self._alpha = rc / (rc + dt)
        self._prev_x = 0.0
        self._prev_y = 0.0

    def reset(self) -> None:
        self._prev_x = 0.0
        self._prev_y = 0.0

    def process(self, samples: np.ndarray) -> np.ndarray:
        """Apply single-pole IIR recurrence y[n] = alpha * (y[n-1] + x[n] - x[n-1])."""
        if samples.size == 0:
            return samples
        # Native float iteration avoids per-element NumPy scalar boxing overhead.
        alpha = self._alpha
        px = self._prev_x
        py = self._prev_y
        out_list: list[float] = []
        append = out_list.append
        for x in samples.tolist():
            y = alpha * (py + x - px)
            append(y)
            px = x
            py = y
        self._prev_x = px
        self._prev_y = py
        return np.asarray(out_list, dtype=np.float32)


class EnergySpectralVad:
    """Deterministic zero-dependency fallback VAD combining speech-band energy and spectral ratio."""

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = max(8000, int(sample_rate))
        self._mask_cache: dict[int, np.ndarray] = {}

    def _voice_mask(self, frame_size: int) -> np.ndarray:
        mask = self._mask_cache.get(frame_size)
        if mask is None:
            freqs = np.fft.rfftfreq(frame_size, d=1.0 / float(self.sample_rate))
            mask = (freqs >= 120.0) & (freqs <= 3400.0)
            self._mask_cache[frame_size] = mask
        return mask

    def probability(self, frame_f32: np.ndarray) -> float:
        if frame_f32.size < 16:
            return 0.0
        rms = float(np.sqrt(np.mean(frame_f32 * frame_f32)))
        if rms < 1e-4:
            return 0.0
        power = np.abs(np.fft.rfft(frame_f32)) ** 2
        voice_band = self._voice_mask(frame_f32.size)
        total_energy = float(np.sum(power)) + 1e-12
        voice_ratio = float(np.sum(power[voice_band])) / total_energy
        # Impulsive keyboard clicks have broadband/high-frequency energy; tonal speech concentrates in 120-3400 Hz.
        energy_score = min(1.0, rms / 0.024)
        return max(0.0, min(1.0, energy_score * (0.35 + 0.85 * voice_ratio)))


@dataclass(frozen=True)
class AudioEvent:
    kind: str  # "speech_start" | "barge_in" | "utterance_partial" | "utterance_end"
    pcm16: bytes = b""
    rms: float = 0.0
    vad_prob: float = 0.0
    snr_ratio: float = 0.0
    frame_index: int = 0
    reason: str = "silence"  # "silence" | "max_utterance" | "flush" | "partial"
    chunk_index: int = 0
    truncated: bool = False
    utterance_id: int = 0
    damaged: bool = False


@dataclass
class AudioGatePipeline:
    """Dual-track 5-layer anti-noise speech detector preserving clean HPF audio for ASR."""

    settings: AudioSettings
    denoiser: DenoiserHook | None = None
    vad: VadHook | None = None
    active: bool = False
    tts_active: bool = False
    partial_interval_ms: int | None = None

    def __post_init__(self) -> None:
        if self.vad is None:
            self.vad = EnergySpectralVad(sample_rate=self.settings.sample_rate)
        if self.partial_interval_ms is None:
            self.partial_interval_ms = max(0, int(self.settings.partial_interval_ms))
        self._hpf = HighPassFilter(self.settings.highpass_hz, self.settings.sample_rate)
        self._noise_floor: float = 0.004
        self._speech_streak: int = 0
        self._silence_streak: int = 0
        self._in_speech: bool = False
        self._frame_index: int = 0
        self._utterance_id: int = 0
        self._chunk_index: int = 0
        self._bytes_since_partial: int = 0
        self._tail_damaged: bool = False
        self._post_reset_silence: int = 0
        self._utterance_damaged: bool = False
        self._pending_pcm = bytearray()
        self._pre_roll: deque[bytes] = deque(maxlen=max(0, self.settings.pre_roll_frames))
        self._onset_frames: list[bytes] = []
        self._raw_buffer = bytearray()
        # Sample-aligned hard byte ceiling enforced across pre-roll, streaming frames, and flush.
        raw_cap = (
            int(self.settings.sample_rate * max(1000, self.settings.max_utterance_ms) / 1000) * 2
        )
        self._max_utterance_bytes = max(2, raw_cap - (raw_cap % 2))

    def reset(self, *, mark_tail_damaged: bool = False, force_damaged: bool = False) -> None:
        was_speaking = self._in_speech or self._speech_streak > 0 or bool(self._raw_buffer)
        self._hpf.reset()
        self._speech_streak = 0
        self._silence_streak = 0
        self._in_speech = False
        self._chunk_index = 0
        self._bytes_since_partial = 0
        self._utterance_damaged = False
        self._tail_damaged = (
            bool(self._tail_damaged or force_damaged or was_speaking)
            if mark_tail_damaged
            else bool(force_damaged)
        )
        self._post_reset_silence = 0
        self._pending_pcm.clear()
        self._pre_roll.clear()
        self._onset_frames.clear()
        self._raw_buffer.clear()

    def push_pcm16(self, pcm16: bytes) -> list[AudioEvent]:
        """Accumulate 16-bit mono LE PCM bytes and process exact fixed-size frames in O(N)."""
        if not pcm16:
            return []
        self._pending_pcm.extend(pcm16)
        frame_bytes = self.settings.frame_samples * 2
        if frame_bytes <= 0:
            return []
        n_frames = len(self._pending_pcm) // frame_bytes
        if n_frames <= 0:
            return []
        consume = n_frames * frame_bytes
        batch = bytes(self._pending_pcm[:consume])
        del self._pending_pcm[:consume]
        view = memoryview(batch)
        events: list[AudioEvent] = []
        for off in range(0, consume, frame_bytes):
            chunk = (
                np.frombuffer(view[off : off + frame_bytes], dtype=np.int16).astype(np.float32)
                / 32768.0
            )
            events.extend(self._process_frame(chunk))
        return events

    def _utterance_end_event(
        self,
        pcm16: bytes,
        *,
        rms: float = 0.0,
        vad_prob: float = 0.0,
        snr_ratio: float = 0.0,
        reason: str = "silence",
        chunk_index: int = 0,
        truncated: bool = False,
    ) -> AudioEvent:
        return AudioEvent(
            kind="utterance_end",
            pcm16=pcm16,
            rms=rms,
            vad_prob=vad_prob,
            snr_ratio=snr_ratio,
            frame_index=self._frame_index,
            reason=reason,
            chunk_index=chunk_index,
            truncated=truncated,
            utterance_id=self._utterance_id,
            damaged=self._utterance_damaged,
        )

    def _partial_interval_bytes(self) -> int:
        ms = self.partial_interval_ms or 0
        if ms <= 0:
            return 0
        effective_ms = max(MIN_PARTIAL_INTERVAL_MS, ms)
        raw = int(self.settings.sample_rate * effective_ms / 1000) * 2
        return max(2, raw - (raw % 2))

    def _append_bounded_pcm(
        self,
        pcm_bytes: bytes,
        *,
        rms: float = 0.0,
        vad_prob: float = 0.0,
        snr_ratio: float = 0.0,
        emit_partials: bool = True,
    ) -> list[AudioEvent]:
        """Append PCM16 bytes while strictly capping every emitted chunk to `_max_utterance_bytes`.

        Preserves exact 2-byte sample alignment, retains `_silence_streak` so silence spanning
        a chunk boundary still closes the utterance, and carries any remainder into `_raw_buffer`
        so continuous voiced segments never lose samples or re-trigger spurious `barge_in`.
        """
        events: list[AudioEvent] = []
        limit = self._max_utterance_bytes
        partial_bytes = self._partial_interval_bytes() if emit_partials else 0
        view = memoryview(pcm_bytes)
        offset = 0
        while offset < len(view):
            space = limit - len(self._raw_buffer)
            take = min(space, len(view) - offset)
            self._raw_buffer.extend(view[offset : offset + take])
            self._bytes_since_partial += take
            offset += take
            if len(self._raw_buffer) >= limit:
                payload = bytes(self._raw_buffer)
                self._raw_buffer.clear()
                self._bytes_since_partial = 0
                events.append(
                    self._utterance_end_event(
                        payload,
                        rms=rms,
                        vad_prob=vad_prob,
                        snr_ratio=snr_ratio,
                        reason="max_utterance",
                        chunk_index=self._chunk_index,
                        truncated=True,
                    )
                )
                self._chunk_index += 1
        if partial_bytes > 0 and self._raw_buffer and self._bytes_since_partial >= partial_bytes:
            self._bytes_since_partial = 0
            # Bound partial ASR upload to the latest 4s window so interim traffic stays O(1).
            partial_window = max(2, int(self.settings.sample_rate * 4) * 2)
            partial_pcm = (
                bytes(self._raw_buffer[-partial_window:])
                if len(self._raw_buffer) > partial_window
                else bytes(self._raw_buffer)
            )
            events.append(
                AudioEvent(
                    kind="utterance_partial",
                    pcm16=partial_pcm,
                    rms=rms,
                    vad_prob=vad_prob,
                    snr_ratio=snr_ratio,
                    frame_index=self._frame_index,
                    reason="partial",
                    chunk_index=self._chunk_index,
                    truncated=False,
                    utterance_id=self._utterance_id,
                    damaged=self._utterance_damaged,
                )
            )
        return events

    def flush(self) -> list[AudioEvent]:
        """Emit buffered speech (including complete PCM16 tail samples) respecting byte cap."""
        events: list[AudioEvent] = []
        if self._in_speech and len(self._pending_pcm) >= 2:
            tail_bytes = len(self._pending_pcm) - (len(self._pending_pcm) % 2)
            tail_samples = (
                np.frombuffer(bytes(self._pending_pcm[:tail_bytes]), dtype=np.int16).astype(
                    np.float32
                )
                / 32768.0
            )
            hpf_tail = self._hpf.process(tail_samples)
            tail_pcm = np.clip(hpf_tail * 32767.0, -32768, 32767).astype(np.int16).tobytes()
            events.extend(self._append_bounded_pcm(tail_pcm, emit_partials=False))
        if self._in_speech and (self._raw_buffer or self._chunk_index > 0):
            events.append(
                self._utterance_end_event(
                    bytes(self._raw_buffer),
                    reason="flush",
                    chunk_index=self._chunk_index,
                    truncated=False,
                )
            )
        self._in_speech = False
        self._speech_streak = 0
        self._silence_streak = 0
        self._chunk_index = 0
        self._bytes_since_partial = 0
        self._utterance_damaged = False
        self._tail_damaged = False
        self._post_reset_silence = 0
        self._pending_pcm.clear()
        self._pre_roll.clear()
        self._onset_frames.clear()
        self._raw_buffer.clear()
        return events

    def _release_utterance(
        self, *, rms: float, vad_prob: float, snr_ratio: float
    ) -> list[AudioEvent]:
        payload = bytes(self._raw_buffer)
        chunk_idx = self._chunk_index
        self._in_speech = False
        self._speech_streak = 0
        self._silence_streak = 0
        self._chunk_index = 0
        self._bytes_since_partial = 0
        self._pre_roll.clear()
        self._onset_frames.clear()
        self._raw_buffer.clear()
        if not payload and chunk_idx == 0:
            self._utterance_damaged = False
            return []
        ev = self._utterance_end_event(
            payload,
            rms=rms,
            vad_prob=vad_prob,
            snr_ratio=snr_ratio,
            reason="silence",
            chunk_index=chunk_idx,
            truncated=False,
        )
        self._utterance_damaged = False
        return [ev]

    def _process_frame(self, chunk: np.ndarray) -> list[AudioEvent]:
        self._frame_index += 1
        # Layer 1: 80 Hz high-pass filter (Track B preserves undistorted HPF audio for ASR).
        hpf_frame = self._hpf.process(chunk)

        # Layer 2: Optional programmatic neural denoiser on Track A (gating track).
        gate_frame = self.denoiser.enhance(hpf_frame) if self.denoiser is not None else hpf_frame

        # Layer 3: VAD probability.
        assert self.vad is not None
        vad_prob = float(self.vad.probability(gate_frame))
        rms = float(np.sqrt(np.mean(gate_frame * gate_frame))) if gate_frame.size else 0.0

        # Layer 4: Near-field RMS & SNR threshold (echo multiplier applies only during TTS playback).
        rms_floor = self.settings.min_speech_rms * (
            self.settings.active_rms_multiplier if self.tts_active else 1.0
        )
        snr_ratio = rms / max(self._noise_floor, 1e-4)
        is_voiced = (
            vad_prob >= self.settings.vad_threshold
            and rms >= rms_floor
            and snr_ratio >= self.settings.min_snr_ratio
        )

        # Update noise floor strictly on low-energy quiet frames (bounded below noise_floor_cap).
        if not self._in_speech and not is_voiced and rms <= self.settings.noise_floor_cap * 1.5:
            self._noise_floor = min(
                self.settings.noise_floor_cap,
                0.92 * self._noise_floor + 0.08 * rms,
            )

        # Layer 5: Pre-onset lookback ring buffer, multi-frame onset gate, and natural pause release.
        events: list[AudioEvent] = []
        hpf_pcm = np.clip(hpf_frame * 32767.0, -32768, 32767).astype(np.int16).tobytes()
        required_onset = (
            self.settings.onset_frames_active if self.active else self.settings.onset_frames_idle
        )

        if is_voiced:
            self._silence_streak = 0
            self._post_reset_silence = 0
            self._speech_streak += 1
            if not self._in_speech:
                self._onset_frames.append(hpf_pcm)
                if self._speech_streak >= required_onset:
                    self._in_speech = True
                    self._utterance_id += 1
                    self._chunk_index = 0
                    self._bytes_since_partial = 0
                    self._utterance_damaged = self._tail_damaged
                    self._tail_damaged = False
                    events.append(
                        AudioEvent(
                            kind="barge_in" if self.active else "speech_start",
                            rms=rms,
                            vad_prob=vad_prob,
                            snr_ratio=snr_ratio,
                            frame_index=self._frame_index,
                            utterance_id=self._utterance_id,
                            damaged=self._utterance_damaged,
                        )
                    )
                    preroll = b"".join(self._pre_roll) + b"".join(self._onset_frames)
                    self._pre_roll.clear()
                    self._onset_frames.clear()
                    events.extend(
                        self._append_bounded_pcm(
                            preroll, rms=rms, vad_prob=vad_prob, snr_ratio=snr_ratio
                        )
                    )
            else:
                events.extend(
                    self._append_bounded_pcm(
                        hpf_pcm, rms=rms, vad_prob=vad_prob, snr_ratio=snr_ratio
                    )
                )
        else:
            if not self._in_speech:
                if self._tail_damaged:
                    # Never carry sub-onset damaged fragments into the clean pre-roll buffer.
                    self._onset_frames.clear()
                    self._speech_streak = 0
                    self._post_reset_silence += 1
                    if self._post_reset_silence >= max(3, self.settings.onset_frames_idle):
                        self._tail_damaged = False
                        self._post_reset_silence = 0
                        self._pre_roll.clear()
                else:
                    for prev in self._onset_frames:
                        self._pre_roll.append(prev)
                    self._onset_frames.clear()
                    self._speech_streak = 0
                    self._pre_roll.append(hpf_pcm)
            else:
                self._speech_streak = 0
                self._onset_frames.clear()
                events.extend(
                    self._append_bounded_pcm(
                        hpf_pcm, rms=rms, vad_prob=vad_prob, snr_ratio=snr_ratio
                    )
                )
                self._silence_streak += 1
                if self._silence_streak >= self.settings.silence_release_frames:
                    events.extend(
                        self._release_utterance(rms=rms, vad_prob=vad_prob, snr_ratio=snr_ratio)
                    )
        return events
