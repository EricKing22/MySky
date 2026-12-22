"""Tests for the 5-layer anti-noise audio gate and stop-phrase filter."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

from mysky.audio import AudioGatePipeline, is_stop_phrase, should_suppress_transcript
from mysky.audio.pipeline import normalize_phrase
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
    assert should_suppress_transcript("嗯！", active=True)
    assert should_suppress_transcript("hmm...", active=True)
    assert not should_suppress_transcript("啊", active=False)
    # Meaningful single-character steering directions/commands must NOT be suppressed.
    for short_cmd in ("左", "右", "上", "下", "好", "是"):
        assert not should_suppress_transcript(short_cmd, active=True)
    assert should_suppress_transcript("。。。", active=True)
    assert not should_suppress_transcript("打开浏览器", active=True)


def test_unicode_normalize_multilingual_fillers_and_brand_symbols() -> None:
    """EXP2-P1-2: NFKC normalization, brand symbol preservation, and strict filler whitelist."""
    # NFKC + Unicode category stripping keeps letters, combining marks (Mn/Mc), and brand symbols.
    assert normalize_phrase("เอ็น") == "เอ็น"
    assert normalize_phrase("เอ็น。") == "เอ็น"
    assert normalize_phrase("嗯…") == "嗯"
    assert normalize_phrase("hmm...") == "hmm"
    assert normalize_phrase("。。。") == ""
    assert normalize_phrase("「嗯」") == "嗯"
    assert normalize_phrase("🤔🎉") == ""
    assert normalize_phrase("हम्म।") == "हम्म"
    assert normalize_phrase("H&M") == "h&m"
    assert normalize_phrase("Ｈ＆Ｍ") == "h&m"
    assert normalize_phrase("H & M") == "h&m"
    assert normalize_phrase("C++") == "c++"
    assert normalize_phrase("¥99") == "¥99"

    # Active suppression: strict whitelist of confirmed multilingual hesitation fillers + repeats.
    for filler in (
        "嗯。",
        "嗯…",
        "嗯嗯嗯",
        "嗯嗯嗯！",
        "hmm...",
        "hmmmmm",
        "uhhhh",
        "ummmm",
        "mmm...",
        "erm",
        "er",
        "ん",
        "うん",
        "うーん",
        "うーーーん",
        "えー",
        "あー",
        "응",
        "음",
        "으음",
        "เอ็น",
        "เอ็น.",
        "เอ่อ",
        "อืม",
        "อือ",
        "อือออ",
        "อ่า",
        "эм",
        "мм",
        "ммм",
        "хм",
        "إم",
        "هم",
        "हम्म",
        "हम्म।",
    ):
        assert should_suppress_transcript(filler, active=True), f"suppress: {filler!r}"

    # Stop phrases ALWAYS take precedence over suppression (including fullwidth ASCII).
    for stop_text in (
        "停",
        "停下！",
        "停…",
        "stop",
        "STOP...",
        "ＳＴＯＰ",
        "cancel",
        "哦，不对。",
        "等等",
    ):
        assert is_stop_phrase(stop_text)
        assert not should_suppress_transcript(stop_text, active=True)

    # Idle mode (active=False) keeps prior behavior: only empty/punct-only is suppressed.
    assert should_suppress_transcript("", active=False)
    assert should_suppress_transcript("。。。", active=False)
    for idle_text in (
        "啊",
        "嗯",
        "嗯嗯嗯",
        "hmm...",
        "erm",
        "ん",
        "응",
        "เอ็น",
        "เอ่อ",
        "อืม",
        "อือออ",
        "эм",
        "إم",
        "हम्म",
    ):
        assert not should_suppress_transcript(idle_text, active=False), f"idle: {idle_text!r}"

    # Real foreign commands, affirmatives, brands, and short CN/EN commands MUST NEVER be suppressed.
    for keep_cmd in (
        "上",
        "下",
        "左",
        "右",
        "好",
        "是",
        "滚",
        "回车",
        "打开浏览器",
        "up",
        "down",
        "go",
        "ok",
        "no",
        "yes",
        "tab",
        "esc",
        "m",
        "5",
        "ＯＫ",
        "ＵＰ",
        "１２３",
        "H&M",
        "Ｈ＆Ｍ",
        "M&M",
        "ครับ",
        "ええ",
        "어",
        "ストップ",
        "やめて",
        "취소",
        "멈춰",
        "стоп",
        "отмена",
        "หยุด",
        "スクロール",
        "스크롤",
        "вниз",
        "下にスクロールしてください",
        "아래로 스크롤해 주세요",
        "아래로 스크롤",
        "スクロールしてください",
    ):
        assert not should_suppress_transcript(keep_cmd, active=True), f"keep: {keep_cmd!r}"


def test_soft_near_field_speech_and_tts_echo_multiplier() -> None:
    # Amplitude 0.022 -> RMS ~0.0155 (normal soft laptop mic speech).
    soft_speech = _sine_wave(440.0, 0.35, 0.022)

    # Idle and active (without TTS playback) must both detect soft near-field speech.
    idle_pipe = AudioGatePipeline(AudioSettings(), active=False)
    assert any(ev.kind == "speech_start" for ev in idle_pipe.push_pcm16(soft_speech))

    active_silent_pipe = AudioGatePipeline(AudioSettings(), active=True, tts_active=False)
    assert any(ev.kind == "barge_in" for ev in active_silent_pipe.push_pcm16(soft_speech))

    # When TTS playback IS active, the echo multiplier raises the floor (0.012 * 1.35 = 0.0162)
    # so 0.0155 RMS echo is rejected while slightly stronger user barge-in (0.030 amp -> 0.021 RMS) passes.
    tts_pipe = AudioGatePipeline(AudioSettings(), active=True, tts_active=True)
    assert tts_pipe.push_pcm16(soft_speech) == []
    assert any(ev.kind == "barge_in" for ev in tts_pipe.push_pcm16(_sine_wave(440.0, 0.35, 0.030)))


def test_pre_onset_ring_buffer_preserves_leading_audio_before_trigger() -> None:
    cfg = AudioSettings(pre_roll_frames=6, onset_frames_idle=3)
    pipe = AudioGatePipeline(cfg, active=False)

    # 8 quiet lead-in frames (below threshold; last 6 frames kept in pre-roll ring buffer).
    lead_in = _sine_wave(440.0, 8 * 0.032, 0.008)
    assert pipe.push_pcm16(lead_in) == []

    # 3 voiced onset frames trigger speech_start and include 6 pre-roll + 3 onset = 9 frames (9216 B).
    voiced = _sine_wave(440.0, 3 * 0.032, 0.15)
    start_events = pipe.push_pcm16(voiced)
    assert any(ev.kind == "speech_start" for ev in start_events)
    flushed = pipe.flush()
    assert len(flushed) == 1
    assert flushed[0].reason == "flush"
    assert flushed[0].truncated is False
    assert len(flushed[0].pcm16) == 9 * 1024


def test_natural_mid_sentence_pause_does_not_split_utterance() -> None:
    pipe = AudioGatePipeline(AudioSettings(), active=False)
    voiced = _sine_wave(440.0, 0.32, 0.16)
    # 512 ms (16 frames < default 22 frames / 704 ms) pause must NOT close the utterance.
    mid_pause = bytes(16 * 1024)
    ev1 = pipe.push_pcm16(voiced) + pipe.push_pcm16(mid_pause) + pipe.push_pcm16(voiced)
    assert sum(1 for e in ev1 if e.kind == "speech_start") == 1
    assert not any(e.kind == "utterance_end" for e in ev1)

    # 768 ms (24 frames >= 22) silence closes the single continuous utterance cleanly.
    end_events = pipe.push_pcm16(bytes(24 * 1024))
    ends = [e for e in end_events if e.kind == "utterance_end"]
    assert len(ends) == 1
    assert ends[0].reason == "silence"
    assert ends[0].truncated is False
    assert ends[0].chunk_index == 0


def test_max_utterance_chunk_metadata_and_optional_partial_events() -> None:
    cfg = AudioSettings(max_utterance_ms=1000, partial_interval_ms=320)
    pipe = AudioGatePipeline(cfg, active=False)
    events = pipe.push_pcm16(_sine_wave(440.0, 1.4, 0.2)) + pipe.flush()
    partials = [e for e in events if e.kind == "utterance_partial"]
    ends = [e for e in events if e.kind == "utterance_end"]
    assert len(partials) >= 2
    assert len(ends) == 2
    assert ends[0].reason == "max_utterance"
    assert ends[0].truncated is True
    assert ends[0].chunk_index == 0
    assert ends[1].reason == "flush"
    assert ends[1].truncated is False
    assert ends[1].chunk_index == 1
    assert ends[0].utterance_id == ends[1].utterance_id > 0


def test_exact_cap_flush_and_silence_emit_non_truncated_terminator() -> None:
    cfg = AudioSettings(
        max_utterance_ms=1024, pre_roll_frames=0, onset_frames_idle=3, silence_release_frames=22
    )
    # Case 1: 32 voiced frames == exact 32768 B cap, followed by flush().
    pipe1 = AudioGatePipeline(cfg, active=False)
    ev1 = pipe1.push_pcm16(_sine_wave(440.0, 32 * 0.032, 0.18)) + pipe1.flush()
    ends1 = [e for e in ev1 if e.kind == "utterance_end"]
    assert [(len(e.pcm16), e.reason, e.chunk_index, e.truncated) for e in ends1] == [
        (32768, "max_utterance", 0, True),
        (0, "flush", 1, False),
    ]
    assert ends1[0].utterance_id == ends1[1].utterance_id

    # Case 2: 10 voiced + 22 silence frames == exact 32768 B cap closed by natural silence.
    pipe2 = AudioGatePipeline(cfg, active=False)
    ev2 = pipe2.push_pcm16(_sine_wave(440.0, 10 * 0.032, 0.18)) + pipe2.push_pcm16(bytes(22 * 1024))
    ends2 = [e for e in ev2 if e.kind == "utterance_end"]
    assert [(len(e.pcm16), e.reason, e.chunk_index, e.truncated) for e in ends2] == [
        (32768, "max_utterance", 0, True),
        (0, "silence", 1, False),
    ]
    assert ends2[0].utterance_id == ends2[1].utterance_id


def test_post_reset_damaged_sub_onset_does_not_leak_into_clean_preroll() -> None:
    cfg = AudioSettings()
    marker = _sine_wave(1000.0, 2 * 0.032, 0.18)
    clean = _sine_wave(440.0, 12 * 0.032, 0.18)
    for gap_frames in (2, 3, 4, 5, 6):
        pipe = AudioGatePipeline(cfg, active=False)
        pipe.push_pcm16(_sine_wave(440.0, 6 * 0.032, 0.18))
        pipe.reset(mark_tail_damaged=True, force_damaged=True)
        events = pipe.push_pcm16(marker + bytes(gap_frames * 1024) + clean) + pipe.flush()
        ends = [e for e in events if e.kind == "utterance_end"]
        assert len(ends) == 1
        end = ends[0]
        if gap_frames < max(3, cfg.onset_frames_idle):
            assert end.damaged is True
        else:
            assert end.damaged is False
            samples = np.frombuffer(end.pcm16, dtype="<i2").reshape(-1, 512)
            peak_bins = np.argmax(np.abs(np.fft.rfft(samples, axis=1)), axis=1)
            assert int(np.sum(peak_bins == 32)) == 0, f"gap={gap_frames} leaked marker"


def test_sensevoice_model_discovery_tag_stripping_and_backend(tmp_path: pathlib.Path) -> None:
    import asyncio
    from types import SimpleNamespace

    from mysky.audio import (
        SenseVoiceLocalASRBackend,
        resolve_local_sensevoice_files,
        strip_sensevoice_tags,
    )

    assert strip_sensevoice_tags("<|zh|><|NEUTRAL|><|Speech|> 打开浏览器 ") == "打开浏览器"
    assert resolve_local_sensevoice_files(str(tmp_path)) is None

    # Nested sense-voice directory prefers model.int8.onnx over model.onnx.
    model_dir = tmp_path / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
    model_dir.mkdir()
    (model_dir / "tokens.txt").write_text("a 0\n", encoding="utf-8")
    (model_dir / "model.onnx").write_text("fp32", encoding="utf-8")
    (model_dir / "model.int8.onnx").write_text("int8", encoding="utf-8")

    found = resolve_local_sensevoice_files(str(tmp_path))
    assert found is not None
    assert found[0].name == "model.int8.onnx"
    assert found[1].name == "tokens.txt"

    # Fake recognizer verifies background execution, dead-silence suppression, and event filtering.
    decoded_calls: list[int] = []
    next_result = {"text": "<|zh|><|NEUTRAL|>打开 Chrome", "lang": "<|zh|>", "event": "<|Speech|>"}

    class _FakeStream:
        def __init__(self) -> None:
            self.samples_len = 0
            self.result = SimpleNamespace(text="", lang="", event="")

        def accept_waveform(self, sr: int, samples: np.ndarray) -> None:
            assert sr == 16000
            self.samples_len = int(samples.size)

    class _FakeRecognizer:
        def create_stream(self) -> _FakeStream:
            return _FakeStream()

        def decode_stream(self, stream: _FakeStream) -> None:
            decoded_calls.append(stream.samples_len)
            stream.result = SimpleNamespace(**next_result)

    factory_kwargs: list[dict[str, object]] = []

    def _factory(**kwargs: object) -> _FakeRecognizer:
        factory_kwargs.append(kwargs)
        return _FakeRecognizer()

    async def _exercise() -> None:
        backend = SenseVoiceLocalASRBackend(
            model_dir=str(tmp_path),
            language="auto",
            num_threads=2,
            recognizer_factory=_factory,
        )
        try:
            # Dead silence returns "" without invoking ONNX inference.
            assert await backend.transcribe(bytes(16000 * 2)) == ""
            assert decoded_calls == []

            voiced = _sine_wave(440.0, 0.3, 0.2)
            assert await backend.transcribe(voiced) == "打开 Chrome"
            assert len(decoded_calls) == 1
            assert factory_kwargs[0]["language"] == ""
            assert factory_kwargs[0]["use_itn"] is True

            # Non-speech / BGM tags are suppressed cleanly.
            next_result.update({"text": "그。", "lang": "<|nospeech|>", "event": "<|Speech|>"})
            assert await backend.transcribe(voiced) == ""

            next_result.update({"text": "music", "lang": "<|en|>", "event": "<|BGM|>"})
            assert await backend.transcribe(voiced) == ""
        finally:
            await backend.close()

    asyncio.run(_exercise())


def test_audio_stream_session_coalesces_slow_partials_and_drops_stale_after_final() -> None:
    import asyncio

    from mysky.audio import ASRBackend, AudioEvent, AudioStreamSession

    async def _exercise() -> None:
        partial_started = asyncio.Event()
        release_partial = asyncio.Event()
        calls: list[int] = []
        sent: list[dict[str, object]] = []

        class _SlowPartialFastFinalASR(ASRBackend):
            async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
                calls.append(len(pcm16))
                if len(pcm16) < 4000:
                    partial_started.set()
                    await release_partial.wait()
                    return "stale-partial"
                return "打开设置"

        async def _send(msg: dict[str, object]) -> None:
            sent.append(msg)

        session = AudioStreamSession(
            send_json=_send,
            asr=_SlowPartialFastFinalASR(),
            sample_rate=16000,
        )
        try:
            await session.emit(AudioEvent(kind="speech_start", utterance_id=1), active=False)
            # Trigger first slow partial, then two newer partials while it is still running.
            await session.emit(
                AudioEvent(kind="utterance_partial", pcm16=b"\x01\x00" * 400, utterance_id=1),
                active=False,
            )
            await asyncio.wait_for(partial_started.wait(), timeout=1.0)
            await session.emit(
                AudioEvent(kind="utterance_partial", pcm16=b"\x01\x00" * 600, utterance_id=1),
                active=False,
            )
            await session.emit(
                AudioEvent(kind="utterance_partial", pcm16=b"\x01\x00" * 800, utterance_id=1),
                active=False,
            )
            # Final arrives before slow partial finishes -> must emit immediately and drop stale partial.
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=b"\x01\x00" * 2500, utterance_id=1),
                active=False,
            )
            release_partial.set()
            for _ in range(30):
                if any(m.get("type") == "transcript.final" for m in sent):
                    break
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.02)
        finally:
            await session.close()

        types = [m["type"] for m in sent]
        assert types == ["speech_start", "transcript.final"]
        assert sent[-1]["text"] == "打开设置"
        # Intermediate 600-sample and 800-sample partials were coalesced & dropped on final.
        assert calls == [800, 5000]

    asyncio.run(_exercise())


def test_sensevoice_dead_silence_guard_preserves_padded_quiet_speech(
    tmp_path: pathlib.Path,
) -> None:
    import asyncio
    from types import SimpleNamespace

    from mysky.audio import SenseVoiceLocalASRBackend

    (tmp_path / "tokens.txt").write_text("a 0\n", encoding="utf-8")
    (tmp_path / "model.int8.onnx").write_text("int8", encoding="utf-8")

    decoded_calls: list[int] = []

    class _FakeStream:
        def __init__(self) -> None:
            self.samples_len = 0
            self.result = SimpleNamespace(text="", lang="", event="")

        def accept_waveform(self, sr: int, samples: np.ndarray) -> None:
            assert sr == 16000
            self.samples_len = int(samples.size)

    class _FakeRecognizer:
        def create_stream(self) -> _FakeStream:
            return _FakeStream()

        def decode_stream(self, stream: _FakeStream) -> None:
            decoded_calls.append(stream.samples_len)
            stream.result = SimpleNamespace(
                text="<|zh|><|Speech|>好", lang="<|zh|>", event="<|Speech|>"
            )

    async def _exercise() -> None:
        backend = SenseVoiceLocalASRBackend(
            model_dir=str(tmp_path),
            recognizer_factory=lambda **_kwargs: _FakeRecognizer(),
        )
        try:
            # 1. Dead silence and sub-threshold floor never invoke ONNX.
            assert await backend.transcribe(bytes(32000)) == ""
            assert await backend.transcribe(_sine_wave(440.0, 0.5, 0.002)) == ""
            click_buf = np.zeros(16000, dtype=np.float32)
            click_buf[100] = 0.005
            assert await backend.transcribe(_pcm_from_float(click_buf)) == ""
            assert decoded_calls == []

            # 2. Short quiet spoken word padded with 0.9s silence (rms < 0.003, max_abs >= 0.008)
            # must NOT be dropped by the dead-silence guard.
            padded_quiet = (
                bytes(int(16000 * 0.2) * 2)
                + _sine_wave(440.0, 0.1, 0.011)
                + bytes(int(16000 * 0.7) * 2)
            )
            samples = np.frombuffer(padded_quiet, dtype="<i2").astype(np.float32) / 32768.0
            assert float(np.sqrt(np.mean(samples * samples))) < 0.003
            assert float(np.max(np.abs(samples))) >= 0.008
            assert await backend.transcribe(padded_quiet) == "好"
            assert len(decoded_calls) == 1
        finally:
            await backend.close()

    asyncio.run(_exercise())


def test_sensevoice_inline_nonspeech_tags_path_redaction_and_close_race(
    tmp_path: pathlib.Path,
) -> None:
    import asyncio
    import threading
    from types import SimpleNamespace

    from mysky.audio import SenseVoiceLocalASRBackend

    (tmp_path / "tokens.txt").write_text("a 0\n", encoding="utf-8")
    (tmp_path / "model.int8.onnx").write_text("int8", encoding="utf-8")
    voiced = _sine_wave(440.0, 0.3, 0.2)

    # 1. Inline non-speech tags are suppressed even when res.lang/res.event are empty.
    next_text = "<|nospeech|>嗯"

    class _InlineStream:
        def __init__(self) -> None:
            self.result = SimpleNamespace(text="", lang="", event="")

        def accept_waveform(self, _sr: int, _samples: np.ndarray) -> None:
            return None

    class _InlineRecognizer:
        def create_stream(self) -> _InlineStream:
            return _InlineStream()

        def decode_stream(self, stream: _InlineStream) -> None:
            stream.result = SimpleNamespace(text=next_text, lang="", event="")

    async def _exercise_inline() -> None:
        nonlocal next_text
        backend = SenseVoiceLocalASRBackend(
            model_dir=str(tmp_path),
            recognizer_factory=lambda **_kwargs: _InlineRecognizer(),
        )
        try:
            for suppressed_text in ("<|nospeech|>嗯", "<|BGM|>la la", "<|Laughter|>haha"):
                next_text = suppressed_text
                assert await backend.transcribe(voiced) == ""
            # Real spoken English words matching event names must not be false-positive suppressed.
            next_text = "<|en|><|Speech|>laughter"
            assert await backend.transcribe(voiced) == "laughter"
        finally:
            await backend.close()

    asyncio.run(_exercise_inline())

    # 2. Unexpected loader exceptions redact local filesystem paths.
    async def _exercise_redaction() -> None:
        def _broken_factory(**_kwargs: object) -> object:
            raise ValueError("failed to open /secret/local/path/model.int8.onnx")

        backend = SenseVoiceLocalASRBackend(
            model_dir=str(tmp_path),
            recognizer_factory=_broken_factory,
        )
        try:
            expected_err = "本机 SenseVoice 模型加载失败（ValueError）"
            with pytest.raises(RuntimeError, match=expected_err) as ei:
                await backend.ensure_ready()
            assert "/secret/local/path" not in str(ei.value)
        finally:
            await backend.close()

    asyncio.run(_exercise_redaction())

    # 3. close() during in-flight decode or executor shutdown returns "" cleanly without raising.
    async def _exercise_close_race() -> None:
        entered = threading.Event()
        release = threading.Event()

        class _SlowStream:
            def __init__(self) -> None:
                self.result = SimpleNamespace(text="hello", lang="<|en|>", event="<|Speech|>")

            def accept_waveform(self, _sr: int, _samples: np.ndarray) -> None:
                return None

        class _SlowRecognizer:
            def create_stream(self) -> _SlowStream:
                return _SlowStream()

            def decode_stream(self, stream: _SlowStream) -> None:
                entered.set()
                release.wait(timeout=2.0)
                stream.result = SimpleNamespace(text="hello", lang="<|en|>", event="<|Speech|>")

        backend = SenseVoiceLocalASRBackend(
            model_dir=str(tmp_path),
            recognizer_factory=lambda **_kwargs: _SlowRecognizer(),
        )
        inflight = asyncio.create_task(backend.transcribe(voiced))
        assert await asyncio.to_thread(entered.wait, 2.0)
        await backend.close()
        release.set()
        assert await inflight == ""
        assert await backend.transcribe(voiced) == ""

        # Simulate shutdown winning the race inside transcribe() while run_in_executor raises.
        backend2 = SenseVoiceLocalASRBackend(
            model_dir=str(tmp_path),
            recognizer_factory=lambda **_kwargs: _SlowRecognizer(),
        )
        backend2._executor.shutdown(wait=False)
        backend2._closed = True
        assert await backend2.transcribe(voiced) == ""

        # Directly trigger RuntimeError from a shut-down executor after the initial _closed check.
        backend3 = SenseVoiceLocalASRBackend(
            model_dir=str(tmp_path),
            recognizer_factory=lambda **_kwargs: _SlowRecognizer(),
        )

        def _closing_factory(**_kwargs: object) -> object:
            backend3._closed = True
            raise RuntimeError("closed mid-load")

        backend3._recognizer_factory = _closing_factory
        try:
            assert await backend3.transcribe(voiced) == ""
        finally:
            await backend3.close()

    asyncio.run(_exercise_close_race())


def test_audio_stream_session_reset_drops_queued_and_inflight_finals_and_errors() -> None:
    import asyncio

    from mysky.audio import ASRBackend, AudioEvent, AudioStreamSession

    async def _exercise() -> None:
        u1_started = asyncio.Event()
        u1_release = asyncio.Event()
        u4_started = asyncio.Event()
        u4_release = asyncio.Event()
        calls: list[bytes] = []
        sent: list[dict[str, object]] = []

        class _ResetAwareASR(ASRBackend):
            async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
                calls.append(pcm16)
                if pcm16 == b"\x01\x00" * 100:
                    u1_started.set()
                    await u1_release.wait()
                    return "pre-reset-inflight"
                if pcm16 == b"\x02\x00" * 100:
                    return "pre-reset-queued"
                if pcm16 == b"\x03\x00" * 100:
                    return "post-reset-ok"
                if pcm16 == b"\x04\x00" * 100:
                    u4_started.set()
                    await u4_release.wait()
                    raise RuntimeError("stale pre-reset boom")
                return "post-error-reset-ok"

        async def _send(msg: dict[str, object]) -> None:
            sent.append(msg)

        session = AudioStreamSession(send_json=_send, asr=_ResetAwareASR(), sample_rate=16000)
        try:
            # u1 runs in-flight, u2 waits in _final_queue; on_reset() must drop both.
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=b"\x01\x00" * 100, utterance_id=1),
                active=False,
            )
            await asyncio.wait_for(u1_started.wait(), timeout=1.0)
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=b"\x02\x00" * 100, utterance_id=2),
                active=False,
            )
            session.on_reset()
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=b"\x03\x00" * 100, utterance_id=3),
                active=False,
            )
            u1_release.set()
            for _ in range(50):
                if any(m.get("utterance_id") == 3 for m in sent):
                    break
                await asyncio.sleep(0.01)

            assert [(m["type"], m.get("utterance_id"), m.get("text")) for m in sent] == [
                ("transcript.final", 3, "post-reset-ok")
            ]
            # Queued u2 was drained before ever reaching ASR.
            assert b"\x02\x00" * 100 not in calls

            # Pre-reset in-flight ASR error must NOT emit transcript.error after on_reset().
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=b"\x04\x00" * 100, utterance_id=4),
                active=False,
            )
            await asyncio.wait_for(u4_started.wait(), timeout=1.0)
            session.on_reset()
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=b"\x05\x00" * 100, utterance_id=5),
                active=False,
            )
            u4_release.set()
            for _ in range(50):
                if any(m.get("utterance_id") == 5 for m in sent):
                    break
                await asyncio.sleep(0.01)

            assert not any(m.get("type") == "transcript.error" for m in sent)
            assert sent[-1]["type"] == "transcript.final"
            assert sent[-1]["utterance_id"] == 5
            assert sent[-1]["text"] == "post-error-reset-ok"
        finally:
            await session.close()

    asyncio.run(_exercise())


def test_audio_stream_session_final_priority_retirement_and_partial_recovery() -> None:
    import asyncio

    from mysky.audio import ASRBackend, AudioEvent, AudioStreamSession

    async def _exercise() -> None:
        final1_started = asyncio.Event()
        final1_release = asyncio.Event()
        u3_partial_release = asyncio.Event()
        err_started = asyncio.Event()
        err_release = asyncio.Event()
        order: list[str] = []
        sent: list[dict[str, object]] = []

        p_final1 = b"\x11\x00" * 50
        p_2a = b"\x21\x00" * 50
        p_2b = b"\x22\x00" * 50
        p_3_old = b"\x31\x00" * 50
        p_4_end = b"\x41\x00" * 50
        p_5_err = b"\x51\x00" * 50
        p_5_ok = b"\x52\x00" * 50

        class _OrderedASR(ASRBackend):
            async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
                if pcm16 == p_final1:
                    order.append("final:1")
                    final1_started.set()
                    await final1_release.wait()
                    return "最终一"
                if pcm16 == p_2a:
                    order.append("partial:2a")
                    return "旧预览"
                if pcm16 == p_2b:
                    order.append("partial:2b")
                    return "新预览"
                if pcm16 == p_3_old:
                    order.append("partial:3")
                    await u3_partial_release.wait()
                    return "过期旧句"
                if pcm16 == p_4_end:
                    order.append("final:4")
                    return "新句完成"
                if pcm16 == p_5_err:
                    order.append("partial:5err")
                    err_started.set()
                    await err_release.wait()
                    raise RuntimeError("transient partial failure")
                if pcm16 == p_5_ok:
                    order.append("partial:5ok")
                    return "恢复成功"
                return ""

        async def _send(msg: dict[str, object]) -> None:
            sent.append(msg)

        session = AudioStreamSession(send_json=_send, asr=_OrderedASR(), sample_rate=16000)
        try:
            # 1. Strict final priority: while final 1 runs, partials for utterance 2 coalesce and wait.
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=p_final1, utterance_id=1),
                active=False,
            )
            await asyncio.wait_for(final1_started.wait(), timeout=1.0)
            await session.emit(
                AudioEvent(kind="utterance_partial", pcm16=p_2a, utterance_id=2),
                active=False,
            )
            await session.emit(
                AudioEvent(kind="utterance_partial", pcm16=p_2b, utterance_id=2),
                active=False,
            )
            for _ in range(5):
                await asyncio.sleep(0)
            assert order == ["final:1"]

            final1_release.set()
            for _ in range(50):
                if any(
                    m.get("type") == "transcript.partial" and m.get("utterance_id") == 2
                    for m in sent
                ):
                    break
                await asyncio.sleep(0.01)
            assert order == ["final:1", "partial:2b"]
            assert [(m["type"], m.get("utterance_id"), m.get("text")) for m in sent] == [
                ("transcript.final", 1, "最终一"),
                ("transcript.partial", 2, "新预览"),
            ]

            # 2. Older utterance partial is retired synchronously when a newer utterance ends.
            await session.emit(
                AudioEvent(kind="utterance_partial", pcm16=p_3_old, utterance_id=3),
                active=False,
            )
            assert session._active_partial_key == (3, 0)
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=p_4_end, utterance_id=4),
                active=False,
            )
            u3_partial_release.set()
            for _ in range(50):
                if any(
                    m.get("type") == "transcript.final" and m.get("utterance_id") == 4 for m in sent
                ):
                    break
                await asyncio.sleep(0.01)
            # Late partial for older completed utterance 3 is ignored without calling ASR.
            before_calls = len(order)
            await session.emit(
                AudioEvent(kind="utterance_partial", pcm16=p_3_old, utterance_id=3),
                active=False,
            )
            assert len(order) == before_calls
            assert not any(m.get("utterance_id") == 3 for m in sent)

            # 3. Transient RuntimeError in partial degrades silently and still drains pending partial.
            await session.emit(
                AudioEvent(kind="utterance_partial", pcm16=p_5_err, utterance_id=5),
                active=False,
            )
            await asyncio.wait_for(err_started.wait(), timeout=1.0)
            await session.emit(
                AudioEvent(kind="utterance_partial", pcm16=p_5_ok, utterance_id=5),
                active=False,
            )
            err_release.set()
            for _ in range(50):
                if any(
                    m.get("type") == "transcript.partial" and m.get("text") == "恢复成功"
                    for m in sent
                ):
                    break
                await asyncio.sleep(0.01)
            assert session._closed is False
            assert any(
                m.get("type") == "transcript.partial"
                and m.get("utterance_id") == 5
                and m.get("text") == "恢复成功"
                for m in sent
            )
        finally:
            await session.close()

    asyncio.run(_exercise())


def test_audio_stream_session_emit_flushed_ordering_and_reset_accounting() -> None:
    import asyncio

    from mysky.audio import ASRBackend, AudioEvent, AudioStreamSession

    async def _exercise() -> None:
        u1_started = asyncio.Event()
        u1_release = asyncio.Event()
        sent: list[dict[str, object]] = []

        class _GateASR(ASRBackend):
            async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
                if pcm16 == b"\x01\x00" * 40:
                    u1_started.set()
                    await u1_release.wait()
                    return "第一句"
                return "第二句"

        async def _send(msg: dict[str, object]) -> None:
            sent.append(msg)

        session = AudioStreamSession(send_json=_send, asr=_GateASR(), sample_rate=16000)
        try:
            # 1. Idle session emits audio.flushed immediately.
            await session.emit_flushed()
            assert sent == [{"type": "audio.flushed"}]
            sent.clear()

            # 2. Multi-utterance drain emits audio.flushed strictly AFTER both finals.
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=b"\x01\x00" * 40, utterance_id=1),
                active=False,
            )
            await asyncio.wait_for(u1_started.wait(), timeout=1.0)
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=b"\x02\x00" * 40, utterance_id=2),
                active=False,
            )
            assert session._pending_finals == 2
            await session.emit_flushed()
            # flush_ack sentinel must NOT inflate _pending_finals.
            assert session._pending_finals == 2
            assert sent == []

            u1_release.set()
            for _ in range(50):
                if any(m.get("type") == "audio.flushed" for m in sent):
                    break
                await asyncio.sleep(0.01)
            assert [(m["type"], m.get("utterance_id"), m.get("text")) for m in sent] == [
                ("transcript.final", 1, "第一句"),
                ("transcript.final", 2, "第二句"),
                ("audio.flushed", None, None),
            ]
            assert session._pending_finals == 0

            # 3. on_reset() drains queued flush_ack without underflowing _pending_finals.
            sent.clear()
            u1_started.clear()
            u1_release.clear()
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=b"\x01\x00" * 40, utterance_id=3),
                active=False,
            )
            await asyncio.wait_for(u1_started.wait(), timeout=1.0)
            await session.emit_flushed()
            session.on_reset()
            assert session._pending_finals == 1
            u1_release.set()
            for _ in range(20):
                if session._pending_finals == 0:
                    break
                await asyncio.sleep(0.01)
            assert session._pending_finals == 0
            assert sent == []
        finally:
            await session.close()

    asyncio.run(_exercise())


def test_probe_local_asr_status_rejects_empty_partial_unreadable_and_warmup_error(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import importlib.util
    import sys
    from types import ModuleType, SimpleNamespace
    from unittest.mock import patch

    from mysky.audio import (
        SenseVoiceLocalASRBackend,
        probe_local_asr_status,
        resolve_local_sensevoice_files,
    )

    def _fake_find_spec(name: str) -> object | None:
        return object() if name == "sherpa_onnx" else None

    monkeypatch.setattr(importlib.util, "find_spec", _fake_find_spec)
    valid_tokens = "\n".join(f"tok{i} {i}" for i in range(1000)) + "\n"

    # 1. Empty 0-byte model is rejected.
    d_empty_model = tmp_path / "empty_model"
    d_empty_model.mkdir()
    (d_empty_model / "model.int8.onnx").write_bytes(b"")
    (d_empty_model / "tokens.txt").write_text(valid_tokens, encoding="utf-8")
    ok, _ = probe_local_asr_status(str(d_empty_model))
    assert ok is False

    # 2. Truncated 4KB model is rejected as incomplete.
    d_partial_model = tmp_path / "partial_model"
    d_partial_model.mkdir()
    (d_partial_model / "model.int8.onnx").write_bytes(b"x" * 4096)
    (d_partial_model / "tokens.txt").write_text(valid_tokens, encoding="utf-8")
    ok, detail = probe_local_asr_status(str(d_partial_model))
    assert ok is False
    assert "不完整" in detail

    # 3. Empty 0-byte tokens.txt is rejected.
    d_empty_tokens = tmp_path / "empty_tokens"
    d_empty_tokens.mkdir()
    (d_empty_tokens / "model.int8.onnx").write_bytes(b"x" * 1_000_000)
    (d_empty_tokens / "tokens.txt").write_text("", encoding="utf-8")
    ok, _ = probe_local_asr_status(str(d_empty_tokens))
    assert ok is False

    # 4. Partial 100-line tokens.txt is rejected as incomplete.
    d_partial_tokens = tmp_path / "partial_tokens"
    d_partial_tokens.mkdir()
    (d_partial_tokens / "model.int8.onnx").write_bytes(b"x" * 1_000_000)
    (d_partial_tokens / "tokens.txt").write_text(
        "\n".join(f"tok{i} {i}" for i in range(100)) + "\n", encoding="utf-8"
    )
    ok, detail = probe_local_asr_status(str(d_partial_tokens))
    assert ok is False
    assert "不完整" in detail

    # 5. Complete files (contiguous 0..1049) report `files_present_unverified` readiness;
    #    deleting a single middle token ID fails both probe and real-path ensure_ready().
    full_lines = [f"tok{i} {i}" for i in range(1050)]
    d_ok = tmp_path / "complete_model"
    d_ok.mkdir()
    (d_ok / "model.int8.onnx").write_bytes(b"x" * 1_000_000)
    (d_ok / "tokens.txt").write_text("\n".join(full_lines) + "\n", encoding="utf-8")
    assert probe_local_asr_status(str(d_ok)) == (True, "files_present_unverified")

    d_gap_tokens = tmp_path / "gap_tokens"
    d_gap_tokens.mkdir()
    (d_gap_tokens / "model.int8.onnx").write_bytes(b"x" * 1_000_000)
    gap_lines = [line for idx, line in enumerate(full_lines) if idx != 500]
    (d_gap_tokens / "tokens.txt").write_text("\n".join(gap_lines) + "\n", encoding="utf-8")
    ok, detail = probe_local_asr_status(str(d_gap_tokens))
    assert ok is False
    assert "不完整" in detail

    # 6. PermissionError on parent iterdir does not crash resolve_local_sensevoice_files.
    d_unreadable = tmp_path / "unreadable_root"
    d_unreadable.mkdir()
    orig_iterdir = pathlib.Path.iterdir

    def _deny_iterdir(self: pathlib.Path) -> object:
        if self == d_unreadable:
            raise PermissionError("denied")
        return orig_iterdir(self)

    monkeypatch.setattr(pathlib.Path, "iterdir", _deny_iterdir)
    assert resolve_local_sensevoice_files(str(d_unreadable)) is None

    # 7. Real sherpa_onnx load path rejects gapped tokens.txt BEFORE loading, and runs a silent
    #    warmup decode on valid tokens.txt to catch runtime decode IndexError before audio.ready.
    factory_called = False

    class _BrokenWarmupStream:
        def accept_waveform(self, _sr: int, _samples: np.ndarray) -> None:
            return None

    class _BrokenWarmupRecognizer:
        def create_stream(self) -> _BrokenWarmupStream:
            return _BrokenWarmupStream()

        def decode_stream(self, _stream: _BrokenWarmupStream) -> None:
            raise IndexError("token id out of range at /secret/model/tokens.txt")

    def _fake_from_sense_voice(**_kwargs: object) -> _BrokenWarmupRecognizer:
        nonlocal factory_called
        factory_called = True
        return _BrokenWarmupRecognizer()

    fake_sherpa = ModuleType("sherpa_onnx")
    fake_sherpa.OfflineRecognizer = SimpleNamespace(  # type: ignore[attr-defined]
        from_sense_voice=_fake_from_sense_voice
    )

    async def _exercise_warmup() -> None:
        backend_gap = SenseVoiceLocalASRBackend(model_dir=str(d_gap_tokens))
        try:
            with (
                patch.dict(sys.modules, {"sherpa_onnx": fake_sherpa}),
                pytest.raises(RuntimeError, match="不完整"),
            ):
                await backend_gap.ensure_ready()
            assert factory_called is False
        finally:
            await backend_gap.close()

        backend = SenseVoiceLocalASRBackend(model_dir=str(d_ok))
        try:
            expected_err = "本机 SenseVoice 模型加载失败（IndexError）"
            with (
                patch.dict(sys.modules, {"sherpa_onnx": fake_sherpa}),
                pytest.raises(RuntimeError, match=expected_err) as ei,
            ):
                await backend.ensure_ready()
            assert factory_called is True
            assert "/secret/model" not in str(ei.value)
            assert backend._recognizer is None
        finally:
            await backend.close()

    asyncio.run(_exercise_warmup())


def test_sensevoice_concurrent_close_queued_futures_and_external_cancel(
    tmp_path: pathlib.Path,
) -> None:
    import asyncio
    import threading
    from types import SimpleNamespace

    from mysky.audio import SenseVoiceLocalASRBackend

    (tmp_path / "tokens.txt").write_text("a 0\n", encoding="utf-8")
    (tmp_path / "model.int8.onnx").write_text("int8", encoding="utf-8")
    voiced = _sine_wave(440.0, 0.2, 0.2)

    async def _exercise() -> None:
        entered = threading.Event()
        release = threading.Event()

        class _SlowStream:
            def __init__(self) -> None:
                self.result = SimpleNamespace(text="hello", lang="<|en|>", event="<|Speech|>")

            def accept_waveform(self, _sr: int, _samples: np.ndarray) -> None:
                return None

        class _SlowRecognizer:
            def create_stream(self) -> _SlowStream:
                return _SlowStream()

            def decode_stream(self, stream: _SlowStream) -> None:
                entered.set()
                release.wait(timeout=2.0)
                stream.result = SimpleNamespace(text="hello", lang="<|en|>", event="<|Speech|>")

        # 1. Queued transcribe() returns "" and queued ensure_ready() raises RuntimeError on close().
        backend = SenseVoiceLocalASRBackend(
            model_dir=str(tmp_path),
            recognizer_factory=lambda **_kwargs: _SlowRecognizer(),
        )
        t_running = asyncio.create_task(backend.transcribe(voiced))
        assert await asyncio.to_thread(entered.wait, 2.0)
        t_queued_tr = asyncio.create_task(backend.transcribe(voiced))
        t_queued_ready = asyncio.create_task(backend.ensure_ready())
        await asyncio.sleep(0)
        await backend.close()
        release.set()

        assert await t_running == ""
        assert await t_queued_tr == ""
        with pytest.raises(RuntimeError, match="Local ASR backend is closed"):
            await t_queued_ready

        # 2. In-flight ensure_ready() finishing AFTER close() never reports success.
        load_entered = threading.Event()
        load_release = threading.Event()

        def _slow_factory(**_kwargs: object) -> _SlowRecognizer:
            load_entered.set()
            load_release.wait(timeout=2.0)
            return _SlowRecognizer()

        backend2 = SenseVoiceLocalASRBackend(
            model_dir=str(tmp_path),
            recognizer_factory=_slow_factory,
        )
        t_inflight_ready = asyncio.create_task(backend2.ensure_ready())
        assert await asyncio.to_thread(load_entered.wait, 2.0)
        await backend2.close()
        load_release.set()
        with pytest.raises(RuntimeError, match="Local ASR backend is closed"):
            await t_inflight_ready

        # 3. External task.cancel() on an open backend still propagates CancelledError.
        ext_entered = threading.Event()
        ext_release = threading.Event()

        class _ExtRecognizer(_SlowRecognizer):
            def decode_stream(self, stream: _SlowStream) -> None:
                ext_entered.set()
                ext_release.wait(timeout=2.0)
                stream.result = SimpleNamespace(text="hello", lang="<|en|>", event="<|Speech|>")

        backend3 = SenseVoiceLocalASRBackend(
            model_dir=str(tmp_path),
            recognizer_factory=lambda **_kwargs: _ExtRecognizer(),
        )
        try:
            t_hold = asyncio.create_task(backend3.transcribe(voiced))
            assert await asyncio.to_thread(ext_entered.wait, 2.0)
            t_cancel = asyncio.create_task(backend3.transcribe(voiced))
            await asyncio.sleep(0)
            t_cancel.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t_cancel
            ext_release.set()
            assert await t_hold == "hello"
        finally:
            await backend3.close()

        # 4. Same-tick external task.cancel() followed immediately by close() (Py3.10-safe)
        #    MUST still propagate asyncio.CancelledError for both transcribe() and ensure_ready().
        race_entered = threading.Event()
        race_release = threading.Event()

        class _RaceRecognizer(_SlowRecognizer):
            def decode_stream(self, stream: _SlowStream) -> None:
                race_entered.set()
                race_release.wait(timeout=2.0)
                stream.result = SimpleNamespace(text="hello", lang="<|en|>", event="<|Speech|>")

        backend4 = SenseVoiceLocalASRBackend(
            model_dir=str(tmp_path),
            recognizer_factory=lambda **_kwargs: _RaceRecognizer(),
        )
        t_hold4 = asyncio.create_task(backend4.transcribe(voiced))
        assert await asyncio.to_thread(race_entered.wait, 2.0)
        t_race_tr = asyncio.create_task(backend4.transcribe(voiced))
        t_race_ready = asyncio.create_task(backend4.ensure_ready())
        await asyncio.sleep(0)
        t_race_tr.cancel()
        t_race_ready.cancel()
        await backend4.close()
        race_release.set()
        assert await t_hold4 == ""
        with pytest.raises(asyncio.CancelledError):
            await t_race_tr
        with pytest.raises(asyncio.CancelledError):
            await t_race_ready

    asyncio.run(_exercise())


def test_issue30_asr_hallucination_suppression_and_verbose_json_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #30: Whisper prompt-echo / hotword-list hallucinations must never execute as goals."""
    import asyncio

    from mysky.audio import (
        AudioEvent,
        AudioStreamSession,
        HttpASRBackend,
        is_asr_hallucination,
        should_suppress_transcript,
    )
    from mysky.config import AudioSettings

    issue30_prompt = (
        "浏览器，Chrome，Safari，Firefox，Edge，哔哩哔哩，B站，小红书，知乎，微博，抖音，"
        "淘宝，京东，微信，飞书，钉钉，GitHub，YouTube，Google，tab，标签页，关闭，停止，停下，打开。"
    )
    short_subset = "浏览器，Chrome，Safari，Firefox，Edge，哔哩哔哩"

    # 1. Zero-config suppression in BOTH idle (active=False) and active (active=True) modes.
    for sample in (issue30_prompt, short_subset):
        assert is_asr_hallucination(sample) is True
        assert should_suppress_transcript(sample, active=False) is True
        assert should_suppress_transcript(sample, active=True) is True

    # 2. Operator-configured MYSKY_ASR_SUPPRESS_PROMPTS splits on newlines only (never `;`)
    #    and NEVER suppresses standalone emergency stop phrases.
    monkeypatch.setenv(
        "MYSKY_ASR_SUPPRESS_PROMPTS",
        "浏览器;Chrome;打开;关闭;停止;取消;不对;Wait\n"
        "CustomDict, AlphaTerm, BetaTerm, GammaTerm\n"
        "Please transcribe accurately.\n"
        "不对\nWait\n停止",
    )
    env_cfg = AudioSettings.from_env()
    assert len(env_cfg.asr_suppress_prompts) == 6
    assert (
        is_asr_hallucination(
            "Please transcribe accurately.", prompt_hints=env_cfg.asr_suppress_prompts
        )
        is True
    )
    assert (
        should_suppress_transcript(
            "AlphaTerm, BetaTerm, GammaTerm, CustomDict",
            active=False,
            prompt_hints=env_cfg.asr_suppress_prompts,
        )
        is True
    )
    assert (
        is_asr_hallucination(
            "浏览器，Chrome，打开，关闭，停止，取消", prompt_hints=env_cfg.asr_suppress_prompts
        )
        is True
    )
    for stop_word in ("不对。", "Wait.", "停止", "取消", "停一下", "stop"):
        assert is_asr_hallucination(stop_word, prompt_hints=env_cfg.asr_suppress_prompts) is False
        assert (
            should_suppress_transcript(
                stop_word, active=True, prompt_hints=env_cfg.asr_suppress_prompts
            )
            is False
        )

    # 3. Real multi-clause commands, app lists with verbs/negations, long dictation lists,
    #    numeric lists, and emergency stops MUST NOT be suppressed (both with prompt_hints
    #    containing issue30_prompt and zero-config).
    combined_hints = (*env_cfg.asr_suppress_prompts, issue30_prompt)
    for real_cmd in (
        "关掉微信、淘宝、京东、微博、抖音、小红书、支付宝。",
        "关掉微信、淘宝、京东、微博、抖音、小红书、浏览器。",
        "退出微信、淘宝、京东、微博、抖音、小红书、浏览器。",
        "关闭，微信、淘宝、京东、微博、抖音、小红书、浏览器。",
        "Block Chrome, Safari, Firefox, edge, Google, YouTube, Github.",
        "不要点击搜索微信、淘宝、京东、微博、抖音、小红书、支付宝。",
        "微信、淘宝、京东、微博、抖音、小红书、支付宝",
        "微信、淘宝、京东、微博、抖音、小红书、支付宝、网易、百度、谷歌、微软、苹果、美团、快手、优酷、携程、腾讯、百度。",
        "打开微信、淘宝、京东、微博、抖音、小红书",
        "搜索Chrome、Safari、Firefox、Edge、哔哩哔哩、B站",
        "不要点击，Safari，Firefox，Edge，哔哩哔哩",
        "Open Chrome, Safari, Firefox, Edge, GitHub, YouTube",
        "Don't click bright, red, blue, green, gray, white, black, brown, yellow, pink, silver, gold, orange.",
        "打开Chrome，进入B站，搜索具身智能，点击第一个视频，开启全屏，然后调大音量",
        "输入 1, 2, 3, 4, 5, 6, 7, 8, 9, 10",
        "请打开哔哩哔哩搜索具身智能机器人",
        "苹果，香蕉，橘子，西瓜，葡萄，草莓",
        "停止",
    ):
        for hints in ((), env_cfg.asr_suppress_prompts, combined_hints):
            assert is_asr_hallucination(real_cmd, prompt_hints=hints) is False
            assert should_suppress_transcript(real_cmd, active=False, prompt_hints=hints) is False
            assert should_suppress_transcript(real_cmd, active=True, prompt_hints=hints) is False

    # 4. HttpASRBackend filters verbose_json segments with high no_speech_prob or compression_ratio.
    class _Resp:
        def __init__(self, body: dict[str, object]) -> None:
            self._body = body

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return self._body

    class _FakeClient:
        def __init__(self, responses: list[dict[str, object]]) -> None:
            self._responses = list(responses)

        async def post(self, *_args: object, **_kwargs: object) -> _Resp:
            return _Resp(self._responses.pop(0))

        async def aclose(self) -> None:
            return None

    async def _exercise_http_and_session() -> None:
        backend = HttpASRBackend("http://127.0.0.1:8000/v1/audio/transcriptions")
        backend._client = _FakeClient(  # type: ignore[assignment]
            [
                {
                    "text": issue30_prompt,
                    "segments": [{"no_speech_prob": 0.94, "compression_ratio": 1.4}],
                },
                {
                    "text": "repeating hallucination",
                    "segments": [{"no_speech_prob": 0.20, "compression_ratio": 3.4}],
                },
                {
                    "text": "打开小红书",
                    "segments": [{"no_speech_prob": 0.04, "compression_ratio": 1.1}],
                },
            ]
        )
        pcm = b"\x01\x02" * 800
        assert await backend.transcribe(pcm) == ""
        assert await backend.transcribe(pcm) == ""
        assert await backend.transcribe(pcm) == "打开小红书"
        await backend.close()

        # 5. AudioStreamSession suppresses hallucinated partials AND finals (even truncated).
        class _EchoAsr:
            async def transcribe(self, _pcm: bytes, *, sample_rate: int = 16000) -> str:
                _ = sample_rate
                return issue30_prompt

        sent: list[dict[str, object]] = []

        async def _send(msg: dict[str, object]) -> None:
            sent.append(msg)

        session = AudioStreamSession(send_json=_send, asr=_EchoAsr(), sample_rate=16000)
        await session.emit(
            AudioEvent(kind="utterance_partial", pcm16=pcm, utterance_id=1), active=False
        )
        await session.emit(
            AudioEvent(
                kind="utterance_end",
                pcm16=pcm,
                utterance_id=1,
                chunk_index=1,
                truncated=True,
            ),
            active=False,
        )
        await session.emit_flushed()
        await session.close()

        assert not any(m.get("type") == "transcript.partial" for m in sent)
        finals = [m for m in sent if m.get("type") == "transcript.final"]
        assert len(finals) == 1
        assert finals[0]["suppressed"] is True
        assert finals[0]["text"] == ""
        assert finals[0]["is_stop"] is False

    asyncio.run(_exercise_http_and_session())


def test_audio_gate_voiced_ms_ignores_trailing_silence_and_forwards_in_session() -> None:
    import asyncio

    from mysky.audio.pipeline import AudioEvent
    from mysky.audio.session import AudioStreamSession

    cfg = AudioSettings(
        sample_rate=16000,
        frame_ms=32,
        onset_frames_idle=3,
        silence_release_frames=18,
        partial_interval_ms=250,
    )
    gate = AudioGatePipeline(settings=cfg)

    t_speech = np.arange(512 * 16, dtype=np.float32) / 16000.0
    speech_f32 = np.clip(0.25 * np.sin(2.0 * np.pi * 500.0 * t_speech), -1.0, 1.0)
    speech_pcm = (speech_f32 * 32767.0).astype(np.int16).tobytes()
    silence_pcm = b"\x00\x00" * (512 * 24)

    # 1. Utterance with 512ms speech followed by pure trailing silence:
    #    voiced_ms stops growing once silence begins (delta == 0ms to final).
    events = gate.push_pcm16(speech_pcm)
    speech_partials = [ev for ev in events if ev.kind == "utterance_partial"]
    assert speech_partials
    end_events = gate.push_pcm16(silence_pcm)
    silence_partials = [ev for ev in end_events if ev.kind == "utterance_partial"]
    finals = [ev for ev in end_events if ev.kind == "utterance_end"]
    assert silence_partials
    assert len(finals) == 1
    assert finals[0].voiced_ms == 512
    for sp in silence_partials:
        assert sp.voiced_ms == finals[0].voiced_ms

    # 2. Second utterance with continued speech after a brief mid-sentence pause:
    #    voiced_ms increases by the additional voiced frames (reset cleanly between utterances).
    pause_pcm = b"\x00\x00" * (512 * 4)
    ev2_a = gate.push_pcm16(speech_pcm)
    early_partials = [ev for ev in ev2_a if ev.kind == "utterance_partial"]
    assert early_partials
    ev2_b = gate.push_pcm16(pause_pcm + speech_pcm + silence_pcm)
    finals2 = [ev for ev in ev2_b if ev.kind == "utterance_end"]
    assert len(finals2) == 1
    assert finals2[0].voiced_ms == 1024
    assert finals2[0].voiced_ms - early_partials[-1].voiced_ms >= 400

    # 3. AudioStreamSession forwards voiced_ms on both transcript.partial and transcript.final.
    class _StubAsr:
        async def transcribe(self, _pcm: bytes, *, sample_rate: int = 16000) -> str:
            _ = sample_rate
            return "停下"

    sent: list[dict[str, object]] = []

    async def _send(msg: dict[str, object]) -> None:
        sent.append(msg)

    async def _run_session() -> None:
        session = AudioStreamSession(send_json=_send, asr=_StubAsr(), sample_rate=16000)
        await session.emit(
            AudioEvent(kind="utterance_partial", pcm16=speech_pcm, utterance_id=1, voiced_ms=512),
            active=True,
        )
        await session.emit(
            AudioEvent(kind="utterance_end", pcm16=speech_pcm, utterance_id=1, voiced_ms=512),
            active=True,
        )
        await session.emit_flushed()
        await session.close()

    asyncio.run(_run_session())
    partial_msgs = [m for m in sent if m.get("type") == "transcript.partial"]
    final_msgs = [m for m in sent if m.get("type") == "transcript.final"]
    assert partial_msgs and partial_msgs[0]["voiced_ms"] == 512
    assert final_msgs and final_msgs[0]["voiced_ms"] == 512
