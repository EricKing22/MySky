"""Tests for the 5-layer anti-noise audio gate and stop-phrase filter."""

from __future__ import annotations

import pathlib

import numpy as np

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
