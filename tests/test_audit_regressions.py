"""Regression tests covering safety races, strict wire validation, audio bounds, and runtime edges."""

from __future__ import annotations

import asyncio
import base64
import itertools
import json
import time
from typing import Any
from unittest.mock import patch

import httpx
import numpy as np
import pytest
import uvicorn
import websockets
from fastapi.testclient import TestClient

from mysky.audio import ASRBackend, AudioGatePipeline, HttpASRBackend
from mysky.client import MySkyController
from mysky.config import AppSettings, AudioSettings, GatewaySettings, ModelSettings, SafetySettings
from mysky.gateway import create_gateway_app
from mysky.protocol import ActionKind, DesktopAction, NormCoord, ProtocolError, extract_json_object
from mysky.providers import (
    OpenAICompatPlanner,
    PlannerResult,
    ScriptedPlanner,
    TurnContext,
    VisionPlanner,
)
from mysky.runtime import LocalDesktopRuntime, VirtualDesktopRuntime
from mysky.safety import SafetyGuard


class _SlowGatePlanner(VisionPlanner):
    """Test planner that signals when inference begins and waits until released."""

    def __init__(self, action: DesktopAction) -> None:
        self.model_name = "slow-gate-mock"
        self._action = action
        self.in_flight = asyncio.Event()
        self.release = asyncio.Event()
        self.call_timestamps: list[float] = []

    async def plan(self, ctx: TurnContext) -> PlannerResult:
        self.call_timestamps.append(time.monotonic())
        self.in_flight.set()
        await self.release.wait()
        return PlannerResult(
            action=self._action, latency_ms=10.0, model=self.model_name, raw_text="{}"
        )


async def _run_with_server(app: Any) -> tuple[uvicorn.Server, asyncio.Task[None], int]:
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    return server, task, port


@pytest.mark.asyncio
async def test_cancel_during_inflight_inference_and_wait_prevents_click_and_unblocks() -> None:
    planner = _SlowGatePlanner(DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)))
    cfg = AppSettings(safety=SafetySettings(mode="autonomous"))
    server, task, port = await _run_with_server(create_gateway_app(cfg, planner=planner))
    try:
        rt = VirtualDesktopRuntime()
        ctrl = MySkyController(rt, cfg)
        run_task = asyncio.create_task(
            ctrl.run_goal("Click CONFIRM", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        )
        await asyncio.wait_for(planner.in_flight.wait(), timeout=2.0)
        ctrl.cancel()
        planner.release.set()
        summary = await asyncio.wait_for(run_task, timeout=2.0)
        assert summary.completed is False
        assert summary.reason == "cancelled"
        assert rt.buttons[0].clicked_count == 0
    finally:
        server.should_exit = True
        await task

    # Long WAIT action must be cancelable immediately without blocking the event loop.
    wait_planner = ScriptedPlanner(actions=[DesktopAction(kind=ActionKind.WAIT, duration_ms=5000)])
    server2, task2, port2 = await _run_with_server(create_gateway_app(cfg, planner=wait_planner))
    try:
        rt2 = VirtualDesktopRuntime()
        ctrl2 = MySkyController(rt2, cfg)
        t0 = time.monotonic()
        run_task2 = asyncio.create_task(
            ctrl2.run_goal("Wait", gateway_url=f"ws://127.0.0.1:{port2}/ws/session")
        )
        await asyncio.sleep(0.08)
        ctrl2.cancel()
        sum2 = await asyncio.wait_for(run_task2, timeout=1.0)
        assert sum2.reason == "cancelled"
        assert (time.monotonic() - t0) < 0.8
    finally:
        server2.should_exit = True
        await task2


@pytest.mark.asyncio
async def test_protected_window_switch_and_first_turn_takeover_prevent_click() -> None:
    planner_a = _SlowGatePlanner(DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)))
    cfg = AppSettings(safety=SafetySettings(mode="autonomous"))
    server, task, port = await _run_with_server(create_gateway_app(cfg, planner=planner_a))
    try:
        rt = VirtualDesktopRuntime()
        ctrl = MySkyController(rt, cfg)
        run_task = asyncio.create_task(
            ctrl.run_goal("Click CONFIRM", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        )
        await asyncio.wait_for(planner_a.in_flight.wait(), timeout=2.0)
        rt.window_title = "1Password — Vault"
        planner_a.release.set()
        summary = await asyncio.wait_for(run_task, timeout=2.0)
        assert summary.completed is False
        assert "protected" in summary.reason.lower()
        assert rt.buttons[0].clicked_count == 0
    finally:
        server.should_exit = True
        await task

    planner_b = _SlowGatePlanner(DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)))
    server, task, port = await _run_with_server(create_gateway_app(cfg, planner=planner_b))
    try:
        rt = VirtualDesktopRuntime()
        ctrl = MySkyController(rt, cfg)
        run_task = asyncio.create_task(
            ctrl.run_goal("Click CONFIRM", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        )
        await asyncio.wait_for(planner_b.in_flight.wait(), timeout=2.0)
        rt.pointer_px = (100, 100)
        planner_b.release.set()
        summary = await asyncio.wait_for(run_task, timeout=2.0)
        assert summary.completed is False
        assert "takeover" in summary.reason.lower()
        assert rt.buttons[0].clicked_count == 0
    finally:
        server.should_exit = True
        await task


@pytest.mark.asyncio
async def test_controller_enforces_max_fps_spacing_and_skips_redundant_jpeg_encoding() -> None:
    rt = VirtualDesktopRuntime()
    ctrl = MySkyController(rt, AppSettings(gateway=GatewaySettings(max_fps=4.0)))
    clock = [100.0]
    capture_times: list[float] = []
    encode_calls = 0

    orig_capture_image = rt.capture_image

    def _capture_image() -> Any:
        capture_times.append(clock[0])
        return orig_capture_image()

    import mysky.runtime.base as rt_base

    orig_encode = rt_base.encode_frame_jpeg

    def _counting_encode(*args: Any, **kwargs: Any) -> tuple[bytes, str]:
        nonlocal encode_calls
        encode_calls += 1
        return orig_encode(*args, **kwargs)

    async def _fake_sleep(seconds: float) -> bool:
        clock[0] += seconds
        return False

    class _FakeClock:
        @staticmethod
        def monotonic() -> float:
            return clock[0]

    rt.capture_image = _capture_image  # type: ignore[method-assign]
    ctrl._sleep_or_cancel = _fake_sleep  # type: ignore[method-assign]

    with (
        patch("mysky.client.controller.time", _FakeClock),
        patch("mysky.runtime.base.encode_frame_jpeg", _counting_encode),
    ):
        f1 = await ctrl._acquire_step_frame(1, 0)
        f2 = await ctrl._acquire_step_frame(2, 0)

    assert f1 is not None and f2 is not None
    assert f1.digest == f2.digest
    # At 4 FPS, captures occur at t = 0, 250, 500, 750, 1000 ms (4 in [0, 1s), spacing >= 250ms).
    assert sum(t < 101.0 - 1e-6 for t in capture_times) == 4
    assert len(capture_times) == 5
    for prev, curr in itertools.pairwise(capture_times):
        assert (curr - prev) >= 0.25 - 1e-9
    # Static unchanged polls skip JPEG encoding: only Step 1 and the 1s heartbeat encode JPEG.
    assert encode_calls == 2


def test_equivalent_hotkey_aliases_and_macos_named_keycodes() -> None:
    guard = SafetyGuard(SafetySettings(mode="supervised"))
    pairs = [
        (["cmd", "q"], ["command", "q"]),
        (["cmd", "shift", "w"], ["meta", "shift", "w"]),
        (["alt", "f4"], ["option", "f4"]),
        (["ctrl", "alt", "delete"], ["control", "option", "del"]),
    ]
    for lhs, rhs in pairs:
        a1 = DesktopAction.from_dict({"action": "hotkey", "keys": lhs})
        a2 = DesktopAction.from_dict({"action": "hotkey", "keys": rhs})
        v1 = guard.check_action(a1, window_title="Editor", frame_digest="d1")
        v2 = guard.check_action(a2, window_title="Editor", frame_digest="d1")
        assert v1.allowed is False and v2.allowed is False
        assert LocalDesktopRuntime._macos_hotkey_script(
            a1.keys
        ) == LocalDesktopRuntime._macos_hotkey_script(a2.keys)
        assert [LocalDesktopRuntime._x11_key(k) for k in a1.keys] == [
            LocalDesktopRuntime._x11_key(k) for k in a2.keys
        ]

    # Named non-printable keys must use AppleScript `key code`, never literal `keystroke "enter"`.
    assert "key code 36" in LocalDesktopRuntime._macos_hotkey_script(("enter",))
    assert "key code 53" in LocalDesktopRuntime._macos_hotkey_script(("esc",))
    assert "key code 48 using {command down}" in LocalDesktopRuntime._macos_hotkey_script(
        ("cmd", "tab")
    )
    assert "key code 118 using {option down}" in LocalDesktopRuntime._macos_hotkey_script(
        ("alt", "f4")
    )

    # Empty keys on non-hotkey actions must be accepted cleanly; '+' token maps to 'plus' / '+'.
    assert DesktopAction.from_dict({"action": "click", "x": 500, "y": 500, "keys": []}).keys == ()
    assert DesktopAction.from_dict({"action": "click", "x": 500, "y": 500, "keys": ""}).keys == ()
    zoom_in = DesktopAction.from_dict({"action": "hotkey", "keys": ["ctrl", "+"]})
    assert zoom_in.keys == ("ctrl", "plus")
    assert LocalDesktopRuntime._x11_key(zoom_in.keys[-1]) == "plus"
    assert (
        LocalDesktopRuntime._macos_hotkey_script(zoom_in.keys)
        == 'tell application "System Events" to keystroke "+" using {control down}'
    )

    # Ambiguous hotkeys (extra non-modifier keys or '+' inside list items) must be rejected everywhere.
    for bad_keys in (["cmd", "other", "q"], ["alt+f4"], ["cmd", "cmd", "q"], ["cmd", "shift"]):
        with pytest.raises(ProtocolError):
            DesktopAction.from_dict({"action": "hotkey", "keys": bad_keys})
        raw_act = DesktopAction(kind=ActionKind.HOTKEY, keys=tuple(bad_keys))
        verdict = guard.check_action(raw_act, window_title="Editor", frame_digest="d1")
        assert verdict.allowed is False and verdict.blocked is True
        rt_darwin = LocalDesktopRuntime()
        rt_darwin.system = "darwin"
        assert rt_darwin.dispatch(raw_act, "bad-hk").ok is False


def test_gateway_strict_wire_validation_keeps_session_alive_and_audio_survives_asr_error() -> None:
    cfg = AppSettings(model=ModelSettings(provider="mock"))
    app = create_gateway_app(cfg)
    rt = VirtualDesktopRuntime()
    frame = rt.capture_frame(7)
    b64 = base64.b64encode(frame.jpeg_bytes).decode("ascii")

    with TestClient(app) as client, client.websocket_connect("/ws/session") as ws:
        _ = ws.receive_json()  # welcome

        # Malformed JSON, binary frames, and non-strict numeric wire types must reply error without dropping WS.
        ws.send_text("not json")
        assert ws.receive_json()["type"] == "error"
        ws.send_bytes(b"binary-frame")
        assert ws.receive_json()["type"] == "error"
        for bad in (
            {"type": "goal.set", "goal": "bad", "revision": 1.8},
            {"type": "goal.set", "goal": "bad", "revision": "abc"},
            {"type": "goal.set", "goal": "bad", "revision": True},
            {"type": "frame.push", "frame_seq": 7.8, "image_b64": b64},
            {"type": "frame.push", "frame_seq": "x", "image_b64": b64},
            {"type": "turn.request", "revision": 1.8},
        ):
            ws.send_json(bad)
            err = ws.receive_json()
            assert err["type"] == "error", f"expected error for {bad}, got {err}"

        # Valid session flow still works on the same unbroken connection.
        ws.send_json({"type": "goal.set", "goal": "First", "revision": 1})
        assert ws.receive_json()["type"] == "goal.ack"
        ws.send_json({"type": "frame.push", "frame_seq": 7, "image_b64": b64})
        assert ws.receive_json()["type"] == "frame.ack"

        ws.send_json({"type": "goal.cancel", "revision": 2})
        assert ws.receive_json()["type"] == "goal.cancelled"

        ws.send_json({"type": "goal.set", "goal": "Second", "revision": 3})
        assert ws.receive_json()["type"] == "goal.ack"

        ws.send_json({"type": "turn.request", "revision": 3})
        err = ws.receive_json()
        assert err["type"] == "error"
        assert "no frame" in err["detail"].lower()

        ws.send_json({"type": "goal.set", "goal": "Old", "revision": 1})
        rev_err = ws.receive_json()
        assert rev_err["type"] == "error"
        assert "revision" in rev_err["detail"].lower()

    # Transient ASR failure must emit transcript.error and keep /ws/audio alive.
    class _FailingASR(ASRBackend):
        async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
            raise httpx.ConnectError("asr unavailable")

    audio_app = create_gateway_app(cfg, asr=_FailingASR())
    sr = 16000
    t = np.arange(int(sr * 0.4), dtype=np.float32) / sr
    tone = (0.25 * np.sin(2.0 * np.pi * 300.0 * t) * 32767.0).astype(np.int16).tobytes()
    with TestClient(audio_app) as client, client.websocket_connect("/ws/audio") as ws:
        ws.send_bytes(tone)
        assert ws.receive_json()["type"] == "speech_start"
        ws.send_json({"type": "flush"})
        assert ws.receive_json()["type"] == "transcript.error"
        # Socket stays alive for a second utterance after ASR failure.
        ws.send_bytes(tone)
        assert ws.receive_json()["type"] == "speech_start"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "missing-session",
        "numeric-session",
        "goal-fraction",
        "goal-null",
        "frame-ack-fraction",
        "proposal-fraction",
        "proposal-bool",
        "proposal-numeric-session",
    ],
)
async def test_controller_strictly_rejects_malformed_wire_types_with_zero_clicks(
    case: str,
) -> None:
    rt = VirtualDesktopRuntime()
    ctrl = MySkyController(rt, AppSettings(safety=SafetySettings(mode="autonomous", max_steps=1)))

    async def handler(ws: Any) -> None:
        welcome: dict[str, Any] = {"type": "welcome", "session_id": "fixture"}
        if case == "missing-session":
            welcome.pop("session_id")
        elif case == "numeric-session":
            welcome["session_id"] = 7
        await ws.send(json.dumps(welcome))
        seq = 1
        async for wire in ws:
            msg = json.loads(wire)
            kind = msg["type"]
            if kind == "goal.set":
                ack: dict[str, Any] = {"type": "goal.ack", "session_id": "fixture", "revision": 1}
                if case == "goal-fraction":
                    ack["revision"] = 1.8
                elif case == "goal-null":
                    ack["revision"] = None
                await ws.send(json.dumps(ack))
            elif kind == "frame.push":
                seq = msg["frame_seq"]
                fack_seq: Any = seq + 0.8 if case == "frame-ack-fraction" else seq
                await ws.send(json.dumps({"type": "frame.ack", "frame_seq": fack_seq}))
            elif kind == "turn.request":
                out: dict[str, Any] = {
                    "type": "action.proposal",
                    "session_id": "fixture",
                    "revision": 1,
                    "frame_seq": seq,
                    "action_id": "m1",
                    "action": {"action": "click", "x": 500, "y": 500},
                }
                if case == "proposal-fraction":
                    out["revision"] = 1.8
                elif case == "proposal-bool":
                    out["frame_seq"] = True
                elif case == "proposal-numeric-session":
                    out["session_id"] = 7
                await ws.send(json.dumps(out))

    async with websockets.serve(handler, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        if case in {"missing-session", "numeric-session"}:
            with pytest.raises(RuntimeError, match="session_id"):
                await ctrl.run_goal("Click", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        else:
            summary = await ctrl.run_goal("Click", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
            assert summary.completed is False
            assert summary.reason.startswith("gateway_error:")
        assert rt.buttons[0].clicked_count == 0


def test_audio_framing_invariance_onset_preroll_bounded_utterance_and_48khz() -> None:
    sr = 16000
    t_one = np.arange(512, dtype=np.float32) / sr
    one_frame = (
        np.clip(0.2 * np.sin(2.0 * np.pi * 440.0 * t_one) * 32767.0, -32768, 32767)
        .astype(np.int16)
        .tobytes()
    )
    assert len(one_frame) == 1024

    p_whole = AudioGatePipeline(AudioSettings(), active=True)
    p_split = AudioGatePipeline(AudioSettings(), active=True)
    ev_whole = p_whole.push_pcm16(one_frame)
    ev_split = []
    for i in range(0, len(one_frame), 256):
        ev_split.extend(p_split.push_pcm16(one_frame[i : i + 256]))
    assert ev_whole == [] and ev_split == []

    p_onset = AudioGatePipeline(AudioSettings(onset_frames_active=4), active=True)
    evs = p_onset.push_pcm16(one_frame * 4)
    assert any(e.kind == "barge_in" for e in evs)
    flushed = p_onset.flush()
    assert len(flushed) == 1 and len(flushed[0].pcm16) == 4096

    p_reset = AudioGatePipeline(AudioSettings(onset_frames_active=4), active=True)
    assert p_reset.push_pcm16(one_frame * 3) == []
    assert p_reset.flush() == []
    assert p_reset.push_pcm16(one_frame) == []

    # Continuous loud tone must hit strict max_utterance_ms byte cap across pre-roll, stream, and flush.
    bounded = AudioGatePipeline(AudioSettings(max_utterance_ms=1000), active=True)
    t_sec = np.arange(sr, dtype=np.float32) / sr
    tone_1s = (0.3 * np.sin(2.0 * np.pi * 300.0 * t_sec) * 32767.0).astype(np.int16).tobytes()
    barge_ins = 0
    emitted_lens: list[int] = []
    for _ in range(3):
        for e in bounded.push_pcm16(tone_1s):
            if e.kind == "barge_in":
                barge_ins += 1
            elif e.kind == "utterance_end":
                emitted_lens.append(len(e.pcm16))
    flushed_lens = [len(e.pcm16) for e in bounded.flush()]
    assert barge_ins == 1
    assert emitted_lens and all(n <= 32000 for n in emitted_lens + flushed_lens)
    assert sum(emitted_lens + flushed_lens) == len(tone_1s) * 3

    # High onset pre-roll (50 frames = 51,200 B) with 1s cap (32,000 B) must split strictly <= 32,000 B.
    preroll_pipe = AudioGatePipeline(
        AudioSettings(max_utterance_ms=1000, onset_frames_idle=50), active=False
    )
    preroll_ev = preroll_pipe.push_pcm16(tone_1s * 2) + preroll_pipe.flush()
    preroll_chunks = [len(e.pcm16) for e in preroll_ev if e.kind == "utterance_end"]
    assert preroll_chunks and all(n <= 32000 for n in preroll_chunks)

    sr48 = 48000
    t48 = np.arange(int(sr48 * 0.25), dtype=np.float32) / sr48
    pcm48 = (
        np.clip(0.2 * np.sin(2.0 * np.pi * 220.0 * t48) * 32767.0, -32768, 32767)
        .astype(np.int16)
        .tobytes()
    )
    p48 = AudioGatePipeline(AudioSettings(sample_rate=48000), active=False)
    evs48 = p48.push_pcm16(pcm48)
    assert any(e.kind == "speech_start" for e in evs48)


def test_desktop_multimonitor_origin_scroll_clamp_and_scroll_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kwargs: Any) -> Any:
        calls.append(cmd)
        return type("Proc", (), {"returncode": 0, "stdout": ""})()

    rt = LocalDesktopRuntime(monitor_index=2)
    rt.system = "linux"
    monkeypatch.setattr(rt, "screen_bounds", lambda: (1920, 80, 1920, 1080))
    monkeypatch.setattr("mysky.runtime.desktop.subprocess.run", _fake_run)

    rec1 = rt.dispatch(DesktopAction(kind=ActionKind.CLICK, target=NormCoord(0, 0)), "a1")
    assert rec1.ok is True
    assert calls[0] == ["xdotool", "mousemove", "--sync", "1920", "80"]
    assert calls[1] == ["xdotool", "click", "1"]

    # Scroll clamps huge delta at protocol layer and moves pointer to target before scrolling.
    calls.clear()
    scroll_act = DesktopAction.from_dict(
        {"action": "scroll", "x": 0, "y": 0, "delta_x": -3, "delta_y": 10**9}
    )
    assert scroll_act.delta_y == 20
    rec2 = rt.dispatch(scroll_act, "a2")
    assert rec2.ok is True
    assert calls == [
        ["xdotool", "mousemove", "--sync", "1920", "80"],
        ["xdotool", "click", "--repeat", "20", "4"],
        ["xdotool", "click", "--repeat", "3", "6"],
    ]


def test_config_failsafes_choice_validation_protocol_numeric_errors_and_strict_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MYSKY_CONFIRM_DESTRUCTIVE", "tru_typo")
    monkeypatch.setenv("MYSKY_PROTECTED_TITLES", " , , ")
    monkeypatch.setenv("MYSKY_ASR_URL", "http://127.0.0.1:8000/v1/audio/transcriptions")
    monkeypatch.setenv("MYSKY_ASR_MODEL", "custom-asr-v1")
    cfg = AppSettings.from_env()
    assert cfg.safety.require_confirm_for_destructive is True
    assert len(cfg.safety.protected_titles) >= 3
    app = create_gateway_app(cfg)
    assert isinstance(app.state.mysky.asr, HttpASRBackend)
    assert app.state.mysky.asr.model == "custom-asr-v1"

    # Typos in enum settings must raise ValueError rather than silently falling back.
    monkeypatch.setenv("MYSKY_SAFETY_MODE", "autonmous")
    with pytest.raises(ValueError, match="MYSKY_SAFETY_MODE"):
        SafetySettings.from_env()
    # `mysky doctor` must stay usable even with an invalid safety env var; `demo` exits 2 cleanly.
    from mysky.cli import main as cli_main

    assert cli_main(["doctor"]) == 0
    assert cli_main(["demo"]) == 2
    monkeypatch.delenv("MYSKY_SAFETY_MODE")
    monkeypatch.setenv("MYSKY_MODEL_PROVIDER", "typo_provider")
    with pytest.raises(ValueError, match="MYSKY_MODEL_PROVIDER"):
        ModelSettings.from_env()
    monkeypatch.delenv("MYSKY_MODEL_PROVIDER")

    with pytest.raises(ProtocolError):
        DesktopAction.from_dict({"action": "wait", "duration_ms": "bad"})
    with pytest.raises(ProtocolError):
        extract_json_object('Sure, here is the action: {"action":"done"}')

    def _bad_num_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"action":"wait","duration_ms":"oops"}'}}]},
        )

    planner = OpenAICompatPlanner(
        ModelSettings(provider="openai_compat", base_url="http://127.0.0.1:8000/v1"),
        client=httpx.AsyncClient(transport=httpx.MockTransport(_bad_num_handler)),
    )
    gw = create_gateway_app(AppSettings(), planner=planner)
    rt = VirtualDesktopRuntime()
    frame = rt.capture_frame(1)
    with TestClient(gw) as client:
        resp = client.post(
            "/v1/plan",
            json={"goal": "Wait", "image_b64": base64.b64encode(frame.jpeg_bytes).decode("ascii")},
        )
        assert resp.status_code == 502


def test_scripted_planner_is_isolated_across_sessions_and_http() -> None:
    app = create_gateway_app(AppSettings(model=ModelSettings(provider="mock")))
    rt = VirtualDesktopRuntime()
    b64 = base64.b64encode(rt.capture_frame(1).jpeg_bytes).decode("ascii")
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            _ = ws.receive_json()
            ws.send_json({"type": "goal.set", "goal": "Task 1", "revision": 1})
            _ = ws.receive_json()
            ws.send_json({"type": "frame.push", "frame_seq": 1, "image_b64": b64})
            _ = ws.receive_json()
            ws.send_json({"type": "turn.request", "revision": 1})
            p1 = ws.receive_json()
            assert p1["action"]["action"] == "click"

        resp = client.post("/v1/plan", json={"goal": "Task 2", "image_b64": b64, "step": 1})
        assert resp.status_code == 200
        assert resp.json()["action"]["action"] == "click"


@pytest.mark.asyncio
async def test_focus_switch_and_pointer_move_during_confirm_callback_block_dispatch() -> None:
    risky_hotkey = DesktopAction.from_dict({"action": "hotkey", "keys": ["cmd", "q"]})

    class _SingleRiskyPlanner(VisionPlanner):
        model_name = "risky-mock"

        async def plan(self, ctx: TurnContext) -> PlannerResult:
            return PlannerResult(action=risky_hotkey, latency_ms=1.0, model=self.model_name)

    cfg = AppSettings(
        safety=SafetySettings(mode="supervised", require_confirm_for_destructive=True)
    )
    server, task, port = await _run_with_server(
        create_gateway_app(cfg, planner=_SingleRiskyPlanner())
    )
    try:
        rt_a = VirtualDesktopRuntime()
        prompts_a = 0

        def _confirm_switch(_act: DesktopAction, _reason: str) -> bool:
            nonlocal prompts_a
            prompts_a += 1
            rt_a.window_title = "1Password — Vault"
            return True

        ctrl_a = MySkyController(rt_a, cfg, confirm_callback=_confirm_switch)
        sum_a = await ctrl_a.run_goal("Quit", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        assert sum_a.completed is False
        assert "protected" in sum_a.reason.lower()
        assert prompts_a == 1
        assert rt_a.hotkeys == []

        rt_b = VirtualDesktopRuntime()
        prompts_b = 0

        def _confirm_move(_act: DesktopAction, _reason: str) -> bool:
            nonlocal prompts_b
            prompts_b += 1
            rt_b.pointer_px = (100, 100)
            return True

        ctrl_b = MySkyController(rt_b, cfg, confirm_callback=_confirm_move)
        sum_b = await ctrl_b.run_goal("Quit", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        assert sum_b.completed is False
        assert "takeover" in sum_b.reason.lower()
        assert prompts_b == 1
        assert rt_b.hotkeys == []
    finally:
        server.should_exit = True
        await task


def test_protocol_rejects_overflow_and_fractional_ints_and_audio_preserves_tail() -> None:
    with pytest.raises(ProtocolError):
        DesktopAction.from_dict({"action": "wait", "duration_ms": float("inf")})
    with pytest.raises(ProtocolError):
        DesktopAction.from_dict({"action": "wait", "duration_ms": 1.8})
    with pytest.raises(ProtocolError):
        DesktopAction.from_dict({"action": "click", "x": float("inf"), "y": 500})

    sr = 16000
    t = np.arange(2304, dtype=np.float32) / sr  # 2304 samples == 4,608 bytes (4.5 frames)
    pcm = (
        np.clip(0.2 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0, -32768, 32767)
        .astype(np.int16)
        .tobytes()
    )
    assert len(pcm) == 4608
    pipe = AudioGatePipeline(AudioSettings(onset_frames_active=4), active=True)
    evs = pipe.push_pcm16(pcm)
    assert any(e.kind == "barge_in" for e in evs)
    flushed = pipe.flush()
    assert len(flushed) == 1
    assert len(flushed[0].pcm16) == 4608


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["cancel-final-read", "focus-final-read", "wait-move"])
async def test_final_read_cancel_or_focus_and_wait_pointer_move_prevent_click(case: str) -> None:
    import threading

    loop = asyncio.get_running_loop()
    waiting = asyncio.Event()
    release = threading.Event()
    dispatched: list[str] = []

    class _SyncDesktop(VirtualDesktopRuntime):
        reads = 0

        def pointer_position(self) -> tuple[int, int]:
            self.reads += 1
            if self.reads == 3 and case in {"cancel-final-read", "focus-final-read"}:
                loop.call_soon_threadsafe(waiting.set)
                assert release.wait(3.0)
            return super().pointer_position()

        def dispatch(self, action: DesktopAction, action_id: str) -> Any:
            dispatched.append(action.kind.value)
            return super().dispatch(action, action_id)

    rt = _SyncDesktop()
    actions = (
        [
            DesktopAction(kind=ActionKind.WAIT, duration_ms=250),
            DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
        ]
        if case == "wait-move"
        else [DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500))]
    )
    cfg = AppSettings(safety=SafetySettings(mode="autonomous", max_steps=len(actions)))
    server, task, port = await _run_with_server(
        create_gateway_app(cfg, planner=ScriptedPlanner(actions=actions))
    )
    try:
        ctrl = MySkyController(rt, cfg)
        if case == "wait-move":
            orig_sleep = ctrl._sleep_or_cancel

            async def _hook_sleep(seconds: float) -> bool:
                if seconds >= 0.2:
                    waiting.set()
                return await orig_sleep(seconds)

            ctrl._sleep_or_cancel = _hook_sleep  # type: ignore[method-assign]

        run_task = asyncio.create_task(
            ctrl.run_goal("Click", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        )
        try:
            await asyncio.wait_for(waiting.wait(), timeout=2.0)
            assert dispatched == []
            if case == "cancel-final-read":
                ctrl.cancel()
            elif case == "focus-final-read":
                rt.window_title = "1Password - virtual"
            elif case == "wait-move":
                rt.pointer_px = (100, 100)
        finally:
            release.set()

        summary = await asyncio.wait_for(run_task, timeout=3.0)
        assert summary.completed is False
        assert rt.buttons[0].clicked_count == 0
        assert dispatched == []
    finally:
        server.should_exit = True
        await task


@pytest.mark.asyncio
async def test_task_cancel_window_read_takeover_and_immediate_restart_safety() -> None:
    import threading

    loop = asyncio.get_running_loop()

    # 1. asyncio Task.cancel() while worker thread is blocked in final read must produce 0 clicks.
    paused = asyncio.Event()
    release = threading.Event()

    class _CancelDesktop(VirtualDesktopRuntime):
        reads = 0

        def pointer_position(self) -> tuple[int, int]:
            self.reads += 1
            if self.reads == 3:
                loop.call_soon_threadsafe(paused.set)
                assert release.wait(3.0)
            return super().pointer_position()

    cfg = AppSettings(safety=SafetySettings(mode="autonomous", max_steps=1))
    server, task, port = await _run_with_server(
        create_gateway_app(
            cfg,
            planner=ScriptedPlanner(
                actions=[DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500))]
            ),
        )
    )
    try:
        rt_cancel = _CancelDesktop()
        ctrl_cancel = MySkyController(rt_cancel, cfg)
        run_task = asyncio.create_task(
            ctrl_cancel.run_goal("Click", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        )
        try:
            await asyncio.wait_for(paused.wait(), timeout=2.0)
            run_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(run_task, timeout=2.0)
        finally:
            release.set()
        await asyncio.sleep(0.05)
        assert rt_cancel.buttons[0].clicked_count == 0

        # 2. Human takeover during slow foreground_window() query must block click.
        win_paused = asyncio.Event()
        win_release = threading.Event()

        class _SlowWindowDesktop(VirtualDesktopRuntime):
            windows = 0

            def foreground_window(self) -> Any:
                self.windows += 1
                if self.windows == 3:
                    loop.call_soon_threadsafe(win_paused.set)
                    assert win_release.wait(3.0)
                return super().foreground_window()

        rt_win = _SlowWindowDesktop()
        ctrl_win = MySkyController(rt_win, cfg)
        win_task = asyncio.create_task(
            ctrl_win.run_goal("Click", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        )
        try:
            await asyncio.wait_for(win_paused.wait(), timeout=2.0)
            rt_win.pointer_px = (100, 100)
            await asyncio.sleep(0.30)
        finally:
            win_release.set()
        win_sum = await asyncio.wait_for(win_task, timeout=3.0)
        assert win_sum.completed is False
        assert rt_win.buttons[0].clicked_count == 0
    finally:
        server.should_exit = True
        await task

    # 3. Cancelling an in-flight goal and immediately starting a new goal must not cancel the new goal.
    got_old = asyncio.Event()

    async def _restart_ws(ws: Any) -> None:
        await ws.send(json.dumps({"type": "welcome", "session_id": "fixture"}))
        seq = 0
        async for wire in ws:
            msg = json.loads(wire)
            mtype = msg["type"]
            if mtype == "goal.set":
                if msg["goal"] == "old":
                    got_old.set()
                    continue
                await ws.send(
                    json.dumps(
                        {"type": "goal.ack", "session_id": "fixture", "revision": msg["revision"]}
                    )
                )
            elif mtype == "frame.push":
                seq = msg["frame_seq"]
                await ws.send(json.dumps({"type": "frame.ack", "frame_seq": seq}))
            elif mtype == "turn.request":
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": "fixture",
                            "revision": msg["revision"],
                            "frame_seq": seq,
                            "action": {"action": "done"},
                            "action_id": "done-1",
                        }
                    )
                )

    ctrl_restart = MySkyController(VirtualDesktopRuntime(), AppSettings())
    async with websockets.serve(_restart_ws, "127.0.0.1", 0) as srv:
        url = f"ws://127.0.0.1:{srv.sockets[0].getsockname()[1]}"
        old_task = asyncio.create_task(ctrl_restart.run_goal("old", gateway_url=url))
        await asyncio.wait_for(got_old.wait(), timeout=2.0)
        ctrl_restart.cancel()
        new_sum = await asyncio.wait_for(ctrl_restart.run_goal("new", gateway_url=url), timeout=3.0)
        old_sum = await asyncio.wait_for(old_task, timeout=3.0)
        assert old_sum.reason == "cancelled"
        assert new_sum.completed is True
        assert new_sum.reason == "done"


def test_audio_cap_split_preserves_silence_streak_for_next_barge_in() -> None:
    def _tone(frames: int) -> bytes:
        idx = np.arange(frames * 512, dtype=np.float32)
        return (
            (np.sin(2.0 * np.pi * 500.0 * idx / 16000.0) * 0.25 * 32767.0).astype("<i2").tobytes()
        )

    for cap_ms, voiced_frames in ((15000, 463), (1000, 25)):
        pipe = AudioGatePipeline(AudioSettings(max_utterance_ms=cap_ms), active=True)
        events = (
            pipe.push_pcm16(_tone(voiced_frames))
            + pipe.push_pcm16(bytes(1024 * 12))
            + pipe.push_pcm16(_tone(5))
            + pipe.flush()
        )
        barge_ins = [e for e in events if e.kind == "barge_in"]
        chunks = [len(e.pcm16) for e in events if e.kind == "utterance_end"]
        assert len(barge_ins) == 2
        assert chunks and all(0 < n <= cap_ms * 32 and n % 2 == 0 for n in chunks)


@pytest.mark.asyncio
async def test_post_move_takeover_and_multi_monitor_expected_pointer() -> None:
    import threading

    # Multi-monitor origin and DRAG end_target semantics for expected_pointer_after.
    local_rt = LocalDesktopRuntime()
    with patch.object(local_rt, "screen_bounds", return_value=(1920, 80, 640, 480)):
        assert local_rt.expected_pointer_after(
            DesktopAction(kind=ActionKind.MOVE, target=NormCoord(1000, 0))
        ) == (2559, 80)
        assert local_rt.expected_pointer_after(
            DesktopAction(
                kind=ActionKind.DRAG, target=NormCoord(0, 0), end_target=NormCoord(1000, 1000)
            )
        ) == (2559, 559)
        assert local_rt.expected_pointer_after(DesktopAction(kind=ActionKind.WAIT)) is None

    # Human takeover during post-MOVE readback must never poison the baseline; control succeeds.
    loop = asyncio.get_running_loop()
    cfg = AppSettings(safety=SafetySettings(mode="autonomous"))
    actions = [
        DesktopAction(kind=ActionKind.MOVE, target=NormCoord(700, 500)),
        DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
        DesktopAction(kind=ActionKind.DONE),
    ]
    for mode in ("no_manual", "during_read"):
        pause = asyncio.Event()
        resume = threading.Event()

        class _PostMoveDesktop(VirtualDesktopRuntime):
            sample_pending = False
            pause_ev = pause
            resume_ev = resume

            def dispatch(self, action: DesktopAction, action_id: str) -> Any:
                rec = super().dispatch(action, action_id)
                if action.kind is ActionKind.MOVE:
                    self.sample_pending = True
                return rec

            def pointer_position(self) -> tuple[int, int]:
                if self.sample_pending:
                    self.sample_pending = False
                    loop.call_soon_threadsafe(self.pause_ev.set)
                    assert self.resume_ev.wait(3.0)
                return super().pointer_position()

        rt = _PostMoveDesktop()
        server, task, port = await _run_with_server(
            create_gateway_app(cfg, planner=ScriptedPlanner(actions=actions))
        )
        try:
            ctrl = MySkyController(rt, cfg)
            run_task = asyncio.create_task(
                ctrl.run_goal("Move then click", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
            )
            await asyncio.wait_for(pause.wait(), timeout=2.0)
            if mode == "during_read":
                rt.pointer_px = (100, 100)
            resume.set()
            summary = await asyncio.wait_for(run_task, timeout=4.0)
            if mode == "during_read":
                assert summary.completed is False
                assert "takeover" in summary.reason.lower()
                assert rt.buttons[0].clicked_count == 0
            else:
                assert summary.completed is True
                assert rt.buttons[0].clicked_count == 1
        finally:
            resume.set()
            server.should_exit = True
            await task


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_mode", ["controller", "task_joined"])
async def test_overlapping_cancelled_worker_cannot_overwrite_new_goal_baseline(
    cancel_mode: str,
) -> None:
    import threading

    loop = asyncio.get_running_loop()
    old_sampling = asyncio.Event()
    old_resume = threading.Event()
    old_read_done = asyncio.Event()
    new_ready = asyncio.Event()
    new_resume = asyncio.Event()

    class _OverlapDesktop(VirtualDesktopRuntime):
        after_move = False

        def dispatch(self, action: DesktopAction, action_id: str) -> Any:
            rec = super().dispatch(action, action_id)
            if action.kind is ActionKind.MOVE:
                self.after_move = True
            return rec

        def pointer_position(self) -> tuple[int, int]:
            if self.after_move:
                self.after_move = False
                loop.call_soon_threadsafe(old_sampling.set)
                assert old_resume.wait(4.0)
                try:
                    return super().pointer_position()
                finally:
                    loop.call_soon_threadsafe(old_read_done.set)
            return super().pointer_position()

    session_ids = iter(["overlap-old", "overlap-new"])

    async def _server(ws: Any) -> None:
        sid = next(session_ids)
        step = 0
        goal = ""
        seq = 0
        try:
            await ws.send(json.dumps({"type": "welcome", "session_id": sid}))
            async for wire in ws:
                msg = json.loads(wire)
                mtype = msg["type"]
                if mtype == "goal.set":
                    goal = msg["goal"]
                    await ws.send(
                        json.dumps(
                            {"type": "goal.ack", "session_id": sid, "revision": msg["revision"]}
                        )
                    )
                elif mtype == "frame.push":
                    seq = msg["frame_seq"]
                    await ws.send(json.dumps({"type": "frame.ack", "frame_seq": seq}))
                elif mtype == "turn.request":
                    step += 1
                    if goal == "new" and step == 1:
                        new_ready.set()
                        await new_resume.wait()
                    act_kind = ("move" if goal == "old" else "click") if step == 1 else "done"
                    await ws.send(
                        json.dumps(
                            {
                                "type": "action.proposal",
                                "session_id": sid,
                                "revision": msg["revision"],
                                "frame_seq": seq,
                                "action": {"action": act_kind, "x": 500, "y": 500},
                                "action_id": f"{goal}-{step}",
                            }
                        )
                    )
        except websockets.exceptions.ConnectionClosed:
            pass

    rt = _OverlapDesktop()
    ctrl = MySkyController(rt, AppSettings(safety=SafetySettings(mode="autonomous")))
    async with websockets.serve(_server, "127.0.0.1", 0) as srv:
        url = f"ws://127.0.0.1:{srv.sockets[0].getsockname()[1]}"
        old_task = asyncio.create_task(ctrl.run_goal("old", gateway_url=url))
        try:
            await asyncio.wait_for(old_sampling.wait(), timeout=2.0)
            if cancel_mode == "task_joined":
                old_task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(old_task, timeout=2.0)
            else:
                ctrl.cancel()

            new_task = asyncio.create_task(ctrl.run_goal("new", gateway_url=url))
            await asyncio.wait_for(new_ready.wait(), timeout=2.0)
            rt.pointer_px = (100, 100)
            old_resume.set()
            await asyncio.wait_for(old_read_done.wait(), timeout=4.0)
            if cancel_mode != "task_joined":
                await asyncio.wait_for(old_task, timeout=2.0)
            new_resume.set()
            new_summary = await asyncio.wait_for(new_task, timeout=3.0)
            assert new_summary.completed is False
            assert "takeover" in new_summary.reason.lower()
            assert rt.buttons[0].clicked_count == 0
        finally:
            old_resume.set()
            new_resume.set()


@pytest.mark.asyncio
async def test_transient_slow_window_query_recovers_while_persistent_stall_blocks() -> None:
    cfg = AppSettings(safety=SafetySettings(mode="autonomous", max_steps=2))
    actions = [
        DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
        DesktopAction(kind=ActionKind.DONE),
    ]

    # Transient single-call cold-start spike (300ms once, then fast) must recover and click.
    class _TransientSlowDesktop(VirtualDesktopRuntime):
        calls = 0

        def foreground_window(self) -> Any:
            self.calls += 1
            if self.calls == 3:
                time.sleep(0.30)
            return super().foreground_window()

    server, task, port = await _run_with_server(
        create_gateway_app(cfg, planner=ScriptedPlanner(actions=actions))
    )
    try:
        rt_ok = _TransientSlowDesktop()
        sum_ok = await MySkyController(rt_ok, cfg).run_goal(
            "Click", gateway_url=f"ws://127.0.0.1:{port}/ws/session"
        )
        assert sum_ok.completed is True
        assert rt_ok.buttons[0].clicked_count == 1
    finally:
        server.should_exit = True
        await task

    # Persistent 300ms window stall across all retries must fail closed with 0 clicks.
    class _AlwaysSlowDesktop(VirtualDesktopRuntime):
        def foreground_window(self) -> Any:
            time.sleep(0.30)
            return super().foreground_window()

    server2, task2, port2 = await _run_with_server(
        create_gateway_app(cfg, planner=ScriptedPlanner(actions=actions))
    )
    try:
        rt_bad = _AlwaysSlowDesktop()
        sum_bad = await MySkyController(rt_bad, cfg).run_goal(
            "Click", gateway_url=f"ws://127.0.0.1:{port2}/ws/session"
        )
        assert sum_bad.completed is False
        assert "stale" in sum_bad.reason.lower()
        assert rt_bad.buttons[0].clicked_count == 0
    finally:
        server2.should_exit = True
        await task2


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["normal", "ctrl_cancel", "task_cancel", "move", "focus"])
async def test_screen_bounds_query_runs_before_final_safety_check_and_reuses_single_lookup(
    case: str,
) -> None:
    import threading

    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    done_worker = asyncio.Event()

    class _BoundsPauseDesktop(VirtualDesktopRuntime):
        bounds_calls = 0

        def screen_bounds(self) -> tuple[int, int, int, int]:
            self.bounds_calls += 1
            if self.bounds_calls == 1:
                loop.call_soon_threadsafe(entered.set)
                assert release.wait(4.0)
            return super().screen_bounds()

    cfg = AppSettings(safety=SafetySettings(mode="autonomous"))
    rt = _BoundsPauseDesktop()
    ctrl = MySkyController(rt, cfg)
    orig_safe_dispatch = ctrl._safe_dispatch_sync

    def _tracked_dispatch(*args: Any, **kwargs: Any) -> Any:
        try:
            return orig_safe_dispatch(*args, **kwargs)
        finally:
            loop.call_soon_threadsafe(done_worker.set)

    ctrl._safe_dispatch_sync = _tracked_dispatch  # type: ignore[method-assign]
    server, task, port = await _run_with_server(create_gateway_app(cfg, planner=ScriptedPlanner()))
    try:
        goal_task = asyncio.create_task(
            ctrl.run_goal("Click CONFIRM", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        )
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        assert rt.buttons[0].clicked_count == 0
        if case == "ctrl_cancel":
            ctrl.cancel()
        elif case == "task_cancel":
            goal_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(goal_task, timeout=2.0)
        elif case == "move":
            rt.pointer_px = (100, 100)
        elif case == "focus":
            rt.window_title = "1Password - virtual"
        release.set()
        await asyncio.wait_for(done_worker.wait(), timeout=3.0)
        if not goal_task.cancelled():
            await asyncio.wait_for(goal_task, timeout=3.0)
        assert rt.buttons[0].clicked_count == (1 if case == "normal" else 0)
        assert rt.bounds_calls == 1
    finally:
        release.set()
        server.should_exit = True
        await task


@pytest.mark.asyncio
async def test_bounds_failure_fails_closed_and_pin_bounds_isolated_across_cold_threads() -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    # 1. Transient screen_bounds() failure on coordinate action must fail closed on 1st lookup (0 clicks).
    class _FailingBoundsDesktop(VirtualDesktopRuntime):
        lookups = 0

        def screen_bounds(self) -> tuple[int, int, int, int]:
            self.lookups += 1
            if self.lookups == 1:
                raise OSError("synthetic display failure")
            return super().screen_bounds()

    cfg = AppSettings(safety=SafetySettings(mode="autonomous"))
    rt_fail = _FailingBoundsDesktop()
    server, task, port = await _run_with_server(create_gateway_app(cfg, planner=ScriptedPlanner()))
    try:
        summary = await MySkyController(rt_fail, cfg).run_goal(
            "Click CONFIRM", gateway_url=f"ws://127.0.0.1:{port}/ws/session"
        )
        assert summary.completed is False
        assert "display bounds" in summary.reason.lower()
        assert rt_fail.lookups == 1
        assert rt_fail.buttons[0].clicked_count == 0
    finally:
        server.should_exit = True
        await task

    # 2. Cold concurrent threads pinning different bounds on the same runtime must stay strictly isolated.
    class _CountingDesktop(VirtualDesktopRuntime):
        queries = 0

        def screen_bounds(self) -> tuple[int, int, int, int]:
            self.queries += 1
            return super().screen_bounds()

    rt_tls = _CountingDesktop()
    move = DesktopAction(kind=ActionKind.MOVE, target=NormCoord(1000, 1000))
    barrier = threading.Barrier(2)

    def _worker(bounds: tuple[int, int, int, int]) -> tuple[tuple[int, int] | None, ...]:
        with rt_tls.pin_screen_bounds(bounds):
            first = rt_tls.expected_pointer_after(move)
            barrier.wait(timeout=3.0)
            second = rt_tls.expected_pointer_after(move)
            return first, second

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_a = pool.submit(_worker, (-1600, -350, 1600, 900))
        f_b = pool.submit(_worker, (1920, 80, 640, 480))
        assert f_a.result(timeout=4.0) == ((-1, 549), (-1, 549))
        assert f_b.result(timeout=4.0) == ((2559, 559), (2559, 559))
    assert rt_tls.queries == 0
    assert rt_tls._get_pinned_bounds() is None
