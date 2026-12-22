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
from mysky.protocol import (
    ActionKind,
    DesktopAction,
    ExecutionReceipt,
    NormCoord,
    ProtocolError,
    extract_json_object,
)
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
    cfg = AppSettings(safety=SafetySettings(mode="autonomous", takeover_mouse_threshold_px=40))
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
    monkeypatch.setattr(rt, "pointer_position", lambda: (0, 0))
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
    monkeypatch.setenv("MYSKY_PROTECTED_TITLES", " , , ")
    monkeypatch.setenv("MYSKY_ASR_URL", "http://127.0.0.1:8000/v1/audio/transcriptions")
    monkeypatch.setenv("MYSKY_ASR_MODEL", "custom-asr-v1")
    cfg = AppSettings.from_env()
    assert not hasattr(cfg.safety, "require_confirm_for_destructive")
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

        async def plan(self, ctx: Any) -> PlannerResult:
            return PlannerResult(action=risky_hotkey, latency_ms=1.0, model=self.model_name)

    cfg = AppSettings(safety=SafetySettings(mode="supervised", takeover_mouse_threshold_px=40))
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
    cfg = AppSettings(
        safety=SafetySettings(
            mode="autonomous", max_steps=len(actions), takeover_mouse_threshold_px=40
        )
    )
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

    cfg = AppSettings(
        safety=SafetySettings(mode="autonomous", max_steps=1, takeover_mouse_threshold_px=40)
    )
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
        pipe = AudioGatePipeline(
            AudioSettings(max_utterance_ms=cap_ms, silence_release_frames=12), active=True
        )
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
    cfg = AppSettings(safety=SafetySettings(mode="autonomous", takeover_mouse_threshold_px=40))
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
    ctrl = MySkyController(
        rt, AppSettings(safety=SafetySettings(mode="autonomous", takeover_mouse_threshold_px=40))
    )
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

    cfg = AppSettings(safety=SafetySettings(mode="autonomous", takeover_mouse_threshold_px=40))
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


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", [ActionKind.CLICK, ActionKind.SCROLL])
@pytest.mark.parametrize("mode", ["control", "cancel", "focus", "manual"])
async def test_x11_post_mousemove_recheck_blocks_click_and_scroll_on_cancel_focus_takeover(
    kind: ActionKind, mode: str
) -> None:
    from types import SimpleNamespace

    from mysky.runtime import desktop as desktop_mod
    from mysky.runtime.base import WindowInfo

    screen = VirtualDesktopRuntime()
    screen.pointer_px = (100, 100)
    trace: list[str] = []
    protected = False

    class _X11Adapter(LocalDesktopRuntime):
        def capture_image(self) -> Any:
            return screen.capture_image()

        def screen_bounds(self) -> tuple[int, int, int, int]:
            return (0, 0, 1280, 720)

        def foreground_window(self) -> WindowInfo:
            return WindowInfo(title="1Password" if protected else "Demo")

        def pointer_position(self) -> tuple[int, int] | None:
            return screen.pointer_position()

    rt = _X11Adapter()
    rt.system = "linux"
    cfg = AppSettings(safety=SafetySettings(mode="autonomous", takeover_mouse_threshold_px=40))
    ctrl = MySkyController(rt, cfg)

    def _fake_run(argv: list[str], **_kw: Any) -> Any:
        nonlocal protected
        if argv[1] == "mousemove":
            trace.append("mousemove")
            screen.pointer_px = (int(argv[-2]), int(argv[-1]))
            if mode == "cancel":
                ctrl.cancel()
            elif mode == "focus":
                protected = True
            elif mode == "manual":
                screen.pointer_px = (20, 20)
        else:
            trace.append(f"button_{argv[-1]}")
        return SimpleNamespace(returncode=0)

    action = DesktopAction(
        kind=kind, target=NormCoord(500, 500), delta_y=-2 if kind is ActionKind.SCROLL else 0
    )
    server, task, port = await _run_with_server(
        create_gateway_app(cfg, planner=ScriptedPlanner([action, DesktopAction(ActionKind.DONE)]))
    )
    try:
        with patch.object(desktop_mod, "subprocess", SimpleNamespace(run=_fake_run)):
            await asyncio.wait_for(
                ctrl.run_goal("pointing", gateway_url=f"ws://127.0.0.1:{port}/ws/session"),
                timeout=6.0,
            )
    finally:
        server.should_exit = True
        await task

    button_calls = sum(t.startswith("button_") for t in trace)
    assert button_calls == (1 if mode == "control" else 0), f"{kind}/{mode}: {trace}"


@pytest.mark.asyncio
async def test_linux_direct_type_and_macos_quartz_unicode_fail_closed() -> None:
    import sys
    from types import SimpleNamespace

    from mysky.runtime import desktop as desktop_mod

    screen = VirtualDesktopRuntime()
    linux_cmds: list[list[str]] = []

    class _DirectDesktop(LocalDesktopRuntime):
        def capture_image(self) -> Any:
            return screen.capture_image()

        def screen_bounds(self) -> tuple[int, int, int, int]:
            return (0, 0, 1280, 720)

        def foreground_window(self) -> Any:
            return screen.foreground_window()

        def pointer_position(self) -> tuple[int, int] | None:
            return screen.pointer_position()

    cfg = AppSettings(
        safety=SafetySettings(mode="autonomous", max_steps=1, takeover_mouse_threshold_px=40)
    )
    server, task, port = await _run_with_server(
        create_gateway_app(
            cfg,
            planner=ScriptedPlanner([DesktopAction(kind=ActionKind.TYPE_TEXT, text="-hello 你好")]),
        )
    )
    url = f"ws://127.0.0.1:{port}/ws/session"
    try:
        # 1. Linux X11 submits text directly via xdotool type without ever touching xclip.
        rt_lin = _DirectDesktop()
        rt_lin.system = "linux"
        with (
            patch.object(
                desktop_mod,
                "subprocess",
                SimpleNamespace(
                    run=lambda argv, **_kw: (
                        linux_cmds.append(list(argv)),
                        SimpleNamespace(returncode=0, stdout=b""),
                    )[1],
                    PIPE=-1,
                    DEVNULL=-3,
                ),
            ),
            patch.object(desktop_mod, "shutil", SimpleNamespace(which=lambda _n: True)),
        ):
            res_lin = await asyncio.wait_for(
                MySkyController(rt_lin, cfg).run_goal("lin-type", gateway_url=url), timeout=5.0
            )
        assert res_lin.receipts and res_lin.receipts[0].ok is True
        assert linux_cmds == [
            ["xdotool", "type", "--clearmodifiers", "--delay", "0", "--", "-hello 你好"]
        ]

        # 2. macOS without Quartz Unicode fails closed even when AppKit/pbcopy exist (zero clipboard).
        fake_appkit = SimpleNamespace(
            NSPasteboard=SimpleNamespace(
                generalPasteboard=lambda: SimpleNamespace(changeCount=lambda: 1)
            )
        )
        for appkit_mod in (None, fake_appkit):
            mac_cmds: list[list[str]] = []
            rt_mac_bare = _DirectDesktop()
            rt_mac_bare.system = "darwin"
            with (
                patch.dict(sys.modules, {"Quartz": SimpleNamespace(), "AppKit": appkit_mod}),
                patch.object(
                    desktop_mod,
                    "subprocess",
                    SimpleNamespace(
                        run=lambda argv, _cmds=mac_cmds, **_kw: (
                            _cmds.append(list(argv)),
                            SimpleNamespace(returncode=0, stdout=b""),
                        )[1],
                        PIPE=-1,
                        DEVNULL=-3,
                    ),
                ),
            ):
                res_bare = await asyncio.wait_for(
                    MySkyController(rt_mac_bare, cfg).run_goal("mac-bare", gateway_url=url),
                    timeout=5.0,
                )
            assert res_bare.receipts and res_bare.receipts[0].ok is False
            assert "Quartz Unicode input unavailable" in res_bare.reason
            assert mac_cmds == []

        # 3. macOS without AppKit but WITH Quartz Unicode API types directly without touching clipboard.
        posted_chunks: list[str] = []
        mac_cmds_q: list[list[str]] = []

        def _mk_ev(_src: Any, keycode: int, down: bool) -> dict[str, Any]:
            return {"keycode": keycode, "down": down, "text": ""}

        def _set_uni(ev: dict[str, Any], _n: int, text: str) -> None:
            ev["text"] = text

        def _post(_tap: int, ev: dict[str, Any]) -> None:
            if ev["down"] and ev["text"]:
                posted_chunks.append(ev["text"])

        quartz_uni = SimpleNamespace(
            kCGHIDEventTap=0,
            kCGEventFlagMaskCommand=0x100000,
            CGEventCreateKeyboardEvent=_mk_ev,
            CGEventKeyboardSetUnicodeString=_set_uni,
            CGEventSetFlags=lambda ev, flags: ev.__setitem__("flags", flags),
            CGEventPost=_post,
        )
        rt_mac_q = _DirectDesktop()
        rt_mac_q.system = "darwin"
        with (
            patch.dict(sys.modules, {"Quartz": quartz_uni, "AppKit": None}),
            patch.object(
                desktop_mod,
                "subprocess",
                SimpleNamespace(
                    run=lambda argv, **_kw: (
                        mac_cmds_q.append(list(argv)),
                        SimpleNamespace(returncode=0, stdout=b""),
                    )[1],
                    PIPE=-1,
                    DEVNULL=-3,
                ),
            ),
        ):
            res_q = await asyncio.wait_for(
                MySkyController(rt_mac_q, cfg).run_goal("mac-quartz", gateway_url=url), timeout=5.0
            )
        assert res_q.receipts and res_q.receipts[0].ok is True
        assert "".join(posted_chunks) == "-hello 你好"
        assert mac_cmds_q == []
    finally:
        server.should_exit = True
        await task


@pytest.mark.asyncio
async def test_lone_surrogate_and_nul_rejected_before_quartz_type() -> None:
    import sys
    from types import SimpleNamespace

    from mysky.protocol import ProtocolError, parse_action_payload
    from mysky.runtime import desktop as desktop_mod

    with pytest.raises(ProtocolError, match="surrogate"):
        parse_action_payload(json.dumps({"kind": "type_text", "text": chr(0xD800)}))
    with pytest.raises(ProtocolError, match="NUL"):
        parse_action_payload(json.dumps({"kind": "type_text", "text": "ab\x00cd"}))

    subproc_calls: list[list[str]] = []
    quartz_uni = SimpleNamespace(
        kCGHIDEventTap=0,
        kCGEventFlagMaskCommand=0x100000,
        CGEventCreateKeyboardEvent=lambda _s, kc, down: {"kc": kc, "down": down},
        CGEventSetFlags=lambda ev, flags: ev.__setitem__("flags", flags),
        CGEventKeyboardSetUnicodeString=lambda ev, n, text: ev.update({"text": text, "n": n}),
        CGEventPost=lambda _tap, _ev: None,
    )
    rt = LocalDesktopRuntime()
    rt.system = "darwin"
    with (
        patch.object(
            desktop_mod,
            "subprocess",
            SimpleNamespace(
                run=lambda argv, **_kw: subproc_calls.append(list(argv)),
                PIPE=-1,
                DEVNULL=-3,
            ),
        ),
        patch.dict(sys.modules, {"Quartz": quartz_uni}),
    ):
        with pytest.raises(UnicodeEncodeError):
            rt.prepare_action(DesktopAction(kind=ActionKind.TYPE_TEXT, text=chr(0xD800)))
        with pytest.raises(ValueError, match="NUL"):
            rt.prepare_action(DesktopAction(kind=ActionKind.TYPE_TEXT, text="a\x00b"))
        prep = rt.prepare_action(DesktopAction(kind=ActionKind.TYPE_TEXT, text="ok"))
        assert prep == {"direct_quartz_type": True}

    with (
        patch.dict(sys.modules, {"Quartz": None}),
        pytest.raises(desktop_mod.DispatchAborted, match="Quartz Unicode input unavailable"),
    ):
        rt.prepare_action(DesktopAction(kind=ActionKind.TYPE_TEXT, text="ok"))
    assert subproc_calls == []


@pytest.mark.asyncio
async def test_x11_late_human_takeover_during_post_move_foreground_query_blocks_button() -> None:
    from types import SimpleNamespace

    from mysky.runtime import desktop as desktop_mod
    from mysky.runtime.base import WindowInfo

    screen = VirtualDesktopRuntime()
    screen.pointer_px = (100, 100)
    trace: list[str] = []

    class _LateMoveDesktop(LocalDesktopRuntime):
        def capture_image(self) -> Any:
            return screen.capture_image()

        def screen_bounds(self) -> tuple[int, int, int, int]:
            return (0, 0, 1280, 720)

        def foreground_window(self) -> WindowInfo:
            if trace and trace[-1] == "mousemove":
                screen.pointer_px = (20, 20)
                trace.append("human_during_fg")
            return WindowInfo(title="Demo")

        def pointer_position(self) -> tuple[int, int] | None:
            return screen.pointer_position()

    rt = _LateMoveDesktop()
    rt.system = "linux"
    cfg = AppSettings(safety=SafetySettings(mode="autonomous", takeover_mouse_threshold_px=40))
    ctrl = MySkyController(rt, cfg)

    def _fake_run(argv: list[str], **_kw: Any) -> Any:
        if argv[1] == "mousemove":
            trace.append("mousemove")
            screen.pointer_px = (int(argv[-2]), int(argv[-1]))
        else:
            trace.append(f"button_{argv[-1]}")
        return SimpleNamespace(returncode=0)

    action = DesktopAction(kind=ActionKind.DOUBLE_CLICK, target=NormCoord(500, 500))
    server, task, port = await _run_with_server(
        create_gateway_app(cfg, planner=ScriptedPlanner([action, DesktopAction(ActionKind.DONE)]))
    )
    try:
        with patch.object(desktop_mod, "subprocess", SimpleNamespace(run=_fake_run)):
            await asyncio.wait_for(
                ctrl.run_goal("late-move", gateway_url=f"ws://127.0.0.1:{port}/ws/session"),
                timeout=6.0,
            )
    finally:
        server.should_exit = True
        await task

    assert not any(t.startswith("button_") for t in trace), trace


@pytest.mark.asyncio
async def test_real_platform_window_identity_and_protected_frame_blocking() -> None:
    import sys
    from types import SimpleNamespace

    from mysky.runtime import desktop as desktop_mod

    # 1. Protected app with ordinary title must block BEFORE uploading any screenshot.
    async def _frame_trial(case: str) -> tuple[list[int], Any]:
        received_frames: list[int] = []

        class _FrameRt(LocalDesktopRuntime):
            def capture_image(self) -> Any:
                return VirtualDesktopRuntime().capture_image()

            def screen_bounds(self) -> tuple[int, int, int, int]:
                return (0, 0, 256, 144)

            def pointer_position(self) -> tuple[int, int] | None:
                return (10, 10)

        class _RecPlanner(ScriptedPlanner):
            async def plan(self, ctx: Any) -> Any:
                received_frames.append(len(ctx.frame.jpeg_bytes))
                return await super().plan(ctx)

        def _fg_cmd(argv: list[str], **_kw: Any) -> Any:
            if case == "unreadable":
                return SimpleNamespace(returncode=1, stdout="")
            app_name = "1Password" if case == "app" else "Editor"
            title = "1Password" if case == "title" else "ordinary"
            return SimpleNamespace(
                returncode=0, stdout=f"{app_name}\t42\t9001\t{title}\tcom.example.Editor\n"
            )

        cfg = AppSettings(safety=SafetySettings(mode="autonomous"))
        rt = _FrameRt()
        rt.system = "darwin"
        server, task, port = await _run_with_server(
            create_gateway_app(cfg, planner=_RecPlanner([DesktopAction(kind=ActionKind.DONE)]))
        )
        try:
            with (
                patch.dict(sys.modules, {"Quartz": SimpleNamespace(), "AppKit": None}),
                patch.object(
                    desktop_mod, "subprocess", SimpleNamespace(run=_fg_cmd, PIPE=-1, DEVNULL=-3)
                ),
            ):
                summary = await asyncio.wait_for(
                    MySkyController(rt, cfg).run_goal(
                        "frame-guard", gateway_url=f"ws://127.0.0.1:{port}/ws/session"
                    ),
                    timeout=5.0,
                )
        finally:
            server.should_exit = True
            await task
        return received_frames, summary

    for case in ("clean", "title", "app", "unreadable"):
        received_frames, summary = await _frame_trial(case)
        assert len(received_frames) == (1 if case == "clean" else 0), f"{case}: {summary}"

    # 2. Real platform window ID parsing distinguishes same-title windows & fails closed on hidden/no-id.
    async def _target_trial(platform_name: str, phase: str) -> list[str]:
        active = "window_A"
        wid = "1001"
        title = "Untitled"
        app_name = "Editor"
        targets: list[str] = []
        window_queries = 0

        class _RealFgRt(LocalDesktopRuntime):
            def capture_image(self) -> Any:
                return VirtualDesktopRuntime().capture_image()

            def screen_bounds(self) -> tuple[int, int, int, int]:
                return (0, 0, 1280, 720)

            def pointer_position(self) -> tuple[int, int] | None:
                return (50, 50)

        def _switch_to_b() -> None:
            nonlocal active, wid, title
            active = "window_B"
            wid = "2002"
            title = (
                "Untitled"
                if phase == "same_title"
                else ("1Password" if phase in ("hidden", "protected") else "OtherEditor")
            )

        def _cmd(argv: list[str], **_kw: Any) -> Any:
            nonlocal window_queries
            if argv[0] == "xdotool" and argv[1] == "getactivewindow":
                window_queries += 1
                if phase == "hidden" and window_queries >= 7:
                    return SimpleNamespace(returncode=1, stdout="")
                if phase in ("protected", "other", "same_title") and window_queries == 7:
                    _switch_to_b()
                return SimpleNamespace(returncode=0, stdout=f"{wid}\n")
            if argv[0] == "xdotool" and argv[1] == "getwindowname":
                return SimpleNamespace(returncode=0, stdout=f"{title}\n")
            if argv[0] == "xdotool" and argv[1] == "getwindowclassname":
                return SimpleNamespace(returncode=0, stdout=f"{app_name}\n")
            if argv[0] == "osascript" and "frontmost" in argv[-1]:
                window_queries += 1
                if phase == "hidden" and window_queries >= 4:
                    return SimpleNamespace(returncode=1, stdout="")
                if phase == "before_first" and window_queries == 3:
                    _switch_to_b()
                if phase in ("protected", "other", "same_title") and window_queries == 4:
                    _switch_to_b()
                if phase == "no_id":
                    return SimpleNamespace(returncode=0, stdout=f"{app_name}, {title}\n")
                return SimpleNamespace(
                    returncode=0,
                    stdout=f"{app_name}\t42\t{wid}\t{title}\tcom.apple.TextEdit\n",
                )
            targets.append(active)
            return SimpleNamespace(returncode=0, stdout="")

        def _quartz_post(_tap: int, ev: dict[str, Any]) -> None:
            if ev.get("down") and ev.get("text"):
                targets.append(active)

        fake_quartz = SimpleNamespace(
            kCGHIDEventTap=0,
            kCGEventFlagMaskCommand=0x100000,
            CGEventCreateKeyboardEvent=lambda _s, kc, down: {"kc": kc, "down": down},
            CGEventSetFlags=lambda ev, flags: ev.__setitem__("flags", flags),
            CGEventKeyboardSetUnicodeString=lambda ev, _n, text: ev.__setitem__("text", text),
            CGEventPost=_quartz_post,
        )
        cfg = AppSettings(safety=SafetySettings(mode="autonomous"))
        rt = _RealFgRt()
        rt.system = platform_name
        action = DesktopAction(kind=ActionKind.TYPE_TEXT, text="x")
        server, task, port = await _run_with_server(
            create_gateway_app(
                cfg, planner=ScriptedPlanner([action, DesktopAction(kind=ActionKind.DONE)])
            )
        )
        try:
            with (
                patch.dict(sys.modules, {"Quartz": fake_quartz, "AppKit": None}),
                patch.object(
                    desktop_mod, "subprocess", SimpleNamespace(run=_cmd, PIPE=-1, DEVNULL=-3)
                ),
                patch.object(desktop_mod, "shutil", SimpleNamespace(which=lambda _n: True)),
            ):
                await asyncio.wait_for(
                    MySkyController(rt, cfg).run_goal(
                        "target-id", gateway_url=f"ws://127.0.0.1:{port}/ws/session"
                    ),
                    timeout=5.0,
                )
        finally:
            server.should_exit = True
            await task
        return targets

    for plat in ("linux", "darwin"):
        assert await _target_trial(plat, "clean") == ["window_A"]
        for bad in ("protected", "other", "same_title", "hidden"):
            assert await _target_trial(plat, bad) == [], f"{plat}/{bad}"
    assert await _target_trial("darwin", "before_first") == []
    assert await _target_trial("darwin", "no_id") == []


def test_mid_utterance_audio_reset_marks_tail_incomplete_until_silence() -> None:
    import numpy as np
    from fastapi.testclient import TestClient

    from mysky.audio import MockASRBackend

    sr = 16000
    t = np.arange(512, dtype=np.float32) / sr
    tone = (np.sin(2.0 * np.pi * 440.0 * t) * 0.2 * 32767.0).astype(np.int16).tobytes()
    silence = np.zeros(512, dtype=np.int16).tobytes()

    cfg = AppSettings()
    asr = MockASRBackend(["tail only", "next healthy"])
    app = create_gateway_app(cfg, asr=asr)
    with TestClient(app) as client, client.websocket_connect("/ws/audio") as ws:
        for _ in range(12):
            ws.send_bytes(tone)
        # Simulate backpressure recovery mid-utterance followed by remaining voiced tail + silence.
        ws.send_json({"type": "reset", "speech_dropped": True})
        for _ in range(12):
            ws.send_bytes(tone)
        for _ in range(30):
            ws.send_bytes(silence)
        # Subsequent healthy utterance after clean silence boundary.
        for _ in range(12):
            ws.send_bytes(tone)
        for _ in range(30):
            ws.send_bytes(silence)

        events: list[dict[str, Any]] = []
        finals = 0
        while finals < 2:
            ev = ws.receive_json()
            events.append(ev)
            if ev.get("type") == "transcript.final":
                finals += 1

    final_events = [e for e in events if e.get("type") == "transcript.final"]
    assert len(final_events) == 2
    assert final_events[0]["text"] == "tail only"
    assert final_events[0]["audio_incomplete"] is True
    assert final_events[1]["text"] == "next healthy"
    assert final_events[1]["audio_incomplete"] is False

    # Silence-time reset (no voiced frames dropped, not in speech) must NOT poison the next utterance.
    asr2 = MockASRBackend(["clean after silence"])
    app2 = create_gateway_app(cfg, asr=asr2)
    with TestClient(app2) as client, client.websocket_connect("/ws/audio") as ws:
        for _ in range(10):
            ws.send_bytes(silence)
        ws.send_json({"type": "reset"})
        for _ in range(12):
            ws.send_bytes(tone)
        for _ in range(30):
            ws.send_bytes(silence)
        final_ev = None
        while final_ev is None:
            ev = ws.receive_json()
            if ev.get("type") == "transcript.final":
                final_ev = ev
    assert final_ev["text"] == "clean after silence"
    assert final_ev["audio_incomplete"] is False

    # Consecutive resets separated by <3 silent frames must preserve damaged state until silence boundary.
    for quiet_frames in (0, 1, 2, 3, 4):
        asr_rec = MockASRBackend(["after second reset", "later healthy"])
        app_rec = create_gateway_app(cfg, asr=asr_rec)
        with TestClient(app_rec) as client, client.websocket_connect("/ws/audio") as ws:
            for _ in range(6):
                ws.send_bytes(tone)
            ws.send_json({"type": "reset", "speech_dropped": True})
            for _ in range(quiet_frames):
                ws.send_bytes(silence)
            # Second unflagged reset (e.g. silent-frame congestion) must NOT wipe unresolved damage.
            ws.send_json({"type": "reset"})
            for _ in range(12):
                ws.send_bytes(tone)
            ws.send_json({"type": "flush"})
            for _ in range(12):
                ws.send_bytes(tone)
            ws.send_json({"type": "flush"})
            got_finals: list[dict[str, Any]] = []
            while len(got_finals) < 2:
                ev = ws.receive_json()
                if ev.get("type") == "transcript.final":
                    got_finals.append(ev)
        expect_damaged = quiet_frames < max(3, cfg.audio.onset_frames_idle)
        assert got_finals[0]["audio_incomplete"] is expect_damaged, f"quiet={quiet_frames}"
        assert got_finals[1]["audio_incomplete"] is False


@pytest.mark.asyncio
async def test_x11_unreadable_class_and_direct_type_error_redaction() -> None:
    import json
    import subprocess
    import sys
    from types import SimpleNamespace

    import mysky.runtime.desktop as desktop_mod
    from mysky.providers.openai_compat import OpenAICompatPlanner
    from mysky.runtime import LocalDesktopRuntime

    marker = "secretMarkerR7"

    async def _run_case(mode: str) -> tuple[int, int, list[bool], list[str]]:
        frames: list[int] = []
        type_calls = 0
        history_seen: list[Any] = []
        bodies_seen: list[Any] = []
        cfg = AppSettings(safety=SafetySettings(mode="autonomous"))
        offline = OpenAICompatPlanner(
            ModelSettings(provider="openai_compat"), client=SimpleNamespace()
        )  # type: ignore[arg-type]

        class _Rt(LocalDesktopRuntime):
            def capture_image(self) -> Any:
                return VirtualDesktopRuntime().capture_image()

            def screen_bounds(self) -> tuple[int, int, int, int]:
                return (0, 0, 1280, 720)

            def pointer_position(self) -> tuple[int, int] | None:
                return (50, 50)

        class _Planner(ScriptedPlanner):
            async def plan(self, ctx: Any) -> Any:
                frames.append(ctx.frame.frame_seq)
                if ctx.step > 1:
                    history_seen.append(ctx.history)
                    bodies_seen.append(offline.build_request_body(ctx))
                return await super().plan(ctx)

        def _cmd(argv: list[str], **kw: Any) -> Any:
            nonlocal type_calls
            if argv[0] == "xdotool" and argv[1] == "getactivewindow":
                return SimpleNamespace(returncode=0, stdout="101\n")
            if argv[0] == "xdotool" and argv[1] == "getwindowname":
                return SimpleNamespace(returncode=0, stdout="ordinary\n")
            if argv[0] == "xdotool" and argv[1] == "getwindowclassname":
                if mode == "class_exit1":
                    return SimpleNamespace(returncode=1, stdout="")
                if mode == "class_empty":
                    return SimpleNamespace(returncode=0, stdout="   \n")
                return SimpleNamespace(returncode=0, stdout="Editor\n")
            type_calls += 1
            if mode == "exit_nonzero":
                raise subprocess.CalledProcessError(1, argv)
            if mode == "timeout":
                raise subprocess.TimeoutExpired(argv, kw.get("timeout", 5))
            return SimpleNamespace(returncode=0, stdout="")

        rt = _Rt()
        rt.system = "linux"
        act = DesktopAction(kind=ActionKind.TYPE_TEXT, text=marker)
        server, task, port = await _run_with_server(
            create_gateway_app(cfg, planner=_Planner([act, DesktopAction(kind=ActionKind.DONE)]))
        )
        try:
            with (
                patch.dict(sys.modules, {"Quartz": None, "AppKit": None}),
                patch.object(
                    desktop_mod, "subprocess", SimpleNamespace(run=_cmd, PIPE=-1, DEVNULL=-3)
                ),
                patch.object(desktop_mod, "shutil", SimpleNamespace(which=lambda _n: True)),
            ):
                summary = await asyncio.wait_for(
                    MySkyController(rt, cfg).run_goal(
                        "x11-r7", gateway_url=f"ws://127.0.0.1:{port}/ws/session"
                    ),
                    timeout=5.0,
                )
        finally:
            server.should_exit = True
            await task

        leaked = [
            any(marker in r.detail for r in summary.receipts),
            marker in json.dumps(history_seen),
            marker in json.dumps(bodies_seen),
        ]
        return len(frames), type_calls, leaked, [r.detail for r in summary.receipts]

    for bad_cls in ("class_exit1", "class_empty"):
        n_frames, n_type, leaked, _ = await _run_case(bad_cls)
        assert n_frames == 0 and n_type == 0 and not any(leaked), bad_cls

    for fail_mode, expected_prefix in (
        ("exit_nonzero", "dispatch_exit_error:type_text:rc=1"),
        ("timeout", "dispatch_timeout:type_text"),
    ):
        n_frames, n_type, leaked, details = await _run_case(fail_mode)
        assert n_frames == 2 and n_type == 1 and not any(leaked), (fail_mode, leaked, details)
        assert details[0] == expected_prefix


@pytest.mark.asyncio
async def test_macos_inprocess_enum_race_strict_window_match_and_applescript_ids() -> None:
    import sys
    from types import SimpleNamespace

    import mysky.runtime.desktop as desktop_mod
    from mysky.runtime import LocalDesktopRuntime, WindowInfo

    # 1. macOS in-process: switching to protected app during final CGWindowListCopyWindowInfo
    # or missing/lost window rows must never dispatch Unicode typing.
    async def _mac_mode_trial(mode: str) -> None:
        pid = 42
        wid = 501
        list_calls = 0
        typed: list[tuple[int, int]] = []
        frames_seen = 0

        def _frontmost() -> Any:
            cur_pid = pid
            return SimpleNamespace(
                processIdentifier=lambda: cur_pid,
                localizedName=lambda: "1Password" if cur_pid == 84 else "Editor",
            )

        def _winlist(*_args: Any) -> list[dict[str, Any]]:
            nonlocal pid, wid, list_calls
            list_calls += 1
            if mode == "no_row" or (mode == "lost_capture_id" and list_calls <= 2):
                return []
            if mode == "lost_capture_id" and list_calls == 3:
                wid = 502
            if mode == "during_final_list" and list_calls == 4:
                pid = 84
                wid = 999
                return [
                    {
                        "kCGWindowOwnerPID": 84,
                        "kCGWindowNumber": 999,
                        "kCGWindowName": "ordinary",
                        "kCGWindowLayer": 0,
                        "kCGWindowOwnerName": "1Password",
                    },
                    {
                        "kCGWindowOwnerPID": 42,
                        "kCGWindowNumber": 501,
                        "kCGWindowName": "ordinary",
                        "kCGWindowLayer": 0,
                        "kCGWindowOwnerName": "Editor",
                    },
                ]
            return [
                {
                    "kCGWindowOwnerPID": pid,
                    "kCGWindowNumber": wid,
                    "kCGWindowName": "ordinary",
                    "kCGWindowLayer": 0,
                    "kCGWindowOwnerName": "1Password" if pid == 84 else "Editor",
                }
            ]

        class _MacRt(LocalDesktopRuntime):
            def capture_image(self) -> Any:
                return VirtualDesktopRuntime().capture_image()

            def screen_bounds(self) -> tuple[int, int, int, int]:
                return (0, 0, 1280, 720)

            def pointer_position(self) -> tuple[int, int] | None:
                return (50, 50)

        class _CountingPlanner(ScriptedPlanner):
            async def plan(self, ctx: Any) -> Any:
                nonlocal frames_seen
                frames_seen += 1
                return await super().plan(ctx)

        def _post(_tap: int, ev: dict[str, Any]) -> None:
            if ev.get("down") and ev.get("text"):
                typed.append((pid, wid))

        cfg = AppSettings(safety=SafetySettings(mode="autonomous"))
        rt = _MacRt()
        rt.system = "darwin"
        fake_appkit = SimpleNamespace(
            NSWorkspace=SimpleNamespace(
                sharedWorkspace=lambda: SimpleNamespace(frontmostApplication=_frontmost)
            ),
        )
        fake_quartz = SimpleNamespace(
            CGWindowListCopyWindowInfo=_winlist,
            kCGHIDEventTap=0,
            kCGEventFlagMaskCommand=0x100000,
            CGEventCreateKeyboardEvent=lambda _s, kc, down: {"kc": kc, "down": down},
            CGEventSetFlags=lambda ev, flags: ev.__setitem__("flags", flags),
            CGEventKeyboardSetUnicodeString=lambda ev, _n, text: ev.__setitem__("text", text),
            CGEventPost=_post,
        )
        act = DesktopAction(kind=ActionKind.TYPE_TEXT, text="h")
        server, task, port = await _run_with_server(
            create_gateway_app(
                cfg, planner=_CountingPlanner([act, DesktopAction(kind=ActionKind.DONE)])
            )
        )
        try:
            with patch.dict(sys.modules, {"AppKit": fake_appkit, "Quartz": fake_quartz}):
                await asyncio.wait_for(
                    MySkyController(rt, cfg).run_goal(
                        f"mac-{mode}", gateway_url=f"ws://127.0.0.1:{port}/ws/session"
                    ),
                    timeout=5.0,
                )
        finally:
            server.should_exit = True
            await task
        if mode == "clean":
            assert typed == [(42, 501)]
        else:
            assert typed == [], f"mode={mode} typed={typed}"
        if mode in ("no_row", "lost_capture_id"):
            assert frames_seen == 0, f"mode={mode} leaked {frames_seen} frames"

    for m in ("clean", "during_final_list", "no_row", "lost_capture_id"):
        await _mac_mode_trial(m)

    # 2. AppleScript malformed PID / missing value / missing bundle_id must fail closed;
    #    valid PID + bundle_id without AXWindowNumber stays readable with empty window_id.
    rt_as = LocalDesktopRuntime()
    rt_as.system = "darwin"
    for bad_out, expect_readable in (
        ("Editor\tmalformed\t701\tordinary\tcom.example.Editor\n", False),
        ("Editor\t42\tmissing value\tordinary\tcom.example.Editor\n", False),
        ("Editor\t42\t\tordinary\tcom.example.Editor\n", True),
        ("Editor\t42\t\tordinary\n", False),
        ("Editor, ordinary\n", False),
    ):
        with (
            patch.dict(sys.modules, {"AppKit": None, "Quartz": None}),
            patch.object(
                desktop_mod,
                "subprocess",
                SimpleNamespace(
                    run=lambda *_a, _o=bad_out, **_kw: SimpleNamespace(returncode=0, stdout=_o),
                    PIPE=-1,
                    DEVNULL=-3,
                ),
            ),
        ):
            info = rt_as.foreground_window()
        assert info.readable is expect_readable and info.window_id == "", bad_out

    # 3. Strict _matches_captured_window (empty title/ID at capture -> populated window at approve)
    # and _frame_window_violation (all-empty WindowInfo(readable=True) -> 0 frames).
    cfg2 = AppSettings(safety=SafetySettings(mode="autonomous"))
    blank_rt = VirtualDesktopRuntime()
    blank_rt.foreground_window = lambda: WindowInfo(  # type: ignore[method-assign]
        title="", app_name="", window_id="", readable=True
    )
    blank_frames = 0

    class _BlankPlanner(ScriptedPlanner):
        async def plan(self, ctx: Any) -> Any:
            nonlocal blank_frames
            blank_frames += 1
            return await super().plan(ctx)

    s2, t2, p2 = await _run_with_server(
        create_gateway_app(cfg2, planner=_BlankPlanner([DesktopAction(kind=ActionKind.DONE)]))
    )
    try:
        res_blank = await MySkyController(blank_rt, cfg2).run_goal(
            "blank-win", gateway_url=f"ws://127.0.0.1:{p2}/ws/session"
        )
    finally:
        s2.should_exit = True
        await t2
    assert blank_frames == 0 and "unable to verify" in res_blank.reason

    # Empty title on capture -> populated title on approve must block mutating click.
    title_calls = 0
    rt_title = VirtualDesktopRuntime()

    def _title_fg() -> WindowInfo:
        nonlocal title_calls
        title_calls += 1
        return WindowInfo(
            title="" if title_calls <= 2 else "Confirm Transfer",
            app_name="Browser",
            window_id="x11:1001",
            readable=True,
        )

    rt_title.foreground_window = _title_fg  # type: ignore[method-assign]
    s3, t3, p3 = await _run_with_server(
        create_gateway_app(
            cfg2,
            planner=ScriptedPlanner(
                [
                    DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
                    DesktopAction(kind=ActionKind.DONE),
                ]
            ),
        )
    )
    try:
        res_title = await MySkyController(rt_title, cfg2).run_goal(
            "empty-title-switch", gateway_url=f"ws://127.0.0.1:{p3}/ws/session"
        )
    finally:
        s3.should_exit = True
        await t3
    # Empty title on capture -> populated title on approve must NOT click on stale screenshot
    # (bounded re-observe skips the stale click cleanly without mutating the new view).
    assert rt_title.buttons[0].clicked_count == 0
    assert any(r.blocked and "foreground title changed" in r.detail for r in res_title.receipts)


@pytest.mark.asyncio
async def test_unstable_frame_retries_strictly_respect_max_fps_cadence() -> None:
    clock = [100.0]
    capture_times: list[float] = []
    fg_calls = 0
    frames_sent: list[int] = []

    rt = VirtualDesktopRuntime()
    orig_capture = rt.capture_image

    def _capture() -> Any:
        capture_times.append(clock[0])
        return orig_capture()

    def _fg() -> Any:
        nonlocal fg_calls
        fg_calls += 1
        # Attempt 1 unstable (wid 1 != wid 2); attempt 2 stable (wid 2 == wid 2).
        wid = "win-1" if fg_calls == 1 else "win-2"
        return VirtualDesktopRuntime(window_id=wid).foreground_window()

    async def _fake_sleep(seconds: float) -> bool:
        clock[0] += seconds
        return False

    class _FakeClock:
        @staticmethod
        def monotonic() -> float:
            return clock[0]

    rt.capture_image = _capture  # type: ignore[method-assign]
    rt.foreground_window = _fg  # type: ignore[method-assign]

    class _RecordingPlanner(ScriptedPlanner):
        async def plan(self, ctx: Any) -> Any:
            frames_sent.append(ctx.frame.frame_seq)
            return await super().plan(ctx)

    cfg = AppSettings(gateway=GatewaySettings(max_fps=4.0))
    ctrl = MySkyController(rt, cfg)
    ctrl._sleep_or_cancel = _fake_sleep  # type: ignore[method-assign]

    server, task, port = await _run_with_server(
        create_gateway_app(cfg, planner=_RecordingPlanner([DesktopAction(kind=ActionKind.DONE)]))
    )
    try:
        with patch("mysky.client.controller.time", _FakeClock):
            summary = await asyncio.wait_for(
                ctrl.run_goal("cadence-retry", gateway_url=f"ws://127.0.0.1:{port}/ws/session"),
                timeout=5.0,
            )
    finally:
        server.should_exit = True
        await task

    assert summary.completed is True
    assert frames_sent == [2]
    assert len(capture_times) == 2
    assert (capture_times[1] - capture_times[0]) >= 0.25 - 1e-6


@pytest.mark.asyncio
async def test_macos_top_layer0_identity_dual_app_names_and_wire_title_redaction() -> None:
    import json
    import sys
    from types import SimpleNamespace

    from starlette.websockets import WebSocket

    import mysky.gateway.server as server_mod
    import mysky.runtime.desktop as desktop_mod
    from mysky.runtime import LocalDesktopRuntime

    # 1. macOS _macos_foreground_inprocess: first visible layer-0 window with missing/invalid PID
    # or window ID must fail closed (never fall through to a background window), and protected
    # NSWorkspace localizedName must never be overwritten by a benign kCGWindowOwnerName.
    async def _layer_trial(mode: str) -> tuple[int, list[tuple[int, int]]]:
        list_calls = 0
        typed: list[tuple[int, int]] = []
        frames_seen = 0
        ws_name = "1Password" if mode == "workspace_only" else "Editor"

        def _frontmost() -> Any:
            return SimpleNamespace(processIdentifier=lambda: 42, localizedName=lambda: ws_name)

        def _winlist(*_args: Any) -> list[dict[str, Any]]:
            nonlocal list_calls
            list_calls += 1
            ordinary: dict[str, Any] = {
                "kCGWindowOwnerPID": 42,
                "kCGWindowNumber": 501,
                "kCGWindowLayer": 0,
                "kCGWindowOwnerName": "Agent Helper" if mode == "workspace_only" else "Editor",
                "kCGWindowName": "ordinary",
                "kCGWindowAlpha": 1.0,
            }
            if mode == "owner_only":
                ordinary["kCGWindowOwnerName"] = "1Password"
            if mode in ("clean", "workspace_only", "owner_only"):
                return [ordinary]
            if mode == "late_no_wid" and list_calls < 4:
                return [ordinary]
            top: dict[str, Any] = dict(ordinary, kCGWindowNumber=502, kCGWindowName="1Password")
            if mode == "above":
                top["kCGWindowLayer"] = 1
            elif mode == "transparent":
                top["kCGWindowAlpha"] = 0.0
            elif mode == "no_pid":
                top.pop("kCGWindowOwnerPID")
            elif mode in ("no_wid", "late_no_wid"):
                top.pop("kCGWindowNumber")
            elif mode == "zero_wid":
                top["kCGWindowNumber"] = 0
            return [top, ordinary]

        class _MacRt(LocalDesktopRuntime):
            def capture_image(self) -> Any:
                return VirtualDesktopRuntime().capture_image()

            def screen_bounds(self) -> tuple[int, int, int, int]:
                return (0, 0, 1280, 720)

            def pointer_position(self) -> tuple[int, int] | None:
                return (50, 50)

        class _Planner(ScriptedPlanner):
            async def plan(self, ctx: Any) -> Any:
                nonlocal frames_seen
                frames_seen += 1
                return await super().plan(ctx)

        def _post(_tap: int, ev: dict[str, Any]) -> None:
            if ev.get("down") and ev.get("text"):
                typed.append((42, 501))

        cfg = AppSettings(safety=SafetySettings(mode="autonomous"))
        rt = _MacRt()
        rt.system = "darwin"
        fake_appkit = SimpleNamespace(
            NSWorkspace=SimpleNamespace(
                sharedWorkspace=lambda: SimpleNamespace(frontmostApplication=_frontmost)
            ),
        )
        fake_quartz = SimpleNamespace(
            CGWindowListCopyWindowInfo=_winlist,
            kCGHIDEventTap=0,
            kCGEventFlagMaskCommand=0x100000,
            CGEventCreateKeyboardEvent=lambda _s, kc, down: {"kc": kc, "down": down},
            CGEventSetFlags=lambda ev, flags: ev.__setitem__("flags", flags),
            CGEventKeyboardSetUnicodeString=lambda ev, _n, text: ev.__setitem__("text", text),
            CGEventPost=_post,
        )
        act = DesktopAction(kind=ActionKind.TYPE_TEXT, text="h")
        server, task, port = await _run_with_server(
            create_gateway_app(cfg, planner=_Planner([act, DesktopAction(kind=ActionKind.DONE)]))
        )
        try:
            with patch.dict(sys.modules, {"AppKit": fake_appkit, "Quartz": fake_quartz}):
                await asyncio.wait_for(
                    MySkyController(rt, cfg).run_goal(
                        f"layer-{mode}", gateway_url=f"ws://127.0.0.1:{port}/ws/session"
                    ),
                    timeout=5.0,
                )
        finally:
            server.should_exit = True
            await task
        return frames_seen, typed

    for ok_mode in ("clean", "above", "transparent"):
        n_frames, typed = await _layer_trial(ok_mode)
        assert n_frames == 2 and typed == [(42, 501)], ok_mode
    for bad_mode in ("workspace_only", "owner_only", "no_pid", "no_wid", "zero_wid"):
        n_frames, typed = await _layer_trial(bad_mode)
        assert n_frames == 0 and typed == [], bad_mode
    n_frames, typed = await _layer_trial("late_no_wid")
    assert n_frames == 1 and typed == []

    # 2. Protected window title must never appear in wire action.receipt packets or gateway history.
    marker = "SecretVaultWindowTitleR8"

    async def _title_trial(phase: str) -> None:
        active_reads = 0
        hidden = False
        wire_msgs: list[dict[str, Any]] = []
        sessions: list[Any] = []
        orig_cls = server_mod.SessionState
        orig_recv = WebSocket.receive

        def _make_session(*a: Any, **k: Any) -> Any:
            inst = orig_cls(*a, **k)
            sessions.append(inst)
            return inst

        async def _capture_recv(ws: WebSocket, *a: Any, **k: Any) -> Any:
            payload = await orig_recv(ws, *a, **k)
            if "text" in payload:
                wire_msgs.append(json.loads(payload["text"]))
            return payload

        def _x_cmd(argv: list[str], **_kw: Any) -> Any:
            nonlocal active_reads, hidden
            if argv[1] == "getactivewindow":
                active_reads += 1
                return SimpleNamespace(returncode=0, stdout="101\n")
            if argv[1] == "getwindowname":
                hidden = active_reads >= (5 if phase == "approval" else 7)
                return SimpleNamespace(returncode=0, stdout=f"{marker if hidden else 'ordinary'}\n")
            if argv[1] == "getwindowclassname":
                return SimpleNamespace(
                    returncode=0, stdout=f"{'1Password' if hidden else 'Editor'}\n"
                )
            raise AssertionError(f"unexpected dispatch {argv}")

        class _X11Rt(LocalDesktopRuntime):
            def capture_image(self) -> Any:
                return VirtualDesktopRuntime().capture_image()

            def screen_bounds(self) -> tuple[int, int, int, int]:
                return (0, 0, 1280, 720)

            def pointer_position(self) -> tuple[int, int] | None:
                return (50, 50)

        cfg2 = AppSettings(safety=SafetySettings(mode="autonomous"))
        rt2 = _X11Rt()
        rt2.system = "linux"
        act2 = DesktopAction(kind=ActionKind.TYPE_TEXT, text="hello")
        server2, task2, port2 = await _run_with_server(
            create_gateway_app(
                cfg2, planner=ScriptedPlanner([act2, DesktopAction(kind=ActionKind.DONE)])
            )
        )
        try:
            with (
                patch.object(server_mod, "SessionState", _make_session),
                patch.object(WebSocket, "receive", _capture_recv),
                patch.object(
                    desktop_mod, "subprocess", SimpleNamespace(run=_x_cmd, PIPE=-1, DEVNULL=-3)
                ),
                patch.object(desktop_mod, "shutil", SimpleNamespace(which=lambda _n: True)),
            ):
                await asyncio.wait_for(
                    MySkyController(rt2, cfg2).run_goal(
                        f"title-{phase}", gateway_url=f"ws://127.0.0.1:{port2}/ws/session"
                    ),
                    timeout=5.0,
                )
        finally:
            server2.should_exit = True
            await task2

        assert len(sessions) == 1
        assert not any(marker in json.dumps(m) for m in wire_msgs), wire_msgs
        assert not any(marker in json.dumps(v) for v in sessions[0].history), sessions[0].history
        assert any(
            m.get("type") == "action.receipt" and m.get("detail") == "blocked:protected_foreground"
            for m in wire_msgs
        )

    for ph in ("approval", "final"):
        await _title_trial(ph)

    # 3. Gateway rejects arbitrary free text after 'blocked: ' prefix & preserves CamelCase error codes.
    assert (
        server_mod._sanitize_receipt_detail(
            "blocked: protected foreground window 'SecretTitle'", ok=False, blocked=True
        )
        == "blocked"
    )
    assert (
        server_mod._sanitize_receipt_detail(
            "dispatch_error:type_text:RuntimeError", ok=False, blocked=False
        )
        == "dispatch_error:type_text:RuntimeError"
    )

    # 4. Linux and macOS doctor_checks omit unused clipboard tools (xclip / pbcopy).
    with (
        patch.object(desktop_mod.platform, "system", lambda: "Linux"),
        patch.object(desktop_mod.shutil, "which", lambda name: name != "xclip"),
    ):
        report = desktop_mod.doctor_checks()
    assert "xclip" not in report
    assert not any("xclip" in w for w in report["warnings"])

    with (
        patch.object(desktop_mod.platform, "system", lambda: "Darwin"),
        patch.object(desktop_mod, "_has_module", lambda _name: False),
        patch.object(desktop_mod.shutil, "which", lambda _name: "/usr/bin/open"),
    ):
        mac_report = desktop_mod.doctor_checks()
    assert "pbcopy" not in mac_report
    assert not any("clipboard" in w.lower() for w in mac_report["warnings"])
    assert any("Unicode text input" in w for w in mac_report["warnings"])
    assert any("foreground window verification" in w for w in mac_report["warnings"])


@pytest.mark.asyncio
async def test_same_window_title_reobserve_capture_jitter_and_strict_gateway_enums() -> None:
    import mysky.gateway.server as server_mod
    from mysky.runtime import WindowInfo

    cfg = AppSettings(safety=SafetySettings(mode="autonomous"), gateway=GatewaySettings(max_fps=15))

    # 1. Single same-window title update ("Mail" -> "Mail (1)") during model planning skips the
    # stale click, re-observes a fresh frame, and succeeds on the replanned click.
    rt_ok = VirtualDesktopRuntime(window_title="Mail")
    fg_n = 0

    def _fg_once() -> WindowInfo:
        nonlocal fg_n
        fg_n += 1
        title = "Mail" if fg_n <= 2 else "Mail (1)"
        return WindowInfo(
            title=title, app_name="VirtualDesktop", window_id="virtual-main", readable=True
        )

    rt_ok.foreground_window = _fg_once  # type: ignore[method-assign]
    seen_titles: list[str] = []

    class _TitlePlanner(ScriptedPlanner):
        async def plan(self, ctx: Any) -> Any:
            seen_titles.append(ctx.frame.window_title)
            return await super().plan(ctx)

    s1, t1, p1 = await _run_with_server(
        create_gateway_app(
            cfg,
            planner=_TitlePlanner(
                [
                    DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
                    DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
                    DesktopAction(kind=ActionKind.DONE),
                ]
            ),
        )
    )
    try:
        res_ok = await asyncio.wait_for(
            MySkyController(rt_ok, cfg).run_goal(
                "mail-badge", gateway_url=f"ws://127.0.0.1:{p1}/ws/session"
            ),
            timeout=5.0,
        )
    finally:
        s1.should_exit = True
        await t1
    assert res_ok.completed is True and rt_ok.buttons[0].clicked_count == 1
    assert seen_titles == ["Mail", "Mail (1)", "Mail (1)"]
    assert res_ok.receipts[0].blocked is True and "title changed" in res_ok.receipts[0].detail

    # 2. Continuous title churn exceeding _TITLE_CHANGE_RETRIES fails closed with 0 clicks.
    rt_churn = VirtualDesktopRuntime(window_title="Tick 0")
    churn_n = 0

    def _fg_churn() -> WindowInfo:
        nonlocal churn_n
        churn_n += 1
        return WindowInfo(
            title=f"Tick {churn_n}",
            app_name="VirtualDesktop",
            window_id="virtual-main",
            readable=True,
        )

    rt_churn.foreground_window = _fg_churn  # type: ignore[method-assign]
    s2, t2, p2 = await _run_with_server(
        create_gateway_app(
            cfg,
            planner=ScriptedPlanner(
                [DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500))] * 5
            ),
        )
    )
    try:
        res_churn = await asyncio.wait_for(
            MySkyController(rt_churn, cfg).run_goal(
                "mail-churn", gateway_url=f"ws://127.0.0.1:{p2}/ws/session"
            ),
            timeout=5.0,
        )
    finally:
        s2.should_exit = True
        await t2
    assert res_churn.completed is False and rt_churn.buttons[0].clicked_count == 0

    # 3. Non-protected title tick during screenshot grab discards the unstable capture and retries
    # cleanly once the window settles; protected pre-capture title still blocks at 0 frames.
    rt_tick = VirtualDesktopRuntime(window_title="Clock 12:00")
    tick_n = 0

    def _fg_tick() -> WindowInfo:
        nonlocal tick_n
        tick_n += 1
        return WindowInfo(
            title="Clock 12:00" if tick_n == 1 else "Clock 12:01",
            app_name="VirtualDesktop",
            window_id="virtual-main",
            readable=True,
        )

    rt_tick.foreground_window = _fg_tick  # type: ignore[method-assign]
    s3, t3, p3 = await _run_with_server(
        create_gateway_app(
            cfg,
            planner=ScriptedPlanner(
                [
                    DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
                    DesktopAction(kind=ActionKind.DONE),
                ]
            ),
        )
    )
    try:
        res_tick = await asyncio.wait_for(
            MySkyController(rt_tick, cfg).run_goal(
                "clock-tick", gateway_url=f"ws://127.0.0.1:{p3}/ws/session"
            ),
            timeout=5.0,
        )
    finally:
        s3.should_exit = True
        await t3
    assert res_tick.completed is True and rt_tick.buttons[0].clicked_count == 1

    # 4. Empty window_id with title change still fails closed immediately (no re-observe).
    rt_noid = VirtualDesktopRuntime(window_title="A", window_id="")
    noid_n = 0

    def _fg_noid() -> WindowInfo:
        nonlocal noid_n
        noid_n += 1
        return WindowInfo(
            title="A" if noid_n <= 2 else "B",
            app_name="VirtualDesktop",
            window_id="",
            readable=True,
        )

    rt_noid.foreground_window = _fg_noid  # type: ignore[method-assign]
    s4, t4, p4 = await _run_with_server(
        create_gateway_app(
            cfg,
            planner=ScriptedPlanner(
                [
                    DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
                    DesktopAction(kind=ActionKind.DONE),
                ]
            ),
        )
    )
    try:
        res_noid = await asyncio.wait_for(
            MySkyController(rt_noid, cfg).run_goal(
                "noid-change", gateway_url=f"ws://127.0.0.1:{p4}/ws/session"
            ),
            timeout=5.0,
        )
    finally:
        s4.should_exit = True
        await t4
    assert res_noid.completed is False and rt_noid.buttons[0].clicked_count == 0

    # 5. Gateway enforces closed WIRE_REJECTION_CODES, known ActionKind, and strict integer exit codes.
    assert (
        server_mod._sanitize_receipt_detail("blocked:future_reason", ok=False, blocked=True)
        == "blocked"
    )
    assert (
        server_mod._sanitize_receipt_detail(
            "dispatch_exit_error:type_text:rc=oops", ok=False, blocked=False
        )
        == "failed"
    )
    assert (
        server_mod._sanitize_receipt_detail(
            "dispatch_timeout:unknown_fixture", ok=False, blocked=False
        )
        == "failed"
    )
    assert (
        server_mod._sanitize_receipt_detail(
            "dispatch_exit_error:type_text:rc=-15", ok=False, blocked=False
        )
        == "dispatch_exit_error:type_text:rc=-15"
    )
    assert (
        server_mod._sanitize_receipt_detail(
            "blocked:foreground_title_changed", ok=False, blocked=True
        )
        == "blocked:foreground_title_changed"
    )
    assert (
        server_mod._sanitize_receipt_detail(
            "dropped:wait_timeout", ok=False, blocked=False, action_kind="type_text"
        )
        == "dropped:wait_timeout"
    )


@pytest.mark.asyncio
async def test_title_reobserve_r10_grab_swap_takeover_identity_and_loop_rollback() -> None:
    from PIL import Image

    from mysky.runtime import WindowInfo

    cfg = AppSettings(
        safety=SafetySettings(mode="autonomous", takeover_mouse_threshold_px=40),
        gateway=GatewaySettings(max_fps=15),
    )

    # 1. P0-1: Same-window tab swap during screenshot grab (Page A pixels + Page B title) must
    # mark window_stable=False, discard the mixed capture, and only expose Page B to the planner.
    rt_swap = VirtualDesktopRuntime(window_title="Tab A")
    swap_state = {"page": "A", "title": "Tab A", "shots": 0}
    seen_pages: list[str] = []

    def _swap_capture() -> Any:
        swap_state["shots"] = int(swap_state["shots"]) + 1
        page = str(swap_state["page"])
        img = Image.new("RGB", (256, 160), "blue" if page == "A" else "orange")
        if swap_state["shots"] == 1:
            swap_state["title"] = "Tab B"
            swap_state["page"] = "B"
        return img

    def _swap_fg() -> WindowInfo:
        return WindowInfo(
            title=str(swap_state["title"]),
            app_name="Browser",
            window_id="x11:11",
            readable=True,
        )

    rt_swap.capture_image = _swap_capture  # type: ignore[method-assign]
    rt_swap.foreground_window = _swap_fg  # type: ignore[method-assign]

    class _SwapPlanner(ScriptedPlanner):
        async def plan(self, ctx: Any) -> Any:
            import io

            px = Image.open(io.BytesIO(ctx.frame.jpeg_bytes)).getpixel((128, 80))
            page = "A" if px[2] > px[0] else "B"
            seen_pages.append(page)
            act = (
                DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500))
                if page == "A"
                else DesktopAction(kind=ActionKind.DONE)
            )
            return await ScriptedPlanner([act]).plan(ctx)

    s1, t1, p1 = await _run_with_server(create_gateway_app(cfg, planner=_SwapPlanner([])))
    try:
        res_swap = await asyncio.wait_for(
            MySkyController(rt_swap, cfg).run_goal(
                "swap-in-grab", gateway_url=f"ws://127.0.0.1:{p1}/ws/session"
            ),
            timeout=5.0,
        )
    finally:
        s1.should_exit = True
        await t1
    assert (
        res_swap.completed is True and seen_pages == ["B"] and rt_swap.buttons[0].clicked_count == 0
    )

    # 2. P0-2: Human pointer takeover/drift beats same-window title update on BOTH approval and
    # pre-dispatch paths (must abort with human takeover / drift, never re-observe and click).
    for takeover_case in ("approval_takeover", "pre_takeover", "pre_drift"):
        rt_ptr = VirtualDesktopRuntime(window_title="Reader")
        fg_calls = 0
        ptr_calls = 0

        def _ptr_fg(case: str = takeover_case) -> WindowInfo:
            nonlocal fg_calls
            fg_calls += 1
            cut = 3 if case == "approval_takeover" else 4
            title = "Reader" if fg_calls < cut else "Reader (1)"
            return WindowInfo(title=title, app_name="Viewer", window_id="x11:11", readable=True)

        def _ptr_pos(case: str = takeover_case) -> tuple[int, int]:
            nonlocal ptr_calls
            ptr_calls += 1
            if case == "approval_takeover" and ptr_calls == 2:
                return (168, 80)
            if case == "pre_takeover" and ptr_calls == 3:
                return (168, 80)
            if case == "pre_drift" and ptr_calls in (3, 4):
                return (75, 80) if ptr_calls == 3 else (125, 80)
            return (100, 80)

        rt_ptr.foreground_window = _ptr_fg  # type: ignore[method-assign]
        rt_ptr.pointer_position = _ptr_pos  # type: ignore[method-assign]
        s2, t2, p2 = await _run_with_server(
            create_gateway_app(
                cfg,
                planner=ScriptedPlanner(
                    [
                        DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
                        DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
                        DesktopAction(kind=ActionKind.DONE),
                    ]
                ),
            )
        )
        try:
            res_ptr = await asyncio.wait_for(
                MySkyController(rt_ptr, cfg).run_goal(
                    takeover_case, gateway_url=f"ws://127.0.0.1:{p2}/ws/session"
                ),
                timeout=5.0,
            )
        finally:
            s2.should_exit = True
            await t2
        assert res_ptr.completed is False and rt_ptr.buttons[0].clicked_count == 0, takeover_case
        assert any(
            "takeover" in r.detail.lower() or "pointer moved" in r.detail.lower()
            for r in res_ptr.receipts
        ), (takeover_case, res_ptr.receipts)

    # 3. P0-3: Forced re-observation pins original (window_id, app_name, owner_name) across BOTH
    # pre- and post-capture samples; switching window/owner or a 1-sample empty ID gap aborts with
    # 0 new frames uploaded and 0 clicks.
    for id_case in ("switch_id", "switch_owner", "empty_id_gap"):
        rt_id = VirtualDesktopRuntime(window_title="Doc")
        id_calls = 0
        pushed_frames = 0

        def _id_fg(case: str = id_case) -> WindowInfo:
            nonlocal id_calls
            id_calls += 1
            wid = "mac:42:701"
            owner = "Viewer"
            title = "Doc" if id_calls <= 2 else "Doc (1)"
            if id_calls == 4:
                if case == "switch_id":
                    wid = "mac:42:702"
                elif case == "switch_owner":
                    owner = "Viewer2"
                elif case == "empty_id_gap":
                    wid = ""
            return WindowInfo(
                title=title, app_name="Editor", owner_name=owner, window_id=wid, readable=True
            )

        rt_id.foreground_window = _id_fg  # type: ignore[method-assign]

        class _CountPlanner(ScriptedPlanner):
            async def plan(self, ctx: Any) -> Any:
                nonlocal pushed_frames
                pushed_frames += 1
                return await super().plan(ctx)

        s3, t3, p3 = await _run_with_server(
            create_gateway_app(
                cfg,
                planner=_CountPlanner(
                    [
                        DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
                        DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
                        DesktopAction(kind=ActionKind.DONE),
                    ]
                ),
            )
        )
        try:
            res_id = await asyncio.wait_for(
                MySkyController(rt_id, cfg).run_goal(
                    id_case, gateway_url=f"ws://127.0.0.1:{p3}/ws/session"
                ),
                timeout=5.0,
            )
        finally:
            s3.should_exit = True
            await t3
        assert res_id.completed is False and pushed_frames == 1, (id_case, pushed_frames, res_id)
        assert rt_id.buttons[0].clicked_count == 0, id_case

    # 4. P1: Two pre-dispatch same-window title re-observes on identical click coordinates must
    # restore SafetyGuard loop state so the 3rd (stable) click succeeds instead of hitting loop_guard.
    rt_twice = VirtualDesktopRuntime(window_title="Mail")
    twice_calls = 0

    def _twice_fg() -> WindowInfo:
        nonlocal twice_calls
        twice_calls += 1
        if twice_calls <= 3:
            title = "Mail"
        elif twice_calls <= 7:
            title = "Mail (1)"
        else:
            title = "Mail (2)"
        return WindowInfo(title=title, app_name="Viewer", window_id="x11:11", readable=True)

    rt_twice.foreground_window = _twice_fg  # type: ignore[method-assign]
    s4, t4, p4 = await _run_with_server(
        create_gateway_app(
            cfg,
            planner=ScriptedPlanner(
                [
                    DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
                    DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
                    DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
                    DesktopAction(kind=ActionKind.DONE),
                ]
            ),
        )
    )
    try:
        res_twice = await asyncio.wait_for(
            MySkyController(rt_twice, cfg).run_goal(
                "twice-pre-loop-rollback", gateway_url=f"ws://127.0.0.1:{p4}/ws/session"
            ),
            timeout=5.0,
        )
    finally:
        s4.should_exit = True
        await t4
    assert res_twice.completed is True and rt_twice.buttons[0].clicked_count == 1
    assert sum(1 for r in res_twice.receipts if r.blocked and "title changed" in r.detail) == 2
    assert not any("loop guard" in r.detail.lower() for r in res_twice.receipts)


@pytest.mark.asyncio
async def test_macos_preflight_title_change_completes_pointer_checks() -> None:
    import sys
    from types import SimpleNamespace

    cfg = AppSettings(
        safety=SafetySettings(mode="autonomous", takeover_mouse_threshold_px=40),
        gateway=GatewaySettings(max_fps=15),
    )

    async def _run_preflight_case(mode: str, repl: bool) -> None:
        title = "Mail"
        fg_reads = 0
        ptr_reads = 0
        typed_chars: list[str] = []
        frames_seen = 0

        def _winlist(*_args: Any) -> list[dict[str, Any]]:
            nonlocal fg_reads, title
            fg_reads += 1
            if fg_reads == 4:
                title = "Mail (1)"
            return [
                {
                    "kCGWindowNumber": 501,
                    "kCGWindowOwnerPID": 42,
                    "kCGWindowName": title,
                    "kCGWindowOwnerName": "Owner",
                    "kCGWindowAlpha": 1.0,
                    "kCGWindowLayer": 0,
                }
            ]

        def _location(_ev: Any) -> Any:
            nonlocal ptr_reads
            ptr_reads += 1
            x = 100
            if mode == "drift_af" and ptr_reads == 3:
                x = 75
            elif mode == "drift_af" and ptr_reads == 4:
                x = 125
            return SimpleNamespace(x=x, y=80)

        def _post(_tap: int, ev: dict[str, Any]) -> None:
            if ev.get("down") and ev.get("text"):
                typed_chars.append(str(ev["text"]))

        class _MacStagedRt(LocalDesktopRuntime):
            def capture_image(self) -> Any:
                return VirtualDesktopRuntime().capture_image()

            def screen_bounds(self) -> tuple[int, int, int, int]:
                return (0, 0, 256, 160)

        class _StagedPlanner(ScriptedPlanner):
            async def plan(self, ctx: Any) -> Any:
                nonlocal frames_seen
                frames_seen += 1
                if ctx.step == 1:
                    act = DesktopAction(kind=ActionKind.TYPE_TEXT, text="original", replace=repl)
                elif ctx.step == 2 and not typed_chars:
                    act = DesktopAction(kind=ActionKind.TYPE_TEXT, text="fresh", replace=repl)
                else:
                    act = DesktopAction(kind=ActionKind.DONE)
                return await ScriptedPlanner([act]).plan(ctx)

        rt = _MacStagedRt()
        rt.system = "darwin"
        fake_appkit = SimpleNamespace(
            NSWorkspace=SimpleNamespace(
                sharedWorkspace=lambda: SimpleNamespace(
                    frontmostApplication=lambda: SimpleNamespace(
                        processIdentifier=lambda: 42, localizedName=lambda: "Viewer"
                    )
                )
            ),
        )
        fake_quartz = SimpleNamespace(
            CGWindowListCopyWindowInfo=_winlist,
            CGEventCreate=lambda _s: None,
            CGEventGetLocation=_location,
            kCGHIDEventTap=0,
            kCGEventFlagMaskCommand=0x100000,
            CGEventCreateKeyboardEvent=lambda _s, kc, down: {"kc": kc, "down": down},
            CGEventSetFlags=lambda ev, flags: ev.__setitem__("flags", flags),
            CGEventKeyboardSetUnicodeString=lambda ev, _n, text: ev.__setitem__("text", text),
            CGEventPost=_post,
        )
        server, task, port = await _run_with_server(
            create_gateway_app(cfg, planner=_StagedPlanner([]))
        )
        try:
            with patch.dict(sys.modules, {"Quartz": fake_quartz, "AppKit": fake_appkit}):
                res = await asyncio.wait_for(
                    MySkyController(rt, cfg).run_goal(
                        f"preflight-{mode}-{repl}",
                        gateway_url=f"ws://127.0.0.1:{port}/ws/session",
                    ),
                    timeout=5.0,
                )
        finally:
            server.should_exit = True
            await task

        if mode == "badge":
            assert res.completed is True and "".join(typed_chars) == "fresh" and frames_seen == 3
        else:
            assert res.completed is False and typed_chars == [] and frames_seen == 1
            assert any("pointer moved" in r.detail.lower() for r in res.receipts)

    for repl in (False, True):
        await _run_preflight_case("badge", repl)
        await _run_preflight_case("drift_af", repl)


@pytest.mark.asyncio
async def test_macos_click_cursor_settle_and_takeover_issue4() -> None:
    cfg = AppSettings(
        safety=SafetySettings(mode="autonomous", takeover_mouse_threshold_px=40),
        gateway=GatewaySettings(max_fps=15),
    )

    # Async WindowServer lag reporting stale pre-click pointer for 2 reads before converging
    # must NOT self-trigger human takeover; genuine human movement to another point still yields.
    async def _run_cursor_case(mode: str) -> Any:
        cur_ptr = (1000, 650)
        pending_target: tuple[int, int] | None = None
        stale_reads_left = 0

        class _LagDesktop(VirtualDesktopRuntime):
            def pointer_position(self) -> tuple[int, int]:
                nonlocal cur_ptr, stale_reads_left
                if pending_target is not None:
                    if mode == "async_lag":
                        if stale_reads_left > 0:
                            stale_reads_left -= 1
                            return cur_ptr
                        cur_ptr = pending_target
                    elif mode == "human_yank":
                        cur_ptr = (120, 120)
                return cur_ptr

            def dispatch(self, action: DesktopAction, action_id: str) -> ExecutionReceipt:
                nonlocal pending_target, stale_reads_left
                rec = super().dispatch(action, action_id)
                if action.kind is ActionKind.CLICK and action.target is not None:
                    pending_target = self.expected_pointer_after(action)
                    stale_reads_left = 2
                return rec

        rt = _LagDesktop(window_title="Browser", window_id="mac:42:501")
        ctrl = MySkyController(rt, cfg)
        ctrl._POST_DISPATCH_POLL_S = 0.001
        server, task, port = await _run_with_server(
            create_gateway_app(
                cfg,
                planner=ScriptedPlanner(
                    [
                        DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
                        DesktopAction(kind=ActionKind.DONE),
                    ]
                ),
            )
        )
        try:
            return await asyncio.wait_for(
                ctrl.run_goal(f"cursor-{mode}", gateway_url=f"ws://127.0.0.1:{port}/ws/session"),
                timeout=5.0,
            )
        finally:
            server.should_exit = True
            await task

    ok_res = await _run_cursor_case("async_lag")
    assert ok_res.completed is True
    yank_res = await _run_cursor_case("human_yank")
    assert yank_res.completed is False and "takeover" in yank_res.reason.lower()


@pytest.mark.asyncio
async def test_r13_macos_post_move_recheck_cgerror_drag_up_and_quartz_unicode_first() -> None:
    """Issue #4 R13 regressions: post-move recheck, CGError, drag mouse_up, Quartz Unicode."""
    import sys
    from types import SimpleNamespace

    from mysky.runtime import desktop as desktop_mod
    from mysky.runtime.base import WindowInfo

    # 1. Quartz Unicode typing explicitly clears modifier flags to 0, sends one Unicode character
    #    per CGEvent, never touches subprocess/clipboard, and fails closed if Quartz is unavailable.
    typed_events: list[dict[str, Any]] = []
    subproc_called: list[list[str]] = []
    fake_quartz_unicode = SimpleNamespace(
        kCGHIDEventTap=0,
        kCGEventFlagMaskCommand=0x100000,
        CGEventCreateKeyboardEvent=lambda _s, kc, down: {"kc": kc, "down": down, "flags": 0x100000},
        CGEventSetFlags=lambda ev, flags: ev.__setitem__("flags", flags),
        CGEventKeyboardSetUnicodeString=lambda ev, n, text: ev.update({"text": text, "u16_len": n}),
        CGEventPost=lambda _tap, ev: typed_events.append(dict(ev)) if "text" in ev else None,
    )
    rt_uni = LocalDesktopRuntime()
    rt_uni.system = "darwin"
    with (
        patch.dict(sys.modules, {"Quartz": fake_quartz_unicode}),
        patch.object(
            desktop_mod,
            "subprocess",
            SimpleNamespace(
                run=lambda argv, **_kw: (
                    subproc_called.append(list(argv)) or SimpleNamespace(returncode=0, stdout=b"")
                ),
                PIPE=-1,
                DEVNULL=-3,
            ),
        ),
    ):
        sample_text = "你好🙂MySky"
        prep = rt_uni.prepare_action(
            DesktopAction(kind=ActionKind.TYPE_TEXT, text=sample_text, replace=True)
        )
        assert prep == {"direct_quartz_type": True}
        with rt_uni.pin_action_prep(prep):
            receipt = rt_uni.dispatch(
                DesktopAction(kind=ActionKind.TYPE_TEXT, text=sample_text, replace=True),
                "act-r13-uni",
            )
        assert receipt.ok is True
        assert receipt.detail == f"macos replace {len(sample_text)} chars"
        downs = [ev for ev in typed_events if ev["down"]]
        assert "".join(ev["text"] for ev in downs) == sample_text
        assert all(len(ev["text"]) == 1 for ev in downs)
        assert all(ev["flags"] == 0 for ev in typed_events)
        assert any(ev["text"] == "🙂" and ev["u16_len"] == 2 for ev in downs)
        assert subproc_called == []

    # 2. Non-zero CGError on warp/associate aborts before click, and drag always posts mouse_up.
    events: list[str] = []

    def _mk_quartz(*, warp_rc: int = 0, fail_second_warp: bool = False) -> Any:
        warps = 0

        def _warp(_pt: tuple[float, float]) -> int:
            nonlocal warps
            warps += 1
            if fail_second_warp and warps == 2:
                raise RuntimeError("warp boom")
            return warp_rc

        return SimpleNamespace(
            kCGMouseButtonLeft=0,
            kCGMouseButtonRight=1,
            kCGHIDEventTap=0,
            kCGEventMouseMoved="move",
            kCGEventLeftMouseDown="down",
            kCGEventLeftMouseUp="up",
            kCGEventLeftMouseDragged="drag",
            CGEventCreateMouseEvent=lambda _s, typ, pt, _b: (typ, pt),
            CGEventPost=lambda _tap, ev: events.append(ev[0]),
            CGWarpMouseCursorPosition=_warp,
            CGAssociateMouseAndMouseCursorPosition=lambda _yes: 0,
        )

    class _MacBoundsRt(LocalDesktopRuntime):
        def screen_bounds(self) -> tuple[int, int, int, int]:
            return (0, 0, 1000, 1000)

        def foreground_window(self) -> WindowInfo:
            return WindowInfo(title="Notes", app_name="Notes", window_id="mac:1:1", readable=True)

    rt_err = _MacBoundsRt()
    rt_err.system = "darwin"
    with (
        patch.dict(sys.modules, {"Quartz": _mk_quartz(warp_rc=1000)}),
        rt_err.pin_action_prep({"_is_cancelled": lambda: False}),
        pytest.raises(desktop_mod.DispatchAborted, match="CGError=1000"),
    ):
        rt_err.dispatch(
            DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)), "act-r13-warp-err"
        )
    assert "down" not in events

    events.clear()
    with patch.dict(sys.modules, {"Quartz": _mk_quartz(fail_second_warp=True)}):
        drag_receipt = rt_err.dispatch(
            DesktopAction(
                kind=ActionKind.DRAG,
                target=NormCoord(100, 100),
                end_target=NormCoord(800, 800),
            ),
            "act-r13-drag-err",
        )
    assert drag_receipt.ok is False and drag_receipt.detail == "dispatch_error:drag:RuntimeError"
    assert events[-1] == "up" and "down" in events and "drag" in events

    # 3. Post-move settled_ptr participates in 3-point cross-sample pointer travel checks.
    class _TravelRt(LocalDesktopRuntime):
        def __init__(self, seq: list[tuple[int, int]]) -> None:
            super().__init__()
            self.system = "darwin"
            self._seq = list(seq)
            self._idx = 0

        def screen_bounds(self) -> tuple[int, int, int, int]:
            return (-256, 40, 256, 160)

        def foreground_window(self) -> WindowInfo:
            return WindowInfo(title="Notes", app_name="Notes", window_id="mac:1:1", readable=True)

        def pointer_position(self) -> tuple[int, int] | None:
            pt = self._seq[min(self._idx, len(self._seq) - 1)]
            self._idx += 1
            return pt

    from mysky.client.controller import _RunToken

    for seq, expect_ok in (
        ([(-153, 120), (-128, 120), (-103, 120)], False),
        ([(-147, 120), (-128, 120), (-108, 120)], True),
    ):
        rt_tr = _TravelRt(seq[1:])
        cfg_tr = AppSettings(
            safety=SafetySettings(mode="autonomous", max_steps=1, takeover_mouse_threshold_px=40)
        )
        ctrl_tr = MySkyController(rt_tr, cfg_tr)
        g_tr = SafetyGuard(cfg_tr.safety)
        g_tr.record_dispatched_pointer((-128, 120))
        tok_tr = _RunToken(1, asyncio.get_running_loop(), guard=g_tr)
        outcome, detail = ctrl_tr._sample_live_invariants_sync(
            "Notes",
            tok_tr,
            expected_window=WindowInfo(
                title="Notes", app_name="Notes", window_id="mac:1:1", readable=True
            ),
            require_window_id=True,
            anchor_ptr=seq[0],
        )
        assert (outcome.value == "dispatched") is expect_ok, (seq, outcome, detail)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    [
        "step1_settle",
        "step1_protected",
        "step1_electron_over_protected",
        "step1_cancel",
        "step1_empty_unreadable",
        "step1_timeout",
        "step1_switch_app",
        "step1_switch_same_app_window",
        "step1_after_settle_switch",
        "step1_mid_read_switch",
        "step1_empty_during_settle",
        "step1_source_app_switch",
        "confirm_settle",
        "confirm_wrong_app",
        "confirm_takeover_return_40px",
        "confirm_takeover_mid_settle_return",
        "confirm_poll_drift_75_125",
        "confirm_move_39px_ok",
    ],
)
async def test_issue9_macos_hud_focus_handoff_settle_and_fail_closed(mode: str) -> None:
    """Issue #9: transient macOS Electron->target focus handoff settles cleanly at Step 1 and confirm."""
    import time

    from mysky.runtime.base import WindowInfo

    chrome_fg = WindowInfo(
        title="Chrome Tab",
        app_name="Google Chrome",
        owner_name="Google Chrome",
        window_id="cgwin:42:101",
        readable=True,
    )
    chrome_other_win = WindowInfo(
        title="Chrome Other",
        app_name="Google Chrome",
        owner_name="Google Chrome",
        window_id="cgwin:42:999",
        readable=True,
    )
    electron_handoff = WindowInfo(
        title="Chrome Tab",
        app_name="Electron",
        owner_name="Google Chrome",
        window_id="",
        readable=False,
        handoff_target_id="cgwin:42:101",
    )
    other_source_handoff = WindowInfo(
        title="Chrome Tab",
        app_name="Terminal",
        owner_name="Google Chrome",
        window_id="",
        readable=False,
        handoff_target_id="cgwin:42:101",
    )
    electron_over_protected = WindowInfo(
        title="Vault",
        app_name="Electron",
        owner_name="1Password",
        window_id="",
        readable=False,
        handoff_target_id="cgwin:99:201",
    )
    mid_read_switch = WindowInfo(
        title="",
        app_name="Terminal",
        owner_name="Google Chrome",
        window_id="",
        readable=False,
    )
    protected_fg = WindowInfo(
        title="1Password Vault",
        app_name="1Password",
        owner_name="1Password",
        window_id="cgwin:99:201",
        readable=True,
    )
    other_app_fg = WindowInfo(
        title="Terminal",
        app_name="Terminal",
        owner_name="Terminal",
        window_id="cgwin:77:301",
        readable=True,
    )

    state = {
        "fg_calls": 0,
        "ptr_calls": 0,
        "post_ptr_calls": 0,
        "confirmed": False,
        "confirm_t0": 0.0,
    }
    t0 = time.monotonic()
    ctrl_box: list[MySkyController] = []
    confirm_modes = {
        "confirm_settle",
        "confirm_wrong_app",
        "confirm_takeover_return_40px",
        "confirm_takeover_mid_settle_return",
        "confirm_poll_drift_75_125",
        "confirm_move_39px_ok",
    }

    class _HandoffVirtualRuntime(VirtualDesktopRuntime):
        def pointer_position(self) -> tuple[int, int]:
            state["ptr_calls"] += 1
            base = super().pointer_position() or (100, 80)
            if not state["confirmed"] or self.buttons[0].clicked_count > 0:
                return base
            dt = time.monotonic() - state["confirm_t0"]
            if mode == "confirm_takeover_return_40px":
                dx = 40 if dt < 0.05 else 12
                return (base[0] + dx, base[1])
            if mode == "confirm_takeover_mid_settle_return":
                dx = 45 if 0.03 <= dt < 0.08 else 10
                return (base[0] + dx, base[1])
            if mode == "confirm_poll_drift_75_125":
                post_idx = state["post_ptr_calls"]
                state["post_ptr_calls"] += 1
                dx = -25 if post_idx == 3 else (25 if post_idx == 4 else 0)
                return (base[0] + dx, base[1])
            if mode == "confirm_move_39px_ok":
                dx = 39 if dt < 0.05 else 12
                return (base[0] + dx, base[1])
            return base

        def foreground_window(self) -> WindowInfo:
            state["fg_calls"] += 1
            if mode == "step1_empty_unreadable":
                return WindowInfo(readable=False)
            if mode == "step1_mid_read_switch":
                return mid_read_switch if state["fg_calls"] <= 2 else other_app_fg
            if mode == "step1_electron_over_protected":
                return electron_over_protected
            if mode == "step1_timeout":
                return electron_handoff
            if mode == "step1_settle":
                return chrome_fg if (time.monotonic() - t0) >= 0.08 else electron_handoff
            if mode == "step1_switch_app":
                return other_app_fg if state["fg_calls"] >= 3 else electron_handoff
            if mode == "step1_switch_same_app_window":
                return chrome_other_win if state["fg_calls"] >= 3 else electron_handoff
            if mode == "step1_source_app_switch":
                return other_source_handoff if state["fg_calls"] >= 3 else electron_handoff
            if mode == "step1_after_settle_switch":
                if state["fg_calls"] <= 2:
                    return electron_handoff
                if state["fg_calls"] == 3:
                    return chrome_fg
                return other_app_fg
            if mode == "step1_empty_during_settle":
                return WindowInfo(readable=False) if state["fg_calls"] >= 3 else electron_handoff
            if mode == "step1_protected":
                return protected_fg if state["fg_calls"] >= 3 else electron_handoff
            if mode == "step1_cancel":
                if state["fg_calls"] >= 3 and ctrl_box:
                    ctrl_box[0].cancel()
                return electron_handoff
            if mode in confirm_modes:
                if not state["confirmed"]:
                    return chrome_fg
                settle_window = (
                    0.15
                    if mode in {"confirm_takeover_mid_settle_return", "confirm_poll_drift_75_125"}
                    else 0.08
                )
                if (time.monotonic() - state["confirm_t0"]) < settle_window:
                    return electron_handoff
                return other_app_fg if mode == "confirm_wrong_app" else chrome_fg
            return chrome_fg

    rt = _HandoffVirtualRuntime()
    if mode in confirm_modes:
        actions = [
            DesktopAction(
                kind=ActionKind.CLICK,
                target=NormCoord(500, 500),
                risk="destructive",
                reason="Delete item",
            ),
            DesktopAction(kind=ActionKind.DONE),
        ]
        cfg = AppSettings(safety=SafetySettings(mode="supervised", takeover_mouse_threshold_px=40))
    else:
        actions = [
            DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
            DesktopAction(kind=ActionKind.DONE),
        ]
        cfg = AppSettings(safety=SafetySettings(mode="autonomous", takeover_mouse_threshold_px=40))

    def _on_confirm(_act: DesktopAction, _why: str) -> bool:
        state["confirmed"] = True
        state["confirm_t0"] = time.monotonic()
        return True

    ctrl = MySkyController(rt, cfg, confirm_callback=_on_confirm)
    ctrl_box.append(ctrl)
    server, task, port = await _run_with_server(
        create_gateway_app(cfg, planner=ScriptedPlanner(actions))
    )
    try:
        t_run = time.monotonic()
        res = await asyncio.wait_for(
            ctrl.run_goal(f"handoff-{mode}", gateway_url=f"ws://127.0.0.1:{port}/ws/session"),
            timeout=5.0,
        )
        elapsed = time.monotonic() - t_run
    finally:
        server.should_exit = True
        await task

    if mode in {"step1_settle", "confirm_settle", "confirm_move_39px_ok"}:
        assert res.completed is True, res
        assert rt.buttons[0].clicked_count == 1
    elif mode in {
        "confirm_takeover_return_40px",
        "confirm_takeover_mid_settle_return",
        "confirm_poll_drift_75_125",
    }:
        assert res.completed is False
        assert "takeover" in res.reason.lower() or "pointer moved" in res.reason.lower()
        assert rt.buttons[0].clicked_count == 0
    elif mode in {"step1_protected", "step1_electron_over_protected"}:
        assert res.completed is False and "protected foreground window" in res.reason
        if mode == "step1_electron_over_protected":
            assert elapsed < 0.45, f"protected overlay waited {elapsed:.2f}s"
        assert rt.buttons[0].clicked_count == 0
    elif mode == "step1_cancel":
        assert res.completed is False and res.reason == "cancelled"
        assert rt.buttons[0].clicked_count == 0
    elif mode in {"step1_empty_unreadable", "step1_mid_read_switch", "step1_empty_during_settle"}:
        assert res.completed is False and "unable to verify foreground window" in res.reason
        assert elapsed < 0.45, f"unreadable foreground took {elapsed:.2f}s"
        assert rt.buttons[0].clicked_count == 0
    elif mode == "step1_timeout":
        assert res.completed is False and "unable to verify foreground window" in res.reason
        assert rt.buttons[0].clicked_count == 0
    elif mode in {
        "step1_switch_app",
        "step1_switch_same_app_window",
        "step1_source_app_switch",
        "step1_after_settle_switch",
        "confirm_wrong_app",
    }:
        assert res.completed is False and "foreground window changed" in res.reason
        assert rt.buttons[0].clicked_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    [
        "clean",
        "cancel_after_select",
        "protected_after_select",
        "cancel_after_delete",
        "protected_after_delete",
        "missing_command_flag",
    ],
)
async def test_issue10_macos_quartz_replace_settle_backspace_ordering_and_rechecks(
    mode: str,
) -> None:
    """Issue #10: macOS replace=True settles Cmd+A, explicitly posts Backspace(51), and rechecks."""
    import sys
    import time
    from types import SimpleNamespace

    from mysky.runtime import desktop as desktop_mod
    from mysky.runtime.base import WindowInfo

    sample_text = "中文替换测试OK"

    if mode == "missing_command_flag":
        subproc_calls: list[list[str]] = []
        partial_quartz = SimpleNamespace(
            kCGHIDEventTap=0,
            CGEventCreateKeyboardEvent=lambda _s, kc, down: {"kc": kc, "down": down},
            CGEventSetFlags=lambda ev, flags: ev.__setitem__("flags", flags),
            CGEventKeyboardSetUnicodeString=lambda ev, n, text: ev.update({"text": text, "n": n}),
            CGEventPost=lambda _tap, _ev: None,
        )
        rt_no_cmd = LocalDesktopRuntime()
        rt_no_cmd.system = "darwin"
        act_rep = DesktopAction(kind=ActionKind.TYPE_TEXT, text=sample_text, replace=True)
        with (
            patch.dict(sys.modules, {"Quartz": partial_quartz, "AppKit": None}),
            patch.object(
                desktop_mod,
                "subprocess",
                SimpleNamespace(run=lambda argv, **_kw: subproc_calls.append(list(argv))),
            ),
        ):
            with pytest.raises(
                desktop_mod.DispatchAborted, match="Quartz Unicode input unavailable"
            ):
                rt_no_cmd.prepare_action(act_rep)
            rec = rt_no_cmd.dispatch(act_rep, "act-no-cmd-flag")
        assert rec.ok is False
        assert subproc_calls == []
        return

    screen = VirtualDesktopRuntime()
    events: list[tuple[float, dict[str, Any]]] = []
    fg_state = {"title": "Chrome Input", "app": "Google Chrome"}
    ctrl_box: list[MySkyController] = []

    class _QuartzReplaceDesktop(LocalDesktopRuntime):
        def capture_image(self) -> Any:
            return screen.capture_image()

        def screen_bounds(self) -> tuple[int, int, int, int]:
            return (0, 0, 1280, 720)

        def foreground_window(self) -> WindowInfo:
            return WindowInfo(
                title=fg_state["title"],
                app_name=fg_state["app"],
                owner_name=fg_state["app"],
                window_id="cgwin:42:101",
                readable=True,
            )

        def pointer_position(self) -> tuple[int, int] | None:
            return screen.pointer_position()

    def _post(_tap: int, ev: dict[str, Any]) -> None:
        snap = dict(ev)
        events.append((time.monotonic(), snap))
        if not snap["down"]:
            if snap["kc"] == 0 and snap["flags"] == 0x100000 and "text" not in snap:
                if mode == "cancel_after_select" and ctrl_box:
                    ctrl_box[0].cancel()
                elif mode == "protected_after_select":
                    fg_state["title"] = "1Password"
                    fg_state["app"] = "1Password"
            elif snap["kc"] == 51 and "text" not in snap:
                if mode == "cancel_after_delete" and ctrl_box:
                    ctrl_box[0].cancel()
                elif mode == "protected_after_delete":
                    fg_state["title"] = "1Password"
                    fg_state["app"] = "1Password"

    fake_quartz = SimpleNamespace(
        kCGHIDEventTap=0,
        kCGEventFlagMaskCommand=0x100000,
        CGEventCreateKeyboardEvent=lambda _s, kc, down: {"kc": kc, "down": down, "flags": 0x100000},
        CGEventSetFlags=lambda ev, flags: ev.__setitem__("flags", flags),
        CGEventKeyboardSetUnicodeString=lambda ev, n, text: ev.update({"text": text, "u16_len": n}),
        CGEventPost=_post,
    )

    rt = _QuartzReplaceDesktop()
    rt.system = "darwin"
    cfg = AppSettings(safety=SafetySettings(mode="autonomous"))
    ctrl = MySkyController(rt, cfg)
    ctrl_box.append(ctrl)
    actions = [
        DesktopAction(kind=ActionKind.TYPE_TEXT, text=sample_text, replace=True),
        DesktopAction(kind=ActionKind.DONE),
    ]
    server, task, port = await _run_with_server(
        create_gateway_app(cfg, planner=ScriptedPlanner(actions))
    )
    try:
        with patch.dict(sys.modules, {"Quartz": fake_quartz, "AppKit": None}):
            res = await asyncio.wait_for(
                ctrl.run_goal(f"replace-{mode}", gateway_url=f"ws://127.0.0.1:{port}/ws/session"),
                timeout=5.0,
            )
    finally:
        server.should_exit = True
        await task

    select_evs = [
        (t, e) for t, e in events if e["kc"] == 0 and e["flags"] == 0x100000 and "text" not in e
    ]
    delete_evs = [(t, e) for t, e in events if e["kc"] == 51 and "text" not in e]
    char_evs = [(t, e) for t, e in events if "text" in e]

    assert len(select_evs) == 2
    if mode == "clean":
        assert res.completed is True, res
        assert len(delete_evs) == 2
        assert all(e["flags"] == 0 for _, e in delete_evs)
        assert delete_evs[0][0] - select_evs[-1][0] >= 0.035
        assert char_evs[0][0] - delete_evs[-1][0] >= 0.015
        downs = [e for _, e in char_evs if e["down"]]
        assert "".join(e["text"] for e in downs) == sample_text
        assert all(e["flags"] == 0 for _, e in char_evs)
    elif mode in {"cancel_after_select", "protected_after_select"}:
        assert res.completed is False
        assert delete_evs == [], f"must abort before Backspace: {delete_evs}"
        assert char_evs == [], f"must abort before typing: {char_evs}"
    elif mode in {"cancel_after_delete", "protected_after_delete"}:
        assert res.completed is False
        assert len(delete_evs) == 2
        assert char_evs == [], f"must abort before typing character 0: {char_evs}"


@pytest.mark.asyncio
async def test_macos_frontmost_refreshes_across_app_switches_and_worker_threads(
    tmp_path: Any,
) -> None:
    """Issue #11: long-lived non-RunLoop daemons must never freeze NSWorkspace on initial app."""
    import sys
    import threading
    from dataclasses import replace
    from types import SimpleNamespace

    import mysky.runtime.desktop as desktop_mod
    from mysky.runtime import WindowInfo
    from mysky.ui_server import create_ui_app

    live_state: dict[str, Any] = {
        "pid": 101,
        "name": "AppA",
        "layer0_pid": 101,
        "layer0_name": "AppA",
        "layer0_wid": 501,
        "layer0_title": "Doc A",
    }
    cached_ws: dict[str, Any] = {"pid": 101, "name": "AppA"}
    pending_refresh_needs_nonzero = False
    pump_threads: list[bool] = []
    ws_threads: list[bool] = []
    handoff_ticks = 0

    def _cf_run_in_mode(mode: Any, seconds: float, _ret_after: bool) -> int:
        nonlocal pending_refresh_needs_nonzero, handoff_ticks
        is_main = threading.current_thread() is threading.main_thread()
        pump_threads.append(is_main)
        if not is_main or mode != "kCFRunLoopDefaultMode":
            return 3  # Worker-thread RunLoop pumping never updates NSWorkspace on macOS.
        if handoff_ticks > 0:
            handoff_ticks -= 1
            if handoff_ticks == 0:
                live_state["pid"] = 300
                live_state["name"] = "Google Chrome"
        if pending_refresh_needs_nonzero and seconds <= 0.0:
            return 3
        pending_refresh_needs_nonzero = False
        if (cached_ws["pid"], cached_ws["name"]) != (live_state["pid"], live_state["name"]):
            cached_ws["pid"] = live_state["pid"]
            cached_ws["name"] = live_state["name"]
            return 4  # kCFRunLoopRunHandledSource
        return 3  # kCFRunLoopRunTimedOut

    def _frontmost() -> Any:
        ws_threads.append(threading.current_thread() is threading.main_thread())
        pid_snap = cached_ws["pid"]
        name_snap = cached_ws["name"]
        return SimpleNamespace(
            processIdentifier=lambda: pid_snap,
            localizedName=lambda: name_snap,
        )

    def _winlist(*_args: Any) -> list[dict[str, Any]]:
        return [
            {
                "kCGWindowLayer": 0,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerPID": live_state["layer0_pid"],
                "kCGWindowOwnerName": live_state["layer0_name"],
                "kCGWindowNumber": live_state["layer0_wid"],
                "kCGWindowName": live_state["layer0_title"],
            }
        ]

    fake_cf = SimpleNamespace(
        CFRunLoopRunInMode=_cf_run_in_mode,
        kCFRunLoopDefaultMode="kCFRunLoopDefaultMode",
        kCFRunLoopRunHandledSource=4,
    )
    fake_appkit = SimpleNamespace(
        NSWorkspace=SimpleNamespace(
            sharedWorkspace=lambda: SimpleNamespace(frontmostApplication=_frontmost)
        )
    )
    fake_quartz = SimpleNamespace(CGWindowListCopyWindowInfo=_winlist)

    clicks: list[str] = []

    class _MacSwitchRt(LocalDesktopRuntime):
        def __init__(self) -> None:
            super().__init__()
            self._ptr: tuple[int, int] = (50, 50)

        def capture_image(self) -> Any:
            return VirtualDesktopRuntime().capture_image()

        def screen_bounds(self) -> tuple[int, int, int, int]:
            return (0, 0, 1280, 720)

        def pointer_position(self) -> tuple[int, int] | None:
            return self._ptr

        def dispatch(self, action: DesktopAction, action_id: str) -> ExecutionReceipt:
            if action.kind is ActionKind.CLICK and action.target is not None:
                self._ptr = self._to_screen(action.target)
                clicks.append(f"{cached_ws['name']}:{live_state['layer0_wid']}")
            return ExecutionReceipt(action_id=action_id, ok=True, detail="clicked", latency_ms=0.5)

    rt = _MacSwitchRt()
    rt.system = "darwin"

    # 1) Standalone main-thread sequential switch AppA -> Finder (repro #3).
    with patch.dict(
        sys.modules,
        {"AppKit": fake_appkit, "Quartz": fake_quartz, "CoreFoundation": fake_cf},
    ):
        w1 = rt.foreground_window()
        assert w1.readable is True and w1.app_name == "AppA" and w1.window_id == "cgwin:101:501"

        live_state.update(
            pid=659,
            name="Finder",
            layer0_pid=659,
            layer0_name="Finder",
            layer0_wid=702,
            layer0_title="Desktop",
        )
        w2 = rt.foreground_window()
        assert w2.readable is True and w2.app_name == "Finder" and w2.window_id == "cgwin:659:702"

        # 1b) Notification requiring non-zero RunLoop tick (0.01s mismatch retry) also recovers.
        live_state.update(
            pid=300,
            name="Google Chrome",
            layer0_pid=300,
            layer0_name="Google Chrome",
            layer0_wid=801,
            layer0_title="Tab",
        )
        pending_refresh_needs_nonzero = True
        w3 = rt.foreground_window()
        assert w3.readable is True
        assert w3.app_name == "Google Chrome"
        assert w3.window_id == "cgwin:300:801"

    # 2) Long-lived asyncio daemon (`asyncio.to_thread` worker threads) across AppA -> Finder,
    #    fast Electron->Chrome focus handoff, and protected 1Password overlay.
    cfg = AppSettings(safety=SafetySettings(mode="autonomous"))
    live_state.update(
        pid=101,
        name="AppA",
        layer0_pid=101,
        layer0_name="AppA",
        layer0_wid=501,
        layer0_title="Doc A",
    )
    cached_ws.update(pid=101, name="AppA")

    async def _run_click_goal(goal: str) -> Any:
        act = DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500))
        server, task, port = await _run_with_server(
            create_gateway_app(
                cfg, planner=ScriptedPlanner([act, DesktopAction(kind=ActionKind.DONE)])
            )
        )
        try:
            return await asyncio.wait_for(
                MySkyController(rt, cfg).run_goal(
                    goal, gateway_url=f"ws://127.0.0.1:{port}/ws/session"
                ),
                timeout=5.0,
            )
        finally:
            server.should_exit = True
            await task

    pump_threads.clear()
    ws_threads.clear()
    with patch.dict(
        sys.modules,
        {"AppKit": fake_appkit, "Quartz": fake_quartz, "CoreFoundation": fake_cf},
    ):
        # Task 1 on AppA.
        r1 = await _run_click_goal("click appA")
        assert r1.completed is True, r1

        # Switch live OS foreground to Finder in the same daemon process.
        live_state.update(
            pid=659,
            name="Finder",
            layer0_pid=659,
            layer0_name="Finder",
            layer0_wid=702,
            layer0_title="Desktop",
        )
        r2 = await _run_click_goal("click finder")
        assert r2.completed is True, r2

        # Fast Electron->Chrome focus handoff settles via main-thread pump on worker poll.
        live_state.update(
            pid=900,
            name="Electron",
            layer0_pid=300,
            layer0_name="Google Chrome",
            layer0_wid=801,
            layer0_title="Tab",
        )
        cached_ws.update(pid=900, name="Electron")
        handoff_ticks = 3
        r3 = await _run_click_goal("click chrome after handoff")
        assert r3.completed is True, r3

        # Protected Layer>0 1Password overlay over Chrome must refresh and block (zero clicks).
        clicks_before_1p = len(clicks)
        live_state.update(
            pid=888,
            name="1Password",
            layer0_pid=300,
            layer0_name="Google Chrome",
            layer0_wid=801,
            layer0_title="Tab",
        )
        r4 = await _run_click_goal("blocked by 1password")
        assert r4.completed is False and "protected" in r4.reason.lower(), r4
        assert len(clicks) == clicks_before_1p

        # 2b) Long-lived create_ui_app daemon (repro #1): sequential tasks on the same UI daemon
        #     across AppA -> Finder must both complete without restarting the daemon.
        desktop_mod._MAIN_THREAD_LOOP_REF = None
        gw_srv, gw_task, gw_port = await _run_with_server(
            create_gateway_app(
                cfg,
                planner=ScriptedPlanner(
                    [
                        DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
                        DesktopAction(kind=ActionKind.DONE),
                        DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
                        DesktopAction(kind=ActionKind.DONE),
                    ]
                ),
            )
        )
        ui_cfg = replace(cfg, gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session")
        ui_app = create_ui_app(
            ui_cfg,
            runtime_factory=lambda: rt,
            state_dir=tmp_path / "ui_issue11",
            ui_token="issue11-token",
        )
        ui_srv, ui_task, _ui_port = await _run_with_server(ui_app)
        try:
            hub = ui_app.state.mysky_ui_hub
            live_state.update(
                pid=101,
                name="AppA",
                layer0_pid=101,
                layer0_name="AppA",
                layer0_wid=501,
                layer0_title="Doc A",
            )
            cached_ws.update(pid=101, name="AppA")
            await hub.start_goal("ui task 1 on AppA")
            assert hub._task is not None
            await asyncio.wait_for(hub._task, timeout=5.0)

            live_state.update(
                pid=659,
                name="Finder",
                layer0_pid=659,
                layer0_name="Finder",
                layer0_wid=702,
                layer0_title="Desktop",
            )
            await hub.start_goal("ui task 2 on Finder")
            assert hub._task is not None
            await asyncio.wait_for(hub._task, timeout=5.0)
        finally:
            ui_srv.should_exit = True
            await ui_task
            gw_srv.should_exit = True
            await gw_task

    assert clicks == ["AppA:501", "Finder:702", "Google Chrome:801", "AppA:501", "Finder:702"]
    assert pump_threads and all(pump_threads), "CFRunLoopRunInMode must run on main thread"
    assert ws_threads and all(ws_threads), "NSWorkspace must be read on main thread"

    # 3) Worker thread WITHOUT any running main-thread asyncio loop:
    #    3a) Uses live lsappinfo when available (tracks AppA -> Finder, handles UTF-8 / quotes).
    ls_live: dict[str, Any] = {
        "asn": "ASN:0x0-0x100:",
        "pid": 101,
        "name": "AppA",
        "bundle_id": "com.example.appa",
    }

    def _fake_lsappinfo(argv: list[str], **_kw: Any) -> Any:
        if argv[1:] == ["front"]:
            return SimpleNamespace(returncode=0, stdout=f"{ls_live['asn']}\n")
        if argv[1:] == [
            "info",
            "-only",
            "pid",
            "-only",
            "name",
            "-only",
            "bundleid",
            ls_live["asn"],
        ]:
            escaped = json.dumps(ls_live["name"], ensure_ascii=False)
            escaped_bid = json.dumps(ls_live["bundle_id"], ensure_ascii=False)
            return SimpleNamespace(
                returncode=0,
                stdout=(
                    f'"LSDisplayName"={escaped}\n'
                    f'"pid"={ls_live["pid"]}\n'
                    f'"CFBundleIdentifier"={escaped_bid}\n'
                ),
            )
        return SimpleNamespace(returncode=1, stdout="")

    # Keep cached_ws frozen on stale AppA to prove worker does not trust stale NSWorkspace.
    cached_ws.update(pid=101, name="AppA")
    live_state.update(
        pid=659,
        name="访达",
        layer0_pid=659,
        layer0_name="访达",
        layer0_wid=702,
        layer0_title="Desktop",
    )
    ls_live.update(asn="ASN:0x0-0x200:", pid=659, name="访达", bundle_id="com.apple.finder")

    def _worker_read() -> WindowInfo:
        return rt.foreground_window()

    orig_loop_ref = desktop_mod._MAIN_THREAD_LOOP_REF
    try:
        desktop_mod._MAIN_THREAD_LOOP_REF = None
        with (
            patch.dict(
                sys.modules,
                {"AppKit": fake_appkit, "Quartz": fake_quartz, "CoreFoundation": fake_cf},
            ),
            patch.object(desktop_mod, "_lsappinfo_available", lambda: True),
            patch.object(
                desktop_mod,
                "subprocess",
                SimpleNamespace(run=_fake_lsappinfo, PIPE=-1, DEVNULL=-3),
            ),
        ):
            out_box: list[WindowInfo] = []
            t = threading.Thread(target=lambda: out_box.append(_worker_read()))
            t.start()
            t.join(timeout=3.0)
            assert len(out_box) == 1
            assert out_box[0].readable is True
            assert out_box[0].app_name == "访达"
            assert out_box[0].window_id == "cgwin:659:702"
            assert out_box[0].bundle_id == "com.apple.finder"

        # 3b) Without main-thread loop AND without lsappinfo when CoreFoundation is present:
        #     fail closed instead of trusting frozen NSWorkspace.
        with (
            patch.dict(
                sys.modules,
                {"AppKit": fake_appkit, "Quartz": fake_quartz, "CoreFoundation": fake_cf},
            ),
            patch.object(desktop_mod, "_lsappinfo_available", lambda: False),
        ):
            out_fail: list[WindowInfo] = []
            t2 = threading.Thread(target=lambda: out_fail.append(_worker_read()))
            t2.start()
            t2.join(timeout=3.0)
            assert len(out_fail) == 1
            assert out_fail[0].readable is False
    finally:
        desktop_mod._MAIN_THREAD_LOOP_REF = orig_loop_ref


@pytest.mark.asyncio
async def test_targetless_scroll_moves_cursor_inside_foreground_window_without_takeover() -> None:
    """Issue #13: scroll without (x, y) moves off the HUD into the foreground window center."""
    import sys
    from types import SimpleNamespace

    from mysky.runtime.base import WindowInfo

    cursor_px = [1380, 860]  # hovering over bottom-right floating HUD capsule
    events: list[tuple[str, Any]] = []
    screen = VirtualDesktopRuntime()

    class _FakeQuartz:
        kCGEventMouseMoved = 5
        kCGMouseButtonLeft = 0
        kCGHIDEventTap = 0
        kCGScrollEventUnitLine = 1

        @staticmethod
        def CGEventCreateMouseEvent(_src: Any, ev_type: int, pt: tuple[float, float], _btn: int):
            return ("move", ev_type, pt)

        @staticmethod
        def CGWarpMouseCursorPosition(pt: tuple[float, float]) -> int:
            cursor_px[0], cursor_px[1] = round(pt[0]), round(pt[1])
            events.append(("warp", (cursor_px[0], cursor_px[1])))
            return 0

        @staticmethod
        def CGAssociateMouseAndMouseCursorPosition(_connected: bool) -> int:
            return 0

        @staticmethod
        def CGEventCreateScrollWheelEvent(_src: Any, _unit: int, _cnt: int, dy: int, dx: int):
            return ("scroll", dx, dy, tuple(cursor_px))

        @staticmethod
        def CGEventPost(_tap: int, ev: Any) -> None:
            events.append(("post", ev))

    class _MacScrollRt(LocalDesktopRuntime):
        def capture_image(self) -> Any:
            return screen.capture_image()

        def screen_bounds(self) -> tuple[int, int, int, int]:
            return (0, 0, 1440, 900)

        def foreground_window(self) -> WindowInfo:
            return WindowInfo(
                title="Long Article",
                app_name="Google Chrome",
                owner_name="Google Chrome",
                window_id="cgwin:200:501",
                readable=True,
                bounds=(100, 40, 1000, 800),
            )

        def pointer_position(self) -> tuple[int, int] | None:
            return (cursor_px[0], cursor_px[1])

    rt = _MacScrollRt()
    rt.system = "darwin"
    cfg = AppSettings(safety=SafetySettings(mode="autonomous", takeover_mouse_threshold_px=40))
    actions = [
        DesktopAction(kind=ActionKind.SCROLL, delta_y=-3),
        DesktopAction(kind=ActionKind.SCROLL, delta_y=-3),
        DesktopAction(kind=ActionKind.DONE, reason="scrolled"),
    ]
    # Change frame slightly between steps so loop guard does not fire on same-frame scroll.
    step_frames = [0]
    orig_capture = rt.capture_image

    def _varying_capture() -> Any:
        step_frames[0] += 1
        img = orig_capture().copy()
        img.putpixel((step_frames[0] * 10, 10), (255, 0, 0))
        return img

    rt.capture_image = _varying_capture  # type: ignore[method-assign]
    srv, task, port = await _run_with_server(
        create_gateway_app(cfg, planner=ScriptedPlanner(actions))
    )
    try:
        with patch.dict(sys.modules, {"Quartz": _FakeQuartz}):
            ctrl = MySkyController(rt, cfg)
            summary = await asyncio.wait_for(
                ctrl.run_goal("往下滚动列表", gateway_url=f"ws://127.0.0.1:{port}/ws/session"),
                timeout=10.0,
            )
    finally:
        srv.should_exit = True
        await task

    assert summary.completed is True
    assert summary.reason == "scrolled"
    # Window bounds (100, 40, 1000, 800) center is (600, 440), well away from HUD (1380, 860).
    scroll_posts = [ev for tag, ev in events if tag == "post" and ev[0] == "scroll"]
    assert len(scroll_posts) == 2
    assert scroll_posts[0] == ("scroll", 0, -3, (600, 440))
    assert scroll_posts[1] == ("scroll", 0, -3, (600, 440))

    # Linux targetless scroll also moves cursor inside X11 window geometry before clicking wheel.
    linux_cmds: list[list[str]] = []

    def _fake_linux_run(argv: list[str], **_kw: Any) -> Any:
        linux_cmds.append(list(argv))
        if argv[:2] == ["xdotool", "getwindowgeometry"]:
            return SimpleNamespace(returncode=0, stdout="X=80\nY=50\nWIDTH=800\nHEIGHT=600\n")
        return SimpleNamespace(returncode=0, stdout="")

    from mysky.runtime import desktop as desktop_mod

    rt_x11 = LocalDesktopRuntime()
    rt_x11.system = "linux"
    rt_x11.screen_bounds = lambda: (0, 0, 1280, 720)  # type: ignore[method-assign]
    act_x11 = DesktopAction(kind=ActionKind.SCROLL, delta_y=-2)
    win_x11 = WindowInfo(title="Docs", app_name="Firefox", window_id="x11:99", readable=True)
    with (
        patch.object(
            desktop_mod, "subprocess", SimpleNamespace(run=_fake_linux_run, PIPE=-1, DEVNULL=-3)
        ),
        patch.object(desktop_mod.shutil, "which", lambda _n: "/usr/bin/xdotool"),
    ):
        with (
            rt_x11.pin_screen_bounds((0, 0, 1280, 720)),
            rt_x11.pin_action_prep({"_expected_window": win_x11}),
        ):
            prep = rt_x11.prepare_action(act_x11)
        assert prep == {"scroll_target_px": (480, 350)}
        with rt_x11.pin_screen_bounds((0, 0, 1280, 720)), rt_x11.pin_action_prep(prep):
            assert rt_x11.expected_pointer_after(act_x11) == (480, 350)
            rec = rt_x11.dispatch(act_x11, "x1")
    assert rec.ok is True
    assert ["xdotool", "mousemove", "--sync", "480", "350"] in linux_cmds


@pytest.mark.asyncio
async def test_macos_finder_desktop_localized_open_app_and_lsappinfo_header(
    tmp_path: Any,
) -> None:
    """Issue #14 (+ #8 lsappinfo): Finder Desktop foreground, localized open_app, safe receipt."""
    import plistlib
    import subprocess
    import sys
    from types import SimpleNamespace

    from mysky.gateway.server import _sanitize_receipt_detail
    from mysky.runtime import desktop as desktop_mod

    # 1) #8 lsappinfo fallback parses macOS line-1 `"Finder" ASN:0x0-0x12012:` output.
    def _fake_lsappinfo_header(argv: list[str], **_kw: Any) -> Any:
        if argv[1:] == ["front"]:
            return SimpleNamespace(returncode=0, stdout="ASN:0x0-0x12012:\n")
        if argv[1:] == [
            "info",
            "-only",
            "pid",
            "-only",
            "name",
            "-only",
            "bundleid",
            "ASN:0x0-0x12012:",
        ]:
            return SimpleNamespace(
                returncode=0,
                stdout='"Finder" ASN:0x0-0x12012:\n    "pid"=659\n',
            )
        return SimpleNamespace(returncode=1, stdout="")

    with patch.object(
        desktop_mod,
        "subprocess",
        SimpleNamespace(run=_fake_lsappinfo_header, PIPE=-1, DEVNULL=-3),
    ):
        assert desktop_mod._macos_frontmost_via_lsappinfo() == (659, "Finder")

    # 2) Finder Desktop state (no Finder Layer-0 window) returns readable cgdesktop:<pid>,
    #    still blocks when 1Password is topmost visible, and fails closed if Finder has a window
    #    covered by another app.
    front_state: dict[str, Any] = {
        "pid": 659,
        "name": "访达",
        "bundle_id": "com.apple.finder",
        "windows": [],
    }

    class _FakeApp:
        def processIdentifier(self) -> int:
            return int(front_state["pid"])

        def localizedName(self) -> str:
            return str(front_state["name"])

        def bundleIdentifier(self) -> str:
            return str(front_state["bundle_id"])

    class _FakeWS:
        @classmethod
        def sharedWorkspace(cls) -> Any:
            return cls()

        def frontmostApplication(self) -> Any:
            return _FakeApp()

    fake_appkit = SimpleNamespace(NSWorkspace=_FakeWS)
    fake_quartz = SimpleNamespace(
        kCGWindowListOptionOnScreenOnly=1,
        kCGWindowListExcludeDesktopElements=16,
        kCGNullWindowID=0,
        CGWindowListCopyWindowInfo=lambda _o, _n: list(front_state["windows"]),
    )

    rt = LocalDesktopRuntime()
    rt.system = "darwin"
    with patch.dict(sys.modules, {"AppKit": fake_appkit, "Quartz": fake_quartz}):
        # 2a) Empty desktop (all windows minimized/closed) -> readable cgdesktop:659.
        w_empty = rt.foreground_window()
        assert w_empty.readable is True
        assert w_empty.window_id == "cgdesktop:659"
        assert w_empty.app_name == "访达"

        # 2b) Desktop focused while unfocused Chrome sits on screen -> readable cgdesktop:659.
        front_state["windows"] = [
            {
                "kCGWindowLayer": 0,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerPID": 200,
                "kCGWindowOwnerName": "Google Chrome",
                "kCGWindowName": "Home",
                "kCGWindowNumber": 501,
            }
        ]
        w_bg = rt.foreground_window()
        assert w_bg.readable is True
        assert w_bg.window_id == "cgdesktop:659"
        assert w_bg.owner_name == "Google Chrome"

        # 2c) Protected app visible on top while Finder is frontmost -> guard MUST block.
        front_state["windows"] = [
            {
                "kCGWindowLayer": 0,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerPID": 999,
                "kCGWindowOwnerName": "1Password",
                "kCGWindowName": "Personal Vault",
                "kCGWindowNumber": 888,
            }
        ]
        w_prot = rt.foreground_window()
        assert w_prot.owner_name == "1Password"
        guard = SafetyGuard(SafetySettings(mode="autonomous"))
        assert MySkyController._window_is_protected(guard, w_prot) is not None

        # 2d) Finder has its own Layer-0 window underneath another app -> fail closed!
        front_state["windows"] = [
            {
                "kCGWindowLayer": 0,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerPID": 200,
                "kCGWindowOwnerName": "Editor",
                "kCGWindowName": "doc.txt",
                "kCGWindowNumber": 502,
            },
            {
                "kCGWindowLayer": 0,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerPID": 659,
                "kCGWindowOwnerName": "Finder",
                "kCGWindowName": "Downloads",
                "kCGWindowNumber": 702,
            },
        ]
        w_covered = rt.foreground_window()
        assert w_covered.readable is False

    # 3) Localized Chinese & short macOS app names resolve to .app bundle paths,
    #    flag injection is rejected, and missing apps yield allowlisted actionable receipt.
    apps_dir = tmp_path / "Applications"
    wechat = apps_dir / "WeChat.app"
    (wechat / "Contents" / "Resources" / "zh-Hans.lproj").mkdir(parents=True)
    (wechat / "Contents" / "Info.plist").write_bytes(
        plistlib.dumps({"CFBundleName": "WeChat", "CFBundleDisplayName": "WeChat"})
    )
    (wechat / "Contents" / "Resources" / "zh-Hans.lproj" / "InfoPlist.strings").write_bytes(
        '"CFBundleDisplayName" = "微信";\n'.encode("utf-16")
    )

    notes = apps_dir / "Notes.app"
    (notes / "Contents" / "Resources" / "zh_CN.lproj").mkdir(parents=True)
    (notes / "Contents" / "Resources" / "zh_CN.lproj" / "InfoPlist.strings").write_bytes(
        plistlib.dumps({"CFBundleDisplayName": "备忘录"})
    )

    chrome = apps_dir / "Google Chrome.app"
    (chrome / "Contents").mkdir(parents=True)
    (chrome / "Contents" / "Info.plist").write_bytes(
        plistlib.dumps({"CFBundleName": "Google Chrome"})
    )

    ran_cmds: list[list[str]] = []

    def _fake_open_run(argv: list[str], **_kw: Any) -> Any:
        ran_cmds.append(list(argv))
        if argv == ["open", "-a", "小红书"]:
            raise subprocess.CalledProcessError(1, argv)
        return SimpleNamespace(returncode=0, stdout="")

    with (
        patch.object(LocalDesktopRuntime, "_macos_app_search_dirs", return_value=(str(apps_dir),)),
        patch.dict(sys.modules, {"Quartz": SimpleNamespace(), "AppKit": SimpleNamespace()}),
        patch.object(desktop_mod.subprocess, "run", _fake_open_run),
    ):
        assert rt.dispatch(DesktopAction(kind=ActionKind.OPEN_APP, text="微信"), "o1").ok is True
        assert rt.dispatch(DesktopAction(kind=ActionKind.OPEN_APP, text="备忘录"), "o2").ok is True
        assert rt.dispatch(DesktopAction(kind=ActionKind.OPEN_APP, text="Chrome"), "o3").ok is True
        rec_miss = rt.dispatch(DesktopAction(kind=ActionKind.OPEN_APP, text="小红书"), "o4")
        rec_flag = rt.dispatch(DesktopAction(kind=ActionKind.OPEN_APP, text="-b com.evil"), "o5")

    assert ran_cmds[:3] == [
        ["open", str(wechat)],
        ["open", str(notes)],
        ["open", str(chrome)],
    ]
    assert rec_miss.ok is False
    assert rec_miss.detail == "app_not_found:try_canonical_name_or_https_url"
    assert rec_flag.ok is False
    assert rec_flag.detail == "app_not_found:try_canonical_name_or_https_url"
    assert (
        _sanitize_receipt_detail(rec_miss.detail, ok=False, blocked=False, action_kind="open_app")
        == "app_not_found:try_canonical_name_or_https_url"
    )


@pytest.mark.asyncio
async def test_macos_chrome_transient_bubble_anchors_main_window_and_blocks_protected_bubble() -> (
    None
):
    """Issue #17: Chrome transient Layer-0 child bubbles anchor to main CGWindowNumber safely."""
    import sys
    from types import SimpleNamespace

    from mysky.runtime.base import WindowInfo

    chrome_main = {
        "kCGWindowLayer": 0,
        "kCGWindowAlpha": 1.0,
        "kCGWindowOwnerPID": 300,
        "kCGWindowOwnerName": "Google Chrome",
        "kCGWindowName": "Wikimedia Status",
        "kCGWindowNumber": 5001,
        "kCGWindowBounds": {"X": 0.0, "Y": 25.0, "Width": 1440.0, "Height": 875.0},
    }
    translate_bubble = {
        "kCGWindowLayer": 0,
        "kCGWindowAlpha": 1.0,
        "kCGWindowOwnerPID": 300,
        "kCGWindowOwnerName": "Google Chrome",
        "kCGWindowName": "Translate this page?",
        "kCGWindowNumber": 5099,
        "kCGWindowBounds": {"X": 1060.0, "Y": 80.0, "Width": 320.0, "Height": 160.0},
    }
    status_strip = {
        "kCGWindowLayer": 0,
        "kCGWindowAlpha": 1.0,
        "kCGWindowOwnerPID": 300,
        "kCGWindowOwnerName": "Google Chrome",
        "kCGWindowName": "",
        "kCGWindowNumber": 5098,
        "kCGWindowBounds": {"X": 0.0, "Y": 878.0, "Width": 320.0, "Height": 22.0},
    }
    password_bubble = {
        "kCGWindowLayer": 0,
        "kCGWindowAlpha": 1.0,
        "kCGWindowOwnerPID": 300,
        "kCGWindowOwnerName": "Google Chrome",
        "kCGWindowName": "Save password?",
        "kCGWindowNumber": 5100,
        "kCGWindowBounds": {"X": 1060.0, "Y": 80.0, "Width": 340.0, "Height": 210.0},
    }
    peer_window = {
        "kCGWindowLayer": 0,
        "kCGWindowAlpha": 1.0,
        "kCGWindowOwnerPID": 300,
        "kCGWindowOwnerName": "Google Chrome",
        "kCGWindowName": "Private Banking",
        "kCGWindowNumber": 5002,
        "kCGWindowBounds": {"X": 40.0, "Y": 40.0, "Width": 1360.0, "Height": 820.0},
    }
    other_app = {
        "kCGWindowLayer": 0,
        "kCGWindowAlpha": 1.0,
        "kCGWindowOwnerPID": 450,
        "kCGWindowOwnerName": "1Password",
        "kCGWindowName": "1Password",
        "kCGWindowNumber": 9001,
        "kCGWindowBounds": {"X": 500.0, "Y": 200.0, "Width": 300.0, "Height": 180.0},
    }

    win_list: list[dict[str, Any]] = [chrome_main]

    class _FakeApp:
        def processIdentifier(self) -> int:
            return 300

        def localizedName(self) -> str:
            return "Google Chrome"

        def bundleIdentifier(self) -> str:
            return "com.google.Chrome"

    class _FakeWS:
        @classmethod
        def sharedWorkspace(cls) -> Any:
            return cls()

        def frontmostApplication(self) -> Any:
            return _FakeApp()

    fake_appkit = SimpleNamespace(NSWorkspace=_FakeWS)
    fake_quartz = SimpleNamespace(
        kCGWindowListOptionOnScreenOnly=1,
        kCGWindowListExcludeDesktopElements=16,
        kCGNullWindowID=0,
        CGWindowListCopyWindowInfo=lambda _o, _n: list(win_list),
    )

    rt = LocalDesktopRuntime()
    rt.system = "darwin"
    with patch.dict(sys.modules, {"AppKit": fake_appkit, "Quartz": fake_quartz}):
        # 1) Untitled link-preview status strip keeps main window_id & unchanged title.
        win_list[:] = [status_strip, chrome_main]
        w_strip = rt.foreground_window()
        assert w_strip.readable is True
        assert w_strip.window_id == "cgwin:300:5001"
        assert w_strip.title == "Wikimedia Status"
        assert w_strip.bounds == (0, 25, 1440, 875)

        # 2) Titled "Translate this page?" bubble keeps main window_id and surfaces bubble title,
        #    so controller treats it as same-window title update (re-observe) instead of hard abort.
        win_list[:] = [translate_bubble, chrome_main]
        w_trans = rt.foreground_window()
        assert w_trans.readable is True
        assert w_trans.window_id == "cgwin:300:5001"
        assert w_trans.title == "Wikimedia Status | Translate this page?"
        assert w_trans.bounds == (0, 25, 1440, 875)

        # 3) Protected child bubble ("Save password?") MUST surface "password" and trigger block!
        win_list[:] = [password_bubble, chrome_main]
        w_pwd = rt.foreground_window()
        assert w_pwd.window_id == "cgwin:300:5001"
        assert "password" in w_pwd.title.lower()
        guard = SafetyGuard(SafetySettings(mode="autonomous"))
        assert MySkyController._window_is_protected(guard, w_pwd) is not None

        # 4) Distinct peer full-size Chrome window MUST keep its own distinct window_id!
        win_list[:] = [peer_window, chrome_main]
        w_peer = rt.foreground_window()
        assert w_peer.window_id == "cgwin:300:5002"
        assert w_peer.title == "Private Banking"

        # 5) Another app's Layer-0 window above Chrome MUST NEVER be skipped!
        win_list[:] = [other_app, chrome_main]
        w_other = rt.foreground_window()
        assert w_other.readable is False
        assert w_other.owner_name == "1Password"

    # 6) Controller E2E: Chrome translate bubble popping up during VLM inference triggers
    #    safe re-observation and completes instead of hard-aborting as foreground switch.
    fg_seq = [
        WindowInfo(
            title="Wikimedia Status",
            app_name="Google Chrome",
            owner_name="Google Chrome",
            window_id="cgwin:300:5001",
            readable=True,
        ),
        WindowInfo(
            title="Wikimedia Status",
            app_name="Google Chrome",
            owner_name="Google Chrome",
            window_id="cgwin:300:5001",
            readable=True,
        ),
        # Live check after VLM inference sees translate bubble anchored to same cgwin:300:5001.
        WindowInfo(
            title="Wikimedia Status | Translate this page?",
            app_name="Google Chrome",
            owner_name="Google Chrome",
            window_id="cgwin:300:5001",
            readable=True,
        ),
    ]
    steady_fg = WindowInfo(
        title="Wikimedia Status | Translate this page?",
        app_name="Google Chrome",
        owner_name="Google Chrome",
        window_id="cgwin:300:5001",
        readable=True,
    )

    class _ReobsChromeRt(VirtualDesktopRuntime):
        def foreground_window(self) -> WindowInfo:
            return fg_seq.pop(0) if fg_seq else steady_fg

    rt_e2e = _ReobsChromeRt()
    cfg = AppSettings(safety=SafetySettings(mode="autonomous"))
    planner = ScriptedPlanner(
        [
            DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM"),
            DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM"),
            DesktopAction(kind=ActionKind.DONE, reason="clicked after reobserve"),
        ]
    )
    srv, task, port = await _run_with_server(create_gateway_app(cfg, planner=planner))
    try:
        ctrl = MySkyController(rt_e2e, cfg)
        res = await asyncio.wait_for(
            ctrl.run_goal("click link", gateway_url=f"ws://127.0.0.1:{port}/ws/session"),
            timeout=10.0,
        )
    finally:
        srv.should_exit = True
        await task

    assert res.completed is True
    assert rt_e2e.buttons[0].clicked_count == 1


@pytest.mark.asyncio
async def test_targetless_scroll_fails_closed_when_window_outside_target_display() -> None:
    """Issue #13 (P1-B): known disjoint foreground window must fail closed instead of scrolling another app."""
    import sys
    from types import SimpleNamespace

    from mysky.runtime import desktop as desktop_mod
    from mysky.runtime.base import WindowInfo

    # 1) Pure geometry helper distinguishes unknown bounds (screen center) from disjoint bounds (None).
    compute = LocalDesktopRuntime._compute_fallback_scroll_target
    assert compute((0, 0, 1280, 720), None) == (640, 360)
    assert compute((0, 0, 1280, 720), (100, 40, 800, 600)) == (500, 340)
    assert compute((0, 0, 1280, 720), (1000, 40, 600, 600)) == (1140, 340)
    assert compute((0, 0, 1280, 720), (1400, 40, 880, 600)) is None
    assert compute((1280, 0, 1280, 720), (80, 40, 880, 600)) is None
    assert (
        MySkyController._wire_rejection_code(
            "blocked: foreground window outside target display", blocked=True, denied=False
        )
        == "blocked:bounds_failed"
    )

    # 2) macOS E2E: active window on right display while capturing left display emits ZERO move/scroll.
    mac_events: list[str] = []
    screen = VirtualDesktopRuntime()

    class _FakeQuartz:
        kCGEventMouseMoved = 5
        kCGMouseButtonLeft = 0
        kCGHIDEventTap = 0
        kCGScrollEventUnitLine = 1

        @staticmethod
        def CGEventCreateMouseEvent(*_a: Any) -> str:
            mac_events.append("move")
            return "move"

        @staticmethod
        def CGWarpMouseCursorPosition(*_a: Any) -> int:
            mac_events.append("warp")
            return 0

        @staticmethod
        def CGAssociateMouseAndMouseCursorPosition(*_a: Any) -> int:
            return 0

        @staticmethod
        def CGEventCreateScrollWheelEvent(*_a: Any) -> str:
            mac_events.append("scroll")
            return "scroll"

        @staticmethod
        def CGEventPost(*_a: Any) -> None:
            mac_events.append("post")

    class _MacDisjointRt(LocalDesktopRuntime):
        def capture_image(self) -> Any:
            return screen.capture_image()

        def screen_bounds(self) -> tuple[int, int, int, int]:
            return (0, 0, 1280, 720)

        def foreground_window(self) -> WindowInfo:
            return WindowInfo(
                title="Browser",
                app_name="Google Chrome",
                owner_name="Google Chrome",
                window_id="cgwin:200:501",
                readable=True,
                bounds=(1400, 40, 880, 600),
            )

        def pointer_position(self) -> tuple[int, int] | None:
            return (1840, 340)

    rt_mac = _MacDisjointRt()
    rt_mac.system = "darwin"
    cfg = AppSettings(safety=SafetySettings(mode="autonomous"))
    srv, task, port = await _run_with_server(
        create_gateway_app(
            cfg,
            planner=ScriptedPlanner(
                [DesktopAction(kind=ActionKind.SCROLL, delta_y=-3), DesktopAction(ActionKind.DONE)]
            ),
        )
    )
    try:
        with patch.dict(sys.modules, {"Quartz": _FakeQuartz}):
            ctrl = MySkyController(rt_mac, cfg)
            summary = await asyncio.wait_for(
                ctrl.run_goal("scroll down", gateway_url=f"ws://127.0.0.1:{port}/ws/session"),
                timeout=10.0,
            )
    finally:
        srv.should_exit = True
        await task

    assert summary.completed is False
    assert summary.reason == "blocked: foreground window outside target display"
    assert mac_events == []

    # 3) Linux X11 E2E (both directions: right Browser on left screen, left Writer on right screen).
    async def _check_x11_disjoint(
        disp_bounds: tuple[int, int, int, int],
        win_geom: str,
        win_title: str,
    ) -> None:
        x11_input_cmds: list[list[str]] = []

        def _fake_x11_run(argv: list[str], **_kw: Any) -> Any:
            if argv[:2] == ["xdotool", "getwindowgeometry"]:
                return SimpleNamespace(returncode=0, stdout=win_geom)
            if argv[:2] == ["xdotool", "getmouselocation"]:
                return SimpleNamespace(returncode=0, stdout="X=100\nY=100\n")
            x11_input_cmds.append(list(argv))
            return SimpleNamespace(returncode=0, stdout="")

        class _X11DisjointRt(LocalDesktopRuntime):
            def capture_image(self) -> Any:
                return screen.capture_image()

            def screen_bounds(self) -> tuple[int, int, int, int]:
                return disp_bounds

            def foreground_window(self) -> WindowInfo:
                return WindowInfo(
                    title=win_title, app_name=win_title, window_id="x11:77", readable=True
                )

        rt_x = _X11DisjointRt()
        rt_x.system = "linux"
        srv_x, task_x, port_x = await _run_with_server(
            create_gateway_app(
                cfg,
                planner=ScriptedPlanner(
                    [
                        DesktopAction(kind=ActionKind.SCROLL, delta_y=-3),
                        DesktopAction(ActionKind.DONE),
                    ]
                ),
            )
        )
        try:
            with (
                patch.object(
                    desktop_mod,
                    "subprocess",
                    SimpleNamespace(run=_fake_x11_run, PIPE=-1, DEVNULL=-3),
                ),
                patch.object(desktop_mod.shutil, "which", lambda _n: "/usr/bin/xdotool"),
            ):
                ctrl_x = MySkyController(rt_x, cfg)
                summary_x = await asyncio.wait_for(
                    ctrl_x.run_goal(
                        "scroll down", gateway_url=f"ws://127.0.0.1:{port_x}/ws/session"
                    ),
                    timeout=10.0,
                )
        finally:
            srv_x.should_exit = True
            await task_x

        assert summary_x.completed is False
        assert summary_x.reason == "blocked: foreground window outside target display"
        assert x11_input_cmds == []

    for disp_bounds, win_geom, win_title in [
        ((0, 0, 1280, 720), "X=1400\nY=40\nWIDTH=880\nHEIGHT=600\n", "Browser"),
        ((1280, 0, 1280, 720), "X=120\nY=40\nWIDTH=880\nHEIGHT=600\n", "Writer"),
    ]:
        await _check_x11_disjoint(disp_bounds, win_geom, win_title)


@pytest.mark.asyncio
async def test_x11_scroll_skips_redundant_mousemove_and_keeps_recheck() -> None:
    """Issue #13 (P1-C): skip xdotool mousemove --sync when pointer is already at target, keeping recheck."""
    from types import SimpleNamespace

    from mysky.runtime import desktop as desktop_mod
    from mysky.runtime.base import WindowInfo

    screen = VirtualDesktopRuntime()
    cfg = AppSettings(safety=SafetySettings(mode="autonomous", takeover_mouse_threshold_px=40))

    # 1) Consecutive targetless scrolls (down, down, up): only step 1 runs mousemove; steps 2-3 skip it.
    cursor = [100, 100]
    cmds: list[list[str]] = []
    frame_idx = [0]

    class _X11ScrollRt(LocalDesktopRuntime):
        def capture_image(self) -> Any:
            frame_idx[0] += 1
            img = screen.capture_image().copy()
            img.putpixel((frame_idx[0] * 12, 12), (0, 255, 0))
            return img

        def screen_bounds(self) -> tuple[int, int, int, int]:
            return (0, 0, 1280, 720)

        def foreground_window(self) -> WindowInfo:
            return WindowInfo(
                title="Browser", app_name="Browser", window_id="x11:88", readable=True
            )

        def pointer_position(self) -> tuple[int, int] | None:
            return (cursor[0], cursor[1])

    def _fake_run(argv: list[str], **_kw: Any) -> Any:
        cmds.append(list(argv))
        if argv[:2] == ["xdotool", "getwindowgeometry"]:
            return SimpleNamespace(returncode=0, stdout="X=80\nY=50\nWIDTH=800\nHEIGHT=600\n")
        if argv[:2] == ["xdotool", "mousemove"]:
            cursor[0], cursor[1] = int(argv[-2]), int(argv[-1])
        return SimpleNamespace(returncode=0, stdout="")

    rt = _X11ScrollRt()
    rt.system = "linux"
    srv, task, port = await _run_with_server(
        create_gateway_app(
            cfg,
            planner=ScriptedPlanner(
                [
                    DesktopAction(kind=ActionKind.SCROLL, delta_y=-2),
                    DesktopAction(kind=ActionKind.SCROLL, delta_y=-2),
                    DesktopAction(kind=ActionKind.SCROLL, delta_y=2),
                    DesktopAction(kind=ActionKind.DONE, reason="done_scrolls"),
                ]
            ),
        )
    )
    try:
        with (
            patch.object(
                desktop_mod, "subprocess", SimpleNamespace(run=_fake_run, PIPE=-1, DEVNULL=-3)
            ),
            patch.object(desktop_mod.shutil, "which", lambda _n: "/usr/bin/xdotool"),
        ):
            ctrl = MySkyController(rt, cfg)
            summary = await asyncio.wait_for(
                ctrl.run_goal("page down and up", gateway_url=f"ws://127.0.0.1:{port}/ws/session"),
                timeout=10.0,
            )
    finally:
        srv.should_exit = True
        await task

    assert summary.completed is True
    assert summary.reason == "done_scrolls"
    move_cmds = [c for c in cmds if c[:2] == ["xdotool", "mousemove"]]
    click_cmds = [c for c in cmds if c[:2] == ["xdotool", "click"]]
    assert move_cmds == [["xdotool", "mousemove", "--sync", "480", "350"]]
    assert click_cmds == [
        ["xdotool", "click", "--repeat", "2", "5"],
        ["xdotool", "click", "--repeat", "2", "5"],
        ["xdotool", "click", "--repeat", "2", "4"],
    ]

    # 2) Starting already at window center (480, 350): zero mousemove calls, wheel still fires.
    cmds.clear()
    cursor[:] = [480, 350]
    srv2, task2, port2 = await _run_with_server(
        create_gateway_app(
            cfg,
            planner=ScriptedPlanner(
                [
                    DesktopAction(kind=ActionKind.SCROLL, delta_y=-3),
                    DesktopAction(kind=ActionKind.DONE, reason="already_centered"),
                ]
            ),
        )
    )
    try:
        with (
            patch.object(
                desktop_mod, "subprocess", SimpleNamespace(run=_fake_run, PIPE=-1, DEVNULL=-3)
            ),
            patch.object(desktop_mod.shutil, "which", lambda _n: "/usr/bin/xdotool"),
        ):
            ctrl2 = MySkyController(rt, cfg)
            summary2 = await asyncio.wait_for(
                ctrl2.run_goal("scroll centered", gateway_url=f"ws://127.0.0.1:{port2}/ws/session"),
                timeout=10.0,
            )
    finally:
        srv2.should_exit = True
        await task2

    assert summary2.completed is True
    assert [c for c in cmds if c[:2] == ["xdotool", "mousemove"]] == []
    assert [c for c in cmds if c[:2] == ["xdotool", "click"]] == [
        ["xdotool", "click", "--repeat", "3", "5"]
    ]

    # 3) Even when mousemove is skipped, _recheck_before_input still blocks cancel / focus / takeover.
    async def _check_skip_move_recheck(mode: str) -> None:
        mode_cmds: list[list[str]] = []
        mode_cursor = [480, 350]
        mode_protected = False
        recheck_triggered = False

        class _SkipMoveRecheckRt(LocalDesktopRuntime):
            def capture_image(self) -> Any:
                return screen.capture_image()

            def screen_bounds(self) -> tuple[int, int, int, int]:
                return (0, 0, 1280, 720)

            def foreground_window(self) -> WindowInfo:
                return WindowInfo(
                    title="1Password" if mode_protected else "Browser",
                    app_name="1Password" if mode_protected else "Browser",
                    window_id="x11:88",
                    readable=True,
                )

            def pointer_position(self) -> tuple[int, int] | None:
                return (mode_cursor[0], mode_cursor[1])

            def _recheck_before_input(
                self, expected_pointer: tuple[int, int] | None = None
            ) -> None:
                nonlocal mode_protected, recheck_triggered
                assert expected_pointer == (480, 350)
                recheck_triggered = True
                if mode == "cancel":
                    ctrl_m.cancel()
                elif mode == "focus":
                    mode_protected = True
                elif mode == "manual":
                    mode_cursor[:] = [20, 20]
                super()._recheck_before_input(expected_pointer)

        def _fake_mode_run(argv: list[str], **_kw: Any) -> Any:
            mode_cmds.append(list(argv))
            if argv[:2] == ["xdotool", "getwindowgeometry"]:
                return SimpleNamespace(returncode=0, stdout="X=80\nY=50\nWIDTH=800\nHEIGHT=600\n")
            return SimpleNamespace(returncode=0, stdout="")

        rt_m = _SkipMoveRecheckRt()
        rt_m.system = "linux"
        ctrl_m = MySkyController(rt_m, cfg)
        srv_m, task_m, port_m = await _run_with_server(
            create_gateway_app(
                cfg,
                planner=ScriptedPlanner(
                    [
                        DesktopAction(kind=ActionKind.SCROLL, delta_y=-2),
                        DesktopAction(ActionKind.DONE),
                    ]
                ),
            )
        )
        try:
            with (
                patch.object(
                    desktop_mod,
                    "subprocess",
                    SimpleNamespace(run=_fake_mode_run, PIPE=-1, DEVNULL=-3),
                ),
                patch.object(desktop_mod.shutil, "which", lambda _n: "/usr/bin/xdotool"),
            ):
                summary_m = await asyncio.wait_for(
                    ctrl_m.run_goal(
                        f"scroll-{mode}", gateway_url=f"ws://127.0.0.1:{port_m}/ws/session"
                    ),
                    timeout=10.0,
                )
        finally:
            srv_m.should_exit = True
            await task_m

        assert recheck_triggered is True, mode
        assert summary_m.completed is False, mode
        assert [c for c in mode_cmds if c[:2] == ["xdotool", "mousemove"]] == [], mode
        assert [c for c in mode_cmds if c[:2] == ["xdotool", "click"]] == [], mode

    for mode in ("cancel", "focus", "manual"):
        await _check_skip_move_recheck(mode)


@pytest.mark.asyncio
async def test_macos_same_pid_independent_small_window_switch_blocks_pre_and_post_approval() -> (
    None
):
    """Issue #17 (P1-A): independent same-PID small windows never collapse into the back window."""
    import sys
    from types import SimpleNamespace

    def _cg_win(
        wid: int,
        title: str | None,
        bounds: tuple[int, int, int, int],
        *,
        pid: int = 340,
        owner: str = "Google Chrome",
    ) -> dict[str, Any]:
        x, y, w, h = bounds
        return {
            "kCGWindowLayer": 0,
            "kCGWindowAlpha": 1.0,
            "kCGWindowOwnerPID": pid,
            "kCGWindowOwnerName": owner,
            "kCGWindowName": title,
            "kCGWindowNumber": wid,
            "kCGWindowBounds": {
                "X": float(x),
                "Y": float(y),
                "Width": float(w),
                "Height": float(h),
            },
        }

    class _FakeApp:
        def processIdentifier(self) -> int:
            return 340

        def localizedName(self) -> str:
            return "Google Chrome"

        def bundleIdentifier(self) -> str:
            return "com.google.Chrome"

    class _FakeWS:
        @classmethod
        def sharedWorkspace(cls) -> Any:
            return cls()

        def frontmostApplication(self) -> Any:
            return _FakeApp()

    screen = VirtualDesktopRuntime()
    cases: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
        (
            "same_title_new_tab",
            _cg_win(701, "新建标签页", (0, 0, 1440, 900)),
            _cg_win(702, "新建标签页", (240, 110, 850, 560)),
        ),
        (
            "same_title_sheet",
            _cg_win(701, "项目表", (0, 0, 1280, 720)),
            _cg_win(702, "项目表", (200, 100, 740, 450)),
        ),
        (
            "untitled_empty",
            _cg_win(701, "", (0, 0, 1440, 900)),
            _cg_win(702, "", (240, 110, 850, 560)),
        ),
        (
            "untitled_none",
            _cg_win(701, None, (0, 0, 1280, 720)),
            _cg_win(702, None, (220, 100, 680, 470)),
        ),
    ]

    class _MacSwapRt(LocalDesktopRuntime):
        def __init__(self, sink: list[DesktopAction]) -> None:
            super().__init__()
            self.system = "darwin"
            self._sink = sink

        def capture_image(self) -> Any:
            return screen.capture_image()

        def screen_bounds(self) -> tuple[int, int, int, int]:
            return (0, 0, 1440, 900)

        def pointer_position(self) -> tuple[int, int] | None:
            return (400, 300)

        def prepare_action(self, action: DesktopAction) -> dict[str, Any] | None:
            _ = action
            return None

        def dispatch(self, action: DesktopAction, action_id: str) -> ExecutionReceipt:
            self._sink.append(action)
            return ExecutionReceipt(action_id=action_id, ok=True, detail="ok")

    class _SwitchDuringPlan(VisionPlanner):
        model_name = "switch-during-plan"

        def __init__(
            self, target_list: list[dict[str, Any]], next_rows: list[dict[str, Any]]
        ) -> None:
            self._target_list = target_list
            self._next_rows = next_rows

        async def plan(self, ctx: Any) -> PlannerResult:
            _ = ctx
            self._target_list[:] = list(self._next_rows)
            return PlannerResult(
                action=DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
                latency_ms=5.0,
                model=self.model_name,
                raw_text="{}",
            )

    for label, win_big, win_small in cases:
        for direction, before_rows, after_rows in (
            ("big_to_small", [win_big, win_small], [win_small, win_big]),
            ("small_to_big", [win_small, win_big], [win_big, win_small]),
        ):
            # 1) Switch during confirmation (post-approval check must block with zero inputs).
            win_list = list(before_rows)
            dispatched: list[DesktopAction] = []
            fake_appkit = SimpleNamespace(NSWorkspace=_FakeWS)
            fake_quartz = SimpleNamespace(
                kCGWindowListOptionOnScreenOnly=1,
                kCGWindowListExcludeDesktopElements=16,
                kCGNullWindowID=0,
                CGWindowListCopyWindowInfo=lambda _o, _n, wl=win_list: list(wl),
            )

            confirm_called = [0]

            def _confirm_and_switch(
                _action: DesktopAction,
                _reason: str,
                *,
                wl: list[dict[str, Any]] = win_list,
                nxt: list[dict[str, Any]] = after_rows,
                cc: list[int] = confirm_called,
            ) -> bool:
                cc[0] += 1
                wl[:] = list(nxt)
                return True

            rt = _MacSwapRt(dispatched)
            cfg = AppSettings()  # default supervised mode
            planner = ScriptedPlanner(
                [
                    DesktopAction(
                        kind=ActionKind.TYPE_TEXT,
                        text="测试",
                        replace=True,
                        risk="destructive",
                    )
                ]
            )
            srv, task, port = await _run_with_server(create_gateway_app(cfg, planner=planner))
            try:
                with patch.dict(sys.modules, {"AppKit": fake_appkit, "Quartz": fake_quartz}):
                    ctrl = MySkyController(rt, cfg, confirm_callback=_confirm_and_switch)
                    summary = await asyncio.wait_for(
                        ctrl.run_goal("替换文字", gateway_url=f"ws://127.0.0.1:{port}/ws/session"),
                        timeout=10.0,
                    )
            finally:
                srv.should_exit = True
                await task

            assert confirm_called[0] == 1, f"{label}/{direction} confirm callback must run"
            assert summary.completed is False, f"{label}/{direction} confirm swap must block"
            assert "foreground window changed during pre-dispatch check" in summary.reason
            assert dispatched == [], f"{label}/{direction} dispatched inputs after confirm swap"

            # 2) Switch during VLM planning (pre-approval check must block with zero inputs).
            plan_win_list = list(before_rows)
            plan_dispatched: list[DesktopAction] = []
            plan_quartz = SimpleNamespace(
                kCGWindowListOptionOnScreenOnly=1,
                kCGWindowListExcludeDesktopElements=16,
                kCGNullWindowID=0,
                CGWindowListCopyWindowInfo=lambda _o, _n, wl=plan_win_list: list(wl),
            )

            rt_plan = _MacSwapRt(plan_dispatched)
            srv2, task2, port2 = await _run_with_server(
                create_gateway_app(cfg, planner=_SwitchDuringPlan(plan_win_list, after_rows))
            )
            try:
                with patch.dict(sys.modules, {"AppKit": fake_appkit, "Quartz": plan_quartz}):
                    ctrl2 = MySkyController(rt_plan, cfg, confirm_callback=lambda _a, _r: True)
                    summary2 = await asyncio.wait_for(
                        ctrl2.run_goal(
                            "点击按钮", gateway_url=f"ws://127.0.0.1:{port2}/ws/session"
                        ),
                        timeout=10.0,
                    )
            finally:
                srv2.should_exit = True
                await task2

            assert summary2.completed is False, f"{label}/{direction} planning swap must block"
            assert "foreground window changed since screenshot capture" in summary2.reason
            assert plan_dispatched == [], f"{label}/{direction} dispatched inputs after plan swap"

    # 3) Stable non-switching smaller independent window completes supervised replace normally.
    stable_big = _cg_win(701, "新建标签页", (0, 0, 1440, 900))
    stable_small = _cg_win(702, "新建标签页", (240, 110, 850, 560))
    stable_list = [stable_small, stable_big]
    stable_dispatched: list[DesktopAction] = []
    fake_appkit = SimpleNamespace(NSWorkspace=_FakeWS)
    stable_quartz = SimpleNamespace(
        kCGWindowListOptionOnScreenOnly=1,
        kCGWindowListExcludeDesktopElements=16,
        kCGNullWindowID=0,
        CGWindowListCopyWindowInfo=lambda _o, _n: list(stable_list),
    )

    rt_stable = _MacSwapRt(stable_dispatched)
    cfg_sup = AppSettings()
    stable_confirms = [0]

    def _approve_stable(_action: DesktopAction, _reason: str) -> bool:
        stable_confirms[0] += 1
        return True

    planner_stable = ScriptedPlanner(
        [
            DesktopAction(
                kind=ActionKind.TYPE_TEXT,
                text="测试",
                replace=True,
                risk="destructive",
            ),
            DesktopAction(kind=ActionKind.DONE, reason="replaced"),
        ]
    )
    srv3, task3, port3 = await _run_with_server(create_gateway_app(cfg_sup, planner=planner_stable))
    try:
        with patch.dict(sys.modules, {"AppKit": fake_appkit, "Quartz": stable_quartz}):
            fg_small = rt_stable.foreground_window()
            assert fg_small.window_id == "cgwin:340:702"
            assert fg_small.bounds == (240, 110, 850, 560)
            ctrl3 = MySkyController(rt_stable, cfg_sup, confirm_callback=_approve_stable)
            summary3 = await asyncio.wait_for(
                ctrl3.run_goal("替换文字", gateway_url=f"ws://127.0.0.1:{port3}/ws/session"),
                timeout=10.0,
            )
    finally:
        srv3.should_exit = True
        await task3

    assert stable_confirms[0] == 1
    assert summary3.completed is True
    assert [a.kind for a in stable_dispatched] == [ActionKind.TYPE_TEXT, ActionKind.DONE]
    assert stable_dispatched[0].text == "测试"

    # 4) Translate bubble appearing during approval invalidates old approval & re-observes safely.
    main_doc = _cg_win(701, "Wikimedia Status", (0, 25, 1440, 875))
    trans_pop = _cg_win(799, "Translate this page?", (1060, 80, 320, 160))
    bubble_list = [main_doc]
    bubble_dispatched: list[DesktopAction] = []
    confirm_calls = [0]
    bubble_quartz = SimpleNamespace(
        kCGWindowListOptionOnScreenOnly=1,
        kCGWindowListExcludeDesktopElements=16,
        kCGNullWindowID=0,
        CGWindowListCopyWindowInfo=lambda _o, _n: list(bubble_list),
    )

    def _confirm_popup(_action: DesktopAction, _reason: str) -> bool:
        confirm_calls[0] += 1
        if confirm_calls[0] == 1:
            bubble_list[:] = [trans_pop, main_doc]
            return True
        return False

    rt_bub = _MacSwapRt(bubble_dispatched)
    planner_bub = ScriptedPlanner(
        [
            DesktopAction(
                kind=ActionKind.TYPE_TEXT,
                text="first",
                replace=True,
                risk="destructive",
            ),
            DesktopAction(
                kind=ActionKind.TYPE_TEXT,
                text="second",
                replace=True,
                risk="destructive",
            ),
        ]
    )
    srv4, task4, port4 = await _run_with_server(create_gateway_app(cfg_sup, planner=planner_bub))
    try:
        with patch.dict(sys.modules, {"AppKit": fake_appkit, "Quartz": bubble_quartz}):
            ctrl4 = MySkyController(rt_bub, cfg_sup, confirm_callback=_confirm_popup)
            summary4 = await asyncio.wait_for(
                ctrl4.run_goal("替换文字", gateway_url=f"ws://127.0.0.1:{port4}/ws/session"),
                timeout=10.0,
            )
    finally:
        srv4.should_exit = True
        await task4

    assert confirm_calls[0] == 2
    assert bubble_dispatched == []
    assert summary4.completed is False


@pytest.mark.asyncio
async def test_macos_smaller_foreground_window_scroll_bounds_and_transient_bubble_invariants() -> (
    None
):
    """Issue #17 (P1-A): smaller foreground windows keep own bounds; real bubbles keep invariants."""
    import sys
    from types import SimpleNamespace

    def _cg_win(
        wid: int,
        title: str | None,
        bounds: tuple[int, int, int, int],
        *,
        pid: int = 300,
        owner: str = "Google Chrome",
    ) -> dict[str, Any]:
        x, y, w, h = bounds
        return {
            "kCGWindowLayer": 0,
            "kCGWindowAlpha": 1.0,
            "kCGWindowOwnerPID": pid,
            "kCGWindowOwnerName": owner,
            "kCGWindowName": title,
            "kCGWindowNumber": wid,
            "kCGWindowBounds": {
                "X": float(x),
                "Y": float(y),
                "Width": float(w),
                "Height": float(h),
            },
        }

    class _FakeApp:
        def processIdentifier(self) -> int:
            return 300

        def localizedName(self) -> str:
            return "Google Chrome"

        def bundleIdentifier(self) -> str:
            return "com.google.Chrome"

    class _FakeWS:
        @classmethod
        def sharedWorkspace(cls) -> Any:
            return cls()

        def frontmostApplication(self) -> Any:
            return _FakeApp()

    win_list: list[dict[str, Any]] = []
    fake_appkit = SimpleNamespace(NSWorkspace=_FakeWS)
    fake_quartz = SimpleNamespace(
        kCGWindowListOptionOnScreenOnly=1,
        kCGWindowListExcludeDesktopElements=16,
        kCGNullWindowID=0,
        CGWindowListCopyWindowInfo=lambda _o, _n: list(win_list),
    )

    rt = LocalDesktopRuntime()
    rt.system = "darwin"
    scroll_action = DesktopAction(kind=ActionKind.SCROLL, delta_y=-3)

    # 1) Smaller independent foreground windows over fullscreen same-PID windows keep own id/bounds.
    scroll_cases = [
        (
            (0, 0, 1280, 720),
            _cg_win(801, "用户手册", (10, 40, 520, 540)),
            _cg_win(800, "新闻主页", (0, 0, 1280, 720)),
            (270, 310),
        ),
        (
            (0, 0, 1280, 720),
            _cg_win(802, "侧边文档", (750, 110, 510, 525)),
            _cg_win(800, "新闻主页", (0, 0, 1280, 720)),
            (1005, 372),
        ),
        (
            (0, 0, 1920, 1080),
            _cg_win(803, "阅读窗口", (40, 80, 820, 650)),
            _cg_win(800, "新闻主页", (0, 0, 1920, 1080)),
            (450, 405),
        ),
        (
            (0, 0, 1920, 1080),
            _cg_win(804, "工作区", (100, 120, 950, 540)),
            _cg_win(800, "新闻主页", (0, 0, 1920, 1080)),
            (575, 390),
        ),
    ]
    with patch.dict(sys.modules, {"AppKit": fake_appkit, "Quartz": fake_quartz}):
        for screen_b, front_win, back_win, expected_pt in scroll_cases:
            win_list[:] = [front_win, back_win]
            fg = rt.foreground_window()
            exp_wid = f"cgwin:300:{front_win['kCGWindowNumber']}"
            fb = front_win["kCGWindowBounds"]
            exp_bounds = (int(fb["X"]), int(fb["Y"]), int(fb["Width"]), int(fb["Height"]))
            assert fg.readable is True
            assert fg.window_id == exp_wid
            assert fg.title == front_win["kCGWindowName"]
            assert fg.bounds == exp_bounds
            with rt.pin_screen_bounds(screen_b), rt.pin_action_prep({"_expected_window": fg}):
                prep = rt.prepare_action(scroll_action)
            assert prep == {"scroll_target_px": expected_pt}

        # 2) Positive controls: small translate bubbles (320x160 & 220x108), bottom status strip
        #    (ch <= 36), and two-layer [strip, translate, main] anchor to main and keep titles.
        main_1280 = _cg_win(900, "Wikimedia Status", (0, 0, 1280, 720))
        trans_small = _cg_win(901, "Translate this page?", (980, 80, 220, 108))
        trans_med = _cg_win(902, "Translate this page?", (920, 80, 320, 160))
        strip_36 = _cg_win(903, "", (0, 684, 400, 36))
        save_pwd = _cg_win(904, "Save password?", (910, 80, 330, 182))
        other_pid = _cg_win(950, "Other App", (300, 150, 600, 400), pid=450, owner="Notes")

        for bubble in (trans_small, trans_med):
            win_list[:] = [bubble, main_1280]
            fg_t = rt.foreground_window()
            assert fg_t.window_id == "cgwin:300:900"
            assert fg_t.title == "Wikimedia Status | Translate this page?"
            assert fg_t.bounds == (0, 0, 1280, 720)

        win_list[:] = [strip_36, main_1280]
        fg_s = rt.foreground_window()
        assert fg_s.window_id == "cgwin:300:900"
        assert fg_s.title == "Wikimedia Status"
        assert fg_s.bounds == (0, 0, 1280, 720)

        win_list[:] = [strip_36, trans_small, main_1280]
        fg_stack = rt.foreground_window()
        assert fg_stack.window_id == "cgwin:300:900"
        assert fg_stack.title == "Wikimedia Status | Translate this page?"
        assert fg_stack.bounds == (0, 0, 1280, 720)

        # 3) Protected bubble ("Save password?", 330x182) alone and stacked triggers hard block.
        guard = SafetyGuard(SafetySettings(mode="autonomous"))
        for rows in ([save_pwd, main_1280], [strip_36, save_pwd, main_1280]):
            win_list[:] = rows
            fg_p = rt.foreground_window()
            assert fg_p.window_id == "cgwin:300:900"
            assert fg_p.title == "Wikimedia Status | Save password?"
            assert MySkyController._window_is_protected(guard, fg_p) is not None

        # 4) Cross-PID occlusion [translate, other_pid, main] NEVER crosses PID boundary.
        win_list[:] = [trans_small, other_pid, main_1280]
        fg_xpid = rt.foreground_window()
        assert fg_xpid.window_id == "cgwin:300:901"
        assert fg_xpid.title == "Translate this page?"
        assert fg_xpid.bounds == (980, 80, 220, 108)

    # 5) Controller E2E: targetless scroll lands inside smaller foreground window (270, 310).
    cursor_px = [1200, 680]
    events: list[tuple[str, Any]] = []
    screen = VirtualDesktopRuntime()
    front_manual = _cg_win(801, "用户手册", (10, 40, 520, 540))
    back_news = _cg_win(800, "新闻主页", (0, 0, 1280, 720))

    class _FakeQuartzScroll:
        kCGWindowListOptionOnScreenOnly = 1
        kCGWindowListExcludeDesktopElements = 16
        kCGNullWindowID = 0
        kCGEventMouseMoved = 5
        kCGMouseButtonLeft = 0
        kCGHIDEventTap = 0
        kCGScrollEventUnitLine = 1

        @staticmethod
        def CGWindowListCopyWindowInfo(_o: int, _n: int) -> list[dict[str, Any]]:
            return [front_manual, back_news]

        @staticmethod
        def CGEventCreateMouseEvent(_src: Any, ev_type: int, pt: tuple[float, float], _btn: int):
            return ("move", ev_type, pt)

        @staticmethod
        def CGWarpMouseCursorPosition(pt: tuple[float, float]) -> int:
            cursor_px[0], cursor_px[1] = round(pt[0]), round(pt[1])
            events.append(("warp", (cursor_px[0], cursor_px[1])))
            return 0

        @staticmethod
        def CGAssociateMouseAndMouseCursorPosition(_connected: bool) -> int:
            return 0

        @staticmethod
        def CGEventCreateScrollWheelEvent(_src: Any, _unit: int, _cnt: int, dy: int, dx: int):
            return ("scroll", dx, dy, tuple(cursor_px))

        @staticmethod
        def CGEventPost(_tap: int, ev: Any) -> None:
            events.append(("post", ev))

    class _MacSmallScrollRt(LocalDesktopRuntime):
        def capture_image(self) -> Any:
            return screen.capture_image()

        def screen_bounds(self) -> tuple[int, int, int, int]:
            return (0, 0, 1280, 720)

        def pointer_position(self) -> tuple[int, int] | None:
            return (cursor_px[0], cursor_px[1])

    rt_scroll = _MacSmallScrollRt()
    rt_scroll.system = "darwin"
    cfg_auto = AppSettings(safety=SafetySettings(mode="autonomous"))
    planner_scroll = ScriptedPlanner(
        [
            DesktopAction(kind=ActionKind.SCROLL, delta_y=-3),
            DesktopAction(kind=ActionKind.DONE, reason="scrolled small window"),
        ]
    )
    srv, task, port = await _run_with_server(create_gateway_app(cfg_auto, planner=planner_scroll))
    try:
        with patch.dict(sys.modules, {"AppKit": fake_appkit, "Quartz": _FakeQuartzScroll}):
            ctrl = MySkyController(rt_scroll, cfg_auto)
            summary = await asyncio.wait_for(
                ctrl.run_goal("向下滚动", gateway_url=f"ws://127.0.0.1:{port}/ws/session"),
                timeout=10.0,
            )
    finally:
        srv.should_exit = True
        await task

    assert summary.completed is True
    scroll_posts = [ev for tag, ev in events if tag == "post" and ev[0] == "scroll"]
    assert scroll_posts == [("scroll", 0, -3, (270, 310))]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode", ["resolved", "not_found", "cancel_during_lookup", "protected_during_lookup"]
)
async def test_macos_open_app_prepares_before_safety_and_cancels_zero_subprocess(
    tmp_path: Any,
    mode: str,
) -> None:
    """macOS open_app resolves bundle path in prepare_action and launches zero subprocesses on cancel/block."""
    import plistlib
    import sys
    from types import SimpleNamespace

    from mysky.runtime import desktop as desktop_mod
    from mysky.runtime.base import WindowInfo

    apps_dir = tmp_path / "Applications"
    notes = apps_dir / "Notes.app"
    (notes / "Contents" / "Resources" / "zh-Hans.lproj").mkdir(parents=True)
    (notes / "Contents" / "Info.plist").write_bytes(plistlib.dumps({"CFBundleName": "Notes"}))
    (notes / "Contents" / "Resources" / "zh-Hans.lproj" / "InfoPlist.strings").write_bytes(
        '"CFBundleDisplayName" = "备忘录";\n'.encode("utf-16")
    )

    screen = VirtualDesktopRuntime()
    fg_state = {"title": "Desktop", "app": "Finder"}
    ctrl_box: list[MySkyController] = []
    resolve_calls: list[str] = []
    ran_cmds: list[list[str]] = []
    orig_resolve = LocalDesktopRuntime._resolve_macos_open_cmd

    class _OpenAppRt(LocalDesktopRuntime):
        def capture_image(self) -> Any:
            return screen.capture_image()

        def screen_bounds(self) -> tuple[int, int, int, int]:
            return (0, 0, 1280, 720)

        def foreground_window(self) -> WindowInfo:
            return WindowInfo(
                title=fg_state["title"],
                app_name=fg_state["app"],
                owner_name=fg_state["app"],
                window_id="cgdesktop:659",
                readable=True,
            )

        def pointer_position(self) -> tuple[int, int] | None:
            return (200, 200)

        @classmethod
        def _resolve_macos_open_cmd(cls, raw_target: str) -> list[str] | None:
            resolve_calls.append(raw_target)
            if mode == "cancel_during_lookup" and ctrl_box:
                ctrl_box[0].cancel()
            elif mode == "protected_during_lookup":
                fg_state["title"] = "1Password"
                fg_state["app"] = "1Password"
            return orig_resolve.__func__(cls, raw_target)

    rt = _OpenAppRt()
    rt.system = "darwin"
    cfg = AppSettings(safety=SafetySettings(mode="autonomous"))
    ctrl = MySkyController(rt, cfg)
    ctrl_box.append(ctrl)
    target_text = "-b com.evil" if mode == "not_found" else "备忘录"
    actions = [
        DesktopAction(kind=ActionKind.OPEN_APP, text=target_text),
        DesktopAction(kind=ActionKind.DONE),
    ]
    srv, task, port = await _run_with_server(
        create_gateway_app(cfg, planner=ScriptedPlanner(actions))
    )
    try:
        with (
            patch.object(_OpenAppRt, "_macos_app_search_dirs", return_value=(str(apps_dir),)),
            patch.dict(sys.modules, {"Quartz": SimpleNamespace(), "AppKit": SimpleNamespace()}),
            patch.object(
                desktop_mod,
                "subprocess",
                SimpleNamespace(
                    run=lambda argv, **_kw: (
                        ran_cmds.append(list(argv)),
                        SimpleNamespace(returncode=0, stdout=""),
                    )[1],
                    PIPE=-1,
                    DEVNULL=-3,
                ),
            ),
        ):
            summary = await asyncio.wait_for(
                ctrl.run_goal(f"open-{mode}", gateway_url=f"ws://127.0.0.1:{port}/ws/session"),
                timeout=5.0,
            )
    finally:
        srv.should_exit = True
        await task

    assert resolve_calls == [target_text], f"expected single prepare_action lookup: {resolve_calls}"
    if mode == "resolved":
        assert summary.completed is True
        assert ran_cmds == [["open", str(notes)]]
    elif mode == "not_found":
        assert summary.completed is True
        assert ran_cmds == []
        assert summary.receipts[0].ok is False
        assert summary.receipts[0].detail == "app_not_found:try_canonical_name_or_https_url"
    elif mode == "cancel_during_lookup":
        assert summary.completed is False and summary.reason == "cancelled"
        assert ran_cmds == []
    else:
        assert summary.completed is False and "protected" in summary.reason.lower()
        assert ran_cmds == []


def test_safety_guard_reset_loop_state_preserves_pointer_and_policy() -> None:
    guard = SafetyGuard(
        SafetySettings(mode="supervised", loop_repeat_limit=3, takeover_mouse_threshold_px=40)
    )
    guard.record_dispatched_pointer((500, 500))
    click = DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500))

    v1 = guard.check_action(click, window_title="Editor", frame_digest="d1")
    v2 = guard.check_action(click, window_title="Editor", frame_digest="d1")
    assert v1.allowed is True and v2.allowed is True

    # Resetting loop state clears repeat counters while preserving pointer baseline and policy.
    guard.reset_loop_state()
    v3 = guard.check_action(click, window_title="Editor", frame_digest="d1")
    v4 = guard.check_action(click, window_title="Editor", frame_digest="d1")
    v5 = guard.check_action(click, window_title="Editor", frame_digest="d1")
    assert v3.allowed is True and v4.allowed is True
    assert v5.allowed is False and v5.blocked is True and "loop guard" in v5.reason.lower()

    assert guard.detect_human_takeover((600, 500)) is True
    assert guard.is_protected_window("1Password — Vault") is True
    assert guard.settings.mode == "supervised"


@pytest.mark.asyncio
async def test_controller_live_barge_in_resume_and_auto_resume_preserve_revision() -> None:
    # 1) Barge-in & resume during WAIT(5000ms) keeps revision=1 and completes quickly.
    wait_started = asyncio.Event()
    barge_acked = asyncio.Event()
    seen_msgs_a: list[dict[str, Any]] = []

    async def _wait_barge_gw(ws: Any) -> None:
        await ws.send(
            json.dumps(
                {
                    "type": "welcome",
                    "session_id": "duplex-wait",
                    "live_steering": True,
                    "duplex_streaming": True,
                }
            )
        )
        seq = 0
        turn_n = 0
        resumed = False
        async for raw in ws:
            msg = json.loads(raw)
            seen_msgs_a.append(msg)
            mtype = msg["type"]
            if mtype == "goal.set":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.ack",
                            "session_id": "duplex-wait",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "frame.push":
                seq = msg["frame_seq"]
                await ws.send(json.dumps({"type": "frame.ack", "frame_seq": seq}))
                if msg.get("trigger") == "passive":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "turn.silent",
                                "session_id": "duplex-wait",
                                "revision": 1,
                                "frame_seq": seq,
                            }
                        )
                    )
            elif mtype == "turn.request":
                turn_n += 1
                if turn_n == 1:
                    action: dict[str, Any] = {"action": "wait", "duration_ms": 5000}
                    wait_started.set()
                elif resumed and turn_n == 2:
                    action = {"action": "click", "x": 500, "y": 500}
                else:
                    action = {"action": "done", "reason": "resumed_ok"}
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": "duplex-wait",
                            "revision": msg["revision"],
                            "frame_seq": seq,
                            "action_id": f"a-{turn_n}",
                            "action": action,
                        }
                    )
                )
            elif mtype == "goal.barge_in":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.barge_in.ack",
                            "session_id": "duplex-wait",
                            "revision": msg["revision"],
                        }
                    )
                )
                barge_acked.set()
            elif mtype == "goal.resume":
                resumed = True
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.resumed",
                            "session_id": "duplex-wait",
                            "revision": msg["revision"],
                        }
                    )
                )

    rt_a = VirtualDesktopRuntime()
    cfg_a = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="autonomous", max_steps=6),
    )
    ctrl_a = MySkyController(rt_a, cfg_a)
    assert ctrl_a.barge_in() is False
    assert ctrl_a.resume_after_barge_in() is False

    async with websockets.serve(_wait_barge_gw, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        t0 = time.monotonic()
        run_task = asyncio.create_task(
            ctrl_a.run_goal("Wait then click", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        )
        await asyncio.wait_for(wait_started.wait(), timeout=2.0)
        await asyncio.sleep(0.05)
        assert ctrl_a.barge_in() is True
        await asyncio.wait_for(barge_acked.wait(), timeout=2.0)
        assert rt_a.buttons[0].clicked_count == 0
        assert ctrl_a.resume_after_barge_in() is True
        summary_a = await asyncio.wait_for(run_task, timeout=3.0)
        elapsed_a = time.monotonic() - t0

    assert summary_a.completed is True
    assert summary_a.revision == 1
    assert rt_a.buttons[0].clicked_count == 1
    assert elapsed_a < 2.5
    goal_sets = [m for m in seen_msgs_a if m["type"] == "goal.set"]
    assert len(goal_sets) == 1
    assert goal_sets[0].get("stream_frames") is True
    assert isinstance(goal_sets[0].get("platform_os"), str)
    assert [m["revision"] for m in seen_msgs_a if m["type"] == "goal.barge_in"] == [1]
    assert [m["revision"] for m in seen_msgs_a if m["type"] == "goal.resume"] == [1]

    # 2) Barge-in during in-flight turn.request discards stale CANCEL proposal + auto-resumes.
    turn1_inflight = asyncio.Event()
    auto_events: list[bool] = []
    seen_msgs_b: list[dict[str, Any]] = []

    async def _inflight_barge_gw(ws: Any) -> None:
        await ws.send(
            json.dumps(
                {
                    "type": "welcome",
                    "session_id": "duplex-prop",
                    "live_steering": True,
                }
            )
        )
        seq = 0
        resumed = False
        done_click = False
        async for raw in ws:
            msg = json.loads(raw)
            seen_msgs_b.append(msg)
            mtype = msg["type"]
            if mtype == "goal.set":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.ack",
                            "session_id": "duplex-prop",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "frame.push":
                seq = msg["frame_seq"]
                await ws.send(json.dumps({"type": "frame.ack", "frame_seq": seq}))
            elif mtype == "turn.request":
                if not resumed:
                    turn1_inflight.set()
                    continue
                if not done_click:
                    done_click = True
                    act: dict[str, Any] = {"action": "click", "x": 500, "y": 500}
                else:
                    act = {"action": "done", "reason": "auto_resumed"}
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": "duplex-prop",
                            "revision": msg["revision"],
                            "frame_seq": seq,
                            "action_id": f"p-{seq}",
                            "action": act,
                        }
                    )
                )
            elif mtype == "goal.barge_in":
                # Emit a stale CANCEL proposal right before goal.barge_in.ack.
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": "duplex-prop",
                            "revision": msg["revision"],
                            "frame_seq": seq,
                            "action_id": "stale-cancel",
                            "action": {"action": "click", "x": 850, "y": 110},
                        }
                    )
                )
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.barge_in.ack",
                            "session_id": "duplex-prop",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "goal.resume":
                resumed = True
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.resumed",
                            "session_id": "duplex-prop",
                            "revision": msg["revision"],
                        }
                    )
                )

    rt_b = VirtualDesktopRuntime()
    ctrl_b = MySkyController(rt_b, cfg_a, on_barge_in_change=auto_events.append)
    ctrl_b._BARGE_IN_AUTO_RESUME_S = 0.08  # type: ignore[misc]
    async with websockets.serve(_inflight_barge_gw, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        run_task = asyncio.create_task(
            ctrl_b.run_goal("Click CONFIRM", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        )
        await asyncio.wait_for(turn1_inflight.wait(), timeout=2.0)
        assert ctrl_b.barge_in() is True
        summary_b = await asyncio.wait_for(run_task, timeout=3.0)

    assert summary_b.completed is True
    assert summary_b.revision == 1
    assert rt_b.buttons[0].clicked_count == 1
    assert rt_b.buttons[1].clicked_count == 0
    assert auto_events == [False]
    assert any(m["type"] == "goal.resume" and m["revision"] == 1 for m in seen_msgs_b)


@pytest.mark.asyncio
async def test_controller_live_steering_drops_stale_action_resets_loop_and_legacy_fallback() -> (
    None
):
    # 1) Live steering on capable gateway: same revision, resets loop guard, aborts stale dispatch.
    loop = asyncio.get_running_loop()
    pre_stale_entered = asyncio.Event()
    pre_stale_release = asyncio.Event()
    seen_live: list[dict[str, Any]] = []
    ctrl_box: list[MySkyController] = []

    class _GateConfirmRt(VirtualDesktopRuntime):
        pass

    rt_live = _GateConfirmRt()
    cfg_live = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="supervised", loop_repeat_limit=3, max_steps=10),
    )

    def _confirm_gate(action: DesktopAction, _reason: str) -> bool:
        if action.kind is ActionKind.HOTKEY:
            loop.call_soon_threadsafe(pre_stale_entered.set)
            # Wait briefly for steering to arrive while confirmation is pending.
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not pre_stale_release.is_set():
                time.sleep(0.01)
            return True
        return True

    ctrl_live = MySkyController(rt_live, cfg_live, confirm_callback=_confirm_gate)
    ctrl_box.append(ctrl_live)

    async def _live_steer_gw(ws: Any) -> None:
        await ws.send(
            json.dumps(
                {
                    "type": "welcome",
                    "session_id": "steer-sess",
                    "live_steering": True,
                }
            )
        )
        seq = 0
        turn_n = 0
        steered_texts: list[str] = []
        post_steer_turn = 0
        async for raw in ws:
            msg = json.loads(raw)
            seen_live.append(msg)
            mtype = msg["type"]
            if mtype == "goal.set":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.ack",
                            "session_id": "steer-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "frame.push":
                seq = msg["frame_seq"]
                await ws.send(json.dumps({"type": "frame.ack", "frame_seq": seq}))
            elif mtype == "goal.steer":
                steered_texts.append(str(msg["text"]))
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.steered",
                            "session_id": "steer-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "turn.request":
                if not steered_texts:
                    turn_n += 1
                    if turn_n <= 2:
                        # Repeat identical no-hit click twice (next would trip loop_repeat_limit=3).
                        act: dict[str, Any] = {"action": "click", "x": 100, "y": 100}
                    else:
                        # Stale destructive hotkey that arrives right before live steer.
                        act = {"action": "hotkey", "keys": ["cmd", "q"]}
                else:
                    post_steer_turn += 1
                    if post_steer_turn == 1:
                        # Same (100, 100) click succeeds because loop guard was reset on steer.
                        act = {"action": "click", "x": 100, "y": 100}
                    elif post_steer_turn == 2:
                        act = {"action": "click", "x": 500, "y": 500}
                    else:
                        act = {"action": "done", "reason": "steered_complete"}
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": "steer-sess",
                            "revision": msg["revision"],
                            "frame_seq": seq,
                            "action_id": f"s-{turn_n}-{post_steer_turn}",
                            "action": act,
                        }
                    )
                )

    async with websockets.serve(_live_steer_gw, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        run_task = asyncio.create_task(
            ctrl_live.run_goal("Initial task", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        )
        await asyncio.wait_for(pre_stale_entered.wait(), timeout=3.0)
        assert ctrl_live.steer_goal("  ") is False
        assert ctrl_live.steer_goal("不要退出") is True
        assert ctrl_live.steer_goal("改为点击确认") is True
        pre_stale_release.set()
        summary_live = await asyncio.wait_for(run_task, timeout=4.0)

    assert summary_live.completed is True
    assert summary_live.revision == 1
    assert "不要退出" in summary_live.goal and "改为点击确认" in summary_live.goal
    assert rt_live.hotkeys == []
    assert rt_live.buttons[0].clicked_count == 1
    goal_steers = [m for m in seen_live if m["type"] == "goal.steer"]
    assert len(goal_steers) == 1
    assert goal_steers[0]["revision"] == 1
    assert goal_steers[0]["text"] == "不要退出; 改为点击确认"
    assert len([m for m in seen_live if m["type"] == "goal.set"]) == 1

    # 2) Legacy gateway (no live_steering): gracefully falls back to revision+1 goal.set.
    legacy_wait = asyncio.Event()
    seen_legacy: list[dict[str, Any]] = []

    async def _legacy_gw(ws: Any) -> None:
        await ws.send(json.dumps({"type": "welcome", "session_id": "legacy-sess"}))
        seq = 0
        rev = 0
        clicked = False
        async for raw in ws:
            msg = json.loads(raw)
            seen_legacy.append(msg)
            mtype = msg["type"]
            if mtype == "goal.set":
                rev = msg["revision"]
                await ws.send(
                    json.dumps({"type": "goal.ack", "session_id": "legacy-sess", "revision": rev})
                )
            elif mtype == "frame.push":
                seq = msg["frame_seq"]
                await ws.send(json.dumps({"type": "frame.ack", "frame_seq": seq}))
            elif mtype == "turn.request":
                if rev == 1:
                    legacy_wait.set()
                    act: dict[str, Any] = {"action": "wait", "duration_ms": 5000}
                elif not clicked:
                    clicked = True
                    act = {"action": "click", "x": 500, "y": 500}
                else:
                    act = {"action": "done", "reason": "legacy_steered"}
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": "legacy-sess",
                            "revision": msg["revision"],
                            "frame_seq": seq,
                            "action_id": f"leg-{rev}-{seq}",
                            "action": act,
                        }
                    )
                )

    rt_leg = VirtualDesktopRuntime()
    ctrl_leg = MySkyController(
        rt_leg,
        AppSettings(
            gateway=GatewaySettings(max_fps=15.0),
            safety=SafetySettings(mode="autonomous", max_steps=6),
        ),
    )
    async with websockets.serve(_legacy_gw, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        run_task = asyncio.create_task(
            ctrl_leg.run_goal("Old goal", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        )
        await asyncio.wait_for(legacy_wait.wait(), timeout=2.0)
        await asyncio.sleep(0.05)
        assert ctrl_leg.steer_goal("Click CONFIRM now") is True
        summary_leg = await asyncio.wait_for(run_task, timeout=3.0)

    assert summary_leg.completed is True
    assert summary_leg.revision == 2
    assert "Click CONFIRM now" in summary_leg.goal
    assert rt_leg.buttons[0].clicked_count == 1
    leg_sets = [m for m in seen_legacy if m["type"] == "goal.set"]
    assert [m["revision"] for m in leg_sets] == [1, 2]
    assert not any(m["type"] == "goal.steer" for m in seen_legacy)


@pytest.mark.asyncio
async def test_controller_wait_passive_frame_streaming_silent_preempt_and_protected_block() -> None:
    wait_issued = asyncio.Event()
    first_silent_sent = asyncio.Event()
    seen_frames: list[dict[str, Any]] = []
    seen_turn_requests: list[dict[str, Any]] = []

    async def _stream_gw(ws: Any) -> None:
        await ws.send(
            json.dumps(
                {
                    "type": "welcome",
                    "session_id": "stream-sess",
                    "live_steering": True,
                    "duplex_streaming": True,
                }
            )
        )
        seq = 0
        passive_n = 0
        turn_n = 0
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg["type"]
            if mtype == "goal.set":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.ack",
                            "session_id": "stream-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "frame.push":
                seq = msg["frame_seq"]
                seen_frames.append({"frame_seq": seq, "trigger": msg.get("trigger")})
                await ws.send(json.dumps({"type": "frame.ack", "frame_seq": seq}))
                if msg.get("trigger") == "passive":
                    passive_n += 1
                    if passive_n == 1:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "turn.silent",
                                    "session_id": "stream-sess",
                                    "revision": 1,
                                    "frame_seq": seq,
                                }
                            )
                        )
                        first_silent_sent.set()
                    else:
                        # Screen is ready -> proactively emit action.proposal to preempt WAIT.
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "action.proposal",
                                    "session_id": "stream-sess",
                                    "revision": 1,
                                    "frame_seq": seq,
                                    "action_id": "proactive-click",
                                    "action": {"action": "click", "x": 500, "y": 500},
                                }
                            )
                        )
            elif mtype == "turn.request":
                turn_n += 1
                seen_turn_requests.append(msg)
                if turn_n == 1:
                    act: dict[str, Any] = {"action": "wait", "duration_ms": 4000}
                    wait_issued.set()
                else:
                    act = {"action": "done", "reason": "proactive_clicked"}
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": "stream-sess",
                            "revision": msg["revision"],
                            "frame_seq": seq,
                            "action_id": f"act-{turn_n}",
                            "action": act,
                        }
                    )
                )

    rt = VirtualDesktopRuntime()
    cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        # noop_settle_limit=1 verifies turn.silent never increments consecutive_noops.
        safety=SafetySettings(mode="autonomous", max_steps=6, noop_settle_limit=1),
    )
    ctrl = MySkyController(rt, cfg)
    async with websockets.serve(_stream_gw, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        t0 = time.monotonic()
        run_task = asyncio.create_task(
            ctrl.run_goal("Wait for ready banner", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        )
        await asyncio.wait_for(wait_issued.wait(), timeout=2.0)
        await asyncio.sleep(0.05)
        rt.alert_banner = "Loading 50%"
        await asyncio.wait_for(first_silent_sent.wait(), timeout=2.0)
        assert rt.buttons[0].clicked_count == 0
        rt.alert_banner = "Ready now!"
        summary = await asyncio.wait_for(run_task, timeout=3.0)
        elapsed = time.monotonic() - t0

    assert summary.completed is True
    assert rt.buttons[0].clicked_count == 1
    assert elapsed < 2.0
    assert seen_frames[0]["trigger"] == "active"
    passive_pushes = [f for f in seen_frames if f["trigger"] == "passive"]
    assert len(passive_pushes) == 2
    # Proactive proposal bypassed a turn.request for the click step (only WAIT + DONE turns).
    assert len(seen_turn_requests) == 2

    # Protected foreground appearing during passive WAIT must block without leaking pixels.
    wait_prot = asyncio.Event()
    leaked_titles: list[str] = []

    async def _prot_gw(ws: Any) -> None:
        await ws.send(
            json.dumps(
                {
                    "type": "welcome",
                    "session_id": "prot-sess",
                    "duplex_streaming": True,
                }
            )
        )
        seq = 0
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg["type"]
            if mtype == "goal.set":
                await ws.send(
                    json.dumps(
                        {"type": "goal.ack", "session_id": "prot-sess", "revision": msg["revision"]}
                    )
                )
            elif mtype == "frame.push":
                seq = msg["frame_seq"]
                leaked_titles.append(str(msg.get("window_title") or ""))
                await ws.send(json.dumps({"type": "frame.ack", "frame_seq": seq}))
            elif mtype == "turn.request":
                wait_prot.set()
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": "prot-sess",
                            "revision": msg["revision"],
                            "frame_seq": seq,
                            "action_id": "w-prot",
                            "action": {"action": "wait", "duration_ms": 2000},
                        }
                    )
                )

    rt_prot = VirtualDesktopRuntime()
    ctrl_prot = MySkyController(rt_prot, cfg)
    async with websockets.serve(_prot_gw, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        run_task = asyncio.create_task(
            ctrl_prot.run_goal("Wait safely", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        )
        await asyncio.wait_for(wait_prot.wait(), timeout=2.0)
        await asyncio.sleep(0.05)
        rt_prot.window_title = "1Password — Vault"
        sum_prot = await asyncio.wait_for(run_task, timeout=2.0)

    assert sum_prot.completed is False
    assert "protected" in sum_prot.reason.lower()
    assert not any("1password" in t.lower() for t in leaked_titles)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    ["recheck_barge_in", "recheck_steer", "is_cancelled_raise", "is_cancelled_receipt"],
)
async def test_controller_mid_dispatch_recheck_and_is_cancelled_preempt_zero_click(
    mode: str,
) -> None:
    """Astra P1-C: barge_in/steer after mousemove and before click/type aborts cleanly as PREEMPTED."""
    from mysky.runtime.base import DispatchAborted

    barge_acked = asyncio.Event()
    ctrl_box: list[MySkyController] = []
    aborts_seen: list[str] = []
    is_cancelled_vals: list[bool] = []
    triggered = [False]

    class _MidDispatchRt(VirtualDesktopRuntime):
        def dispatch(self, action: DesktopAction, action_id: str) -> ExecutionReceipt:
            if not triggered[0] and action.kind in {ActionKind.CLICK, ActionKind.TYPE_TEXT}:
                triggered[0] = True
                ctrl = ctrl_box[0]
                if mode in {"recheck_barge_in", "recheck_steer"}:
                    assert action.target is not None
                    px, py = action.target.to_device_px(self.width, self.height)
                    # Simulate OS mousemove completing before click subprocess starts.
                    self.pointer_px = (px, py)
                    if mode == "recheck_barge_in":
                        assert ctrl.barge_in() is True
                    else:
                        assert ctrl.steer_goal("改为点确认") is True
                    try:
                        self._recheck_before_input((px, py))
                    except DispatchAborted as exc:
                        aborts_seen.append(exc.reason)
                        raise
                    raise AssertionError("Expected _recheck_before_input to abort before click")
                # Trigger barge_in before typing and check pinned `_is_cancelled` hook.
                assert ctrl.barge_in() is True
                cancelled_now = self._is_dispatch_cancelled()
                is_cancelled_vals.append(cancelled_now)
                assert cancelled_now is True
                if mode == "is_cancelled_raise":
                    # Mirrors desktop.py raising DispatchAborted("cancelled", "cancelled").
                    raise DispatchAborted("cancelled", "cancelled")
                return ExecutionReceipt(
                    action_id=action_id, ok=False, detail="aborted before input"
                )
            return super().dispatch(action, action_id)

    async def _mid_gw(ws: Any) -> None:
        await ws.send(
            json.dumps(
                {
                    "type": "welcome",
                    "session_id": f"mid-{mode}",
                    "live_steering": True,
                }
            )
        )
        seq = 0
        after_interrupt = False
        done_confirm = False
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg["type"]
            if mtype == "goal.set":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.ack",
                            "session_id": f"mid-{mode}",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "frame.push":
                seq = msg["frame_seq"]
                await ws.send(json.dumps({"type": "frame.ack", "frame_seq": seq}))
            elif mtype == "goal.barge_in":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.barge_in.ack",
                            "session_id": f"mid-{mode}",
                            "revision": msg["revision"],
                        }
                    )
                )
                barge_acked.set()
            elif mtype == "goal.resume":
                after_interrupt = True
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.resumed",
                            "session_id": f"mid-{mode}",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "goal.steer":
                after_interrupt = True
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.steered",
                            "session_id": f"mid-{mode}",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "turn.request":
                if not after_interrupt:
                    if mode in {"recheck_barge_in", "recheck_steer"}:
                        # CANCEL button (980..1180, 40..120) -> norm (850, 110).
                        act: dict[str, Any] = {"action": "click", "x": 850, "y": 110}
                    else:
                        act = {"action": "type_text", "text": "stale input"}
                elif not done_confirm:
                    done_confirm = True
                    act = {"action": "click", "x": 500, "y": 500}
                else:
                    act = {"action": "done", "reason": "mid_preempt_recovered"}
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": f"mid-{mode}",
                            "revision": msg["revision"],
                            "frame_seq": seq,
                            "action_id": f"m-{seq}",
                            "action": act,
                        }
                    )
                )

    rt = _MidDispatchRt()
    cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="autonomous", max_steps=6),
    )
    ctrl = MySkyController(rt, cfg)
    ctrl_box.append(ctrl)
    async with websockets.serve(_mid_gw, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        run_task = asyncio.create_task(
            ctrl.run_goal("Mid dispatch test", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        )
        if mode != "recheck_steer":
            await asyncio.wait_for(barge_acked.wait(), timeout=2.0)
            assert rt.buttons[1].clicked_count == 0
            assert rt.typed_text == ""
            assert ctrl.resume_after_barge_in() is True
        summary = await asyncio.wait_for(run_task, timeout=3.0)

    assert summary.completed is True
    assert summary.revision == 1
    assert rt.buttons[0].clicked_count == 1
    assert rt.buttons[1].clicked_count == 0
    assert rt.typed_text == ""
    if mode in {"recheck_barge_in", "recheck_steer"}:
        assert aborts_seen == ["preempted"]
    else:
        assert is_cancelled_vals == [True]


@pytest.mark.asyncio
async def test_controller_duplex_wait_timeout_drops_late_older_proposal_after_next_frame_ack() -> (
    None
):
    """Neon B2: late passive action.proposal(seq=2) arriving after frame.ack(seq=3) is discarded."""
    wait_issued = asyncio.Event()
    passive_pushed = asyncio.Event()
    late_sent = [False]

    async def _late_proposal_gw(ws: Any) -> None:
        await ws.send(
            json.dumps(
                {
                    "type": "welcome",
                    "session_id": "late-seq-sess",
                    "live_steering": True,
                    "duplex_streaming": True,
                }
            )
        )
        seq = 0
        passive_seq = 0
        turn_n = 0
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg["type"]
            if mtype == "goal.set":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.ack",
                            "session_id": "late-seq-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "frame.push":
                seq = msg["frame_seq"]
                await ws.send(json.dumps({"type": "frame.ack", "frame_seq": seq}))
                if msg.get("trigger") == "passive":
                    passive_seq = seq
                    passive_pushed.set()
                    # Intentionally withhold reply until WAIT expires and active frame 3 is acked.
            elif mtype == "turn.request":
                turn_n += 1
                if turn_n == 1:
                    wait_issued.set()
                    await ws.send(
                        json.dumps(
                            {
                                "type": "action.proposal",
                                "session_id": "late-seq-sess",
                                "revision": msg["revision"],
                                "frame_seq": seq,
                                "action_id": "wait-1",
                                "action": {"action": "wait", "duration_ms": 1150},
                            }
                        )
                    )
                elif turn_n == 2:
                    # Emit stale passive proposal(frame_seq=2) AFTER frame.ack(3) cleared drain flag.
                    assert passive_seq > 0 and passive_seq < seq
                    late_sent[0] = True
                    await ws.send(
                        json.dumps(
                            {
                                "type": "action.proposal",
                                "session_id": "late-seq-sess",
                                "revision": msg["revision"],
                                "frame_seq": passive_seq,
                                "action_id": "stale-late-cancel",
                                "action": {"action": "click", "x": 850, "y": 110},
                            }
                        )
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "type": "action.proposal",
                                "session_id": "late-seq-sess",
                                "revision": msg["revision"],
                                "frame_seq": seq,
                                "action_id": "fresh-confirm",
                                "action": {"action": "click", "x": 500, "y": 500},
                            }
                        )
                    )
                else:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "action.proposal",
                                "session_id": "late-seq-sess",
                                "revision": msg["revision"],
                                "frame_seq": seq,
                                "action_id": "done-3",
                                "action": {"action": "done", "reason": "late_seq_ignored"},
                            }
                        )
                    )

    rt = VirtualDesktopRuntime()
    cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="autonomous", max_steps=6),
    )
    ctrl = MySkyController(rt, cfg)
    async with websockets.serve(_late_proposal_gw, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        run_task = asyncio.create_task(
            ctrl.run_goal(
                "Survive late passive frame",
                gateway_url=f"ws://127.0.0.1:{port}/ws/session",
            )
        )
        await asyncio.wait_for(wait_issued.wait(), timeout=2.0)
        await asyncio.sleep(0.05)
        rt.alert_banner = "Still loading..."
        await asyncio.wait_for(passive_pushed.wait(), timeout=2.0)
        summary = await asyncio.wait_for(run_task, timeout=4.0)

    assert late_sent[0] is True
    assert summary.completed is True
    assert rt.buttons[0].clicked_count == 1
    assert rt.buttons[1].clicked_count == 0


@pytest.mark.asyncio
async def test_controller_passive_wait_error_summary_unhashable_regression() -> None:
    """Bug A: ControllerRunSummary returned from passive WAIT must never crash with TypeError."""
    wait_started = asyncio.Event()

    async def _err_passive_gw(ws: Any) -> None:
        await ws.send(
            json.dumps(
                {
                    "type": "welcome",
                    "session_id": "passive-err-sess",
                    "duplex_streaming": True,
                }
            )
        )
        seq = 0
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg["type"]
            if mtype == "goal.set":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.ack",
                            "session_id": "passive-err-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "frame.push":
                seq = msg["frame_seq"]
                await ws.send(json.dumps({"type": "frame.ack", "frame_seq": seq}))
                if msg.get("trigger") == "passive":
                    await ws.send(json.dumps({"type": "error", "detail": "passive_boom"}))
            elif mtype == "turn.request":
                wait_started.set()
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": "passive-err-sess",
                            "revision": msg["revision"],
                            "frame_seq": seq,
                            "action_id": "w-1",
                            "action": {"action": "wait", "duration_ms": 3000},
                        }
                    )
                )

    rt = VirtualDesktopRuntime()
    cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="autonomous", max_steps=4),
    )
    ctrl = MySkyController(rt, cfg)
    async with websockets.serve(_err_passive_gw, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        run_task = asyncio.create_task(
            ctrl.run_goal("Wait passive err", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        )
        await asyncio.wait_for(wait_started.wait(), timeout=2.0)
        await asyncio.sleep(0.05)
        rt.alert_banner = "Trigger passive push"
        summary = await asyncio.wait_for(run_task, timeout=3.0)

    assert summary.completed is False
    assert "passive_boom" in summary.reason


@pytest.mark.asyncio
async def test_controller_post_open_app_window_settle_and_protected_fail_closed() -> None:
    """Bug B: Step 2 after OPEN_APP waits briefly for new app Layer-0 window; protected still blocks."""
    from mysky.runtime.base import WindowInfo

    cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="autonomous", max_steps=6),
    )

    # Case 1: New app is briefly unreadable (3 polls) after OPEN_APP, then settles -> completes.
    class _SlowLaunchRt(VirtualDesktopRuntime):
        def __init__(self) -> None:
            super().__init__(window_title="Desktop", window_id="mac:10:1")
            self.unreadable_polls_left = 0

        def dispatch(self, action: DesktopAction, action_id: str) -> ExecutionReceipt:
            rec = super().dispatch(action, action_id)
            if action.kind is ActionKind.OPEN_APP and rec.ok:
                self.unreadable_polls_left = 3
            return rec

        def foreground_window(self) -> WindowInfo:
            if self.unreadable_polls_left > 0:
                self.unreadable_polls_left -= 1
                return WindowInfo(
                    title="", app_name="Notes", owner_name="", window_id="", readable=False
                )
            return super().foreground_window()

    rt_ok = _SlowLaunchRt()
    ctrl_ok = MySkyController(rt_ok, cfg)
    ctrl_ok._POST_OPEN_APP_POLL_S = 0.01
    s1, t1, p1 = await _run_with_server(
        create_gateway_app(
            cfg,
            planner=ScriptedPlanner(
                [
                    DesktopAction(kind=ActionKind.OPEN_APP, text="Notes"),
                    DesktopAction(kind=ActionKind.DONE, reason="notes_opened"),
                ]
            ),
        )
    )
    try:
        res_ok = await asyncio.wait_for(
            ctrl_ok.run_goal("Open Notes", gateway_url=f"ws://127.0.0.1:{p1}/ws/session"),
            timeout=5.0,
        )
    finally:
        s1.should_exit = True
        await t1
    assert res_ok.completed is True
    assert res_ok.reason == "notes_opened"
    assert rt_ok.opened_apps == ["Notes"]

    # Case 2: Protected window appears during post-OPEN_APP settle -> fail-closed immediately, 0 Step-2 frames.
    class _ProtectedLaunchRt(VirtualDesktopRuntime):
        def __init__(self) -> None:
            super().__init__(window_title="Desktop", window_id="mac:10:1")
            self.launched = False

        def dispatch(self, action: DesktopAction, action_id: str) -> ExecutionReceipt:
            rec = super().dispatch(action, action_id)
            if action.kind is ActionKind.OPEN_APP and rec.ok:
                self.launched = True
            return rec

        def foreground_window(self) -> WindowInfo:
            if self.launched:
                return WindowInfo(
                    title="1Password — Vault",
                    app_name="1Password",
                    owner_name="1Password",
                    window_id="",
                    readable=False,
                )
            return super().foreground_window()

    frames_seen = 0

    class _CountingPlanner(ScriptedPlanner):
        async def plan(self, ctx: Any) -> Any:
            nonlocal frames_seen
            frames_seen += 1
            return await super().plan(ctx)

    rt_prot = _ProtectedLaunchRt()
    ctrl_prot = MySkyController(rt_prot, cfg)
    ctrl_prot._POST_OPEN_APP_POLL_S = 0.01
    s2, t2, p2 = await _run_with_server(
        create_gateway_app(
            cfg,
            planner=_CountingPlanner(
                [
                    DesktopAction(kind=ActionKind.OPEN_APP, text="1Password"),
                    DesktopAction(kind=ActionKind.DONE),
                ]
            ),
        )
    )
    try:
        res_prot = await asyncio.wait_for(
            ctrl_prot.run_goal("Open protected", gateway_url=f"ws://127.0.0.1:{p2}/ws/session"),
            timeout=5.0,
        )
    finally:
        s2.should_exit = True
        await t2
    assert res_prot.completed is False
    assert "protected" in res_prot.reason.lower()
    assert frames_seen == 1

    # Case 3: Unreadable window never settles past deadline -> fails closed cleanly.
    class _NeverSettleRt(VirtualDesktopRuntime):
        def __init__(self) -> None:
            super().__init__(window_title="Desktop", window_id="mac:10:1")
            self.launched = False

        def dispatch(self, action: DesktopAction, action_id: str) -> ExecutionReceipt:
            rec = super().dispatch(action, action_id)
            if action.kind is ActionKind.OPEN_APP and rec.ok:
                self.launched = True
            return rec

        def foreground_window(self) -> WindowInfo:
            if self.launched:
                return WindowInfo(title="", app_name="GhostApp", window_id="", readable=False)
            return super().foreground_window()

    rt_timeout = _NeverSettleRt()
    ctrl_timeout = MySkyController(rt_timeout, cfg)
    ctrl_timeout._POST_OPEN_APP_SETTLE_S = 0.08
    ctrl_timeout._POST_OPEN_APP_POLL_S = 0.01
    s3, t3, p3 = await _run_with_server(
        create_gateway_app(
            cfg,
            planner=ScriptedPlanner(
                [
                    DesktopAction(kind=ActionKind.OPEN_APP, text="GhostApp"),
                    DesktopAction(kind=ActionKind.DONE),
                ]
            ),
        )
    )
    try:
        res_to = await asyncio.wait_for(
            ctrl_timeout.run_goal("Open ghost", gateway_url=f"ws://127.0.0.1:{p3}/ws/session"),
            timeout=5.0,
        )
    finally:
        s3.should_exit = True
        await t3
    assert res_to.completed is False
    assert "unable to verify foreground window" in res_to.reason.lower()


@pytest.mark.asyncio
async def test_static_screen_same_direction_scroll_circuit_breaker_e2e() -> None:
    """Bug C: 3 same-direction scrolls on an unchanged screen trip loop guard even with varied dy/target."""
    guard = SafetyGuard(SafetySettings(mode="autonomous", loop_repeat_limit=3))

    # Varying magnitude & target on same static screen still trips at count == 3.
    s1 = DesktopAction(kind=ActionKind.SCROLL, delta_y=3, target=NormCoord(500, 500))
    s2 = DesktopAction(kind=ActionKind.SCROLL, delta_y=6, target=NormCoord(520, 480))
    s3 = DesktopAction(kind=ActionKind.SCROLL, delta_y=10)
    assert guard.check_action(s1, window_title="Browser", frame_digest="top").allowed
    assert guard.check_action(s2, window_title="Browser", frame_digest="top").allowed
    v3 = guard.check_action(s3, window_title="Browser", frame_digest="top")
    assert not v3.allowed and v3.blocked
    assert "repeated scroll" in v3.reason

    # Reversing direction on the same screen resets and is allowed.
    s_down = DesktopAction(kind=ActionKind.SCROLL, delta_y=-4)
    assert guard.check_action(s_down, window_title="Browser", frame_digest="top").allowed

    # Explicit screen_changed=False catches repeated same-direction scroll even if digest ticks.
    guard.reset_task_state()
    assert guard.check_action(
        s1, window_title="Browser", frame_digest="t1", screen_changed=True
    ).allowed
    assert guard.check_action(
        s2, window_title="Browser", frame_digest="t2", screen_changed=False
    ).allowed
    v_sc = guard.check_action(s3, window_title="Browser", frame_digest="t3", screen_changed=False)
    assert not v_sc.allowed and v_sc.blocked

    # E2E controller test: never loops 20 steps when model keeps scrolling up at top of page.
    cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="autonomous", loop_repeat_limit=3, max_steps=15),
    )
    rt = VirtualDesktopRuntime()
    scroll_actions = [DesktopAction(kind=ActionKind.SCROLL, delta_y=3 + (i % 5)) for i in range(12)]
    srv, task, port = await _run_with_server(
        create_gateway_app(cfg, planner=ScriptedPlanner(scroll_actions))
    )
    try:
        ctrl = MySkyController(rt, cfg)
        ctrl.monitor.heartbeat_s = 0.05
        orig_new_mon = ctrl._new_monitor

        def _fast_mon() -> Any:
            m = orig_new_mon()
            m.heartbeat_s = 0.05
            return m

        ctrl._new_monitor = _fast_mon  # type: ignore[method-assign]
        summary = await asyncio.wait_for(
            ctrl.run_goal("Scroll to top", gateway_url=f"ws://127.0.0.1:{port}/ws/session"),
            timeout=5.0,
        )
    finally:
        srv.should_exit = True
        await task

    assert summary.completed is False
    assert summary.steps == 3
    assert "loop guard" in summary.reason.lower()
    assert "repeated scroll" in summary.reason.lower()
    assert any(r.blocked and "loop guard" in r.detail.lower() for r in summary.receipts)


@pytest.mark.asyncio
async def test_controller_continuous_video_pump_stream_ack_protected_zero_leak_and_cleanup() -> (
    None
):
    """Continuous video pump streams changed frames, blocks protected windows, ignores stream acks, leaks 0 tasks."""
    turn1_inflight = asyncio.Event()
    release_turn1 = asyncio.Event()
    passive_wait_started = asyncio.Event()
    stream_frame_seen = asyncio.Event()
    stream_frames: list[dict[str, Any]] = []
    all_titles: list[str] = []

    async def _av_gw(ws: Any) -> None:
        await ws.send(
            json.dumps(
                {
                    "type": "welcome",
                    "session_id": "pump-sess",
                    "duplex_streaming": True,
                    "live_steering": True,
                    "action_format": "compact",
                    "native_audio_stream": True,
                    "video_stream_fps": 12.0,  # Clamped to 4.0 by controller.
                }
            )
        )
        active_seq = 0
        turn_n = 0
        bg_tasks: list[asyncio.Task[None]] = []
        try:
            async for raw in ws:
                msg = json.loads(raw)
                mtype = msg["type"]
                if mtype == "goal.set":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "goal.ack",
                                "session_id": "pump-sess",
                                "revision": msg["revision"],
                            }
                        )
                    )
                elif mtype == "frame.push":
                    all_titles.append(str(msg.get("window_title") or ""))
                    trig = msg.get("trigger")
                    if trig == "stream":
                        stream_frames.append(msg)
                        stream_frame_seen.set()
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "frame.ack",
                                    "frame_seq": msg["frame_seq"],
                                    "trigger": "stream",
                                }
                            )
                        )
                    else:
                        active_seq = msg["frame_seq"]
                        if trig == "active" and turn_n >= 1:
                            await ws.send(
                                json.dumps(
                                    {
                                        "type": "frame.ack",
                                        "frame_seq": active_seq + 99,
                                        "trigger": "stream",
                                    }
                                )
                            )
                        await ws.send(json.dumps({"type": "frame.ack", "frame_seq": active_seq}))
                        if trig == "passive":
                            await ws.send(
                                json.dumps(
                                    {
                                        "type": "frame.ack",
                                        "frame_seq": active_seq + 50,
                                        "trigger": "stream",
                                    }
                                )
                            )
                            await ws.send(
                                json.dumps(
                                    {
                                        "type": "turn.silent",
                                        "session_id": "pump-sess",
                                        "revision": 1,
                                        "frame_seq": active_seq,
                                    }
                                )
                            )
                elif mtype == "turn.request":
                    turn_n += 1
                    if turn_n == 1:
                        turn1_inflight.set()

                        async def _finish_turn1(
                            rev: int = msg["revision"], seq: int = active_seq
                        ) -> None:
                            await release_turn1.wait()
                            await ws.send(
                                json.dumps(
                                    {
                                        "type": "frame.ack",
                                        "frame_seq": seq + 77,
                                        "trigger": "stream",
                                    }
                                )
                            )
                            passive_wait_started.set()
                            await ws.send(
                                json.dumps(
                                    {
                                        "type": "action.proposal",
                                        "session_id": "pump-sess",
                                        "revision": rev,
                                        "frame_seq": seq,
                                        "action_id": "p-1",
                                        "action": {"action": "wait", "duration_ms": 300},
                                    }
                                )
                            )

                        bg_tasks.append(asyncio.create_task(_finish_turn1()))
                    else:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "action.proposal",
                                    "session_id": "pump-sess",
                                    "revision": msg["revision"],
                                    "frame_seq": active_seq,
                                    "action_id": f"p-{turn_n}",
                                    "action": {"action": "done", "reason": "pump_finished"},
                                }
                            )
                        )
        finally:
            for t in bg_tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*bg_tasks, return_exceptions=True)

    protected_pixel_grabs = 0

    class _CountingCaptureRt(VirtualDesktopRuntime):
        def capture_image(self) -> Any:
            nonlocal protected_pixel_grabs
            if "1password" in self.window_title.lower():
                protected_pixel_grabs += 1
            return super().capture_image()

    rt = _CountingCaptureRt()
    cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="autonomous", max_steps=5),
    )
    ctrl = MySkyController(rt, cfg)
    before_tasks = asyncio.all_tasks()
    async with websockets.serve(_av_gw, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        run_task = asyncio.create_task(
            ctrl.run_goal("Watch live stream", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        )
        await asyncio.wait_for(turn1_inflight.wait(), timeout=2.0)
        assert ctrl.action_format == "compact"
        assert ctrl.supports_native_audio_stream is True
        assert ctrl.video_stream_fps == 4.0

        # Mutate screen while turn.request is in-flight -> background pump pushes changed stream frame.
        rt.alert_banner = "Dynamic change 1"
        await asyncio.wait_for(stream_frame_seen.wait(), timeout=2.0)

        # Protected window during stream must short-circuit BEFORE local pixel capture (0 grabs, 0 leaks).
        prev_title = rt.window_title
        rt.window_title = "1Password — Personal Vault"
        rt.alert_banner = "Secret vault screen"
        await asyncio.sleep(0.35)
        rt.window_title = prev_title
        rt.alert_banner = "Back to safe screen"

        # Release turn 1 (WAIT) -> mutate screen during passive WAIT to test interleaved stream ack there too.
        release_turn1.set()
        await asyncio.wait_for(passive_wait_started.wait(), timeout=2.0)
        await asyncio.sleep(0.05)
        rt.alert_banner = "Passive wait update"
        summary = await asyncio.wait_for(run_task, timeout=4.0)

    for _ in range(5):
        await asyncio.sleep(0)
    assert summary.completed is True
    assert summary.reason == "pump_finished"
    assert len(stream_frames) >= 1
    assert protected_pixel_grabs == 0
    assert not any("1password" in t.lower() for t in all_titles)
    assert ctrl.supports_native_audio_stream is False
    assert asyncio.all_tasks() - before_tasks == set()


@pytest.mark.asyncio
async def test_controller_native_audio_chunking_and_transcript_forwarding() -> None:
    """submit_native_audio chunks ~400ms PCM16 + audio.commit; transcript.final routes to on_transcript."""
    wait_started = asyncio.Event()
    commit_seen = asyncio.Event()
    audio_chunks: list[dict[str, Any]] = []
    audio_commits: list[dict[str, Any]] = []
    turn_requests: list[dict[str, Any]] = []
    transcripts: list[dict[str, Any]] = []
    saw_barge_in_before_commit = [False]

    async def _native_audio_gw(ws: Any) -> None:
        await ws.send(
            json.dumps(
                {
                    "type": "welcome",
                    "session_id": "native-aud-sess",
                    "duplex_streaming": True,
                    "live_steering": True,
                    "native_audio_stream": True,
                    "video_stream_fps": 0.0,
                }
            )
        )
        seq = 0
        turn_n = 0
        barge_in_seen = False
        steered = False
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg["type"]
            if mtype == "goal.set":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.ack",
                            "session_id": "native-aud-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "goal.barge_in":
                barge_in_seen = True
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.barge_in.ack",
                            "session_id": "native-aud-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "audio.chunk":
                audio_chunks.append(msg)
            elif mtype == "audio.commit":
                saw_barge_in_before_commit[0] = barge_in_seen
                audio_commits.append(msg)
                steered = True
                commit_seen.set()
                await ws.send(
                    json.dumps(
                        {
                            "type": "transcript.final",
                            "text": "改为点确认",
                            "is_stop": False,
                            "native_audio": True,
                            "applied_steer": True,
                            "utterance_id": msg.get("utterance_id", ""),
                        }
                    )
                )
            elif mtype == "frame.push":
                seq = msg["frame_seq"]
                await ws.send(json.dumps({"type": "frame.ack", "frame_seq": seq}))
                if msg.get("trigger") == "passive":
                    # Interleave an informational transcript.final during passive WAIT.
                    await ws.send(
                        json.dumps(
                            {
                                "type": "transcript.final",
                                "text": "",
                                "is_stop": False,
                                "suppressed": True,
                                "native_audio": True,
                                "applied_steer": False,
                                "utterance_id": "bg-0",
                            }
                        )
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "type": "turn.silent",
                                "session_id": "native-aud-sess",
                                "revision": 1,
                                "frame_seq": seq,
                            }
                        )
                    )
            elif mtype == "turn.request":
                turn_requests.append(msg)
                assert msg.get("frame_seq") == seq
                turn_n += 1
                if not steered:
                    wait_started.set()
                    act: dict[str, Any] = {"action": "wait", "duration_ms": 4000}
                elif turn_n == 2:
                    # Also deliver an informational transcript.final right before proposal in _recv_step_wire_msg.
                    await ws.send(
                        json.dumps(
                            {
                                "type": "transcript.final",
                                "text": "继续",
                                "is_stop": False,
                                "native_audio": True,
                                "applied_steer": False,
                                "utterance_id": "step-2",
                            }
                        )
                    )
                    act = {"action": "click", "x": 500, "y": 500}
                else:
                    act = {"action": "done", "reason": "native_audio_steered"}
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": "native-aud-sess",
                            "revision": msg["revision"],
                            "frame_seq": seq,
                            "action_id": f"na-{turn_n}",
                            "action": act,
                        }
                    )
                )

    async def _on_transcript(msg: dict[str, Any]) -> None:
        transcripts.append(msg)

    rt = VirtualDesktopRuntime()
    cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="autonomous", max_steps=6),
    )
    ctrl = MySkyController(rt, cfg, on_transcript=_on_transcript)
    # Idle controller returns False for submit_native_audio.
    assert await ctrl.submit_native_audio(b"\x00\x01" * 100) is False

    async with websockets.serve(_native_audio_gw, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        run_task = asyncio.create_task(
            ctrl.run_goal("Initial task", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        )
        await asyncio.wait_for(wait_started.wait(), timeout=2.0)
        assert ctrl.supports_native_audio_stream is True

        # Trigger passive frame during WAIT first, then submit 1.0s PCM16 (32000 bytes -> 3 chunks).
        rt.alert_banner = "Trigger passive"
        await asyncio.sleep(0.1)
        pcm_1s = bytes(range(256)) * 125  # 32000 bytes = 1.0s @ 16kHz PCM16
        ok = await ctrl.submit_native_audio(pcm_1s, sample_rate=16000, utterance_id="utt-42")
        assert ok is True
        await asyncio.wait_for(commit_seen.wait(), timeout=2.0)
        summary = await asyncio.wait_for(run_task, timeout=4.0)

    assert summary.completed is True
    assert summary.reason == "native_audio_steered"
    assert rt.buttons[0].clicked_count == 1
    assert saw_barge_in_before_commit[0] is True
    # 32000 bytes / 12800 bytes per 400ms chunk = 3 chunks (12800, 12800, 6400).
    assert len(audio_chunks) == 3
    import base64

    assert all("pcm16_b64" in c and "audio_b64" not in c for c in audio_chunks)
    reassembled = b"".join(base64.b64decode(c["pcm16_b64"]) for c in audio_chunks)
    assert reassembled == pcm_1s
    assert len(audio_commits) == 1
    assert audio_commits[0]["revision"] == 1
    assert audio_commits[0]["utterance_id"] == "utt-42"
    assert audio_commits[0]["auto_steer"] is True
    assert audio_commits[0]["auto_plan"] is False
    assert "platform_os" in audio_commits[0]
    assert len(turn_requests) == 3
    assert all(isinstance(tr.get("frame_seq"), int) and tr["frame_seq"] > 0 for tr in turn_requests)
    assert any(
        t.get("utterance_id") == "utt-42"
        and t.get("native_audio") is True
        and t.get("applied_steer") is True
        and t.get("text") == "改为点确认"
        for t in transcripts
    )
    assert any(t.get("utterance_id") == "step-2" for t in transcripts)


@pytest.mark.asyncio
async def test_step2_general_focus_transition_settle_and_annotate_loop_breaker() -> None:
    """P0-1 + P0-3: step>=2 transient focus settle (non-OPEN_APP) & repeated ANNOTATE loop breaker."""
    from mysky.runtime.base import WindowInfo

    cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="autonomous", loop_repeat_limit=3, max_steps=10),
    )

    # 1. P0-1: Hotkey/click app launch causing transient unreadable foreground on Step 2 settles cleanly.
    class _HotkeyTransitionRt(VirtualDesktopRuntime):
        def __init__(self) -> None:
            super().__init__(window_title="Desktop", window_id="mac:10:1")
            self.unreadable_polls_left = 0

        def dispatch(self, action: DesktopAction, action_id: str) -> ExecutionReceipt:
            rec = super().dispatch(action, action_id)
            if action.kind is ActionKind.HOTKEY and rec.ok:
                self.unreadable_polls_left = 3
            return rec

        def foreground_window(self) -> WindowInfo:
            if self.unreadable_polls_left > 0:
                self.unreadable_polls_left -= 1
                return WindowInfo(
                    title="", app_name="Spotlight", owner_name="", window_id="", readable=False
                )
            return super().foreground_window()

    rt_ok = _HotkeyTransitionRt()
    ctrl_ok = MySkyController(rt_ok, cfg)
    ctrl_ok._POST_OPEN_APP_POLL_S = 0.01
    s1, t1, p1 = await _run_with_server(
        create_gateway_app(
            cfg,
            planner=ScriptedPlanner(
                [
                    DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "space")),
                    DesktopAction(kind=ActionKind.DONE, reason="hotkey_settled"),
                ]
            ),
        )
    )
    try:
        res_ok = await asyncio.wait_for(
            ctrl_ok.run_goal("Open via hotkey", gateway_url=f"ws://127.0.0.1:{p1}/ws/session"),
            timeout=5.0,
        )
    finally:
        s1.should_exit = True
        await t1
    assert res_ok.completed is True
    assert res_ok.reason == "hotkey_settled"

    # 2. P0-1: Protected window during step>=2 transient settle immediately fails closed (0 Step-2 frames).
    class _HotkeyProtectedRt(VirtualDesktopRuntime):
        def __init__(self) -> None:
            super().__init__(window_title="Desktop", window_id="mac:10:1")
            self.phase = 0

        def dispatch(self, action: DesktopAction, action_id: str) -> ExecutionReceipt:
            rec = super().dispatch(action, action_id)
            if action.kind is ActionKind.HOTKEY and rec.ok:
                self.phase = 1
            return rec

        def foreground_window(self) -> WindowInfo:
            if self.phase == 1:
                self.phase = 2
                return WindowInfo(title="", app_name="Launching", window_id="", readable=False)
            if self.phase >= 2:
                return WindowInfo(
                    title="1Password — Vault",
                    app_name="1Password",
                    owner_name="1Password",
                    window_id="mac:99:1",
                    readable=True,
                )
            return super().foreground_window()

    frames_seen = 0

    class _CountingPlanner(ScriptedPlanner):
        async def plan(self, ctx: Any) -> Any:
            nonlocal frames_seen
            frames_seen += 1
            return await super().plan(ctx)

    rt_prot = _HotkeyProtectedRt()
    ctrl_prot = MySkyController(rt_prot, cfg)
    ctrl_prot._POST_OPEN_APP_POLL_S = 0.01
    s2, t2, p2 = await _run_with_server(
        create_gateway_app(
            cfg,
            planner=_CountingPlanner(
                [
                    DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "space")),
                    DesktopAction(kind=ActionKind.DONE),
                ]
            ),
        )
    )
    try:
        res_prot = await asyncio.wait_for(
            ctrl_prot.run_goal("Hotkey to vault", gateway_url=f"ws://127.0.0.1:{p2}/ws/session"),
            timeout=5.0,
        )
    finally:
        s2.should_exit = True
        await t2
    assert res_prot.completed is False
    assert "protected" in res_prot.reason.lower()
    assert frames_seen == 1

    # 3. P0-3: SafetyGuard blocks repeated consecutive ANNOTATE even with varying coords/digests.
    guard = SafetyGuard(SafetySettings(mode="autonomous", loop_repeat_limit=3))
    a1 = DesktopAction(kind=ActionKind.ANNOTATE, target=NormCoord(100, 100), label="A")
    a2 = DesktopAction(kind=ActionKind.ANNOTATE, target=NormCoord(108, 104), label="B")
    a3 = DesktopAction(kind=ActionKind.ANNOTATE, target=NormCoord(112, 98), label="C")
    assert guard.check_action(a1, window_title="Browser", frame_digest="d1").allowed
    assert guard.check_action(a2, window_title="Browser", frame_digest="d2").allowed
    v3 = guard.check_action(a3, window_title="Browser", frame_digest="d3")
    assert not v3.allowed and v3.blocked
    assert "repeated annotate" in v3.reason

    # Intervening mutating action resets consecutive annotate count cleanly.
    assert guard.check_action(
        DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
        window_title="Browser",
        frame_digest="d4",
    ).allowed
    assert guard.check_action(a1, window_title="Browser", frame_digest="d5").allowed

    # E2E controller test: scripted 10-step ANNOTATE loop halts safely at step 3.
    rt_ann = VirtualDesktopRuntime()
    ann_actions = [
        DesktopAction(kind=ActionKind.ANNOTATE, target=NormCoord(200 + i * 5, 300), label=f"L{i}")
        for i in range(10)
    ]
    s3, t3, p3 = await _run_with_server(
        create_gateway_app(cfg, planner=ScriptedPlanner(ann_actions))
    )
    try:
        res_ann = await asyncio.wait_for(
            MySkyController(rt_ann, cfg).run_goal(
                "Annotate loop", gateway_url=f"ws://127.0.0.1:{p3}/ws/session"
            ),
            timeout=5.0,
        )
    finally:
        s3.should_exit = True
        await t3
    assert res_ann.completed is False
    assert res_ann.steps == 3
    assert "loop guard" in res_ann.reason.lower()
    assert "repeated annotate" in res_ann.reason.lower()


@pytest.mark.asyncio
async def test_native_audio_late_barge_in_ack_drain_and_draft_error_pause() -> None:
    """Neon B5 + Astra P1-C: drain late goal.barge_in.ack after native_steered; keep pause on draft/error."""
    cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="autonomous", max_steps=6),
    )

    # 1. Late goal.barge_in.ack arriving right before next step's frame.ack must be drained cleanly.
    wait_started = asyncio.Event()
    late_ack_sent = [False]

    async def _late_ack_gw(ws: Any) -> None:
        await ws.send(
            json.dumps(
                {
                    "type": "welcome",
                    "session_id": "late-ack-sess",
                    "duplex_streaming": True,
                    "live_steering": True,
                    "native_audio_stream": True,
                }
            )
        )
        seq = 0
        turn_n = 0
        steered = False
        pending_barge_rev: int | None = None
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg["type"]
            if mtype == "goal.set":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.ack",
                            "session_id": "late-ack-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "goal.barge_in":
                # Deliberately withhold goal.barge_in.ack until next frame.push arrives.
                pending_barge_rev = msg["revision"]
            elif mtype == "audio.chunk":
                assert "pcm16_b64" in msg
            elif mtype == "audio.commit":
                assert msg.get("auto_steer") is True
                assert msg.get("auto_plan") is False
                steered = True
                await ws.send(
                    json.dumps(
                        {
                            "type": "transcript.final",
                            "text": "点确认",
                            "is_stop": False,
                            "native_audio": True,
                            "applied_steer": True,
                            "utterance_id": msg.get("utterance_id", ""),
                        }
                    )
                )
            elif mtype == "frame.push":
                seq = msg["frame_seq"]
                if steered and pending_barge_rev is not None and not late_ack_sent[0]:
                    late_ack_sent[0] = True
                    await ws.send(
                        json.dumps(
                            {
                                "type": "goal.barge_in.ack",
                                "session_id": "late-ack-sess",
                                "revision": pending_barge_rev,
                            }
                        )
                    )
                await ws.send(json.dumps({"type": "frame.ack", "frame_seq": seq}))
            elif mtype == "turn.request":
                assert msg.get("frame_seq") == seq
                turn_n += 1
                if not steered:
                    wait_started.set()
                    act: dict[str, Any] = {"action": "wait", "duration_ms": 4000}
                elif turn_n == 2:
                    act = {"action": "click", "x": 500, "y": 500}
                else:
                    act = {"action": "done", "reason": "late_barge_ack_drained"}
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": "late-ack-sess",
                            "revision": msg["revision"],
                            "frame_seq": seq,
                            "action_id": f"la-{turn_n}",
                            "action": act,
                        }
                    )
                )

    rt1 = VirtualDesktopRuntime()
    ctrl1 = MySkyController(rt1, cfg)
    async with websockets.serve(_late_ack_gw, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        run_task = asyncio.create_task(
            ctrl1.run_goal("Drain late ack", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        )
        await asyncio.wait_for(wait_started.wait(), timeout=2.0)
        assert await ctrl1.submit_native_audio(b"\x01\x02" * 6400, utterance_id="u-late") is True
        summary1 = await asyncio.wait_for(run_task, timeout=4.0)

    assert late_ack_sent[0] is True
    assert summary1.completed is True
    assert summary1.reason == "late_barge_ack_drained"
    assert rt1.buttons[0].clicked_count == 1

    # 2. Draft mode (auto_steer=False) & error transcript must NEVER auto-resume stale task.
    wait2 = asyncio.Event()
    commits_seen: list[dict[str, Any]] = []
    transcripts2: list[dict[str, Any]] = []

    async def _draft_err_gw(ws: Any) -> None:
        await ws.send(
            json.dumps(
                {
                    "type": "welcome",
                    "session_id": "draft-err-sess",
                    "duplex_streaming": True,
                    "live_steering": True,
                    "native_audio_stream": True,
                }
            )
        )
        seq = 0
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg["type"]
            if mtype == "goal.set":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.ack",
                            "session_id": "draft-err-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "goal.barge_in":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.barge_in.ack",
                            "session_id": "draft-err-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "audio.commit":
                commits_seen.append(msg)
                if len(commits_seen) == 1:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "transcript.final",
                                "text": "草稿文本",
                                "is_stop": False,
                                "native_audio": True,
                                "applied_steer": False,
                                "utterance_id": msg.get("utterance_id", ""),
                            }
                        )
                    )
                else:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "transcript.final",
                                "text": "",
                                "is_stop": False,
                                "native_audio": True,
                                "applied_steer": False,
                                "error": "audio_chunk_rejected",
                                "utterance_id": msg.get("utterance_id", ""),
                            }
                        )
                    )
            elif mtype == "frame.push":
                seq = msg["frame_seq"]
                await ws.send(json.dumps({"type": "frame.ack", "frame_seq": seq}))
            elif mtype == "turn.request":
                wait2.set()
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": "draft-err-sess",
                            "revision": msg["revision"],
                            "frame_seq": seq,
                            "action_id": "w-2",
                            "action": {"action": "wait", "duration_ms": 4000},
                        }
                    )
                )

    rt2 = VirtualDesktopRuntime()
    ctrl2 = MySkyController(rt2, cfg, on_transcript=lambda m: transcripts2.append(m))
    ctrl2._BARGE_IN_AUTO_RESUME_S = 0.25
    async with websockets.serve(_draft_err_gw, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        run_task2 = asyncio.create_task(
            ctrl2.run_goal("Draft & error test", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        )
        await asyncio.wait_for(wait2.wait(), timeout=2.0)
        assert (
            await ctrl2.submit_native_audio(
                b"\x01\x02" * 3200, utterance_id="u-draft", auto_steer=False
            )
            is True
        )
        await asyncio.sleep(0.08)
        assert not run_task2.done()
        assert (
            await ctrl2.submit_native_audio(
                b"\x01\x02" * 3200, utterance_id="u-err", auto_steer=False
            )
            is True
        )
        summary2 = await asyncio.wait_for(run_task2, timeout=2.0)

    assert len(commits_seen) == 2
    assert all(c["auto_steer"] is False and c["auto_plan"] is False for c in commits_seen)
    assert summary2.completed is False
    assert "audio_chunk_rejected" in summary2.reason
    assert rt2.buttons[0].clicked_count == 0
    assert any(t.get("text") == "草稿文本" for t in transcripts2)
    assert any(t.get("error") == "audio_chunk_rejected" for t in transcripts2)

    # 3. Astra Rev 2 P1-1: draft final holds barge-in pause past _BARGE_IN_AUTO_RESUME_S with
    #    ZERO goal.resume and ZERO clicks until explicit steer_goal or cancel.
    wait3 = asyncio.Event()
    resumes_seen: list[dict[str, Any]] = []
    steers_seen: list[dict[str, Any]] = []

    async def _draft_hold_gw(ws: Any) -> None:
        await ws.send(
            json.dumps(
                {
                    "type": "welcome",
                    "session_id": "draft-hold-sess",
                    "duplex_streaming": True,
                    "live_steering": True,
                    "native_audio_stream": True,
                }
            )
        )
        seq = 0
        steered = False
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg["type"]
            if mtype == "goal.set":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.ack",
                            "session_id": "draft-hold-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "goal.barge_in":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.barge_in.ack",
                            "session_id": "draft-hold-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "goal.resume":
                resumes_seen.append(msg)
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.resumed",
                            "session_id": "draft-hold-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "goal.steer":
                steers_seen.append(msg)
                steered = True
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.steered",
                            "session_id": "draft-hold-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "audio.commit":
                await ws.send(
                    json.dumps(
                        {
                            "type": "transcript.final",
                            "text": "请先确认草稿",
                            "is_stop": False,
                            "suppressed": False,
                            "native_audio": True,
                            "applied_steer": False,
                            "utterance_id": msg.get("utterance_id", ""),
                        }
                    )
                )
            elif mtype == "frame.push":
                seq = msg["frame_seq"]
                await ws.send(json.dumps({"type": "frame.ack", "frame_seq": seq}))
            elif mtype == "turn.request":
                if not steered:
                    wait3.set()
                    act: dict[str, Any] = {"action": "wait", "duration_ms": 4000}
                else:
                    act = {"action": "done", "reason": "explicit_steer_after_draft"}
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": "draft-hold-sess",
                            "revision": msg["revision"],
                            "frame_seq": seq,
                            "action_id": "dh-1",
                            "action": act,
                        }
                    )
                )

    rt3 = VirtualDesktopRuntime()
    ctrl3 = MySkyController(rt3, cfg)
    ctrl3._BARGE_IN_AUTO_RESUME_S = 0.15
    async with websockets.serve(_draft_hold_gw, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        run_task3 = asyncio.create_task(
            ctrl3.run_goal("Draft hold test", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        )
        await asyncio.wait_for(wait3.wait(), timeout=2.0)
        assert (
            await ctrl3.submit_native_audio(
                b"\x01\x02" * 3200, utterance_id="u-draft-hold", auto_steer=False
            )
            is True
        )
        # Wait well past _BARGE_IN_AUTO_RESUME_S (0.15s) -> must stay paused, 0 goal.resume, 0 clicks.
        await asyncio.sleep(0.35)
        assert not run_task3.done()
        assert resumes_seen == []
        assert rt3.buttons[0].clicked_count == 0
        # Explicit steer exits the draft pause cleanly.
        assert ctrl3.steer_goal("确认发送草稿") is True
        summary3 = await asyncio.wait_for(run_task3, timeout=3.0)

    assert summary3.completed is True
    assert summary3.reason == "explicit_steer_after_draft"
    assert resumes_seen == []
    assert len(steers_seen) == 1
    assert rt3.buttons[0].clicked_count == 0


@pytest.mark.asyncio
async def test_unmocked_controller_gateway_native_av_video_pump_stop_steer_and_draft() -> None:
    """Real MySkyController + real create_gateway_app E2E (zero mocking of either peer)."""
    import uvicorn

    from mysky.config import DuplexSettings, GatewaySettings, ModelSettings
    from mysky.gateway.server import create_gateway_app
    from mysky.providers import PlannerResult, VisionPlanner

    class _NativeAvE2EPlanner(VisionPlanner):
        model_name = "e2e-native-av-mock"

        def __init__(self, *, scenario: str) -> None:
            self.scenario = scenario
            self.plan_calls = 0
            self.stream_audio_calls = 0
            self.received_pcm_bytes = 0
            self.received_stream_frames = 0
            self.first_plan_started = asyncio.Event()
            self.allow_first_plan = asyncio.Event()

        def supports_persistent_stream(self) -> bool:
            return True

        def supports_native_audio_stream(self) -> bool:
            return True

        async def push_video_frame(self, session_id: str, frame: Any) -> None:
            self.received_stream_frames += 1

        async def plan(self, ctx: Any) -> PlannerResult:
            if ctx.passive_frame:
                return PlannerResult(
                    action=DesktopAction(kind=ActionKind.NOOP, reason="duplex_silent_gate"),
                    latency_ms=5.0,
                    model=self.model_name,
                )
            self.plan_calls += 1
            if self.scenario == "video_pump":
                await asyncio.sleep(0.35)
                if self.plan_calls == 1:
                    return PlannerResult(
                        action=DesktopAction(kind=ActionKind.WAIT, duration_ms=700, reason="wait"),
                        latency_ms=350.0,
                        model=self.model_name,
                    )
                if self.plan_calls == 2:
                    return PlannerResult(
                        action=DesktopAction(
                            kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM"
                        ),
                        latency_ms=350.0,
                        model=self.model_name,
                    )
                return PlannerResult(
                    action=DesktopAction(kind=ActionKind.DONE, reason="video-pump-done"),
                    latency_ms=5.0,
                    model=self.model_name,
                )

            if self.plan_calls == 1:
                self.first_plan_started.set()
                await asyncio.wait_for(self.allow_first_plan.wait(), timeout=5.0)
                return PlannerResult(
                    action=DesktopAction(
                        kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM"
                    ),
                    latency_ms=50.0,
                    model=self.model_name,
                )
            if "搜索" in ctx.goal or "搜索" in ctx.steering_text:
                return PlannerResult(
                    action=DesktopAction(kind=ActionKind.DONE, reason="steered-search-done"),
                    latency_ms=5.0,
                    model=self.model_name,
                )
            return PlannerResult(
                action=DesktopAction(
                    kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM"
                ),
                latency_ms=5.0,
                model=self.model_name,
            )

        async def stream_audio_turn(
            self, ctx: Any, *, pcm16: bytes, sample_rate_hz: int = 16000
        ) -> tuple[str, PlannerResult | None]:
            self.stream_audio_calls += 1
            self.received_pcm_bytes += len(pcm16)
            assert len(ctx.frame.jpeg_bytes) > 0
            if self.scenario == "stop":
                return "停止", None
            return (
                "改为点击搜索",
                PlannerResult(
                    action=DesktopAction(
                        kind=ActionKind.CLICK, target=NormCoord(500, 500), label="UNSOLICITED"
                    ),
                    latency_ms=10.0,
                    model=self.model_name,
                ),
            )

    async def _run(
        scenario: str,
    ) -> tuple[Any, _NativeAvE2EPlanner, VirtualDesktopRuntime, list[dict[str, Any]]]:
        planner = _NativeAvE2EPlanner(scenario=scenario)
        cfg = AppSettings(
            gateway=GatewaySettings(host="127.0.0.1", port=0, max_fps=10.0),
            model=ModelSettings(provider="duplex"),
            duplex=DuplexSettings(
                persistent_session=True, native_audio_input=True, video_stream_fps=4.0
            ),
            safety=SafetySettings(mode="autonomous", max_steps=10),
        )
        app = create_gateway_app(cfg, planner=planner, asr=None)
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        srv_task = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.02)
        port = server.servers[0].sockets[0].getsockname()[1]

        try:
            rt = VirtualDesktopRuntime()
            if scenario == "video_pump":
                from PIL import ImageDraw

                orig_img = rt.capture_image
                counter = [0]

                def _dynamic_img() -> Any:
                    counter[0] += 1
                    img = orig_img()
                    c = (counter[0] * 53) % 240
                    ImageDraw.Draw(img).rectangle([0, 0, 260, 140], fill=(c, 240 - c, 80))
                    return img

                rt.capture_image = _dynamic_img  # type: ignore[method-assign]

            transcripts: list[dict[str, Any]] = []
            ctrl = MySkyController(rt, cfg, on_transcript=lambda ev: transcripts.append(ev))
            task = asyncio.create_task(
                ctrl.run_goal(
                    "Click CONFIRM button", gateway_url=f"ws://127.0.0.1:{port}/ws/session"
                )
            )
            if scenario != "video_pump":
                await asyncio.wait_for(planner.first_plan_started.wait(), timeout=5.0)
                pcm = b"\x10\x20" * 16000
                ok = await ctrl.submit_native_audio(
                    pcm,
                    sample_rate=16000,
                    utterance_id=f"u-{scenario}",
                    auto_steer=(scenario != "draft"),
                )
                assert ok is True
                planner.allow_first_plan.set()
                if scenario == "stop":
                    for _ in range(40):
                        if any(t.get("is_stop") for t in transcripts):
                            ctrl.cancel()
                            break
                        await asyncio.sleep(0.05)
                elif scenario == "draft":
                    for _ in range(40):
                        if transcripts:
                            break
                        await asyncio.sleep(0.05)
                    await asyncio.sleep(0.25)
                    assert rt.buttons[0].clicked_count == 0
                    ctrl.cancel()
            summary = await asyncio.wait_for(task, timeout=10.0)
            return summary, planner, rt, transcripts
        finally:
            server.should_exit = True
            await srv_task

    # 1) 1.5/2.0 FPS dynamic video pump must never trigger frame_seq mismatch.
    s1, p1, r1, _ = await _run("video_pump")
    assert s1.completed is True
    assert r1.buttons[0].clicked_count == 1
    assert p1.received_stream_frames >= 1

    # 2) Native audio stop delivers exact PCM bytes and produces zero clicks.
    _, p2, r2, tr2 = await _run("stop")
    assert p2.stream_audio_calls == 1
    assert p2.received_pcm_bytes == 32000
    assert r2.buttons[0].clicked_count == 0
    assert any(t.get("is_stop") is True for t in tr2)

    # 3) Native audio auto_steer applies once without unsolicited proposals or extra plans.
    s3, p3, r3, tr3 = await _run("steer")
    assert s3.completed is True
    assert s3.reason == "steered-search-done"
    assert p3.stream_audio_calls == 1
    assert p3.received_pcm_bytes == 32000
    assert p3.plan_calls == 2
    assert r3.buttons[0].clicked_count == 0
    assert any(t.get("applied_steer") is True for t in tr3)

    # 4) Native audio draft mode (auto_steer=False) leaves draft without mutating goal or clicking.
    _, p4, r4, tr4 = await _run("draft")
    assert p4.stream_audio_calls == 1
    assert p4.received_pcm_bytes == 32000
    assert p4.plan_calls == 1
    assert r4.buttons[0].clicked_count == 0
    assert any(t.get("text") == "改为点击搜索" and t.get("applied_steer") is False for t in tr4)


@pytest.mark.asyncio
async def test_r2_p1_1_concurrent_ws_reader_during_blocked_capture_and_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2-P1-1: persistent WS reader delivers transcript.final(error/is_stop) <0.2s during 0.6s capture_now."""
    import mysky.gateway.server as gateway_server
    from mysky.config import DuplexSettings

    before_tasks = set(asyncio.all_tasks())

    # 1) Unmocked MySkyController + real create_gateway_app:
    #    capture_now blocks for 0.6s; submit_native_audio hits gateway grace timeout (0.06s)
    #    and delivers transcript.final(error="no_valid_video_frame") <0.2s BEFORE capture_now ends.
    monkeypatch.setattr(gateway_server, "_AUDIO_FIRST_FRAME_WAIT_S", 0.06)

    class _NoFrameAudioPlanner(VisionPlanner):
        model_name = "r2-no-frame-mock"

        def __init__(self) -> None:
            self.stream_audio_calls = 0

        def supports_persistent_stream(self) -> bool:
            return True

        def supports_native_audio_stream(self) -> bool:
            return True

        async def stream_audio_turn(
            self, ctx: TurnContext, *, pcm16: bytes, sample_rate_hz: int = 16000
        ) -> tuple[str, PlannerResult | None]:
            self.stream_audio_calls += 1
            assert len(ctx.frame.jpeg_bytes) > 0
            return "unexpected", None

        async def plan(self, ctx: TurnContext) -> PlannerResult:
            return PlannerResult(
                action=DesktopAction(kind=ActionKind.DONE, reason="done"),
                latency_ms=1.0,
                model=self.model_name,
            )

    loop = asyncio.get_running_loop()
    capture_entered_1 = asyncio.Event()
    capture_done_mono_1: list[float] = []

    class _BlockingCaptureRt(VirtualDesktopRuntime):
        def __init__(self, entered_ev: asyncio.Event, done_ts: list[float]) -> None:
            super().__init__()
            self._entered_ev = entered_ev
            self._done_ts = done_ts
            self._blocked_once = False

        def capture_frame(self, frame_seq: int, *, max_width: int = 1280, quality: int = 80) -> Any:
            if not self._blocked_once:
                self._blocked_once = True
                loop.call_soon_threadsafe(self._entered_ev.set)
                time.sleep(0.6)
                self._done_ts.append(time.monotonic())
            return super().capture_frame(frame_seq, max_width=max_width, quality=quality)

    planner1 = _NoFrameAudioPlanner()
    cfg1 = AppSettings(
        gateway=GatewaySettings(host="127.0.0.1", port=0, max_fps=15.0),
        model=ModelSettings(provider="duplex"),
        duplex=DuplexSettings(
            persistent_session=True, native_audio_input=True, video_stream_fps=0.0
        ),
        safety=SafetySettings(mode="autonomous", max_steps=4),
    )
    srv1, srv1_task, port1 = await _run_with_server(
        create_gateway_app(cfg1, planner=planner1, asr=None)
    )
    events_1: list[tuple[float, dict[str, Any]]] = []
    err_seen_1 = asyncio.Event()

    async def _on_tr_1(msg: dict[str, Any]) -> None:
        events_1.append((time.monotonic(), msg))
        if msg.get("error") == "no_valid_video_frame":
            err_seen_1.set()

    try:
        rt1 = _BlockingCaptureRt(capture_entered_1, capture_done_mono_1)
        ctrl1 = MySkyController(rt1, cfg1, on_transcript=_on_tr_1)
        ctrl1._BARGE_IN_AUTO_RESUME_S = 0.12
        run_task_1 = asyncio.create_task(
            ctrl1.run_goal(
                "Blocked capture error", gateway_url=f"ws://127.0.0.1:{port1}/ws/session"
            )
        )
        await asyncio.wait_for(capture_entered_1.wait(), timeout=2.0)
        t_submit = time.monotonic()
        ok = await ctrl1.submit_native_audio(
            b"\x10\x20" * 1600, sample_rate=16000, utterance_id="utt-cap-err"
        )
        assert ok is True
        await asyncio.wait_for(err_seen_1.wait(), timeout=0.2)
        err_mono = events_1[0][0]
        assert (err_mono - t_submit) < 0.2
        assert not capture_done_mono_1, "error transcript must arrive before capture ends"

        summary1 = await asyncio.wait_for(run_task_1, timeout=3.0)
        assert capture_done_mono_1 and err_mono < capture_done_mono_1[0]
        assert summary1.completed is False
        assert "no_valid_video_frame" in summary1.reason
        assert planner1.stream_audio_calls == 0
        assert rt1.buttons[0].clicked_count == 0
    finally:
        srv1.should_exit = True
        await srv1_task

    # 2) Blocked 0.6s capture_now while gateway pushes BOTH transcript.final(error="no_valid_video_frame")
    #    and transcript.final(is_stop=True) (+ partial): callbacks MUST arrive <0.2s before capture ends
    #    and is_stop=True cancels the run with zero clicks.
    capture_entered_2 = asyncio.Event()
    capture_done_mono_2: list[float] = []
    sent_push_mono: list[float] = []
    err_seen_2 = asyncio.Event()
    stop_seen_2 = asyncio.Event()
    events_2: list[tuple[float, dict[str, Any]]] = []

    async def _push_during_capture_gw(ws: Any) -> None:
        await ws.send(
            json.dumps(
                {
                    "type": "welcome",
                    "session_id": "r2-ws-reader-sess",
                    "duplex_streaming": True,
                    "live_steering": True,
                    "native_audio_stream": True,
                    "video_stream_fps": 0.0,
                }
            )
        )
        async for raw in ws:
            msg = json.loads(raw)
            if msg.get("type") == "goal.set":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.ack",
                            "session_id": "r2-ws-reader-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
                await asyncio.wait_for(capture_entered_2.wait(), timeout=2.0)
                sent_push_mono.append(time.monotonic())
                await ws.send(
                    json.dumps(
                        {
                            "type": "transcript.partial",
                            "text": "停",
                            "utterance_id": "utt-cap-stop",
                        }
                    )
                )
                await ws.send(
                    json.dumps(
                        {
                            "type": "transcript.final",
                            "text": "",
                            "suppressed": False,
                            "is_stop": False,
                            "native_audio": True,
                            "applied_steer": False,
                            "error": "no_valid_video_frame",
                            "utterance_id": "utt-cap-err2",
                        }
                    )
                )
                await ws.send(
                    json.dumps(
                        {
                            "type": "transcript.final",
                            "text": "停止",
                            "suppressed": False,
                            "is_stop": True,
                            "native_audio": True,
                            "applied_steer": False,
                            "utterance_id": "utt-cap-stop",
                        }
                    )
                )
            elif msg.get("type") == "goal.cancel":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.cancelled",
                            "session_id": "r2-ws-reader-sess",
                            "revision": msg["revision"],
                        }
                    )
                )

    async def _on_tr_2(msg: dict[str, Any]) -> None:
        events_2.append((time.monotonic(), msg))
        if msg.get("type") == "transcript.final" and msg.get("error") == "no_valid_video_frame":
            err_seen_2.set()
        if msg.get("type") == "transcript.final" and msg.get("is_stop") is True:
            stop_seen_2.set()

    rt2 = _BlockingCaptureRt(capture_entered_2, capture_done_mono_2)
    ctrl2 = MySkyController(rt2, cfg1, on_transcript=_on_tr_2)
    async with websockets.serve(_push_during_capture_gw, "127.0.0.1", 0) as ws_srv:
        port2 = ws_srv.sockets[0].getsockname()[1]
        run_task_2 = asyncio.create_task(
            ctrl2.run_goal("Stop during capture", gateway_url=f"ws://127.0.0.1:{port2}/ws/session")
        )
        await asyncio.wait_for(asyncio.gather(err_seen_2.wait(), stop_seen_2.wait()), timeout=1.5)
        assert not capture_done_mono_2, "Both error and is_stop must arrive before capture_now ends"
        t0 = sent_push_mono[0]
        err_t = next(t for t, m in events_2 if m.get("error") == "no_valid_video_frame")
        stop_t = next(t for t, m in events_2 if m.get("is_stop") is True)
        assert (err_t - t0) < 0.2
        assert (stop_t - t0) < 0.2
        assert any(
            m.get("type") == "transcript.partial" and m.get("text") == "停" for _, m in events_2
        )

        summary2 = await asyncio.wait_for(run_task_2, timeout=3.0)
        assert capture_done_mono_2 and stop_t < capture_done_mono_2[0]
        assert summary2.completed is False
        assert summary2.reason == "cancelled"
        assert rt2.buttons[0].clicked_count == 0

    # 3) Abrupt WS disconnect propagates cleanly via ws_inbox sentinel with zero hang / task leak.
    async def _drop_after_ack_gw(ws: Any) -> None:
        await ws.send(json.dumps({"type": "welcome", "session_id": "drop-sess"}))
        raw = await ws.recv()
        msg = json.loads(raw)
        await ws.send(
            json.dumps({"type": "goal.ack", "session_id": "drop-sess", "revision": msg["revision"]})
        )
        await ws.close(code=1011, reason="abrupt_drop")

    ctrl3 = MySkyController(VirtualDesktopRuntime(), cfg1)
    async with websockets.serve(_drop_after_ack_gw, "127.0.0.1", 0) as drop_srv:
        port3 = drop_srv.sockets[0].getsockname()[1]
        with pytest.raises(websockets.exceptions.ConnectionClosed):
            await asyncio.wait_for(
                ctrl3.run_goal("Drop test", gateway_url=f"ws://127.0.0.1:{port3}/ws/session"),
                timeout=2.0,
            )

    assert asyncio.all_tasks() - before_tasks == set()


@pytest.mark.asyncio
async def test_r2_p1_1_astra_first_frame_barge_in_default_grace_and_protected_guard() -> None:
    """Astra P1: default 1.5s grace succeeds on steer/stop/draft during 350ms capture; protected stays blocked."""
    import mysky.gateway.server as gateway_server
    from mysky.config import DuplexSettings
    from mysky.protocol import FrameRecord

    assert gateway_server._AUDIO_FIRST_FRAME_WAIT_S == 1.5
    before_tasks = set(asyncio.all_tasks())
    loop = asyncio.get_running_loop()

    class _FirstFrameAudioPlanner(VisionPlanner):
        model_name = "astra-first-frame-mock"

        def __init__(self, *, scenario: str) -> None:
            self.scenario = scenario
            self.pushed_stream_frames: list[FrameRecord] = []
            self.stream_audio_calls: list[tuple[TurnContext, bytes]] = []
            self.plan_calls = 0

        def supports_persistent_stream(self) -> bool:
            return True

        def supports_native_audio_stream(self) -> bool:
            return True

        async def push_video_frame(self, session_id: str, frame: FrameRecord) -> None:
            self.pushed_stream_frames.append(frame)

        async def stream_audio_turn(
            self, ctx: TurnContext, *, pcm16: bytes, sample_rate_hz: int = 16000
        ) -> tuple[str, PlannerResult | None]:
            assert len(ctx.frame.jpeg_bytes) > 0
            self.stream_audio_calls.append((ctx, pcm16))
            if self.scenario == "stop":
                return "停止", None
            if self.scenario == "draft":
                return "请确认首帧草稿", None
            return "改为点击搜索", None

        async def plan(self, ctx: TurnContext) -> PlannerResult:
            self.plan_calls += 1
            if "搜索" in ctx.goal or "搜索" in ctx.steering_text:
                return PlannerResult(
                    action=DesktopAction(kind=ActionKind.DONE, reason="steered-first-frame-done"),
                    latency_ms=2.0,
                    model=self.model_name,
                )
            return PlannerResult(
                action=DesktopAction(
                    kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM"
                ),
                latency_ms=2.0,
                model=self.model_name,
            )

    class _SlowFirstCaptureRt(VirtualDesktopRuntime):
        def __init__(self, entered_ev: asyncio.Event, *, window_title: str = "MySky Demo") -> None:
            super().__init__(window_title=window_title)
            self._entered_ev = entered_ev
            self._delayed_once = False

        def capture_frame(self, frame_seq: int, *, max_width: int = 1280, quality: int = 80) -> Any:
            if not self._delayed_once:
                self._delayed_once = True
                loop.call_soon_threadsafe(self._entered_ev.set)
                time.sleep(0.35)
            return super().capture_frame(frame_seq, max_width=max_width, quality=quality)

    cfg = AppSettings(
        gateway=GatewaySettings(host="127.0.0.1", port=0, max_fps=15.0),
        model=ModelSettings(provider="duplex"),
        duplex=DuplexSettings(
            persistent_session=True, native_audio_input=True, video_stream_fps=0.0
        ),
        safety=SafetySettings(mode="autonomous", max_steps=6),
    )

    async def _run_scenario(
        scenario: str,
    ) -> tuple[Any, _FirstFrameAudioPlanner, VirtualDesktopRuntime, list[dict[str, Any]]]:
        planner = _FirstFrameAudioPlanner(scenario=scenario)
        srv, srv_task, port = await _run_with_server(
            create_gateway_app(cfg, planner=planner, asr=None)
        )
        entered = asyncio.Event()
        win_title = "1Password — Vault" if scenario == "protected" else "MySky Demo"
        rt = _SlowFirstCaptureRt(entered, window_title=win_title)
        transcripts: list[dict[str, Any]] = []
        tr_seen = asyncio.Event()

        def _on_tr(msg: dict[str, Any]) -> None:
            transcripts.append(msg)
            if msg.get("type") == "transcript.final":
                tr_seen.set()

        ctrl = MySkyController(rt, cfg, on_transcript=_on_tr)
        if scenario == "draft":
            ctrl._BARGE_IN_AUTO_RESUME_S = 0.2
        elif scenario == "protected":
            ctrl._BARGE_IN_AUTO_RESUME_S = 1.8

        try:
            task = asyncio.create_task(
                ctrl.run_goal(
                    "Click CONFIRM button", gateway_url=f"ws://127.0.0.1:{port}/ws/session"
                )
            )
            await asyncio.wait_for(entered.wait(), timeout=2.0)
            ok = await ctrl.submit_native_audio(
                b"\x10\x20" * 3200,
                sample_rate=16000,
                utterance_id=f"u-first-{scenario}",
                auto_steer=(scenario != "draft"),
            )
            assert ok is True
            if scenario == "draft":
                await asyncio.wait_for(tr_seen.wait(), timeout=2.0)
                await asyncio.sleep(0.3)
                assert not task.done()
                assert rt.buttons[0].clicked_count == 0
                assert planner.plan_calls == 0
                ctrl.cancel()
            elif scenario == "protected":
                await asyncio.wait_for(tr_seen.wait(), timeout=3.0)
            summary = await asyncio.wait_for(task, timeout=4.0)
            return summary, planner, rt, transcripts
        finally:
            srv.should_exit = True
            await srv_task

    # 1) Voice steer during 350ms first capture succeeds under default 1.5s grace with 0 old clicks.
    s_steer, p_steer, r_steer, tr_steer = await _run_scenario("steer")
    assert s_steer.completed is True
    assert s_steer.reason == "steered-first-frame-done"
    assert len(p_steer.pushed_stream_frames) == 1
    assert len(p_steer.pushed_stream_frames[0].jpeg_bytes) > 0
    assert len(p_steer.stream_audio_calls) == 1
    assert r_steer.buttons[0].clicked_count == 0
    assert not any(t.get("error") == "no_valid_video_frame" for t in tr_steer)
    assert any(t.get("applied_steer") is True and t.get("text") == "改为点击搜索" for t in tr_steer)

    # 2) Voice stop during 350ms first capture succeeds under default 1.5s grace with 0 clicks.
    s_stop, p_stop, r_stop, tr_stop = await _run_scenario("stop")
    assert s_stop.completed is False
    assert s_stop.reason == "cancelled"
    assert len(p_stop.pushed_stream_frames) == 1
    assert len(p_stop.stream_audio_calls) == 1
    assert p_stop.plan_calls == 0
    assert r_stop.buttons[0].clicked_count == 0
    assert not any(t.get("error") == "no_valid_video_frame" for t in tr_stop)
    assert any(t.get("is_stop") is True for t in tr_stop)

    # 3) Voice draft during 350ms first capture succeeds under default 1.5s grace and holds pause.
    s_draft, p_draft, r_draft, tr_draft = await _run_scenario("draft")
    assert s_draft.completed is False
    assert len(p_draft.pushed_stream_frames) == 1
    assert len(p_draft.stream_audio_calls) == 1
    assert p_draft.plan_calls == 0
    assert r_draft.buttons[0].clicked_count == 0
    assert not any(t.get("error") == "no_valid_video_frame" for t in tr_draft)
    assert any(
        t.get("text") == "请确认首帧草稿" and t.get("applied_steer") is False for t in tr_draft
    )

    # 4) Protected window during 350ms first capture uploads ZERO frames and never calls audio model.
    s_prot, p_prot, r_prot, tr_prot = await _run_scenario("protected")
    assert s_prot.completed is False
    assert "no_valid_video_frame" in s_prot.reason
    assert len(p_prot.pushed_stream_frames) == 0
    assert len(p_prot.stream_audio_calls) == 0
    assert p_prot.plan_calls == 0
    assert r_prot.buttons[0].clicked_count == 0
    assert any(t.get("error") == "no_valid_video_frame" for t in tr_prot)

    # 5) Barge-in BEFORE Step 1 capture_now even begins: _handle_barge_in_pause silently captures
    #    and pushes one safe trigger="stream" context frame so early audio.commit succeeds!
    p_pre = _FirstFrameAudioPlanner(scenario="steer")
    srv_pre, srv_pre_task, port_pre = await _run_with_server(
        create_gateway_app(cfg, planner=p_pre, asr=None)
    )
    caps_ready = asyncio.Event()
    tr_pre: list[dict[str, Any]] = []
    rt_pre = VirtualDesktopRuntime()
    ctrl_pre_box: list[MySkyController] = []

    def _on_caps_pre(_caps: dict[str, Any]) -> None:
        ctrl_pre_box[0].barge_in()
        caps_ready.set()

    ctrl_pre = MySkyController(
        rt_pre,
        cfg,
        on_transcript=lambda m: tr_pre.append(m),
        on_capabilities_change=_on_caps_pre,
    )
    ctrl_pre_box.append(ctrl_pre)
    try:
        task_pre = asyncio.create_task(
            ctrl_pre.run_goal(
                "Click CONFIRM button", gateway_url=f"ws://127.0.0.1:{port_pre}/ws/session"
            )
        )
        await asyncio.wait_for(caps_ready.wait(), timeout=2.0)
        assert (
            await ctrl_pre.submit_native_audio(
                b"\x10\x20" * 3200, sample_rate=16000, utterance_id="u-pre-cap"
            )
            is True
        )
        s_pre = await asyncio.wait_for(task_pre, timeout=4.0)
    finally:
        srv_pre.should_exit = True
        await srv_pre_task

    assert s_pre.completed is True
    assert s_pre.reason == "steered-first-frame-done"
    assert len(p_pre.pushed_stream_frames) == 1
    assert len(p_pre.stream_audio_calls) == 1
    assert rt_pre.buttons[0].clicked_count == 0
    assert not any(t.get("error") == "no_valid_video_frame" for t in tr_pre)

    assert asyncio.all_tasks() - before_tasks == set()


@pytest.mark.asyncio
async def test_r2_p1_1_neon_ephemeral_state_reset_across_bypass_paths() -> None:
    """Neon P1-1: reset barge-in ephemeral flags on suppressed resume, text steer, and resume()."""
    cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="autonomous", max_steps=8),
    )
    loop = asyncio.get_running_loop()

    class _SlowCaptureOnceRt(VirtualDesktopRuntime):
        def __init__(self, entered_ev: asyncio.Event, delay_s: float = 0.35) -> None:
            super().__init__()
            self._entered_ev = entered_ev
            self._delay_s = delay_s
            self._delayed = False

        def capture_frame(self, frame_seq: int, *, max_width: int = 1280, quality: int = 80) -> Any:
            if not self._delayed:
                self._delayed = True
                loop.call_soon_threadsafe(self._entered_ev.set)
                time.sleep(self._delay_s)
            return super().capture_frame(frame_seq, max_width=max_width, quality=quality)

    # 1) suppressed=True during capture_now auto-resumes & clears barge_in_sent_to_gateway so a
    #    second barge_in MUST send a second goal.barge_in.
    barge_in_count_1 = 0
    wait_entered_1 = asyncio.Event()
    suppressed_seen_1 = asyncio.Event()

    async def _suppressed_gw(ws: Any) -> None:
        nonlocal barge_in_count_1
        await ws.send(
            json.dumps(
                {
                    "type": "welcome",
                    "session_id": "neon-supp-sess",
                    "duplex_streaming": True,
                    "live_steering": True,
                    "native_audio_stream": True,
                }
            )
        )
        seq = 0
        commits = 0
        steered = False
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg["type"]
            if mtype == "goal.set":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.ack",
                            "session_id": "neon-supp-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "goal.barge_in":
                barge_in_count_1 += 1
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.barge_in.ack",
                            "session_id": "neon-supp-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "audio.commit":
                commits += 1
                if commits == 1:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "transcript.final",
                                "text": "",
                                "suppressed": True,
                                "is_stop": False,
                                "native_audio": True,
                                "applied_steer": False,
                                "utterance_id": msg.get("utterance_id", ""),
                            }
                        )
                    )
                else:
                    steered = True
                    await ws.send(
                        json.dumps(
                            {
                                "type": "transcript.final",
                                "text": "二次纠偏完成",
                                "suppressed": False,
                                "is_stop": False,
                                "native_audio": True,
                                "applied_steer": True,
                                "utterance_id": msg.get("utterance_id", ""),
                            }
                        )
                    )
            elif mtype == "frame.push":
                seq = msg["frame_seq"]
                ack: dict[str, Any] = {"type": "frame.ack", "frame_seq": seq}
                if msg.get("trigger") == "stream":
                    ack["trigger"] = "stream"
                await ws.send(json.dumps(ack))
            elif mtype == "turn.request":
                if not steered:
                    wait_entered_1.set()
                    act: dict[str, Any] = {"action": "wait", "duration_ms": 4000}
                else:
                    act = {"action": "done", "reason": "second_barge_in_sent"}
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": "neon-supp-sess",
                            "revision": msg["revision"],
                            "frame_seq": seq,
                            "action_id": f"sp-{commits}",
                            "action": act,
                        }
                    )
                )

    cap_entered_1 = asyncio.Event()
    rt1 = _SlowCaptureOnceRt(cap_entered_1)
    ctrl1 = MySkyController(
        rt1,
        cfg,
        on_transcript=lambda m: suppressed_seen_1.set() if m.get("suppressed") else None,
    )
    async with websockets.serve(_suppressed_gw, "127.0.0.1", 0) as srv1:
        port1 = srv1.sockets[0].getsockname()[1]
        task1 = asyncio.create_task(
            ctrl1.run_goal("Suppressed reset", gateway_url=f"ws://127.0.0.1:{port1}/ws/session")
        )
        await asyncio.wait_for(cap_entered_1.wait(), timeout=2.0)
        assert await ctrl1.submit_native_audio(b"\x01\x02" * 1600, utterance_id="u-noise") is True
        await asyncio.wait_for(suppressed_seen_1.wait(), timeout=1.0)
        await asyncio.wait_for(wait_entered_1.wait(), timeout=2.0)
        assert await ctrl1.submit_native_audio(b"\x01\x02" * 1600, utterance_id="u-real") is True
        summary1 = await asyncio.wait_for(task1, timeout=3.0)

    assert barge_in_count_1 == 2
    assert summary1.completed is True
    assert summary1.reason == "second_barge_in_sent"

    # 2 & 3) Draft or audio_error during capture_now bypassed via steer_goal() or resume_after_barge_in()
    #        must clear native_draft_pending, native_audio_error, and barge_in_sent_to_gateway.
    async def _run_bypass_case(*, first_kind: str, recovery: str) -> tuple[Any, int, int]:
        cap_ev = asyncio.Event()
        wait_ev = asyncio.Event()
        tr_ev = asyncio.Event()
        barge_ins = 0
        resumes = 0

        async def _gw(ws: Any) -> None:
            nonlocal barge_ins, resumes
            await ws.send(
                json.dumps(
                    {
                        "type": "welcome",
                        "session_id": f"neon-{first_kind}-{recovery}",
                        "duplex_streaming": True,
                        "live_steering": True,
                        "native_audio_stream": True,
                    }
                )
            )
            seq = 0
            resumed_once = False
            async for raw in ws:
                msg = json.loads(raw)
                mtype = msg["type"]
                if mtype == "goal.set":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "goal.ack",
                                "session_id": f"neon-{first_kind}-{recovery}",
                                "revision": msg["revision"],
                            }
                        )
                    )
                elif mtype == "goal.barge_in":
                    barge_ins += 1
                    await ws.send(
                        json.dumps(
                            {
                                "type": "goal.barge_in.ack",
                                "session_id": f"neon-{first_kind}-{recovery}",
                                "revision": msg["revision"],
                            }
                        )
                    )
                elif mtype == "goal.steer":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "goal.steered",
                                "session_id": f"neon-{first_kind}-{recovery}",
                                "revision": msg["revision"],
                            }
                        )
                    )
                elif mtype == "goal.resume":
                    resumes += 1
                    resumed_once = True
                    await ws.send(
                        json.dumps(
                            {
                                "type": "goal.resumed",
                                "session_id": f"neon-{first_kind}-{recovery}",
                                "revision": msg["revision"],
                            }
                        )
                    )
                elif mtype == "audio.commit":
                    if first_kind == "draft":
                        payload: dict[str, Any] = {
                            "type": "transcript.final",
                            "text": "草稿先放着",
                            "suppressed": False,
                            "is_stop": False,
                            "native_audio": True,
                            "applied_steer": False,
                            "utterance_id": msg.get("utterance_id", ""),
                        }
                    else:
                        payload = {
                            "type": "transcript.final",
                            "text": "",
                            "suppressed": False,
                            "is_stop": False,
                            "native_audio": True,
                            "applied_steer": False,
                            "error": "audio_chunk_rejected",
                            "utterance_id": msg.get("utterance_id", ""),
                        }
                    await ws.send(json.dumps(payload))
                elif mtype == "frame.push":
                    seq = msg["frame_seq"]
                    ack: dict[str, Any] = {"type": "frame.ack", "frame_seq": seq}
                    if msg.get("trigger") == "stream":
                        ack["trigger"] = "stream"
                    await ws.send(json.dumps(ack))
                elif mtype == "turn.request":
                    if not resumed_once:
                        wait_ev.set()
                        act: dict[str, Any] = {"action": "wait", "duration_ms": 4000}
                    else:
                        act = {"action": "done", "reason": f"clean_resume_{first_kind}_{recovery}"}
                    await ws.send(
                        json.dumps(
                            {
                                "type": "action.proposal",
                                "session_id": f"neon-{first_kind}-{recovery}",
                                "revision": msg["revision"],
                                "frame_seq": seq,
                                "action_id": "bp-1",
                                "action": act,
                            }
                        )
                    )

        rt = _SlowCaptureOnceRt(cap_ev)
        ctrl = MySkyController(
            rt,
            cfg,
            on_transcript=lambda m: tr_ev.set() if m.get("type") == "transcript.final" else None,
        )
        ctrl._BARGE_IN_AUTO_RESUME_S = 0.15
        async with websockets.serve(_gw, "127.0.0.1", 0) as srv:
            port = srv.sockets[0].getsockname()[1]
            task = asyncio.create_task(
                ctrl.run_goal("Bypass reset", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
            )
            await asyncio.wait_for(cap_ev.wait(), timeout=2.0)
            assert (
                await ctrl.submit_native_audio(
                    b"\x01\x02" * 1600,
                    utterance_id=f"u-{first_kind}",
                    auto_steer=(first_kind != "draft"),
                )
                is True
            )
            await asyncio.wait_for(tr_ev.wait(), timeout=1.0)
            if recovery == "steer":
                assert ctrl.steer_goal("文字纠偏继续") is True
            else:
                assert ctrl.resume_after_barge_in() is True
            await asyncio.wait_for(wait_ev.wait(), timeout=2.0)
            # Trigger a second plain barge-in and let _BARGE_IN_AUTO_RESUME_S (0.15s) expire:
            # must send goal.barge_in #2, auto-resume via goal.resume, and NEVER hang or fail.
            assert ctrl.barge_in() is True
            summary = await asyncio.wait_for(task, timeout=2.5)
        return summary, barge_ins, resumes

    s_draft_steer, bi_ds, res_ds = await _run_bypass_case(first_kind="draft", recovery="steer")
    assert s_draft_steer.completed is True
    assert s_draft_steer.reason == "clean_resume_draft_steer"
    assert bi_ds == 2 and res_ds == 1

    s_err_steer, bi_es, res_es = await _run_bypass_case(first_kind="error", recovery="steer")
    assert s_err_steer.completed is True
    assert s_err_steer.reason == "clean_resume_error_steer"
    assert bi_es == 2 and res_es == 1

    s_err_resume, bi_er, res_er = await _run_bypass_case(first_kind="error", recovery="resume")
    assert s_err_resume.completed is True
    assert s_err_resume.reason == "clean_resume_error_resume"
    assert bi_er == 2 and res_er == 1


@pytest.mark.asyncio
async def test_r2_p1_2_unmocked_oversized_audio_chunk_error_drain_on_resume_and_steer() -> None:
    """Neon P1-2: 1.2 MB oversized PCM16 triggers audio_chunk_rejected; resume & steer stay clean."""
    from mysky.config import DuplexSettings

    before_tasks = set(asyncio.all_tasks())

    class _RecoveryPlanner(VisionPlanner):
        model_name = "neon-p1-2-mock"

        def __init__(self) -> None:
            self.wait_started = asyncio.Event()
            self.plan_contexts: list[TurnContext] = []

        def supports_persistent_stream(self) -> bool:
            return True

        def supports_native_audio_stream(self) -> bool:
            return True

        async def stream_audio_turn(
            self, ctx: TurnContext, *, pcm16: bytes, sample_rate_hz: int = 16000
        ) -> tuple[str, PlannerResult | None]:
            raise AssertionError("Oversized damaged utterance must never reach stream_audio_turn")

        async def plan(self, ctx: TurnContext) -> PlannerResult:
            self.plan_contexts.append(ctx)
            if len(self.plan_contexts) == 1:
                self.wait_started.set()
                return PlannerResult(
                    action=DesktopAction(kind=ActionKind.WAIT, duration_ms=4000, reason="wait"),
                    latency_ms=2.0,
                    model=self.model_name,
                )
            return PlannerResult(
                action=DesktopAction(kind=ActionKind.DONE, reason="recovered_after_chunk_reject"),
                latency_ms=2.0,
                model=self.model_name,
            )

    cfg = AppSettings(
        gateway=GatewaySettings(host="127.0.0.1", port=0, max_fps=15.0),
        model=ModelSettings(provider="duplex"),
        duplex=DuplexSettings(
            persistent_session=True, native_audio_input=True, video_stream_fps=0.0
        ),
        safety=SafetySettings(mode="autonomous", max_steps=6),
    )
    oversized_pcm = b"\x01\x02" * 600_000  # 1.2 MB > 480 KB gateway limit

    for mode in ("resume", "steer"):
        planner = _RecoveryPlanner()
        srv, srv_task, port = await _run_with_server(
            create_gateway_app(cfg, planner=planner, asr=None)
        )
        rejected_seen = asyncio.Event()
        transcripts: list[dict[str, Any]] = []

        def _on_tr(
            msg: dict[str, Any],
            _seen: asyncio.Event = rejected_seen,
            _buf: list[dict[str, Any]] = transcripts,
        ) -> None:
            _buf.append(msg)
            if msg.get("error") == "audio_chunk_rejected":
                _seen.set()

        try:
            rt = VirtualDesktopRuntime()
            ctrl = MySkyController(rt, cfg, on_transcript=_on_tr)
            run_task = asyncio.create_task(
                ctrl.run_goal("Oversized recovery", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
            )
            await asyncio.wait_for(planner.wait_started.wait(), timeout=2.0)
            ok = await ctrl.submit_native_audio(
                oversized_pcm, sample_rate=16000, utterance_id=f"u-big-{mode}"
            )
            assert ok is True
            await asyncio.wait_for(rejected_seen.wait(), timeout=3.0)
            if mode == "resume":
                assert ctrl.resume_after_barge_in() is True
            else:
                assert ctrl.steer_goal("改为直接完成") is True
            summary = await asyncio.wait_for(run_task, timeout=4.0)
            assert summary.completed is True
            assert summary.reason == "recovered_after_chunk_reject"
            assert any(t.get("error") == "audio_chunk_rejected" for t in transcripts)
            if mode == "steer":
                assert "改为直接完成" in planner.plan_contexts[-1].goal
        finally:
            srv.should_exit = True
            await srv_task

    assert asyncio.all_tasks() - before_tasks == set()


@pytest.mark.asyncio
async def test_r3_p1_1_short_wait_skips_passive_frames_and_long_wait_timeout_emits_dropped_receipt() -> (
    None
):
    """R3-P1-1: short waits (<800ms) never push passive frames; timed-out long waits emit dropped receipt."""
    # 1) Short wait (300ms): even with screen mutations at 15 FPS, zero passive frames are pushed.
    short_wait_issued = asyncio.Event()
    short_seen_frames: list[dict[str, Any]] = []
    short_turn_reqs: list[dict[str, Any]] = []

    async def _short_wait_gw(ws: Any) -> None:
        await ws.send(
            json.dumps(
                {
                    "type": "welcome",
                    "session_id": "short-wait-sess",
                    "live_steering": True,
                    "duplex_streaming": True,
                }
            )
        )
        seq = 0
        turn_n = 0
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg["type"]
            if mtype == "goal.set":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.ack",
                            "session_id": "short-wait-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "frame.push":
                seq = msg["frame_seq"]
                short_seen_frames.append({"frame_seq": seq, "trigger": msg.get("trigger")})
                await ws.send(json.dumps({"type": "frame.ack", "frame_seq": seq}))
            elif mtype == "turn.request":
                turn_n += 1
                short_turn_reqs.append(msg)
                if turn_n == 1:
                    short_wait_issued.set()
                    act: dict[str, Any] = {"action": "wait", "duration_ms": 300}
                elif turn_n == 2:
                    act = {"action": "type_text", "text": "计算器"}
                else:
                    act = {"action": "done", "reason": "short_wait_clean"}
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": "short-wait-sess",
                            "revision": msg["revision"],
                            "frame_seq": seq,
                            "action_id": f"sw-{turn_n}",
                            "action": act,
                        }
                    )
                )

    rt_short = VirtualDesktopRuntime()
    cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="autonomous", max_steps=6),
    )
    ctrl_short = MySkyController(rt_short, cfg)
    assert ctrl_short._MIN_PASSIVE_WAIT_BUDGET_S == 0.8
    async with websockets.serve(_short_wait_gw, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        run_task = asyncio.create_task(
            ctrl_short.run_goal("Open calculator", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        )
        await asyncio.wait_for(short_wait_issued.wait(), timeout=2.0)
        for idx in range(3):
            await asyncio.sleep(0.05)
            rt_short.alert_banner = f"Spotlight opening {idx}"
        summary_short = await asyncio.wait_for(run_task, timeout=3.0)

    assert summary_short.completed is True
    assert summary_short.reason == "short_wait_clean"
    assert rt_short.typed_text == "计算器"
    assert [f["trigger"] for f in short_seen_frames] == ["active", "active", "active"]
    assert len(short_turn_reqs) == 3

    # 1b) Inside a longer wait (1000ms), once passive frame 1 returns turn.silent leaving <800ms
    #     remaining, further screen changes must NOT push a second passive frame.
    mid_wait_ev = asyncio.Event()
    mid_silent_ev = asyncio.Event()
    mid_passive_count = [0]

    async def _mid_budget_gw(ws: Any) -> None:
        await ws.send(
            json.dumps(
                {
                    "type": "welcome",
                    "session_id": "mid-budget-sess",
                    "live_steering": True,
                    "duplex_streaming": True,
                }
            )
        )
        seq = 0
        turn_n = 0
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg["type"]
            if mtype == "goal.set":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.ack",
                            "session_id": "mid-budget-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "frame.push":
                seq = msg["frame_seq"]
                await ws.send(json.dumps({"type": "frame.ack", "frame_seq": seq}))
                if msg.get("trigger") == "passive":
                    mid_passive_count[0] += 1
                    await asyncio.sleep(0.45)
                    await ws.send(
                        json.dumps(
                            {
                                "type": "turn.silent",
                                "session_id": "mid-budget-sess",
                                "revision": 1,
                                "frame_seq": seq,
                            }
                        )
                    )
                    mid_silent_ev.set()
            elif mtype == "turn.request":
                turn_n += 1
                if turn_n == 1:
                    mid_wait_ev.set()
                    act = {"action": "wait", "duration_ms": 1150}
                else:
                    act = {"action": "done", "reason": "mid_budget_ok"}
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": "mid-budget-sess",
                            "revision": msg["revision"],
                            "frame_seq": seq,
                            "action_id": f"mb-{turn_n}",
                            "action": act,
                        }
                    )
                )

    rt_mid = VirtualDesktopRuntime()
    ctrl_mid = MySkyController(rt_mid, cfg)
    async with websockets.serve(_mid_budget_gw, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        run_task = asyncio.create_task(
            ctrl_mid.run_goal("Mid budget wait", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        )
        await asyncio.wait_for(mid_wait_ev.wait(), timeout=2.0)
        await asyncio.sleep(0.05)
        rt_mid.alert_banner = "First change"
        await asyncio.wait_for(mid_silent_ev.wait(), timeout=2.0)
        rt_mid.alert_banner = "Second change with <800ms left"
        summary_mid = await asyncio.wait_for(run_task, timeout=4.0)

    assert summary_mid.completed is True
    assert mid_passive_count[0] == 1

    # 2) Long wait (>=800ms) whose passive proposal arrives late (both before frame.ack and after
    #    frame.ack) emits action.receipt(ok=False, blocked=False, detail="dropped:wait_timeout")
    #    without executing the dropped action or polluting local summary.receipts.
    for delivery_phase in ("before_frame_ack", "after_frame_ack"):
        wait_ev = asyncio.Event()
        passive_ev = asyncio.Event()
        wire_receipts: list[dict[str, Any]] = []
        receipt_before_turn2 = [False]

        async def _late_receipt_gw(
            ws: Any,
            *,
            _phase: str = delivery_phase,
            _wait_ev: asyncio.Event = wait_ev,
            _passive_ev: asyncio.Event = passive_ev,
            _wire_receipts: list[dict[str, Any]] = wire_receipts,
            _before_t2: list[bool] = receipt_before_turn2,
        ) -> None:
            await ws.send(
                json.dumps(
                    {
                        "type": "welcome",
                        "session_id": f"drop-sess-{_phase}",
                        "live_steering": True,
                        "duplex_streaming": True,
                    }
                )
            )
            seq = 0
            passive_seq = 0
            turn_n = 0
            late_emitted = False
            async for raw in ws:
                msg = json.loads(raw)
                mtype = msg["type"]
                if mtype == "goal.set":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "goal.ack",
                                "session_id": f"drop-sess-{_phase}",
                                "revision": msg["revision"],
                            }
                        )
                    )
                elif mtype == "action.receipt":
                    _wire_receipts.append(msg)
                elif mtype == "frame.push":
                    seq = msg["frame_seq"]
                    if msg.get("trigger") == "passive":
                        passive_seq = seq
                        await ws.send(json.dumps({"type": "frame.ack", "frame_seq": seq}))
                        _passive_ev.set()
                        continue
                    if _phase == "before_frame_ack" and passive_seq > 0 and not late_emitted:
                        late_emitted = True
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "action.proposal",
                                    "session_id": f"drop-sess-{_phase}",
                                    "revision": 1,
                                    "frame_seq": passive_seq,
                                    "action_id": "late-passive-type",
                                    "action": {"action": "type_text", "text": "计算器"},
                                }
                            )
                        )
                    await ws.send(json.dumps({"type": "frame.ack", "frame_seq": seq}))
                elif mtype == "turn.request":
                    turn_n += 1
                    if turn_n == 1:
                        _wait_ev.set()
                        act = {"action": "wait", "duration_ms": 1150}
                    elif turn_n == 2:
                        if _phase == "before_frame_ack":
                            _before_t2[0] = any(
                                r.get("action_id") == "late-passive-type"
                                and r.get("detail") == "dropped:wait_timeout"
                                for r in _wire_receipts
                            )
                        elif not late_emitted:
                            late_emitted = True
                            await ws.send(
                                json.dumps(
                                    {
                                        "type": "action.proposal",
                                        "session_id": f"drop-sess-{_phase}",
                                        "revision": msg["revision"],
                                        "frame_seq": passive_seq,
                                        "action_id": "late-passive-type",
                                        "action": {"action": "type_text", "text": "计算器"},
                                    }
                                )
                            )
                        act = {"action": "click", "x": 500, "y": 500}
                    else:
                        act = {"action": "done", "reason": "dropped_receipt_sent"}
                    await ws.send(
                        json.dumps(
                            {
                                "type": "action.proposal",
                                "session_id": f"drop-sess-{_phase}",
                                "revision": msg["revision"],
                                "frame_seq": seq,
                                "action_id": f"act-{turn_n}",
                                "action": act,
                            }
                        )
                    )

        rt_late = VirtualDesktopRuntime()
        ctrl_late = MySkyController(rt_late, cfg)
        async with websockets.serve(_late_receipt_gw, "127.0.0.1", 0) as srv:
            port = srv.sockets[0].getsockname()[1]
            run_task = asyncio.create_task(
                ctrl_late.run_goal(
                    f"Late passive {delivery_phase}",
                    gateway_url=f"ws://127.0.0.1:{port}/ws/session",
                )
            )
            await asyncio.wait_for(wait_ev.wait(), timeout=2.0)
            await asyncio.sleep(0.05)
            rt_late.alert_banner = "Still opening..."
            await asyncio.wait_for(passive_ev.wait(), timeout=2.0)
            summary_late = await asyncio.wait_for(run_task, timeout=4.0)

        assert summary_late.completed is True
        assert rt_late.typed_text == ""
        assert rt_late.buttons[0].clicked_count == 1
        dropped = [r for r in wire_receipts if r.get("action_id") == "late-passive-type"]
        assert len(dropped) == 1
        assert dropped[0]["ok"] is False
        assert dropped[0]["blocked"] is False
        assert dropped[0]["detail"] == "dropped:wait_timeout"
        assert dropped[0].get("action") == {"kind": "type_text", "text_len": 3, "replace": False}
        assert all(r.action_id != "late-passive-type" for r in summary_late.receipts)
        if delivery_phase == "before_frame_ack":
            assert receipt_before_turn2[0] is True


@pytest.mark.asyncio
async def test_r3_p2_1_controller_e2e_ab_oscillating_scroll_triggers_loop_guard_and_real_scroll_passes() -> (
    None
):
    """R3-P2-1 E2E: controller trips loop_guard on A/B ping-pong scroll without breaking real scroll."""
    from PIL import ImageDraw

    cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="autonomous", loop_repeat_limit=3, max_steps=12),
    )

    class _AlternatingScrollRuntime(VirtualDesktopRuntime):
        def __init__(self, *, mode: str) -> None:
            super().__init__()
            self._mode = mode
            self._cap_idx = 0

        def capture_image(self) -> Any:
            self._cap_idx += 1
            img = super().capture_image()
            draw = ImageDraw.Draw(img)
            if self._mode == "pingpong":
                # Strict A <-> B visual oscillation (e.g. blinking caret / banner at scrollY=0).
                color = (220, 40, 40) if (self._cap_idx % 2 == 1) else (40, 220, 40)
                draw.rectangle([20, 20, 240, 140], fill=color)
            else:
                # Genuine scrolling: every frame has unique visual content.
                c = (self._cap_idx * 37) % 240
                draw.rectangle(
                    [20, 20 + self._cap_idx * 15, 240, 80 + self._cap_idx * 15],
                    fill=(c, 120, 240 - c),
                )
            return img

    # 1) A <-> B ping-pong at top of page trips loop_guard at step 4 (never runs all 12 steps).
    rt_pp = _AlternatingScrollRuntime(mode="pingpong")
    scroll_actions = [DesktopAction(kind=ActionKind.SCROLL, delta_y=4) for _ in range(12)]
    srv1, task1, port1 = await _run_with_server(
        create_gateway_app(cfg, planner=ScriptedPlanner(scroll_actions))
    )
    try:
        ctrl1 = MySkyController(rt_pp, cfg)
        res_pp = await asyncio.wait_for(
            ctrl1.run_goal("Scroll to top", gateway_url=f"ws://127.0.0.1:{port1}/ws/session"),
            timeout=5.0,
        )
    finally:
        srv1.should_exit = True
        await task1

    assert res_pp.completed is False
    assert res_pp.steps == 4
    assert "loop guard" in res_pp.reason.lower()
    assert "repeated scroll" in res_pp.reason.lower()

    # 2) Genuine continuous scrolling with distinct frames completes all 6 scrolls + DONE.
    rt_real = _AlternatingScrollRuntime(mode="real")
    real_actions = [DesktopAction(kind=ActionKind.SCROLL, delta_y=-4) for _ in range(6)] + [
        DesktopAction(kind=ActionKind.DONE, reason="scrolled_to_target")
    ]
    srv2, task2, port2 = await _run_with_server(
        create_gateway_app(cfg, planner=ScriptedPlanner(real_actions))
    )
    try:
        ctrl2 = MySkyController(rt_real, cfg)
        res_real = await asyncio.wait_for(
            ctrl2.run_goal("Scroll down", gateway_url=f"ws://127.0.0.1:{port2}/ws/session"),
            timeout=5.0,
        )
    finally:
        srv2.should_exit = True
        await task2

    assert res_real.completed is True
    assert res_real.reason == "scrolled_to_target"
    assert res_real.steps == 7


@pytest.mark.asyncio
async def test_astra_p1_2_x11_same_coord_pointer_and_drag_skip_mousemove_keep_recheck_and_mouseup() -> (
    None
):
    """Astra P1-2: X11 pointer/drag skip redundant mousemove --sync, keep recheck & drag mouseup."""
    from types import SimpleNamespace

    from mysky.runtime import desktop as desktop_mod
    from mysky.runtime.base import WindowInfo

    screen = VirtualDesktopRuntime()
    cfg = AppSettings(safety=SafetySettings(mode="autonomous", takeover_mouse_threshold_px=40))

    # 1) MOVE(500,500) -> CLICK(500,500) -> DRAG(500,500 -> 800,500) -> DRAG(800,500 -> 800,500):
    #    never runs mousemove --sync to a coordinate where the cursor already sits, and always
    #    executes click/mousedown/mouseup cleanly.
    cursor = [100, 100]
    cmds: list[list[str]] = []
    frame_idx = [0]

    class _X11PtrDragRt(LocalDesktopRuntime):
        def capture_image(self) -> Any:
            frame_idx[0] += 1
            img = screen.capture_image().copy()
            img.putpixel((frame_idx[0] * 10, 10), (255, 0, 0))
            return img

        def screen_bounds(self) -> tuple[int, int, int, int]:
            return (0, 0, 1001, 1001)

        def foreground_window(self) -> WindowInfo:
            return WindowInfo(title="Canvas", app_name="Canvas", window_id="x11:77", readable=True)

        def pointer_position(self) -> tuple[int, int] | None:
            return (cursor[0], cursor[1])

    def _fake_run(argv: list[str], **_kw: Any) -> Any:
        cmds.append(list(argv))
        if argv[:2] == ["xdotool", "mousemove"]:
            target_pt = (int(argv[-2]), int(argv[-1]))
            if target_pt == (cursor[0], cursor[1]):
                raise AssertionError(f"redundant xdotool mousemove --sync to {target_pt}")
            cursor[0], cursor[1] = target_pt
        return SimpleNamespace(returncode=0, stdout="")

    rt = _X11PtrDragRt()
    rt.system = "linux"
    actions = [
        DesktopAction(kind=ActionKind.MOVE, target=NormCoord(500, 500)),
        DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
        DesktopAction(
            kind=ActionKind.DRAG,
            target=NormCoord(500, 500),
            end_target=NormCoord(800, 500),
        ),
        DesktopAction(
            kind=ActionKind.DRAG,
            target=NormCoord(800, 500),
            end_target=NormCoord(800, 500),
        ),
        DesktopAction(kind=ActionKind.DONE, reason="x11_ptr_drag_ok"),
    ]
    srv, task, port = await _run_with_server(
        create_gateway_app(cfg, planner=ScriptedPlanner(actions))
    )
    try:
        with patch.object(
            desktop_mod, "subprocess", SimpleNamespace(run=_fake_run, PIPE=-1, DEVNULL=-3)
        ):
            ctrl = MySkyController(rt, cfg)
            summary = await asyncio.wait_for(
                ctrl.run_goal("move click drag", gateway_url=f"ws://127.0.0.1:{port}/ws/session"),
                timeout=10.0,
            )
    finally:
        srv.should_exit = True
        await task

    assert summary.completed is True
    assert summary.reason == "x11_ptr_drag_ok"
    assert cmds == [
        ["xdotool", "mousemove", "--sync", "500", "500"],
        ["xdotool", "click", "1"],
        ["xdotool", "mousedown", "1"],
        ["xdotool", "mousemove", "--sync", "800", "500"],
        ["xdotool", "mouseup", "1"],
        ["xdotool", "mousedown", "1"],
        ["xdotool", "mouseup", "1"],
    ]

    # 2) Same-coord CLICK and DRAG still invoke _recheck_before_input and abort before click/mousedown.
    async def _check_same_coord_recheck(kind: ActionKind, mode: str) -> None:
        mode_cmds: list[list[str]] = []
        mode_cursor = [500, 500]
        mode_protected = False
        rechecked = [False]

        class _SameCoordRecheckRt(LocalDesktopRuntime):
            def capture_image(self) -> Any:
                return screen.capture_image()

            def screen_bounds(self) -> tuple[int, int, int, int]:
                return (0, 0, 1001, 1001)

            def foreground_window(self) -> WindowInfo:
                return WindowInfo(
                    title="1Password" if mode_protected else "Canvas",
                    app_name="1Password" if mode_protected else "Canvas",
                    window_id="x11:77",
                    readable=True,
                )

            def pointer_position(self) -> tuple[int, int] | None:
                return (mode_cursor[0], mode_cursor[1])

            def _recheck_before_input(
                self, expected_pointer: tuple[int, int] | None = None
            ) -> None:
                nonlocal mode_protected
                assert expected_pointer == (500, 500)
                rechecked[0] = True
                if mode == "cancel":
                    ctrl_m.cancel()
                elif mode == "focus":
                    mode_protected = True
                elif mode == "manual":
                    mode_cursor[:] = [20, 20]
                super()._recheck_before_input(expected_pointer)

        def _record_mode_run(argv: list[str], **_kw: Any) -> Any:
            mode_cmds.append(list(argv))
            return SimpleNamespace(returncode=0, stdout="")

        rt_m = _SameCoordRecheckRt()
        rt_m.system = "linux"
        ctrl_m = MySkyController(rt_m, cfg)
        act_m = (
            DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500))
            if kind is ActionKind.CLICK
            else DesktopAction(
                kind=ActionKind.DRAG,
                target=NormCoord(500, 500),
                end_target=NormCoord(800, 500),
            )
        )
        srv_m, task_m, port_m = await _run_with_server(
            create_gateway_app(
                cfg, planner=ScriptedPlanner([act_m, DesktopAction(ActionKind.DONE)])
            )
        )
        try:
            with patch.object(
                desktop_mod,
                "subprocess",
                SimpleNamespace(run=_record_mode_run, PIPE=-1, DEVNULL=-3),
            ):
                res_m = await asyncio.wait_for(
                    ctrl_m.run_goal(
                        f"same-{kind.value}-{mode}",
                        gateway_url=f"ws://127.0.0.1:{port_m}/ws/session",
                    ),
                    timeout=6.0,
                )
        finally:
            srv_m.should_exit = True
            await task_m

        assert rechecked[0] is True, (kind, mode)
        assert res_m.completed is False, (kind, mode)
        assert mode_cmds == [], (kind, mode, mode_cmds)

    for kind in (ActionKind.CLICK, ActionKind.DRAG):
        for mode in ("cancel", "focus", "manual"):
            await _check_same_coord_recheck(kind, mode)

    # 3) If mousemove --sync fails mid-drag after mousedown, finally MUST still release mouseup 1.
    drag_err_cmds: list[list[str]] = []

    def _fail_drag_move(argv: list[str], **_kw: Any) -> Any:
        drag_err_cmds.append(list(argv))
        if argv[:2] == ["xdotool", "mousemove"]:
            raise RuntimeError("x11 drag move boom")
        return SimpleNamespace(returncode=0, stdout="")

    rt_err = _X11PtrDragRt()
    rt_err.system = "linux"
    cursor[:] = [500, 500]
    with patch.object(
        desktop_mod, "subprocess", SimpleNamespace(run=_fail_drag_move, PIPE=-1, DEVNULL=-3)
    ):
        rec_err = rt_err.dispatch(
            DesktopAction(
                kind=ActionKind.DRAG,
                target=NormCoord(500, 500),
                end_target=NormCoord(800, 500),
            ),
            "drag-err",
        )
    assert rec_err.ok is False and rec_err.detail == "dispatch_error:drag:RuntimeError"
    assert drag_err_cmds == [
        ["xdotool", "mousedown", "1"],
        ["xdotool", "mousemove", "--sync", "800", "500"],
        ["xdotool", "mouseup", "1"],
    ]


@pytest.mark.asyncio
async def test_r4_chinese_protected_window_and_bundle_id_block_e2e() -> None:
    """R4-P1-1 E2E: Chinese 系统设置 and localized bundle_id apps block at 0 uploaded frames."""
    from mysky.runtime.base import WindowInfo

    cfg = AppSettings(safety=SafetySettings(mode="autonomous"))

    class _ProtRt(VirtualDesktopRuntime):
        def __init__(self, win: WindowInfo) -> None:
            super().__init__()
            self._win = win
            self.dispatched: list[DesktopAction] = []

        def foreground_window(self) -> WindowInfo:
            return self._win

        def dispatch(self, action: DesktopAction, action_id: str) -> ExecutionReceipt:
            self.dispatched.append(action)
            return super().dispatch(action, action_id)

    for label, prot_win in (
        (
            "zh_sys_settings_no_bundle",
            WindowInfo(
                title="",
                app_name="系统设置",
                owner_name="系统设置",
                window_id="cgwin:801:10",
                readable=True,
                bundle_id="",
            ),
        ),
        (
            "fr_sys_settings_bundle_id",
            WindowInfo(
                title="",
                app_name="Réglages Système",
                owner_name="Réglages Système",
                window_id="cgwin:802:11",
                readable=True,
                bundle_id="com.apple.systempreferences",
            ),
        ),
        (
            "jp_passwords_bundle_id",
            WindowInfo(
                title="",
                app_name="パスワード",
                owner_name="パスワード",
                window_id="cgwin:803:12",
                readable=True,
                bundle_id="com.apple.Passwords",
            ),
        ),
        (
            "onepassword_bundle_id",
            WindowInfo(
                title="",
                app_name="Vault",
                owner_name="Vault",
                window_id="cgwin:804:13",
                readable=True,
                bundle_id="com.1password.1password",
            ),
        ),
    ):
        rt = _ProtRt(prot_win)
        planner = ScriptedPlanner(
            [
                DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
                DesktopAction(kind=ActionKind.DONE),
            ]
        )
        srv, task, port = await _run_with_server(create_gateway_app(cfg, planner=planner))
        try:
            ctrl = MySkyController(rt, cfg)
            summary = await asyncio.wait_for(
                ctrl.run_goal(f"test-{label}", gateway_url=f"ws://127.0.0.1:{port}/ws/session"),
                timeout=6.0,
            )
        finally:
            srv.should_exit = True
            await task
        assert summary.completed is False, label
        assert "protected" in summary.reason.lower(), (label, summary.reason)
        assert summary.steps == 0, (label, summary.steps)
        assert rt.dispatched == [], (label, rt.dispatched)
        assert len(planner.seen_turns) == 0, (label, planner.seen_turns)
