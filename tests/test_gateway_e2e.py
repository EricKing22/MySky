"""End-to-end tests for FastAPI gateway HTTP/WS endpoints, audio stream, and MySkyController."""

from __future__ import annotations

import asyncio
import base64
import json
import time
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import uvicorn
import websockets
from fastapi.testclient import TestClient

from mysky.audio import MockASRBackend
from mysky.client import MySkyController
from mysky.config import AppSettings, DuplexSettings, ModelSettings
from mysky.duplex import RealtimeDuplexPlanner
from mysky.gateway import create_gateway_app
from mysky.runtime import VirtualDesktopRuntime


def test_gateway_http_health_and_stateless_plan_with_auth() -> None:
    cfg = AppSettings()
    cfg = replace(
        cfg,
        gateway=replace(cfg.gateway, auth_token="unit-test-token"),
        model=replace(cfg.model, provider="mock"),
    )
    app = create_gateway_app(cfg)
    client = TestClient(app)

    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.json()["ok"] is True

    rt = VirtualDesktopRuntime()
    frame = rt.capture_frame(1)
    body = {
        "goal": "Click CONFIRM",
        "image_b64": base64.b64encode(frame.jpeg_bytes).decode("ascii"),
        "width": frame.width,
        "height": frame.height,
    }
    unauth = client.post("/v1/plan", json=body)
    assert unauth.status_code == 401

    ok = client.post("/v1/plan", json=body, headers={"Authorization": "Bearer unit-test-token"})
    assert ok.status_code == 200
    payload = ok.json()
    assert payload["action"]["action"] == "click"
    assert payload["action"]["x"] == 500


def test_gateway_audio_ws_emits_barge_in_and_transcript() -> None:
    cfg = AppSettings()
    app = create_gateway_app(cfg, asr=MockASRBackend(["停下"]))
    client = TestClient(app)

    t = np.arange(int(16000 * 0.35), dtype=np.float32) / 16000.0
    speech = (
        np.clip(0.2 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0, -32768, 32767)
        .astype(np.int16)
        .tobytes()
    )

    with client.websocket_connect("/ws/audio") as ws:
        ws.send_json({"type": "state", "active": True})
        ws.send_bytes(speech)
        ev1 = ws.receive_json()
        assert ev1["type"] == "barge_in"
        ws.send_json({"type": "flush"})
        ev2 = ws.receive_json()
        assert ev2["type"] == "transcript.final"
        assert ev2["text"] == "停下"
        assert ev2["is_stop"] is True
        assert ev2["reason"] == "flush"
        assert ev2["chunk_truncated"] is False
        assert ev2["chunk_index"] == 0


def test_gateway_audio_ws_streams_partials_and_chunk_truncation_metadata() -> None:
    cfg = replace(
        AppSettings(),
        audio=replace(AppSettings().audio, max_utterance_ms=1000, partial_interval_ms=400),
    )
    app = create_gateway_app(cfg, asr=MockASRBackend(["打开", "打开浏览器", "打开浏览器并搜索"]))
    client = TestClient(app)

    t = np.arange(int(16000 * 1.25), dtype=np.float32) / 16000.0
    speech = (
        np.clip(0.2 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0, -32768, 32767)
        .astype(np.int16)
        .tobytes()
    )

    with client.websocket_connect("/ws/audio") as ws:
        ws.send_json({"type": "state", "active": False, "tts_active": False})
        ws.send_bytes(speech)
        ws.send_json({"type": "flush"})
        received = [ws.receive_json() for _ in range(5)]

    types = [m["type"] for m in received]
    assert "speech_start" in types
    assert "transcript.partial" in types
    finals = [m for m in received if m["type"] == "transcript.final"]
    assert len(finals) == 2
    assert finals[0]["chunk_truncated"] is True
    assert finals[0]["reason"] == "max_utterance"
    assert finals[0]["chunk_index"] == 0
    assert finals[1]["chunk_truncated"] is False
    assert finals[1]["reason"] == "flush"
    assert finals[1]["chunk_index"] == 1
    assert finals[0]["utterance_id"] == finals[1]["utterance_id"]


def test_gateway_audio_ws_isolates_timeout_oserror_sanitizes_errors_and_caps_partial_rate() -> None:
    import httpx

    from mysky.audio import ASRBackend

    tone = (np.sin(2.0 * np.pi * 440.0 * np.arange(16000) / 16000.0) * 6000).astype("<i2").tobytes()

    # 1) Partial TimeoutError/OSError degrades silently and final transcript still succeeds.
    for exc_cls in (TimeoutError, OSError):

        class _FlakyPartialASR(ASRBackend):
            def __init__(self, err: type[Exception]) -> None:
                self._err = err
                self.calls = 0

            async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
                self.calls += 1
                if self.calls == 1:
                    raise self._err("partial backend failed")
                return "STOP"

        asr = _FlakyPartialASR(exc_cls)
        cfg = replace(AppSettings(), audio=replace(AppSettings().audio, partial_interval_ms=250))
        with (
            TestClient(create_gateway_app(cfg, asr=asr)) as client,
            client.websocket_connect("/ws/audio") as ws,
        ):
            ws.send_bytes(tone[: 12 * 1024])
            ws.send_json({"type": "flush"})
            _ = ws.receive_json()
            final = ws.receive_json()
        assert asr.calls == 2
        assert final["type"] == "transcript.final"
        assert final["is_stop"] is True

    # 2) Final ASR backend failure never crashes WS or leaks internal backend URLs.
    class _LeakASR(ASRBackend):
        async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
            raise httpx.ConnectError("failed http://internal-asr.invalid/v1")

    with (
        TestClient(create_gateway_app(AppSettings(), asr=_LeakASR())) as client,
        client.websocket_connect("/ws/audio") as ws,
    ):
        ws.send_bytes(tone[: 12 * 1024])
        _ = ws.receive_json()
        ws.send_json({"type": "flush"})
        err_msg = ws.receive_json()
    assert err_msg["type"] == "transcript.error"
    assert "internal-asr.invalid" not in err_msg["detail"]

    # 3) Client partial_interval_ms=1 is clamped to floor so 1s audio cannot amplify into 30+ ASR calls.
    class _CountASR(ASRBackend):
        calls = 0

        async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
            self.calls += 1
            return f"p-{self.calls}"

    counter = _CountASR()
    with (
        TestClient(create_gateway_app(AppSettings(), asr=counter)) as client,
        client.websocket_connect("/ws/audio") as ws,
    ):
        ws.send_json({"type": "state", "active": False, "partial_interval_ms": 1})
        ws.send_bytes(tone[: 32 * 1024])
        ws.send_json({"type": "flush"})
        for _ in range(20):
            m = ws.receive_json()
            if m["type"] == "transcript.final":
                break
    assert counter.calls <= 6

    # 4) Active multi-chunk utterance with 1-char trailing chunk is NEVER silently dropped.
    cfg_multi = replace(AppSettings(), audio=replace(AppSettings().audio, max_utterance_ms=1000))
    asr_multi = MockASRBackend(["帮我打开浏览器", "吧"])
    long_tone = (
        (np.sin(2.0 * np.pi * 440.0 * np.arange(20000) / 16000.0) * 6000).astype("<i2").tobytes()
    )
    with (
        TestClient(create_gateway_app(cfg_multi, asr=asr_multi)) as client,
        client.websocket_connect("/ws/audio") as ws,
    ):
        ws.send_json({"type": "state", "active": True, "tts_active": False})
        ws.send_bytes(long_tone)
        ws.send_json({"type": "flush"})
        evts = [ws.receive_json() for _ in range(3)]
    finals_multi = [e for e in evts if e["type"] == "transcript.final"]
    assert len(finals_multi) == 2
    assert finals_multi[0]["chunk_truncated"] is True
    assert finals_multi[1]["chunk_truncated"] is False
    assert finals_multi[1]["text"] == "吧"
    assert finals_multi[0]["utterance_id"] == finals_multi[1]["utterance_id"]


@pytest.mark.asyncio
async def test_controller_e2e_against_live_uvicorn_gateway() -> None:
    cfg = AppSettings()
    cfg = replace(
        cfg,
        model=replace(cfg.model, provider="mock"),
        safety=replace(cfg.safety, mode="autonomous"),
    )
    app = create_gateway_app(cfg)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)
    try:
        port = server.servers[0].sockets[0].getsockname()[1]
        rt = VirtualDesktopRuntime()
        ctrl = MySkyController(rt, cfg)
        summary = await ctrl.run_goal(
            "Click CONFIRM", gateway_url=f"ws://127.0.0.1:{port}/ws/session"
        )
        assert summary.completed is True
        assert summary.steps == 2
        assert rt.buttons[0].clicked_count == 1
    finally:
        server.should_exit = True
        await task


@pytest.mark.asyncio
async def test_controller_settles_after_consecutive_noops_and_records_structured_history() -> None:
    from mysky.protocol import ActionKind, DesktopAction, NormCoord
    from mysky.providers import PlannerResult, TurnContext, VisionPlanner

    observed_contexts: list[TurnContext] = []

    class _NoopSettlingPlanner(VisionPlanner):
        model_name = "noop-settle-mock"

        async def plan(self, ctx: TurnContext) -> PlannerResult:
            observed_contexts.append(ctx)
            if ctx.step == 1:
                return PlannerResult(
                    action=DesktopAction(
                        kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM"
                    ),
                    latency_ms=1.0,
                    model=self.model_name,
                )
            return PlannerResult(
                action=DesktopAction(kind=ActionKind.NOOP, reason="duplex_silent_gate"),
                latency_ms=1.0,
                model=self.model_name,
            )

    cfg = replace(
        AppSettings(),
        safety=replace(AppSettings().safety, mode="autonomous", max_steps=10, noop_settle_limit=2),
    )
    app = create_gateway_app(cfg, planner=_NoopSettlingPlanner())
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)
    try:
        port = server.servers[0].sockets[0].getsockname()[1]
        rt = VirtualDesktopRuntime()
        ctrl = MySkyController(rt, cfg)
        summary = await ctrl.run_goal(
            "Click CONFIRM and stop on consecutive noops",
            gateway_url=f"ws://127.0.0.1:{port}/ws/session",
        )
        assert summary.completed is False
        assert summary.steps == 3
        assert summary.reason == "duplex_silent_no_progress"
        assert rt.buttons[0].clicked_count == 1
        # Turn 2 must receive structured action summary from Turn 1 receipt plus platform_os.
        assert observed_contexts[1].platform_os
        assert observed_contexts[1].history[0]["action"]["kind"] == "click"
        assert observed_contexts[1].history[0]["action"]["x"] == 500
    finally:
        server.should_exit = True
        await task


@pytest.mark.asyncio
async def test_controller_post_mutation_noop_and_wait_never_fake_complete() -> None:
    """After mutating steps change pixels and window title, NOOP/WAIT caps stay completed=False."""
    from mysky.protocol import ActionKind, DesktopAction, ExecutionReceipt, NormCoord
    from mysky.providers import ScriptedPlanner

    class _TitleChangingClickRt(VirtualDesktopRuntime):
        def dispatch(self, action: DesktopAction, action_id: str) -> ExecutionReceipt:
            rec = super().dispatch(action, action_id)
            if action.kind is ActionKind.CLICK and rec.ok:
                self.window_title = "Confirmed Window"
                self.alert_banner = "Button clicked"
            return rec

    cfg = replace(
        AppSettings(),
        safety=replace(AppSettings().safety, mode="autonomous", max_steps=10, noop_settle_limit=2),
    )
    click_act = DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM")

    cases: list[tuple[list[DesktopAction], bool, str, int]] = [
        (
            [
                click_act,
                DesktopAction(kind=ActionKind.NOOP, reason="duplex_silent_gate"),
                DesktopAction(kind=ActionKind.NOOP, reason="duplex_silent_gate"),
            ],
            False,
            "duplex_silent_no_progress",
            3,
        ),
        (
            [
                click_act,
                DesktopAction(kind=ActionKind.NOOP, reason=""),
                DesktopAction(kind=ActionKind.NOOP, reason=""),
            ],
            False,
            "noop_without_progress",
            3,
        ),
        (
            [
                click_act,
                DesktopAction(kind=ActionKind.NOOP, reason="noop_settled"),
                DesktopAction(kind=ActionKind.NOOP, reason="noop_settled"),
            ],
            False,
            "noop_without_progress",
            3,
        ),
        (
            [
                click_act,
                DesktopAction(kind=ActionKind.NOOP, reason="done"),
                DesktopAction(kind=ActionKind.NOOP, reason="done"),
            ],
            False,
            "noop_without_progress",
            3,
        ),
        (
            [
                click_act,
                DesktopAction(kind=ActionKind.NOOP, reason="custom_idle"),
                DesktopAction(kind=ActionKind.NOOP, reason="custom_idle"),
            ],
            False,
            "custom_idle",
            3,
        ),
        (
            [
                click_act,
                DesktopAction(kind=ActionKind.WAIT, duration_ms=10),
                DesktopAction(kind=ActionKind.WAIT, duration_ms=10),
                DesktopAction(kind=ActionKind.WAIT, duration_ms=10),
                DesktopAction(kind=ActionKind.WAIT, duration_ms=10),
            ],
            False,
            "wait_without_progress",
            4,
        ),
        (
            [click_act, DesktopAction(kind=ActionKind.DONE, reason="skydive_stop")],
            True,
            "skydive_stop",
            2,
        ),
    ]
    for actions, expected_completed, expected_reason, expected_steps in cases:
        app = create_gateway_app(cfg, planner=ScriptedPlanner(actions=actions))
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        task = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.02)
        try:
            port = server.servers[0].sockets[0].getsockname()[1]
            rt = _TitleChangingClickRt()
            summary = await MySkyController(rt, cfg).run_goal(
                "Click CONFIRM", gateway_url=f"ws://127.0.0.1:{port}/ws/session"
            )
            assert summary.completed is expected_completed
            assert summary.reason == expected_reason
            assert summary.steps == expected_steps
            assert rt.buttons[0].clicked_count == 1
            assert rt.window_title == "Confirmed Window"
        finally:
            server.should_exit = True
            await task


@pytest.mark.asyncio
async def test_controller_noop_without_succeeded_action_marks_incomplete() -> None:
    from mysky.protocol import ActionKind, DesktopAction, ExecutionReceipt
    from mysky.providers import ScriptedPlanner

    cfg = replace(
        AppSettings(),
        safety=replace(AppSettings().safety, mode="autonomous", max_steps=6, noop_settle_limit=2),
    )
    for actions, expected_reason in (
        ([DesktopAction(kind=ActionKind.NOOP, reason="idle")] * 3, "idle"),
        (
            [DesktopAction(kind=ActionKind.NOOP, reason="duplex_silent_gate")] * 3,
            "duplex_silent_no_progress",
        ),
        (
            [DesktopAction(kind=ActionKind.NOOP, reason="")] * 3,
            "noop_without_progress",
        ),
        (
            [
                DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "z")),
                DesktopAction(kind=ActionKind.NOOP, reason="duplex_silent_gate"),
                DesktopAction(kind=ActionKind.NOOP, reason="duplex_silent_gate"),
            ],
            "duplex_silent_no_progress",
        ),
    ):
        app = create_gateway_app(cfg, planner=ScriptedPlanner(actions=actions))
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        task = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.02)
        try:
            port = server.servers[0].sockets[0].getsockname()[1]

            class _FailHotkeyRt(VirtualDesktopRuntime):
                def dispatch(self, action: DesktopAction, action_id: str) -> ExecutionReceipt:
                    if action.kind is ActionKind.HOTKEY:
                        return ExecutionReceipt(action_id=action_id, ok=False, detail="fail")
                    return super().dispatch(action, action_id)

            ctrl = MySkyController(_FailHotkeyRt(), cfg)
            summary = await ctrl.run_goal(
                "Do work", gateway_url=f"ws://127.0.0.1:{port}/ws/session"
            )
            assert summary.completed is False
            assert summary.reason == expected_reason
        finally:
            server.should_exit = True
            await task


@pytest.mark.asyncio
async def test_controller_e2e_gates_model_flagged_destructive_click_over_ws() -> None:
    from mysky.protocol import ActionKind, DesktopAction, NormCoord
    from mysky.providers import ScriptedPlanner

    cfg = replace(AppSettings(), safety=replace(AppSettings().safety, mode="supervised"))
    risky_actions = [
        DesktopAction(
            kind=ActionKind.CLICK,
            target=NormCoord(500, 500),
            label="确定",
            risk="destructive",
        ),
        DesktopAction(kind=ActionKind.DONE, reason="deleted"),
    ]
    app = create_gateway_app(cfg, planner=ScriptedPlanner(actions=risky_actions))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)
    try:
        port = server.servers[0].sockets[0].getsockname()[1]

        # Denied -> 0 clicks executed, confirmation prompt seen.
        rt_deny = VirtualDesktopRuntime()
        seen_reasons: list[str] = []
        ctrl_deny = MySkyController(
            rt_deny,
            cfg,
            confirm_callback=lambda a, r: seen_reasons.append(r) or False,
        )
        res_deny = await ctrl_deny.run_goal(
            "Delete all records", gateway_url=f"ws://127.0.0.1:{port}/ws/session"
        )
        assert not res_deny.completed
        assert rt_deny.buttons[0].clicked_count == 0
        assert seen_reasons == ["model-flagged destructive click"]

        # Approved -> executes click and finishes cleanly.
        rt_ok = VirtualDesktopRuntime()
        ctrl_ok = MySkyController(rt_ok, cfg, confirm_callback=lambda a, r: True)
        res_ok = await ctrl_ok.run_goal(
            "Delete all records", gateway_url=f"ws://127.0.0.1:{port}/ws/session"
        )
        assert res_ok.completed is True
        assert rt_ok.buttons[0].clicked_count == 1
    finally:
        server.should_exit = True
        await task


@pytest.mark.asyncio
async def test_controller_zero_progress_noop_done_normalized_and_failed_type_text_retry() -> None:
    """Issue #8: zero-progress noop 'done'/'completed' normalizes; failed type_text retries cleanly."""
    from mysky.protocol import ActionKind, DesktopAction, ExecutionReceipt
    from mysky.providers import ScriptedPlanner

    cfg = replace(
        AppSettings(),
        safety=replace(AppSettings().safety, mode="autonomous", max_steps=6, noop_settle_limit=2),
    )

    # 1) Zero-progress NOOP with free-form "done" / "completed" normalizes to noop_without_progress.
    for raw_reason in ("done", "  DONE  ", "Completed"):
        actions = [DesktopAction(kind=ActionKind.NOOP, reason=raw_reason)] * 3
        app = create_gateway_app(cfg, planner=ScriptedPlanner(actions=actions))
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        task = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.02)
        try:
            port = server.servers[0].sockets[0].getsockname()[1]
            summary = await MySkyController(VirtualDesktopRuntime(), cfg).run_goal(
                "Zero progress noop done", gateway_url=f"ws://127.0.0.1:{port}/ws/session"
            )
            assert summary.completed is False
            assert summary.reason == "noop_without_progress"
        finally:
            server.should_exit = True
            await task

    # 2) Failed 1st type_text dispatch does not trip loop guard on retry, while a 2nd succeeded
    #    identical type_text is still blocked on the very next repeat.
    class _FailFirstTypeRt(VirtualDesktopRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.type_attempts = 0

        def dispatch(self, action: DesktopAction, action_id: str) -> ExecutionReceipt:
            if action.kind is ActionKind.TYPE_TEXT:
                self.type_attempts += 1
                if self.type_attempts == 1:
                    return ExecutionReceipt(action_id=action_id, ok=False, detail="transient_err")
            return super().dispatch(action, action_id)

    t_act = DesktopAction(kind=ActionKind.TYPE_TEXT, text="hello world")
    retry_ok_actions = [t_act, t_act, DesktopAction(kind=ActionKind.DONE, reason="typed")]
    app_ok = create_gateway_app(cfg, planner=ScriptedPlanner(actions=retry_ok_actions))
    server_ok = uvicorn.Server(uvicorn.Config(app_ok, host="127.0.0.1", port=0, log_level="error"))
    task_ok = asyncio.create_task(server_ok.serve())
    while not server_ok.started:
        await asyncio.sleep(0.02)
    try:
        port = server_ok.servers[0].sockets[0].getsockname()[1]
        rt_ok = _FailFirstTypeRt()
        res_retry = await MySkyController(rt_ok, cfg).run_goal(
            "Retry failed type_text", gateway_url=f"ws://127.0.0.1:{port}/ws/session"
        )
        assert res_retry.completed is True
        assert rt_ok.type_attempts == 2
        assert rt_ok.typed_text == "hello world"
    finally:
        server_ok.should_exit = True
        await task_ok

    # After attempt 1 fails and attempt 2 succeeds, attempt 3 with the same payload MUST be blocked.
    repeat_block_actions = [t_act, t_act, t_act, DesktopAction(kind=ActionKind.DONE)]
    app_blk = create_gateway_app(cfg, planner=ScriptedPlanner(actions=repeat_block_actions))
    server_blk = uvicorn.Server(
        uvicorn.Config(app_blk, host="127.0.0.1", port=0, log_level="error")
    )
    task_blk = asyncio.create_task(server_blk.serve())
    while not server_blk.started:
        await asyncio.sleep(0.02)
    try:
        port = server_blk.servers[0].sockets[0].getsockname()[1]
        rt_blk = _FailFirstTypeRt()
        res_blk = await MySkyController(rt_blk, cfg).run_goal(
            "Block repeat after succeeded retry", gateway_url=f"ws://127.0.0.1:{port}/ws/session"
        )
        assert res_blk.completed is False
        assert "repeated type_text" in res_blk.reason
        assert rt_blk.type_attempts == 2
    finally:
        server_blk.should_exit = True
        await task_blk


async def _start_gateway_server(app: Any) -> tuple[uvicorn.Server, asyncio.Task[None], int]:
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    return server, task, port


async def _ws_send(ws: Any, payload: dict[str, Any]) -> None:
    await ws.send(json.dumps(payload))


async def _ws_recv(ws: Any, *, timeout: float = 2.0) -> dict[str, Any]:
    raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
    data = json.loads(raw)
    assert isinstance(data, dict)
    return data


def _frame_push_msg(
    rt: VirtualDesktopRuntime,
    frame_seq: int,
    *,
    trigger: str = "",
    window_title: str = "",
    platform_os: str = "",
) -> dict[str, Any]:
    frame = rt.capture_frame(frame_seq)
    msg: dict[str, Any] = {
        "type": "frame.push",
        "frame_seq": frame.frame_seq,
        "captured_ms": frame.captured_ms,
        "width": frame.width,
        "height": frame.height,
        "image_b64": base64.b64encode(frame.jpeg_bytes).decode("ascii"),
        "digest": frame.digest,
        "window_title": window_title or frame.window_title,
    }
    if trigger:
        msg["trigger"] = trigger
    if platform_os:
        msg["platform_os"] = platform_os
    return msg


def test_gateway_capabilities_advertise_live_steering_and_duplex_streaming() -> None:
    # 1) Non-persistent planner advertises live_steering=True, duplex_streaming=False.
    mock_cfg = replace(AppSettings(), model=ModelSettings(provider="mock"))
    with TestClient(create_gateway_app(mock_cfg)) as client:
        health = client.get("/healthz").json()
        assert health["live_steering"] is True
        assert health["duplex_streaming"] is False
        with client.websocket_connect("/ws/session") as ws:
            welcome = ws.receive_json()
            assert welcome["live_steering"] is True
            assert welcome["duplex_streaming"] is False

    # 2) Persistent RealtimeDuplexPlanner advertises duplex_streaming=True.
    duplex_cfg = replace(AppSettings(), model=ModelSettings(provider="duplex"))
    persistent_planner = RealtimeDuplexPlanner(DuplexSettings(persistent_session=True))
    with TestClient(create_gateway_app(duplex_cfg, planner=persistent_planner)) as client:
        health = client.get("/healthz").json()
        assert health["live_steering"] is True
        assert health["duplex_streaming"] is True
        with client.websocket_connect("/ws/session") as ws:
            welcome = ws.receive_json()
            assert welcome["live_steering"] is True
            assert welcome["duplex_streaming"] is True

    # 3) Ephemeral RealtimeDuplexPlanner advertises duplex_streaming=False.
    ephemeral_planner = RealtimeDuplexPlanner(DuplexSettings(persistent_session=False))
    with TestClient(create_gateway_app(duplex_cfg, planner=ephemeral_planner)) as client:
        health = client.get("/healthz").json()
        assert health["live_steering"] is True
        assert health["duplex_streaming"] is False
        with client.websocket_connect("/ws/session") as ws:
            welcome = ws.receive_json()
            assert welcome["live_steering"] is True
            assert welcome["duplex_streaming"] is False


@pytest.mark.asyncio
async def test_gateway_ws_nonblocking_barge_in_cancels_inflight_and_resumes() -> None:
    from mysky.protocol import ActionKind, DesktopAction, NormCoord
    from mysky.providers import PlannerResult, TurnContext, VisionPlanner

    class _InterruptiblePlanner(VisionPlanner):
        model_name = "interruptible-mock"

        def __init__(self, *, release_on_cancel: bool = False) -> None:
            self._release_on_cancel = release_on_cancel
            self.in_flight = asyncio.Event()
            self.release = asyncio.Event()
            self.block_next = False
            self.cancel_calls: list[str] = []
            self.reset_calls: list[tuple[str, int]] = []
            self.contexts: list[TurnContext] = []

        async def cancel_inflight(self, session_id: str) -> None:
            self.cancel_calls.append(session_id)
            if self._release_on_cancel:
                self.release.set()

        def on_revision_reset(self, session_id: str, revision: int) -> None:
            self.reset_calls.append((session_id, revision))

        async def plan(self, ctx: TurnContext) -> PlannerResult:
            self.contexts.append(ctx)
            if self.block_next:
                self.block_next = False
                self.in_flight.set()
                await self.release.wait()
                return PlannerResult(
                    action=DesktopAction(kind=ActionKind.CLICK, target=NormCoord(999, 999)),
                    latency_ms=5.0,
                    model=self.model_name,
                )
            return PlannerResult(
                action=DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
                latency_ms=2.0,
                model=self.model_name,
            )

    for release_on_cancel in (False, True):
        planner = _InterruptiblePlanner(release_on_cancel=release_on_cancel)
        server, task, port = await _start_gateway_server(
            create_gateway_app(AppSettings(), planner=planner)
        )
        rt = VirtualDesktopRuntime()
        try:
            async with websockets.connect(f"ws://127.0.0.1:{port}/ws/session") as ws:
                welcome = await _ws_recv(ws)
                sid = welcome["session_id"]
                await _ws_send(ws, {"type": "goal.set", "goal": "Open panel", "revision": 1})
                assert (await _ws_recv(ws))["type"] == "goal.ack"
                assert planner.reset_calls == [(sid, 1)]

                # Turn 1 succeeds and records history.
                await _ws_send(ws, _frame_push_msg(rt, 1))
                assert (await _ws_recv(ws))["type"] == "frame.ack"
                await _ws_send(ws, {"type": "turn.request", "revision": 1})
                prop1 = await _ws_recv(ws)
                assert prop1["type"] == "action.proposal"
                await _ws_send(
                    ws,
                    {
                        "type": "action.receipt",
                        "action_id": prop1["action_id"],
                        "ok": True,
                        "detail": "ok",
                        "action": {"kind": "click", "x": 500, "y": 500},
                    },
                )

                # Turn 2 blocks in-flight; WS receive loop remains non-blocking for ping and barge_in.
                planner.block_next = True
                await _ws_send(ws, _frame_push_msg(rt, 2))
                assert (await _ws_recv(ws))["type"] == "frame.ack"
                await _ws_send(ws, {"type": "turn.request", "revision": 1})
                await asyncio.wait_for(planner.in_flight.wait(), timeout=2.0)

                await _ws_send(ws, {"type": "ping"})
                assert (await _ws_recv(ws))["type"] == "pong"

                # Stale revision barge_in / resume are rejected cleanly without cancelling active plan.
                await _ws_send(ws, {"type": "goal.barge_in", "revision": 99})
                ignored = await _ws_recv(ws)
                assert ignored["type"] == "barge_in.ignored"
                assert ignored["reason"] == "stale_revision"
                assert ignored["current_revision"] == 1
                assert planner.cancel_calls == []

                # Matching revision barge_in cancels in-flight plan with zero stale proposal leakage.
                await _ws_send(ws, {"type": "goal.barge_in", "revision": 1})
                ack = await _ws_recv(ws)
                assert ack == {"type": "goal.barge_in.ack", "session_id": sid, "revision": 1}
                assert planner.cancel_calls == [sid]
                assert planner.reset_calls == [(sid, 1)]  # on_revision_reset NOT called!

                # Even after ping roundtrip and brief wait, zero stale proposal leaks.
                await _ws_send(ws, {"type": "ping"})
                assert (await _ws_recv(ws))["type"] == "pong"
                with pytest.raises(asyncio.TimeoutError):
                    await _ws_recv(ws, timeout=0.08)

                # Stale resume ignored; valid resume succeeds and next turn keeps prior history.
                await _ws_send(ws, {"type": "goal.resume", "revision": 99})
                assert (await _ws_recv(ws))["type"] == "resume.ignored"
                await _ws_send(ws, {"type": "goal.resume", "revision": 1})
                assert (await _ws_recv(ws)) == {
                    "type": "goal.resumed",
                    "session_id": sid,
                    "revision": 1,
                }
                await _ws_send(ws, {"type": "turn.request", "revision": 1})
                prop3 = await _ws_recv(ws)
                assert prop3["type"] == "action.proposal"
                assert prop3["action"]["x"] == 500
                assert len(planner.contexts[-1].history) == 1
                assert planner.contexts[-1].history[0]["action"]["kind"] == "click"
        finally:
            server.should_exit = True
            await task


@pytest.mark.asyncio
async def test_gateway_ws_live_steer_preserves_history_merges_and_validates() -> None:
    from mysky.protocol import ActionKind, DesktopAction, NormCoord
    from mysky.providers import PlannerResult, TurnContext, VisionPlanner

    class _SteerRecorderPlanner(VisionPlanner):
        model_name = "steer-recorder-mock"

        def __init__(self) -> None:
            self.in_flight = asyncio.Event()
            self.release = asyncio.Event()
            self.block_next = False
            self.cancel_calls: list[str] = []
            self.reset_calls: list[tuple[str, int]] = []
            self.contexts: list[TurnContext] = []

        async def cancel_inflight(self, session_id: str) -> None:
            self.cancel_calls.append(session_id)

        def on_revision_reset(self, session_id: str, revision: int) -> None:
            self.reset_calls.append((session_id, revision))

        async def plan(self, ctx: TurnContext) -> PlannerResult:
            self.contexts.append(ctx)
            if self.block_next:
                self.block_next = False
                self.in_flight.set()
                await self.release.wait()
            x = 123 if ctx.steering_text else 500
            return PlannerResult(
                action=DesktopAction(kind=ActionKind.CLICK, target=NormCoord(x, 456)),
                latency_ms=2.0,
                model=self.model_name,
            )

    planner = _SteerRecorderPlanner()
    server, task, port = await _start_gateway_server(
        create_gateway_app(AppSettings(), planner=planner)
    )
    rt = VirtualDesktopRuntime()
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}/ws/session") as ws:
            welcome = await _ws_recv(ws)
            sid = welcome["session_id"]

            # Steering with no active goal returns an error.
            await _ws_send(ws, {"type": "goal.steer", "revision": 0, "text": "No goal yet"})
            no_goal_err = await _ws_recv(ws)
            assert no_goal_err == {"type": "error", "detail": "No active goal set"}

            await _ws_send(ws, {"type": "goal.set", "goal": "Submit form", "revision": 1})
            assert (await _ws_recv(ws))["type"] == "goal.ack"
            assert planner.reset_calls == [(sid, 1)]

            # Validation errors: stale revision, blank text, non-strict int revision.
            await _ws_send(ws, {"type": "goal.steer", "revision": 2, "text": "Wrong rev"})
            stale = await _ws_recv(ws)
            assert stale["type"] == "steer.ignored"
            assert stale["reason"] == "stale_revision"
            assert stale["current_revision"] == 1

            await _ws_send(ws, {"type": "goal.steer", "revision": 1, "text": "   "})
            blank_err = await _ws_recv(ws)
            assert blank_err == {"type": "error", "detail": "Steering text must be non-empty"}

            await _ws_send(ws, {"type": "goal.steer", "revision": 1.5, "text": "Bad rev type"})
            assert (await _ws_recv(ws))["type"] == "error"

            # Turn 1 completes and records receipt history.
            await _ws_send(ws, _frame_push_msg(rt, 1))
            assert (await _ws_recv(ws))["type"] == "frame.ack"
            await _ws_send(ws, {"type": "turn.request", "revision": 1})
            prop1 = await _ws_recv(ws)
            assert prop1["type"] == "action.proposal"
            await _ws_send(
                ws,
                {
                    "type": "action.receipt",
                    "action_id": prop1["action_id"],
                    "ok": True,
                    "detail": "ok",
                    "action": {"kind": "click", "x": 500, "y": 456},
                },
            )

            # Start slow Turn 2 and hot-steer mid-flight; cancels Turn 2, preserves history, does NOT auto-plan.
            planner.block_next = True
            await _ws_send(ws, _frame_push_msg(rt, 2))
            assert (await _ws_recv(ws))["type"] == "frame.ack"
            await _ws_send(ws, {"type": "turn.request", "revision": 1})
            await asyncio.wait_for(planner.in_flight.wait(), timeout=2.0)

            await _ws_send(ws, {"type": "goal.steer", "revision": 1, "text": "Don't click Save"})
            steered1 = await _ws_recv(ws)
            assert steered1 == {
                "type": "goal.steered",
                "session_id": sid,
                "revision": 1,
                "text": "Don't click Save",
            }
            assert planner.cancel_calls == [sid]
            assert planner.reset_calls == [(sid, 1)]  # Never reset on steer!

            # Second consecutive steer merges pending_steering and still does NOT auto-plan.
            await _ws_send(
                ws, {"type": "goal.steer", "revision": 1, "text": "Click Cancel instead"}
            )
            steered2 = await _ws_recv(ws)
            assert steered2["type"] == "goal.steered"
            assert steered2["text"] == "Click Cancel instead"
            await _ws_send(ws, {"type": "ping"})
            assert (await _ws_recv(ws))["type"] == "pong"
            assert len(planner.contexts) == 2

            # Next active turn.request consumes merged steering and keeps updated goal & Turn 1 receipt.
            await _ws_send(ws, _frame_push_msg(rt, 3, trigger="active"))
            assert (await _ws_recv(ws))["type"] == "frame.ack"
            await _ws_send(ws, {"type": "turn.request", "revision": 1})
            prop3 = await _ws_recv(ws)
            assert prop3["type"] == "action.proposal"
            assert prop3["action"]["x"] == 123
            expected_goal = "Submit form | Don't click Save | Click Cancel instead"
            assert planner.contexts[-1].goal == expected_goal
            assert planner.contexts[-1].steering_text == "Don't click Save\nClick Cancel instead"
            assert planner.contexts[-1].passive_frame is False
            assert len(planner.contexts[-1].history) == 1
            assert planner.contexts[-1].history[0]["action"]["x"] == 500

            # Subsequent turn.request keeps the updated effective goal while steering_text is empty.
            await _ws_send(ws, {"type": "turn.request", "revision": 1})
            prop4 = await _ws_recv(ws)
            assert prop4["action"]["x"] == 500
            assert planner.contexts[-1].goal == expected_goal
            assert planner.contexts[-1].steering_text == ""

            # Explicit auto_plan=True triggers an immediate non-passive plan after goal.steered.
            await _ws_send(
                ws,
                {
                    "type": "goal.steer",
                    "revision": 1,
                    "text": "Click Cancel now",
                    "auto_plan": True,
                },
            )
            steered_auto = await _ws_recv(ws)
            assert steered_auto["type"] == "goal.steered"
            prop_auto = await _ws_recv(ws)
            assert prop_auto["type"] == "action.proposal"
            assert prop_auto["action"]["x"] == 123
            assert planner.contexts[-1].goal == f"{expected_goal} | Click Cancel now"
            assert planner.contexts[-1].steering_text == "Click Cancel now"
            assert planner.contexts[-1].passive_frame is False
    finally:
        server.should_exit = True
        await task


@pytest.mark.asyncio
async def test_gateway_ws_passive_frame_gating_coalescing_and_barge_in_pause() -> None:
    from mysky.protocol import ActionKind, DesktopAction, NormCoord
    from mysky.providers import PlannerResult, TurnContext, VisionPlanner

    class _PassivePlanner(VisionPlanner):
        model_name = "passive-gate-mock"

        def __init__(self) -> None:
            self.contexts: list[TurnContext] = []
            self.block_frame_seq: int | None = None
            self.blocked = asyncio.Event()
            self.release = asyncio.Event()

        async def plan(self, ctx: TurnContext) -> PlannerResult:
            self.contexts.append(ctx)
            if self.block_frame_seq == ctx.frame.frame_seq:
                self.block_frame_seq = None
                self.blocked.set()
                await self.release.wait()
            if ctx.frame.window_title == "ACTION_READY":
                return PlannerResult(
                    action=DesktopAction(kind=ActionKind.CLICK, target=NormCoord(222, 333)),
                    latency_ms=3.0,
                    model=self.model_name,
                )
            return PlannerResult(
                action=DesktopAction(kind=ActionKind.NOOP, reason="duplex_silent_gate"),
                latency_ms=1.5,
                model=self.model_name,
            )

    planner = _PassivePlanner()
    server, task, port = await _start_gateway_server(
        create_gateway_app(AppSettings(), planner=planner)
    )
    rt = VirtualDesktopRuntime()
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}/ws/session") as ws:
            welcome = await _ws_recv(ws)
            sid = welcome["session_id"]

            # 1) stream_frames=False (default): passive frames only ack and do NOT trigger plans.
            await _ws_send(ws, {"type": "goal.set", "goal": "No stream", "revision": 1})
            assert (await _ws_recv(ws))["type"] == "goal.ack"
            await _ws_send(ws, _frame_push_msg(rt, 1, trigger="passive"))
            assert (await _ws_recv(ws))["type"] == "frame.ack"
            await _ws_send(ws, {"type": "ping"})
            assert (await _ws_recv(ws))["type"] == "pong"
            assert len(planner.contexts) == 0

            # 2) stream_frames=True: silent passive frames emit turn.silent without incrementing step.
            await _ws_send(
                ws,
                {
                    "type": "goal.set",
                    "goal": "Monitor screen",
                    "revision": 2,
                    "stream_frames": True,
                    "platform_os": "Darwin",
                },
            )
            assert (await _ws_recv(ws))["type"] == "goal.ack"

            for seq in (1, 2):
                await _ws_send(ws, _frame_push_msg(rt, seq, trigger="passive"))
                assert (await _ws_recv(ws))["type"] == "frame.ack"
                silent = await _ws_recv(ws)
                assert silent["type"] == "turn.silent"
                assert silent["session_id"] == sid
                assert silent["revision"] == 2
                assert silent["frame_seq"] == seq
                assert silent["model"] == "passive-gate-mock"
            assert [c.step for c in planner.contexts] == [0, 0]
            assert all(c.passive_frame and c.platform_os == "Darwin" for c in planner.contexts)

            # 3) Latest-Frame-Only coalescing: while frame 3 is in-flight, frames 4, 5, 6 arrive;
            #    only frame 6 runs as follow-up (skipping 4 and 5) and emits action.proposal + step+=1.
            planner.block_frame_seq = 3
            await _ws_send(ws, _frame_push_msg(rt, 3, trigger="passive"))
            assert (await _ws_recv(ws))["type"] == "frame.ack"
            await asyncio.wait_for(planner.blocked.wait(), timeout=2.0)

            await _ws_send(ws, _frame_push_msg(rt, 4, trigger="passive"))
            assert (await _ws_recv(ws))["frame_seq"] == 4
            await _ws_send(ws, _frame_push_msg(rt, 5, trigger="passive"))
            assert (await _ws_recv(ws))["frame_seq"] == 5
            await _ws_send(
                ws, _frame_push_msg(rt, 6, trigger="passive", window_title="ACTION_READY")
            )
            assert (await _ws_recv(ws))["frame_seq"] == 6

            planner.release.set()
            silent3 = await _ws_recv(ws)
            assert silent3["type"] == "turn.silent"
            assert silent3["frame_seq"] == 3
            prop6 = await _ws_recv(ws)
            assert prop6["type"] == "action.proposal"
            assert prop6["frame_seq"] == 6
            assert prop6["action"]["action"] == "click"
            assert prop6["action"]["x"] == 222
            assert [c.frame.frame_seq for c in planner.contexts] == [1, 2, 3, 6]

            # Active turn.request sees step=2 (only non-silent passive frame 6 incremented step to 1).
            await _ws_send(ws, {"type": "turn.request", "revision": 2})
            prop_act = await _ws_recv(ws)
            assert prop_act["type"] == "action.proposal"
            assert planner.contexts[-1].step == 2
            assert planner.contexts[-1].passive_frame is False

            # 4) During barge_in_paused, passive frames do NOT trigger planning; resume restores it.
            await _ws_send(ws, {"type": "goal.barge_in", "revision": 2})
            assert (await _ws_recv(ws))["type"] == "goal.barge_in.ack"
            count_before = len(planner.contexts)
            await _ws_send(ws, _frame_push_msg(rt, 7, trigger="passive"))
            assert (await _ws_recv(ws))["type"] == "frame.ack"
            await _ws_send(ws, {"type": "ping"})
            assert (await _ws_recv(ws))["type"] == "pong"
            assert len(planner.contexts) == count_before

            await _ws_send(ws, {"type": "goal.resume", "revision": 2})
            assert (await _ws_recv(ws))["type"] == "goal.resumed"
            await _ws_send(ws, _frame_push_msg(rt, 8, trigger="passive"))
            assert (await _ws_recv(ws))["type"] == "frame.ack"
            silent8 = await _ws_recv(ws)
            assert silent8["type"] == "turn.silent"
            assert silent8["frame_seq"] == 8

            # 5) Stray passive frame after goal.steer must NOT steal pending_steering from turn.request.
            await _ws_send(ws, {"type": "goal.steer", "revision": 2, "text": "Keep for active"})
            assert (await _ws_recv(ws))["type"] == "goal.steered"
            await _ws_send(ws, _frame_push_msg(rt, 9, trigger="passive"))
            assert (await _ws_recv(ws))["type"] == "frame.ack"
            assert (await _ws_recv(ws))["type"] == "turn.silent"
            assert planner.contexts[-1].steering_text == ""
            await _ws_send(ws, _frame_push_msg(rt, 10, trigger="active"))
            assert (await _ws_recv(ws))["type"] == "frame.ack"
            await _ws_send(ws, {"type": "turn.request", "revision": 2})
            assert (await _ws_recv(ws))["type"] == "action.proposal"
            assert planner.contexts[-1].steering_text == "Keep for active"
    finally:
        server.should_exit = True
        await task


@pytest.mark.asyncio
async def test_gateway_persistent_duplex_full_loop_barge_in_steer_and_passive() -> None:
    """Full closed-loop: Gateway + RealtimeDuplexPlanner(persistent) + in-process Mock AURA WS."""
    ws_connections = 0
    disconnects = 0
    close_codes: list[int | None] = []
    cancel_events = 0
    seen_updates: list[dict[str, Any]] = []
    in_generation = asyncio.Event()
    turn_idx = 0

    async def _mock_aura_ws(ws: Any) -> None:
        nonlocal ws_connections, disconnects, cancel_events, turn_idx
        ws_connections += 1
        last_user_text = ""
        last_force_respond = True
        try:
            async for raw in ws:
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "session.update":
                    eb = msg["session"].get("extra_body") or {}
                    seen_updates.append(eb)
                    last_user_text = str(eb.get("aura_user_text") or "")
                    last_force_respond = bool(eb.get("aura_force_respond"))
                    await ws.send(
                        json.dumps({"type": "session.updated", "session": msg["session"]})
                    )
                elif mtype == "input_audio_buffer.commit":
                    turn_idx += 1
                    if "SLOW_GEN" in last_user_text:
                        in_generation.set()
                        continue
                    if not last_force_respond and turn_idx == 2:
                        await ws.send(json.dumps({"type": "response.listen"}))
                        continue
                    if "[Live user steering]: Click Cancel instead" in last_user_text:
                        reply = '{"action":"click","x":120,"y":340,"label":"Cancel"}'
                    elif not last_force_respond and turn_idx >= 5:
                        reply = '{"action":"done","reason":"passive popup handled"}'
                    else:
                        reply = '{"action":"click","x":500,"y":500,"label":"CONFIRM"}'
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.output_audio_transcript.delta",
                                "delta": f"<|respond|>{reply}",
                            }
                        )
                    )
                    await ws.send(
                        json.dumps({"type": "response.done", "response": {"status": "completed"}})
                    )
                elif mtype == "response.cancel":
                    cancel_events += 1
                    await ws.send(
                        json.dumps({"type": "response.done", "response": {"status": "cancelled"}})
                    )
        finally:
            disconnects += 1
            code = getattr(ws, "close_code", None)
            if code is None and getattr(ws, "protocol", None) is not None:
                code = ws.protocol.close_code
            close_codes.append(code)

    async with websockets.serve(_mock_aura_ws, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        duplex_cfg = DuplexSettings(
            ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
            model="aura-e2e-mock",
            profile="aura_silent",
            action_format="json",
            persistent_session=True,
            force_respond=True,
            max_parse_retries=0,
        )
        planner = RealtimeDuplexPlanner(duplex_cfg)
        app_cfg = replace(AppSettings(), model=ModelSettings(provider="duplex"), duplex=duplex_cfg)
        server, task, gport = await _start_gateway_server(
            create_gateway_app(app_cfg, planner=planner)
        )
        rt = VirtualDesktopRuntime()
        try:
            async with websockets.connect(f"ws://127.0.0.1:{gport}/ws/session") as ws:
                welcome = await _ws_recv(ws)
                assert welcome["live_steering"] is True
                assert welcome["duplex_streaming"] is True

                await _ws_send(
                    ws,
                    {
                        "type": "goal.set",
                        "goal": "Open settings and confirm",
                        "revision": 1,
                        "stream_frames": True,
                        "platform_os": "Darwin",
                    },
                )
                assert (await _ws_recv(ws))["type"] == "goal.ack"

                # Turn 1 (active): opens the single persistent AURA WS and returns click(500, 500).
                await _ws_send(ws, _frame_push_msg(rt, 1, trigger="active"))
                assert (await _ws_recv(ws))["type"] == "frame.ack"
                await _ws_send(ws, {"type": "turn.request", "revision": 1})
                prop1 = await _ws_recv(ws)
                assert prop1["type"] == "action.proposal"
                assert prop1["action"]["x"] == 500
                await _ws_send(
                    ws,
                    {
                        "type": "action.receipt",
                        "action_id": prop1["action_id"],
                        "ok": True,
                        "detail": "ok",
                        "action": {"kind": "click", "x": 500, "y": 500},
                    },
                )
                assert ws_connections == 1
                assert disconnects == 0

                # Turn 2 (passive silent): incremental update with force_respond=False -> turn.silent.
                await _ws_send(ws, _frame_push_msg(rt, 2, trigger="passive"))
                assert (await _ws_recv(ws))["type"] == "frame.ack"
                silent2 = await _ws_recv(ws)
                assert silent2["type"] == "turn.silent"
                assert silent2["frame_seq"] == 2
                assert ws_connections == 1
                assert disconnects == 0

                # Turn 3 (slow active): barge-in mid-generation sends response.cancel & keeps WS alive!
                await _ws_send(
                    ws, _frame_push_msg(rt, 3, trigger="active", window_title="SLOW_GEN")
                )
                assert (await _ws_recv(ws))["type"] == "frame.ack"
                await _ws_send(ws, {"type": "turn.request", "revision": 1})
                await asyncio.wait_for(in_generation.wait(), timeout=2.0)

                await _ws_send(ws, {"type": "goal.barge_in", "revision": 1})
                assert (await _ws_recv(ws))["type"] == "goal.barge_in.ack"
                assert cancel_events == 1
                assert ws_connections == 1
                assert disconnects == 0
                with pytest.raises(asyncio.TimeoutError):
                    await _ws_recv(ws, timeout=0.08)

                # Turn 4 (live steer): same revision, keeps WS #1 and Turn 1 receipt history!
                await _ws_send(
                    ws, {"type": "goal.steer", "revision": 1, "text": "Click Cancel instead"}
                )
                assert (await _ws_recv(ws))["type"] == "goal.steered"
                await _ws_send(ws, _frame_push_msg(rt, 4, trigger="active", window_title="Dialog"))
                assert (await _ws_recv(ws))["type"] == "frame.ack"
                await _ws_send(ws, {"type": "turn.request", "revision": 1})
                prop4 = await _ws_recv(ws)
                assert prop4["type"] == "action.proposal"
                assert prop4["frame_seq"] == 4
                assert prop4["action"]["x"] == 120
                assert prop4["action"]["y"] == 340
                assert ws_connections == 1
                assert disconnects == 0

                # Turn 5 (passive proactive action): AURA responds over the SAME persistent WS #1!
                await _ws_send(ws, _frame_push_msg(rt, 5, trigger="passive"))
                assert (await _ws_recv(ws))["type"] == "frame.ack"
                prop5 = await _ws_recv(ws)
                assert prop5["type"] == "action.proposal"
                assert prop5["frame_seq"] == 5
                assert prop5["action"]["action"] == "done"
                assert ws_connections == 1
                assert disconnects == 0

            # Verify full protocol trace: 1 full session.update + 4 incremental updates, history intact.
            assert len(seen_updates) == 5
            assert "aura_system_prompt" in seen_updates[0]
            for eb in seen_updates[1:]:
                assert "aura_system_prompt" not in eb
            assert seen_updates[1]["aura_force_respond"] is False
            assert seen_updates[1]["aura_user_text"] == ""
            assert "[Live user steering]: Click Cancel instead" in seen_updates[3]["aura_user_text"]
            assert (
                "Goal: Open settings and confirm | Click Cancel instead"
                in seen_updates[3]["aura_user_text"]
            )
            assert '"kind": "click"' in seen_updates[3]["aura_user_text"]

            # Closing client WS cleanly closes the single persistent AURA WS with code 1000.
            for _ in range(40):
                if disconnects == 1:
                    break
                await asyncio.sleep(0.02)
            assert ws_connections == 1
            assert disconnects == 1
            assert close_codes == [1000]
        finally:
            server.should_exit = True
            await task


@pytest.mark.asyncio
async def test_gateway_steer_persists_goal_across_overflow_and_duplex_rebase() -> None:
    from mysky.gateway.server import SessionState
    from mysky.protocol import ActionKind, DesktopAction, NormCoord
    from mysky.providers import PlannerResult, TurnContext, VisionPlanner

    assert not hasattr(SessionState("sess-check"), "steering_history")

    # 1) Long repeated steering overflows 2000-char cap while preserving head intent + latest steer,
    #    and Turn 2+ sees the persisted goal without re-emitting consumed pending_steering.
    seen_ctxs: list[TurnContext] = []

    class _GoalCapturePlanner(VisionPlanner):
        model_name = "goal-capture-mock"

        async def plan(self, ctx: TurnContext) -> PlannerResult:
            seen_ctxs.append(ctx)
            return PlannerResult(
                action=DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
                latency_ms=1.0,
                model=self.model_name,
            )

    server, task, port = await _start_gateway_server(
        create_gateway_app(AppSettings(), planner=_GoalCapturePlanner())
    )
    rt = VirtualDesktopRuntime()
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}/ws/session") as ws:
            await _ws_recv(ws)
            await _ws_send(ws, {"type": "goal.set", "goal": "Original root goal", "revision": 1})
            assert (await _ws_recv(ws))["type"] == "goal.ack"
            await _ws_send(ws, _frame_push_msg(rt, 1, trigger="active"))
            assert (await _ws_recv(ws))["type"] == "frame.ack"

            for idx in range(30):
                chunk = f"steer-{idx:02d}-" + ("x" * 90)
                await _ws_send(ws, {"type": "goal.steer", "revision": 1, "text": chunk})
                assert (await _ws_recv(ws))["type"] == "goal.steered"
            latest_steer = "FINAL_CRITICAL_STEER_TARGET"
            await _ws_send(ws, {"type": "goal.steer", "revision": 1, "text": latest_steer})
            assert (await _ws_recv(ws))["type"] == "goal.steered"

            await _ws_send(ws, {"type": "turn.request", "revision": 1})
            assert (await _ws_recv(ws))["type"] == "action.proposal"
            ctx1 = seen_ctxs[-1]
            assert len(ctx1.goal) <= 2000
            assert ctx1.goal.startswith("Original root goal | ")
            assert ctx1.goal.endswith(latest_steer)
            assert latest_steer in ctx1.steering_text

            # Next turn keeps the exact updated goal while steering_text is consumed once (empty).
            await _ws_send(ws, {"type": "turn.request", "revision": 1})
            assert (await _ws_recv(ws))["type"] == "action.proposal"
            ctx2 = seen_ctxs[-1]
            assert ctx2.goal == ctx1.goal
            assert ctx2.steering_text == ""
    finally:
        server.should_exit = True
        await task

    # 2) Persistent RealtimeDuplexPlanner rebase (max_session_turns=2) retains steered effective goal.
    ws_connections = 0
    seen_updates: list[dict[str, Any]] = []

    async def _rebase_aura_ws(ws: Any) -> None:
        nonlocal ws_connections
        ws_connections += 1
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                seen_updates.append(msg["session"].get("extra_body") or {})
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                await ws.send(
                    json.dumps(
                        {
                            "type": "response.output_audio_transcript.delta",
                            "delta": '<|respond|>{"action":"click","x":500,"y":500}',
                        }
                    )
                )
                await ws.send(
                    json.dumps({"type": "response.done", "response": {"status": "completed"}})
                )

    async with websockets.serve(_rebase_aura_ws, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        duplex_cfg = DuplexSettings(
            ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
            model="aura-rebase-mock",
            profile="aura_silent",
            action_format="json",
            persistent_session=True,
            max_session_turns=2,
            force_respond=True,
            max_parse_retries=0,
        )
        planner = RealtimeDuplexPlanner(duplex_cfg)
        app_cfg = replace(AppSettings(), model=ModelSettings(provider="duplex"), duplex=duplex_cfg)
        srv2, task2, gport = await _start_gateway_server(
            create_gateway_app(app_cfg, planner=planner)
        )
        try:
            async with websockets.connect(f"ws://127.0.0.1:{gport}/ws/session") as ws:
                await _ws_recv(ws)
                await _ws_send(ws, {"type": "goal.set", "goal": "Open settings", "revision": 1})
                assert (await _ws_recv(ws))["type"] == "goal.ack"
                await _ws_send(ws, _frame_push_msg(rt, 1, trigger="active"))
                assert (await _ws_recv(ws))["type"] == "frame.ack"

                # Turn 1 on WS #1.
                await _ws_send(ws, {"type": "turn.request", "revision": 1})
                assert (await _ws_recv(ws))["type"] == "action.proposal"

                # Hot-steer and run Turn 2 on WS #1.
                await _ws_send(
                    ws, {"type": "goal.steer", "revision": 1, "text": "Switch to dark mode"}
                )
                assert (await _ws_recv(ws))["type"] == "goal.steered"
                await _ws_send(ws, _frame_push_msg(rt, 2, trigger="active"))
                assert (await _ws_recv(ws))["type"] == "frame.ack"
                await _ws_send(ws, {"type": "turn.request", "revision": 1})
                assert (await _ws_recv(ws))["type"] == "action.proposal"
                assert ws_connections == 1

                # Turn 3 triggers max_session_turns=2 rebase -> WS #2 must receive the steered goal!
                await _ws_send(ws, _frame_push_msg(rt, 3, trigger="active"))
                assert (await _ws_recv(ws))["type"] == "frame.ack"
                await _ws_send(ws, {"type": "turn.request", "revision": 1})
                assert (await _ws_recv(ws))["type"] == "action.proposal"
                assert ws_connections == 2

            assert len(seen_updates) == 3
            assert "aura_system_prompt" in seen_updates[2]
            assert "Goal: Open settings | Switch to dark mode" in seen_updates[2]["aura_user_text"]
            assert "[Live user steering]" not in seen_updates[2]["aura_user_text"]
        finally:
            srv2.should_exit = True
            await task2


@pytest.mark.asyncio
async def test_gateway_active_frame_push_cancels_inflight_passive_before_ack() -> None:
    from mysky.protocol import ActionKind, DesktopAction, NormCoord
    from mysky.providers import PlannerResult, TurnContext, VisionPlanner

    class _SlowPassivePlanner(VisionPlanner):
        model_name = "slow-passive-mock"

        def __init__(self, *, release_on_cancel: bool = False) -> None:
            self._release_on_cancel = release_on_cancel
            self.in_flight = asyncio.Event()
            self.release = asyncio.Event()
            self.cancel_calls: list[str] = []
            self.planned_seqs: list[int] = []

        async def cancel_inflight(self, session_id: str) -> None:
            self.cancel_calls.append(session_id)
            if self._release_on_cancel:
                self.release.set()

        async def plan(self, ctx: TurnContext) -> PlannerResult:
            self.planned_seqs.append(ctx.frame.frame_seq)
            if ctx.passive_frame:
                self.in_flight.set()
                await self.release.wait()
                return PlannerResult(
                    action=DesktopAction(kind=ActionKind.CLICK, target=NormCoord(999, 999)),
                    latency_ms=5.0,
                    model=self.model_name,
                )
            return PlannerResult(
                action=DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
                latency_ms=2.0,
                model=self.model_name,
            )

    for release_on_cancel, active_trigger in ((False, "active"), (True, "")):
        planner = _SlowPassivePlanner(release_on_cancel=release_on_cancel)
        server, task, port = await _start_gateway_server(
            create_gateway_app(AppSettings(), planner=planner)
        )
        rt = VirtualDesktopRuntime()
        try:
            async with websockets.connect(f"ws://127.0.0.1:{port}/ws/session") as ws:
                welcome = await _ws_recv(ws)
                sid = welcome["session_id"]
                await _ws_send(
                    ws,
                    {
                        "type": "goal.set",
                        "goal": "Wait then click",
                        "revision": 1,
                        "stream_frames": True,
                    },
                )
                assert (await _ws_recv(ws))["type"] == "goal.ack"

                # Passive frame 1 starts slow inference; passive frame 99 marks dirty_passive_frame.
                await _ws_send(ws, _frame_push_msg(rt, 1, trigger="passive"))
                assert (await _ws_recv(ws))["frame_seq"] == 1
                await asyncio.wait_for(planner.in_flight.wait(), timeout=2.0)

                await _ws_send(ws, _frame_push_msg(rt, 99, trigger="passive"))
                assert (await _ws_recv(ws))["frame_seq"] == 99

                # Active (or default-trigger) frame 2 must cancel passive plan BEFORE sending frame.ack.
                await _ws_send(ws, _frame_push_msg(rt, 2, trigger=active_trigger))
                ack2 = await _ws_recv(ws)
                assert ack2["type"] == "frame.ack"
                assert ack2["frame_seq"] == 2
                assert planner.cancel_calls == [sid]

                # Zero late passive proposal or dirty follow-up (seq 1 / 99) may leak after frame.ack!
                with pytest.raises(asyncio.TimeoutError):
                    await _ws_recv(ws, timeout=0.08)

                # Subsequent turn.request receives matching frame_seq=2 proposal with zero mismatch.
                await _ws_send(ws, {"type": "turn.request", "revision": 1})
                prop2 = await _ws_recv(ws)
                assert prop2["type"] == "action.proposal"
                assert prop2["frame_seq"] == 2
                assert prop2["action"]["x"] == 500
                assert planner.planned_seqs == [1, 2]
        finally:
            server.should_exit = True
            await task


def test_gateway_audio_ws_allows_single_char_steering_and_emits_suppressed_final() -> None:
    cfg = AppSettings()
    asr = MockASRBackend(["左", "右", "啊", "嗯"])
    app = create_gateway_app(cfg, asr=asr)
    t = np.arange(int(16000 * 0.35), dtype=np.float32) / 16000.0
    speech = (
        np.clip(0.2 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0, -32768, 32767)
        .astype(np.int16)
        .tobytes()
    )

    with TestClient(app) as client, client.websocket_connect("/ws/audio") as ws:
        ws.send_json({"type": "state", "active": True})
        results: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for _ in range(4):
            ws.send_bytes(speech)
            barge = ws.receive_json()
            ws.send_json({"type": "flush"})
            final = ws.receive_json()
            results.append((barge, final))

    # 1) Single-character directional steering ("左", "右") passes through intact.
    for idx, expected in ((0, "左"), (1, "右")):
        barge, final = results[idx]
        assert barge["type"] == "barge_in"
        assert final["type"] == "transcript.final"
        assert final["text"] == expected
        assert final["is_stop"] is False
        assert final["suppressed"] is False
        assert final["utterance_id"] == barge["utterance_id"]

    # 2) Filler noise ("啊", "嗯") MUST emit terminal transcript.final(text="", suppressed=True).
    for idx in (2, 3):
        barge, final = results[idx]
        assert barge["type"] == "barge_in"
        assert final["type"] == "transcript.final"
        assert final["text"] == ""
        assert final["is_stop"] is False
        assert final["suppressed"] is True
        assert final["utterance_id"] == barge["utterance_id"]


def test_gateway_capabilities_advertise_native_av_and_action_format() -> None:
    from mysky.protocol import ActionKind, DesktopAction
    from mysky.providers import PlannerResult, TurnContext, VisionPlanner

    class _NativeAVPlanner(VisionPlanner):
        model_name = "aura-native-av-mock"

        def __init__(self, *, persistent: bool = True, native_audio: bool = True) -> None:
            self._persistent = persistent
            self._native_audio = native_audio

        def supports_persistent_stream(self) -> bool:
            return self._persistent

        def supports_native_audio_stream(self) -> bool:
            return self._native_audio

        async def plan(self, ctx: TurnContext) -> PlannerResult:
            return PlannerResult(
                action=DesktopAction(kind=ActionKind.DONE),
                latency_ms=1.0,
                model=self.model_name,
            )

    # 1) Non-duplex mock provider defaults to json, native_audio_stream=False, video_stream_fps=0.0.
    mock_cfg = replace(
        AppSettings(),
        model=ModelSettings(provider="mock"),
        duplex=DuplexSettings(action_format="skydive_17", video_stream_fps=2.0),
    )
    with TestClient(create_gateway_app(mock_cfg)) as client:
        health = client.get("/healthz").json()
        assert health["action_format"] == "json"
        assert health["native_audio_stream"] is False
        assert health["video_stream_fps"] == 0.0
        assert health["asr_configured"] is False
        assert health["external_asr_configured"] is False
        with client.websocket_connect("/ws/session") as ws:
            welcome = ws.receive_json()
            assert welcome["action_format"] == "json"
            assert welcome["native_audio_stream"] is False
            assert welcome["video_stream_fps"] == 0.0
            assert welcome["asr_configured"] is False
            assert welcome["external_asr_configured"] is False

    # 2) Duplex persistent planner with native audio advertises asr_configured=True and
    #    external_asr_configured=False when no external ASR backend is configured.
    duplex_cfg = replace(
        AppSettings(),
        model=ModelSettings(provider="duplex"),
        duplex=DuplexSettings(
            persistent_session=True,
            action_format="skydive_17",
            video_stream_fps=2.0,
        ),
    )
    with TestClient(
        create_gateway_app(duplex_cfg, planner=_NativeAVPlanner(persistent=True, native_audio=True))
    ) as client:
        health = client.get("/healthz").json()
        assert health["action_format"] == "skydive_17"
        assert health["native_audio_stream"] is True
        assert health["video_stream_fps"] == 2.0
        assert health["asr_configured"] is True
        assert health["external_asr_configured"] is False
        with client.websocket_connect("/ws/session") as ws:
            welcome = ws.receive_json()
            assert welcome["action_format"] == "skydive_17"
            assert welcome["native_audio_stream"] is True
            assert welcome["video_stream_fps"] == 2.0
            assert welcome["asr_configured"] is True
            assert welcome["external_asr_configured"] is False

    # 3) External ASR sets external_asr_configured=True alongside asr_configured=True.
    with TestClient(
        create_gateway_app(
            duplex_cfg,
            planner=_NativeAVPlanner(persistent=True, native_audio=True),
            asr=MockASRBackend(["ok"]),
        )
    ) as client:
        health = client.get("/healthz").json()
        assert health["asr_configured"] is True
        assert health["external_asr_configured"] is True
        with client.websocket_connect("/ws/session") as ws:
            welcome = ws.receive_json()
            assert welcome["asr_configured"] is True
            assert welcome["external_asr_configured"] is True

    # 4) Default AppSettings() uses full-duplex (aura_silent, skydive_17, 1.5 FPS).
    default_cfg = AppSettings()
    assert default_cfg.model.provider == "duplex"
    assert default_cfg.duplex.profile == "aura_silent"
    assert default_cfg.duplex.action_format == "skydive_17"
    with TestClient(create_gateway_app(default_cfg)) as client:
        health = client.get("/healthz").json()
        assert health["provider"] == "duplex"
        assert health["duplex_profile"] == "aura_silent"
        assert health["action_format"] == "skydive_17"
        assert health["native_audio_stream"] is True
        assert health["video_stream_fps"] == 1.5
        assert "duplex_mode" not in health
        assert "duplex_modes" not in health
        assert "grounding_model" not in health

    # 4b) Persistent planner with default DuplexSettings tracks configured default format & FPS.
    default_duplex_cfg = replace(AppSettings(), model=ModelSettings(provider="duplex"))
    expected_default_fmt = getattr(DuplexSettings(), "action_format", "json")
    expected_default_fps = float(getattr(DuplexSettings(), "video_stream_fps", 1.5))
    with TestClient(
        create_gateway_app(
            default_duplex_cfg,
            planner=_NativeAVPlanner(persistent=True, native_audio=False),
        )
    ) as client:
        health = client.get("/healthz").json()
        assert health["action_format"] == expected_default_fmt
        assert health["native_audio_stream"] is False
        assert health["video_stream_fps"] == expected_default_fps
        assert health["asr_configured"] is False
        assert health["external_asr_configured"] is False

    # 5) Ephemeral planner advertises video_stream_fps=0.0.
    with TestClient(
        create_gateway_app(
            duplex_cfg, planner=_NativeAVPlanner(persistent=False, native_audio=False)
        )
    ) as client:
        health = client.get("/healthz").json()
        assert health["video_stream_fps"] == 0.0
        with client.websocket_connect("/ws/session") as ws:
            assert ws.receive_json()["video_stream_fps"] == 0.0


@pytest.mark.asyncio
async def test_gateway_ws_frame_push_stream_rate_limit_and_no_plan_race() -> None:
    from mysky.protocol import ActionKind, DesktopAction, FrameRecord, NormCoord
    from mysky.providers import PlannerResult, TurnContext, VisionPlanner

    class _VideoStreamPlanner(VisionPlanner):
        model_name = "video-stream-mock"

        def __init__(self) -> None:
            self.pushed_frames: list[tuple[str, int]] = []
            self.fail_next_push = False
            self.block_plan = False
            self.plan_in_flight = asyncio.Event()
            self.release_plan = asyncio.Event()
            self.cancel_calls: list[str] = []
            self.contexts: list[TurnContext] = []

        def supports_persistent_stream(self) -> bool:
            return True

        async def push_video_frame(self, session_id: str, frame: FrameRecord) -> None:
            if self.fail_next_push:
                self.fail_next_push = False
                raise RuntimeError("transient video frame push failure")
            self.pushed_frames.append((session_id, frame.frame_seq))

        async def cancel_inflight(self, session_id: str) -> None:
            self.cancel_calls.append(session_id)

        async def plan(self, ctx: TurnContext) -> PlannerResult:
            self.contexts.append(ctx)
            if self.block_plan:
                self.block_plan = False
                self.plan_in_flight.set()
                await self.release_plan.wait()
            return PlannerResult(
                action=DesktopAction(kind=ActionKind.CLICK, target=NormCoord(400, 400)),
                latency_ms=2.0,
                model=self.model_name,
            )

    planner = _VideoStreamPlanner()
    cfg = replace(
        AppSettings(),
        gateway=replace(AppSettings().gateway, max_fps=1.0),
    )
    server, task, port = await _start_gateway_server(create_gateway_app(cfg, planner=planner))
    rt = VirtualDesktopRuntime()
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}/ws/session") as ws:
            welcome = await _ws_recv(ws)
            sid = welcome["session_id"]

            # 1) Invalid trigger values are rejected cleanly without disconnecting WS.
            await _ws_send(ws, _frame_push_msg(rt, 1, trigger="invalid_mode"))
            err = await _ws_recv(ws)
            assert err["type"] == "error"
            assert "trigger" in err["detail"]

            bad_msg = _frame_push_msg(rt, 1)
            bad_msg["trigger"] = 123
            await _ws_send(ws, bad_msg)
            err_type = await _ws_recv(ws)
            assert err_type["type"] == "error"

            await _ws_send(
                ws,
                {"type": "goal.set", "goal": "Watch stream", "revision": 1, "stream_frames": True},
            )
            assert (await _ws_recv(ws))["type"] == "goal.ack"

            # 2) Stale revision on trigger="stream" returns turn.ignored without pushing or throttling.
            stale_stream = _frame_push_msg(rt, 9, trigger="stream")
            stale_stream["revision"] = 99
            await _ws_send(ws, stale_stream)
            ignored_stream = await _ws_recv(ws)
            assert ignored_stream["type"] == "turn.ignored"
            assert ignored_stream["reason"] == "stale_revision"
            assert planner.pushed_frames == []

            # 3) First stream frame is accepted and forwarded to push_video_frame (without populating
            #    latest_frame); immediate second stream frame exceeds max_fps=1.0 -> dropped=True.
            valid_stream = _frame_push_msg(rt, 10, trigger="stream")
            valid_stream["revision"] = 1
            await _ws_send(ws, valid_stream)
            ack10 = await _ws_recv(ws)
            assert ack10["type"] == "frame.ack"
            assert ack10["frame_seq"] == 10
            assert ack10["trigger"] == "stream"
            assert "dropped" not in ack10
            assert planner.pushed_frames == [(sid, 10)]

            # Stream-only frame MUST NOT satisfy turn.request (latest_frame stays None).
            await _ws_send(ws, {"type": "turn.request", "revision": 1})
            no_active_frame_err = await _ws_recv(ws)
            assert no_active_frame_err == {"type": "error", "detail": "No frame received yet"}

            await _ws_send(ws, _frame_push_msg(rt, 11, trigger="stream"))
            ack11 = await _ws_recv(ws)
            assert ack11["type"] == "frame.ack"
            assert ack11["frame_seq"] == 11
            assert ack11["trigger"] == "stream"
            assert ack11["dropped"] is True
            assert planner.pushed_frames == [(sid, 10)]
            assert len(planner.contexts) == 0  # stream trigger never starts a plan

            # 4) While an active plan is blocked in-flight, a stream frame NEVER cancels it,
            #    NEVER increments step, and NEVER triggers an extra action.proposal.
            planner.block_plan = True
            await _ws_send(ws, _frame_push_msg(rt, 12, trigger="active"))
            assert (await _ws_recv(ws))["type"] == "frame.ack"
            await _ws_send(ws, {"type": "turn.request", "revision": 1, "frame_seq": 12})
            await asyncio.wait_for(planner.plan_in_flight.wait(), timeout=2.0)

            await _ws_send(ws, _frame_push_msg(rt, 13, trigger="stream"))
            ack13 = await _ws_recv(ws)
            assert ack13["type"] == "frame.ack"
            assert ack13["trigger"] == "stream"
            assert planner.cancel_calls == []

            planner.release_plan.set()
            prop = await _ws_recv(ws)
            assert prop["type"] == "action.proposal"
            assert prop["frame_seq"] == 12
            assert planner.contexts[-1].step == 1

            # 5) A passive plan in-flight must also NOT be cancelled by trigger="stream".
            planner.plan_in_flight.clear()
            planner.release_plan.clear()
            planner.block_plan = True
            await _ws_send(ws, _frame_push_msg(rt, 14, trigger="passive"))
            assert (await _ws_recv(ws))["type"] == "frame.ack"
            await asyncio.wait_for(planner.plan_in_flight.wait(), timeout=2.0)

            await _ws_send(ws, _frame_push_msg(rt, 15, trigger="stream"))
            assert (await _ws_recv(ws))["trigger"] == "stream"
            assert planner.cancel_calls == []

            planner.release_plan.set()
            prop_p = await _ws_recv(ws)
            assert prop_p["type"] == "action.proposal"
            assert prop_p["frame_seq"] == 14
    finally:
        server.should_exit = True
        await task

    # 6) High-FPS server verifies stream frames NEVER overwrite session.latest_frame,
    #    turn.request(frame_seq=...) enforces exact match against latest_frame, and transient
    #    push_video_frame failure survives cleanly without dropping WS or active plans.
    planner2 = _VideoStreamPlanner()
    cfg_fast = replace(AppSettings(), gateway=replace(AppSettings().gateway, max_fps=15.0))
    srv2, task2, port2 = await _start_gateway_server(create_gateway_app(cfg_fast, planner=planner2))
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port2}/ws/session") as ws:
            welcome2 = await _ws_recv(ws)
            sid2 = welcome2["session_id"]
            await _ws_send(ws, {"type": "goal.set", "goal": "Fast stream", "revision": 1})
            assert (await _ws_recv(ws))["type"] == "goal.ack"

            planner2.block_plan = True
            await _ws_send(ws, _frame_push_msg(rt, 1, trigger="active"))
            assert (await _ws_recv(ws))["type"] == "frame.ack"
            await _ws_send(ws, {"type": "turn.request", "revision": 1, "frame_seq": 1})
            await asyncio.wait_for(planner2.plan_in_flight.wait(), timeout=2.0)

            await _ws_send(ws, _frame_push_msg(rt, 2, trigger="stream"))
            ack2 = await _ws_recv(ws)
            assert ack2["type"] == "frame.ack"
            assert ack2["frame_seq"] == 2
            assert ack2["trigger"] == "stream"
            assert "dropped" not in ack2
            assert planner2.pushed_frames == [(sid2, 2)]
            assert planner2.cancel_calls == []

            planner2.release_plan.set()
            prop2 = await _ws_recv(ws)
            assert prop2["type"] == "action.proposal"
            assert prop2["frame_seq"] == 1
            assert len(planner2.contexts) == 1

            # Stream frame 2 MUST NOT overwrite latest_frame (still frame 1):
            # mismatched frame_seq=2 fails explicitly; matching frame_seq=1 succeeds on frame 1.
            await _ws_send(ws, {"type": "turn.request", "revision": 1, "frame_seq": 2})
            mismatch_err = await _ws_recv(ws)
            assert mismatch_err == {"type": "error", "detail": "frame_seq mismatch (2 != 1)"}

            await _ws_send(ws, {"type": "turn.request", "revision": 1, "frame_seq": 1})
            prop3 = await _ws_recv(ws)
            assert prop3["type"] == "action.proposal"
            assert prop3["frame_seq"] == 1
            assert planner2.contexts[-1].step == 2

            # Transient push_video_frame failure logs warning and still acks without breaking WS.
            await asyncio.sleep(0.08)
            planner2.fail_next_push = True
            await _ws_send(ws, _frame_push_msg(rt, 3, trigger="stream"))
            ack3 = await _ws_recv(ws)
            assert ack3["type"] == "frame.ack"
            assert ack3["frame_seq"] == 3
            assert ack3["trigger"] == "stream"
    finally:
        srv2.should_exit = True
        await task2


@pytest.mark.asyncio
async def test_gateway_ws_native_audio_passthrough_barge_in_suppress_stop_and_steer(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    from mysky.protocol import ActionKind, DesktopAction, FrameRecord, NormCoord
    from mysky.providers import PlannerError, PlannerResult, TurnContext, VisionPlanner

    class _NativeAudioPlanner(VisionPlanner):
        model_name = "aura-native-audio-mock"

        def __init__(self, *, enable_native_audio: bool = True) -> None:
            self._enable_native_audio = enable_native_audio
            self.block_plan = False
            self.plan_in_flight = asyncio.Event()
            self.release_plan = asyncio.Event()
            self.block_audio = False
            self.audio_in_flight = asyncio.Event()
            self.release_audio = asyncio.Event()
            self.cancel_calls: list[str] = []
            self.plan_contexts: list[TurnContext] = []
            self.audio_calls: list[tuple[TurnContext, bytes, int]] = []
            self.audio_responses: list[Any] = []
            self.pushed_frames: list[int] = []

        def supports_persistent_stream(self) -> bool:
            return True

        def supports_native_audio_stream(self) -> bool:
            return self._enable_native_audio

        async def push_video_frame(self, session_id: str, frame: FrameRecord) -> None:
            self.pushed_frames.append(frame.frame_seq)

        async def cancel_inflight(self, session_id: str) -> None:
            self.cancel_calls.append(session_id)

        async def stream_audio_turn(
            self,
            ctx: TurnContext,
            *,
            pcm16: bytes,
            sample_rate_hz: int = 16000,
        ) -> tuple[str, PlannerResult | None]:
            self.audio_calls.append((ctx, pcm16, sample_rate_hz))
            if self.block_audio:
                self.block_audio = False
                self.audio_in_flight.set()
                await self.release_audio.wait()
            nxt = self.audio_responses.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

        async def plan(self, ctx: TurnContext) -> PlannerResult:
            self.plan_contexts.append(ctx)
            if self.block_plan:
                self.block_plan = False
                self.plan_in_flight.set()
                await self.release_plan.wait()
            if ctx.passive_frame:
                return PlannerResult(
                    action=DesktopAction(kind=ActionKind.NOOP, reason="duplex_silent_gate"),
                    latency_ms=1.0,
                    model=self.model_name,
                )
            return PlannerResult(
                action=DesktopAction(kind=ActionKind.CLICK, target=NormCoord(512, 512)),
                latency_ms=2.0,
                model=self.model_name,
            )

    pcm_chunk_a = b"\x01\x02" * 160  # 320 bytes
    pcm_chunk_b = b"\x03\x04" * 160  # 320 bytes
    b64_a = base64.b64encode(pcm_chunk_a).decode("ascii")
    b64_b = base64.b64encode(pcm_chunk_b).decode("ascii")

    planner = _NativeAudioPlanner(enable_native_audio=True)
    cfg = replace(AppSettings(), gateway=replace(AppSettings().gateway, max_fps=15.0))
    server, task, port = await _start_gateway_server(create_gateway_app(cfg, planner=planner))
    rt = VirtualDesktopRuntime()
    caplog.set_level(logging.INFO, logger="mysky.gateway.server")
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}/ws/session") as ws:
            welcome = await _ws_recv(ws)
            sid = welcome["session_id"]
            assert welcome["native_audio_stream"] is True

            await _ws_send(
                ws,
                {
                    "type": "goal.set",
                    "goal": "Submit invoice",
                    "revision": 1,
                    "stream_frames": True,
                },
            )
            assert (await _ws_recv(ws))["type"] == "goal.ack"

            # 0) No valid video frame yet -> audio.commit NEVER constructs a dummy jpeg_bytes=b""
            #    frame or invokes stream_audio_turn; returns suppressed=False + no_valid_video_frame.
            await _ws_send(
                ws,
                {
                    "type": "audio.chunk",
                    "revision": 1,
                    "pcm16_b64": b64_a,
                    "sample_rate": 16000,
                    "utterance_id": "utt-no-frame",
                },
            )
            await _ws_send(
                ws, {"type": "audio.commit", "revision": 1, "utterance_id": "utt-no-frame"}
            )
            no_frame_final = await _ws_recv(ws, timeout=3.5)
            assert no_frame_final == {
                "type": "transcript.final",
                "text": "",
                "suppressed": False,
                "is_stop": False,
                "utterance_id": "utt-no-frame",
                "revision": 1,
                "native_audio": True,
                "applied_steer": False,
                "error": "no_valid_video_frame",
            }
            assert len(planner.audio_calls) == 0

            # Push active frame 1 for remaining scenarios.
            await _ws_send(ws, _frame_push_msg(rt, 1, trigger="active"))
            assert (await _ws_recv(ws))["type"] == "frame.ack"

            # 1) Stale revision rejection on audio.chunk & audio.commit -> audio.ignored.
            await _ws_send(
                ws,
                {
                    "type": "audio.chunk",
                    "revision": 99,
                    "pcm16_b64": b64_a,
                    "sample_rate": 16000,
                    "utterance_id": "utt-stale",
                },
            )
            stale_chunk = await _ws_recv(ws)
            assert stale_chunk == {
                "type": "audio.ignored",
                "reason": "stale_revision",
                "revision": 99,
                "current_revision": 1,
            }
            await _ws_send(
                ws, {"type": "audio.commit", "revision": 99, "utterance_id": "utt-stale"}
            )
            stale_commit = await _ws_recv(ws)
            assert stale_commit["type"] == "audio.ignored"
            assert stale_commit["current_revision"] == 1

            # 2) Strict validation on pcm16_b64 (invalid base64, odd bytes, >15s limit) increments
            #    audio_chunk_errors so commit returns error="audio_chunk_rejected" (suppressed=False!).
            await _ws_send(
                ws,
                {
                    "type": "audio.chunk",
                    "revision": 1,
                    "pcm16_b64": "!!!not-b64!!!",
                    "utterance_id": "utt-bad-chunks",
                },
            )
            assert (await _ws_recv(ws))["type"] == "error"

            odd_b64 = base64.b64encode(b"\x01\x02\x03").decode("ascii")
            await _ws_send(
                ws,
                {
                    "type": "audio.chunk",
                    "revision": 1,
                    "pcm16_b64": odd_b64,
                    "utterance_id": "utt-bad-chunks",
                },
            )
            assert (await _ws_recv(ws))["type"] == "error"

            oversized_b64 = base64.b64encode(b"\x00\x00" * 240_001).decode("ascii")  # 480_002 B
            await _ws_send(
                ws,
                {
                    "type": "audio.chunk",
                    "revision": 1,
                    "pcm16_b64": oversized_b64,
                    "utterance_id": "utt-bad-chunks",
                },
            )
            assert (await _ws_recv(ws))["type"] == "error"

            await _ws_send(
                ws, {"type": "audio.commit", "revision": 1, "utterance_id": "utt-bad-chunks"}
            )
            rejected_final = await _ws_recv(ws)
            assert rejected_final == {
                "type": "transcript.final",
                "text": "",
                "suppressed": False,
                "is_stop": False,
                "utterance_id": "utt-bad-chunks",
                "revision": 1,
                "native_audio": True,
                "applied_steer": False,
                "error": "audio_chunk_rejected",
            }
            assert len(planner.audio_calls) == 0

            # 2b) Partially damaged utterance (2 valid + 1 bad + 1 valid) rejects the ENTIRE
            #     utterance on commit without forwarding truncated audio to stream_audio_turn.
            for chunk_b64 in (b64_a, b64_b, "!!!corrupt-mid-chunk!!!", b64_a):
                await _ws_send(
                    ws,
                    {
                        "type": "audio.chunk",
                        "revision": 1,
                        "pcm16_b64": chunk_b64,
                        "sample_rate": 16000,
                        "utterance_id": "utt-partial-bad",
                    },
                )
            assert (await _ws_recv(ws))["type"] == "error"
            await _ws_send(
                ws, {"type": "audio.commit", "revision": 1, "utterance_id": "utt-partial-bad"}
            )
            partial_rejected = await _ws_recv(ws)
            assert partial_rejected == {
                "type": "transcript.final",
                "text": "",
                "suppressed": False,
                "is_stop": False,
                "utterance_id": "utt-partial-bad",
                "revision": 1,
                "native_audio": True,
                "applied_steer": False,
                "error": "audio_chunk_rejected",
            }
            assert len(planner.audio_calls) == 0

            # 3) Clean empty buffer commit (after chunk errors cleared) emits suppressed=True.
            await _ws_send(ws, {"type": "audio.commit", "revision": 1, "utterance_id": "utt-empty"})
            empty_final = await _ws_recv(ws)
            assert empty_final == {
                "type": "transcript.final",
                "text": "",
                "suppressed": True,
                "is_stop": False,
                "utterance_id": "utt-empty",
                "revision": 1,
                "native_audio": True,
                "applied_steer": False,
            }

            # 4) Acoustic barge-in on first audio.chunk cancels in-flight plan; filler ("嗯")
            #    suppresses cleanly, restores barge_in_paused=False, and keeps goal intact.
            planner.block_plan = True
            await _ws_send(ws, {"type": "turn.request", "revision": 1})
            await asyncio.wait_for(planner.plan_in_flight.wait(), timeout=2.0)

            planner.audio_responses.append(("嗯", None))
            await _ws_send(
                ws,
                {
                    "type": "audio.chunk",
                    "revision": 1,
                    "pcm16_b64": b64_a,
                    "sample_rate": 16000,
                    "utterance_id": "utt-filler",
                },
            )
            await _ws_send(
                ws,
                {
                    "type": "audio.commit",
                    "revision": 1,
                    "utterance_id": "utt-filler",
                    "platform_os": "Darwin",
                },
            )
            filler_final = await _ws_recv(ws)
            assert filler_final == {
                "type": "transcript.final",
                "text": "",
                "suppressed": True,
                "is_stop": False,
                "utterance_id": "utt-filler",
                "revision": 1,
                "native_audio": True,
                "applied_steer": False,
            }
            assert planner.cancel_calls == [sid]
            assert planner.audio_calls[-1][0].platform_os == "Darwin"
            assert planner.audio_calls[-1][1] == pcm_chunk_a

            # After filler clears barge_in_paused, passive frame triggers normally.
            await _ws_send(ws, _frame_push_msg(rt, 2, trigger="passive"))
            assert (await _ws_recv(ws))["type"] == "frame.ack"
            assert (await _ws_recv(ws))["type"] == "turn.silent"

            # 5) Draft mode (auto_steer=False):
            #    - pauses via barge_in first, verifies non-stop text does NOT mutate goal,
            #      pending_steering, or barge_in_paused, and emits ZERO proposals/plans;
            #    - stop phrase ("停止") STILL takes highest priority even with auto_steer=False!
            await _ws_send(ws, {"type": "goal.barge_in", "revision": 1})
            assert (await _ws_recv(ws))["type"] == "goal.barge_in.ack"

            planner.audio_responses.append(
                (
                    "Draft text not applied",
                    PlannerResult(
                        action=DesktopAction(kind=ActionKind.CLICK, target=NormCoord(99, 99)),
                        latency_ms=1.0,
                        model=planner.model_name,
                    ),
                )
            )
            await _ws_send(
                ws,
                {
                    "type": "audio.chunk",
                    "revision": 1,
                    "pcm16_b64": b64_a,
                    "sample_rate": 16000,
                    "utterance_id": "utt-draft",
                },
            )
            await _ws_send(
                ws,
                {
                    "type": "audio.commit",
                    "revision": 1,
                    "utterance_id": "utt-draft",
                    "auto_steer": False,
                    "auto_plan": True,
                },
            )
            draft_final = await _ws_recv(ws)
            assert draft_final == {
                "type": "transcript.final",
                "text": "Draft text not applied",
                "suppressed": False,
                "is_stop": False,
                "utterance_id": "utt-draft",
                "revision": 1,
                "native_audio": True,
                "applied_steer": False,
            }
            # Zero unsolicited proposal; barge_in_paused stays True (passive frame stays silent).
            plan_count_draft = len(planner.plan_contexts)
            await _ws_send(ws, _frame_push_msg(rt, 3, trigger="passive"))
            assert (await _ws_recv(ws))["type"] == "frame.ack"
            await _ws_send(ws, {"type": "ping"})
            assert (await _ws_recv(ws))["type"] == "pong"
            assert len(planner.plan_contexts) == plan_count_draft

            # Stop phrase under auto_steer=False MUST still emit is_stop=True.
            planner.audio_responses.append(("停止", None))
            await _ws_send(
                ws,
                {
                    "type": "audio.chunk",
                    "revision": 1,
                    "pcm16_b64": b64_a,
                    "sample_rate": 16000,
                    "utterance_id": "utt-stop-draft",
                },
            )
            await _ws_send(
                ws,
                {
                    "type": "audio.commit",
                    "revision": 1,
                    "utterance_id": "utt-stop-draft",
                    "auto_steer": False,
                },
            )
            stop_final = await _ws_recv(ws)
            assert stop_final == {
                "type": "transcript.final",
                "text": "停止",
                "suppressed": False,
                "is_stop": True,
                "utterance_id": "utt-stop-draft",
                "revision": 1,
                "native_audio": True,
                "applied_steer": False,
            }

            # 6) Default auto_steer=True, auto_plan=False:
            #    - concatenates multi-chunk PCM16
            #    - merges into session.goal + writes pending_steering + logs sanitized steer_len
            #    - emits ZERO unsolicited action.proposal and ZERO redundant followup plan!
            secret_steer = "Click SECRET_TOKEN_42 instead"
            planner.audio_responses.append(
                (
                    secret_steer,
                    PlannerResult(
                        action=DesktopAction(kind=ActionKind.CLICK, target=NormCoord(321, 654)),
                        latency_ms=4.5,
                        model=planner.model_name,
                    ),
                )
            )
            await _ws_send(
                ws,
                {
                    "type": "audio.chunk",
                    "revision": 1,
                    "pcm16_b64": b64_a,
                    "sample_rate": 16000,
                    "utterance_id": "utt-steer-default",
                },
            )
            await _ws_send(
                ws,
                {
                    "type": "audio.chunk",
                    "revision": 1,
                    "pcm16_b64": b64_b,
                    "sample_rate": 16000,
                    "utterance_id": "utt-steer-default",
                },
            )
            await _ws_send(
                ws, {"type": "audio.commit", "revision": 1, "utterance_id": "utt-steer-default"}
            )
            steer_final = await _ws_recv(ws)
            assert steer_final == {
                "type": "transcript.final",
                "text": secret_steer,
                "suppressed": False,
                "is_stop": False,
                "utterance_id": "utt-steer-default",
                "revision": 1,
                "native_audio": True,
                "applied_steer": True,
            }
            assert planner.audio_calls[-1][1] == pcm_chunk_a + pcm_chunk_b
            assert planner.audio_calls[-1][2] == 16000

            # No unsolicited proposal or followup plan was emitted!
            await _ws_send(ws, {"type": "ping"})
            assert (await _ws_recv(ws))["type"] == "pong"
            assert len(planner.plan_contexts) == plan_count_draft

            audit_logs = "\n".join(rec.getMessage() for rec in caplog.records)
            assert f"steer_len={len(secret_steer)}" in audit_logs
            assert "SECRET_TOKEN_42" not in audit_logs

            # Next explicit turn.request receives the merged goal + pending_steering (and NOT draft).
            await _ws_send(ws, {"type": "turn.request", "revision": 1, "frame_seq": 3})
            prop_after = await _ws_recv(ws)
            assert prop_after["type"] == "action.proposal"
            assert prop_after["frame_seq"] == 3
            assert planner.plan_contexts[-1].goal == f"Submit invoice | {secret_steer}"
            assert planner.plan_contexts[-1].steering_text == secret_steer
            assert "Draft text not applied" not in planner.plan_contexts[-1].goal

            # 7) Explicit auto_plan=True emits action.proposal bound strictly to ctx.frame.frame_seq
            #    (NEVER re-reading a newer active or stream frame that arrived mid-await!).
            planner.block_audio = True
            planner.audio_responses.append(
                (
                    "Confirm dialog now",
                    PlannerResult(
                        action=DesktopAction(kind=ActionKind.CLICK, target=NormCoord(222, 333)),
                        latency_ms=3.0,
                        model=planner.model_name,
                    ),
                )
            )
            await _ws_send(
                ws,
                {
                    "type": "audio.chunk",
                    "revision": 1,
                    "pcm16_b64": b64_a,
                    "sample_rate": 16000,
                    "utterance_id": "utt-autoplan",
                },
            )
            await _ws_send(
                ws,
                {
                    "type": "audio.commit",
                    "revision": 1,
                    "utterance_id": "utt-autoplan",
                    "auto_plan": True,
                },
            )
            await asyncio.wait_for(planner.audio_in_flight.wait(), timeout=2.0)

            # Both a newer active frame (8) and stream frame (9) arrive while audio turn is awaiting.
            await _ws_send(ws, _frame_push_msg(rt, 8, trigger="active"))
            assert (await _ws_recv(ws))["frame_seq"] == 8
            await _ws_send(ws, _frame_push_msg(rt, 9, trigger="stream"))
            assert (await _ws_recv(ws))["frame_seq"] == 9

            planner.release_audio.set()
            ap_final = await _ws_recv(ws)
            assert ap_final["type"] == "transcript.final"
            assert ap_final["applied_steer"] is True
            ap_prop = await _ws_recv(ws)
            assert ap_prop["type"] == "action.proposal"
            # Model saw frame_seq=3 at commit time, so proposal MUST bind frame_seq=3 (NOT 8 or 9!).
            assert ap_prop["frame_seq"] == 3
            assert ap_prop["action"]["x"] == 222

            # Even with auto_plan=True, None/NOOP result MUST NOT spawn a redundant followup plan.
            plan_count_before_noop = len(planner.plan_contexts)
            planner.audio_responses.append(("Wait a moment", None))
            await _ws_send(
                ws,
                {
                    "type": "audio.chunk",
                    "revision": 1,
                    "pcm16_b64": b64_a,
                    "sample_rate": 16000,
                    "utterance_id": "utt-autoplan-none",
                },
            )
            await _ws_send(
                ws,
                {
                    "type": "audio.commit",
                    "revision": 1,
                    "utterance_id": "utt-autoplan-none",
                    "auto_plan": True,
                },
            )
            none_final = await _ws_recv(ws)
            assert none_final["type"] == "transcript.final"
            assert none_final["applied_steer"] is True
            await _ws_send(ws, {"type": "ping"})
            assert (await _ws_recv(ws))["type"] == "pong"
            assert len(planner.plan_contexts) == plan_count_before_noop

            # 8) PlannerError during stream_audio_turn returns sanitized transcript.final with
            #    suppressed=False and non-empty error (never suppressed=True or fatal error frame).
            planner.audio_responses.append(PlannerError("failed http://internal-omni.invalid/v1"))
            await _ws_send(
                ws,
                {
                    "type": "audio.chunk",
                    "revision": 1,
                    "pcm16_b64": b64_a,
                    "utterance_id": "utt-err",
                },
            )
            await _ws_send(ws, {"type": "audio.commit", "revision": 1, "utterance_id": "utt-err"})
            err_final = await _ws_recv(ws)
            assert err_final == {
                "type": "transcript.final",
                "text": "",
                "suppressed": False,
                "is_stop": False,
                "utterance_id": "utt-err",
                "revision": 1,
                "native_audio": True,
                "applied_steer": False,
                "error": "native_audio_error:PlannerError",
            }
            assert "internal-omni.invalid" not in err_final["error"]

            # 9) Stale plan_seq cancellation guard: goal.cancel during in-flight audio.commit
            #    drops late transcript.final and never leaks or corrupts the new revision!
            planner.audio_in_flight.clear()
            planner.release_audio.clear()
            planner.block_audio = True
            planner.audio_responses.append(("Stale late steer", None))
            await _ws_send(
                ws,
                {
                    "type": "audio.chunk",
                    "revision": 1,
                    "pcm16_b64": b64_a,
                    "utterance_id": "utt-stale-inflight",
                },
            )
            await _ws_send(
                ws,
                {"type": "audio.commit", "revision": 1, "utterance_id": "utt-stale-inflight"},
            )
            await asyncio.wait_for(planner.audio_in_flight.wait(), timeout=2.0)

            await _ws_send(ws, {"type": "goal.cancel", "revision": 2})
            cancelled = await _ws_recv(ws)
            assert cancelled["type"] == "goal.cancelled"
            assert cancelled["revision"] == 2
            planner.release_audio.set()
            await _ws_send(ws, {"type": "ping"})
            assert (await _ws_recv(ws))["type"] == "pong"
            with pytest.raises(asyncio.TimeoutError):
                await _ws_recv(ws, timeout=0.08)

            # 10) Stream-only frame (latest_frame is None, latest_stream_frame present) satisfies
            #     audio.commit without dummy jpeg_bytes=b"".
            planner.audio_responses.clear()
            await _ws_send(ws, {"type": "goal.set", "goal": "Stream audio", "revision": 3})
            assert (await _ws_recv(ws))["type"] == "goal.ack"
            await _ws_send(ws, _frame_push_msg(rt, 21, trigger="stream"))
            assert (await _ws_recv(ws))["trigger"] == "stream"
            planner.audio_responses.append(("Open calendar", None))
            await _ws_send(
                ws,
                {
                    "type": "audio.chunk",
                    "revision": 3,
                    "pcm16_b64": b64_a,
                    "utterance_id": "utt-stream-frame",
                },
            )
            await _ws_send(
                ws, {"type": "audio.commit", "revision": 3, "utterance_id": "utt-stream-frame"}
            )
            sf_final = await _ws_recv(ws)
            assert sf_final["type"] == "transcript.final"
            assert sf_final["text"] == "Open calendar"
            assert sf_final["applied_steer"] is True
            assert planner.audio_calls[-1][0].frame.frame_seq == 21
            assert len(planner.audio_calls[-1][0].frame.jpeg_bytes) > 0
    finally:
        server.should_exit = True
        await task

    # 11) Unsupported planner (supports_native_audio_stream=False) degrades cleanly to suppressed final.
    unsupported_planner = _NativeAudioPlanner(enable_native_audio=False)
    srv2, task2, port2 = await _start_gateway_server(
        create_gateway_app(AppSettings(), planner=unsupported_planner)
    )
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port2}/ws/session") as ws:
            welcome2 = await _ws_recv(ws)
            assert welcome2["native_audio_stream"] is False
            await _ws_send(
                ws,
                {
                    "type": "audio.chunk",
                    "revision": 0,
                    "pcm16_b64": b64_a,
                    "utterance_id": "utt-nosup",
                },
            )
            await _ws_send(ws, {"type": "audio.commit", "revision": 0, "utterance_id": "utt-nosup"})
            nosup_final = await _ws_recv(ws)
            assert nosup_final == {
                "type": "transcript.final",
                "text": "",
                "suppressed": True,
                "is_stop": False,
                "utterance_id": "utt-nosup",
                "revision": 0,
                "native_audio": True,
                "applied_steer": False,
            }
            assert len(unsupported_planner.audio_calls) == 0
    finally:
        srv2.should_exit = True
        await task2


@pytest.mark.asyncio
async def test_gateway_audio_commit_first_frame_grace_wait_and_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2-P1-1: audio.commit waits non-blockingly for first frame arrival; times out cleanly if absent."""
    import mysky.gateway.server as gateway_server
    from mysky.protocol import ActionKind, DesktopAction, FrameRecord, NormCoord
    from mysky.providers import PlannerResult, TurnContext, VisionPlanner

    assert gateway_server._AUDIO_FIRST_FRAME_WAIT_S == 1.5

    class _GraceAudioPlanner(VisionPlanner):
        model_name = "grace-audio-mock"

        def __init__(self) -> None:
            self.audio_calls: list[tuple[TurnContext, bytes, int]] = []
            self.pushed_stream_seqs: list[int] = []

        def supports_persistent_stream(self) -> bool:
            return True

        def supports_native_audio_stream(self) -> bool:
            return True

        async def push_video_frame(self, session_id: str, frame: FrameRecord) -> None:
            self.pushed_stream_seqs.append(frame.frame_seq)

        async def stream_audio_turn(
            self, ctx: TurnContext, *, pcm16: bytes, sample_rate_hz: int = 16000
        ) -> tuple[str, PlannerResult | None]:
            assert len(ctx.frame.jpeg_bytes) > 0
            self.audio_calls.append((ctx, pcm16, sample_rate_hz))
            return f"收到第{ctx.frame.frame_seq}帧", None

        async def plan(self, ctx: TurnContext) -> PlannerResult:
            return PlannerResult(
                action=DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
                latency_ms=1.0,
                model=self.model_name,
            )

    pcm_bytes = b"\x05\x06" * 320
    pcm_b64 = base64.b64encode(pcm_bytes).decode("ascii")
    planner = _GraceAudioPlanner()
    cfg = replace(AppSettings(), gateway=replace(AppSettings().gateway, max_fps=15.0))
    server, srv_task, port = await _start_gateway_server(create_gateway_app(cfg, planner=planner))
    rt = VirtualDesktopRuntime()
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}/ws/session") as ws:
            welcome = await _ws_recv(ws)
            assert welcome["native_audio_stream"] is True

            # 1) audio.commit arrives BEFORE frame.push(seq=1); 150ms later frame.push(seq=1)
            #    arrives -> succeeds without no_valid_video_frame!
            await _ws_send(ws, {"type": "goal.set", "goal": "First frame grace", "revision": 1})
            assert (await _ws_recv(ws))["type"] == "goal.ack"
            await _ws_send(
                ws,
                {
                    "type": "audio.chunk",
                    "revision": 1,
                    "pcm16_b64": pcm_b64,
                    "sample_rate": 16000,
                    "utterance_id": "utt-early-active",
                },
            )
            await _ws_send(
                ws, {"type": "audio.commit", "revision": 1, "utterance_id": "utt-early-active"}
            )
            await asyncio.sleep(0.15)
            await _ws_send(ws, _frame_push_msg(rt, 1, trigger="active"))

            received_1 = [await _ws_recv(ws), await _ws_recv(ws)]
            by_type_1 = {m["type"]: m for m in received_1}
            assert "frame.ack" in by_type_1
            assert by_type_1["frame.ack"]["frame_seq"] == 1
            assert "transcript.final" in by_type_1
            tr1 = by_type_1["transcript.final"]
            assert "error" not in tr1
            assert tr1["text"] == "收到第1帧"
            assert tr1["applied_steer"] is True
            assert tr1["utterance_id"] == "utt-early-active"
            assert len(planner.audio_calls) == 1
            assert planner.audio_calls[0][0].frame.frame_seq == 1
            assert len(planner.audio_calls[0][0].frame.jpeg_bytes) > 0

            # 2) New revision clears first_frame_event; delayed stream frame (150ms) also unlocks commit.
            await _ws_send(ws, {"type": "goal.set", "goal": "Stream grace", "revision": 2})
            assert (await _ws_recv(ws))["type"] == "goal.ack"
            await _ws_send(
                ws,
                {
                    "type": "audio.chunk",
                    "revision": 2,
                    "pcm16_b64": pcm_b64,
                    "sample_rate": 16000,
                    "utterance_id": "utt-early-stream",
                },
            )
            await _ws_send(
                ws, {"type": "audio.commit", "revision": 2, "utterance_id": "utt-early-stream"}
            )
            await asyncio.sleep(0.15)
            await _ws_send(ws, _frame_push_msg(rt, 2, trigger="stream"))

            received_2 = [await _ws_recv(ws), await _ws_recv(ws)]
            by_type_2 = {m["type"]: m for m in received_2}
            assert by_type_2["frame.ack"]["trigger"] == "stream"
            tr2 = by_type_2["transcript.final"]
            assert "error" not in tr2
            assert tr2["text"] == "收到第2帧"
            assert tr2["applied_steer"] is True
            assert len(planner.audio_calls) == 2
            assert planner.audio_calls[1][0].frame.frame_seq == 2
            assert planner.pushed_stream_seqs == [2]

            # 3) No frame ever arrives -> WS loop stays non-blocking (ping/pong responds immediately),
            #    then after grace timeout cleanly emits error="no_valid_video_frame" with 0 audio calls.
            monkeypatch.setattr(gateway_server, "_AUDIO_FIRST_FRAME_WAIT_S", 0.25)
            await _ws_send(ws, {"type": "goal.set", "goal": "No frame timeout", "revision": 3})
            assert (await _ws_recv(ws))["type"] == "goal.ack"
            await _ws_send(
                ws,
                {
                    "type": "audio.chunk",
                    "revision": 3,
                    "pcm16_b64": pcm_b64,
                    "sample_rate": 16000,
                    "utterance_id": "utt-never-frame",
                },
            )
            t_commit = time.monotonic()
            await _ws_send(
                ws, {"type": "audio.commit", "revision": 3, "utterance_id": "utt-never-frame"}
            )
            # Prove the WS reader loop is NOT blocked by awaiting first_frame_event.
            await _ws_send(ws, {"type": "ping"})
            pong = await _ws_recv(ws, timeout=0.15)
            assert pong["type"] == "pong"

            timeout_final = await _ws_recv(ws, timeout=1.5)
            elapsed = time.monotonic() - t_commit
            assert elapsed >= 0.2
            assert timeout_final == {
                "type": "transcript.final",
                "text": "",
                "suppressed": False,
                "is_stop": False,
                "utterance_id": "utt-never-frame",
                "revision": 3,
                "native_audio": True,
                "applied_steer": False,
                "error": "no_valid_video_frame",
            }
            assert len(planner.audio_calls) == 2

            # 4) Revision reset / goal.cancel during grace wait exits silently without cross-talk.
            await _ws_send(ws, {"type": "goal.set", "goal": "Cancel during wait", "revision": 4})
            assert (await _ws_recv(ws))["type"] == "goal.ack"
            await _ws_send(
                ws,
                {
                    "type": "audio.chunk",
                    "revision": 4,
                    "pcm16_b64": pcm_b64,
                    "sample_rate": 16000,
                    "utterance_id": "utt-cancel-wait",
                },
            )
            await _ws_send(
                ws, {"type": "audio.commit", "revision": 4, "utterance_id": "utt-cancel-wait"}
            )
            await _ws_send(ws, {"type": "goal.cancel", "revision": 5})
            cancelled = await _ws_recv(ws)
            assert cancelled["type"] == "goal.cancelled"
            assert cancelled["revision"] == 5
            with pytest.raises(asyncio.TimeoutError):
                await _ws_recv(ws, timeout=0.35)
            assert len(planner.audio_calls) == 2

            # 5) Stale revision active/stream frame.push must be rejected as turn.ignored and MUST
            #    NEVER wake the new revision's first_frame_event.
            await _ws_send(ws, {"type": "goal.set", "goal": "Stale frame fence", "revision": 6})
            assert (await _ws_recv(ws))["type"] == "goal.ack"
            await _ws_send(
                ws,
                {
                    "type": "audio.chunk",
                    "revision": 6,
                    "pcm16_b64": pcm_b64,
                    "sample_rate": 16000,
                    "utterance_id": "utt-stale-frame-fence",
                },
            )
            await _ws_send(
                ws,
                {
                    "type": "audio.commit",
                    "revision": 6,
                    "utterance_id": "utt-stale-frame-fence",
                },
            )
            stale_active = _frame_push_msg(rt, 30, trigger="active")
            stale_active["revision"] = 5
            await _ws_send(ws, stale_active)
            ign_active = await _ws_recv(ws)
            assert ign_active == {
                "type": "turn.ignored",
                "reason": "stale_revision",
                "revision": 5,
                "current_revision": 6,
            }

            stale_stream = _frame_push_msg(rt, 31, trigger="stream")
            stale_stream["revision"] = 5
            await _ws_send(ws, stale_stream)
            ign_stream = await _ws_recv(ws)
            assert ign_stream == {
                "type": "turn.ignored",
                "reason": "stale_revision",
                "revision": 5,
                "current_revision": 6,
            }

            stale_timeout_final = await _ws_recv(ws, timeout=1.5)
            assert stale_timeout_final == {
                "type": "transcript.final",
                "text": "",
                "suppressed": False,
                "is_stop": False,
                "utterance_id": "utt-stale-frame-fence",
                "revision": 6,
                "native_audio": True,
                "applied_steer": False,
                "error": "no_valid_video_frame",
            }
            assert len(planner.audio_calls) == 2

            # Matching revision active frame unlocks audio.commit cleanly.
            await _ws_send(
                ws,
                {
                    "type": "audio.chunk",
                    "revision": 6,
                    "pcm16_b64": pcm_b64,
                    "sample_rate": 16000,
                    "utterance_id": "utt-valid-rev6",
                },
            )
            await _ws_send(
                ws, {"type": "audio.commit", "revision": 6, "utterance_id": "utt-valid-rev6"}
            )
            valid_active = _frame_push_msg(rt, 32, trigger="active")
            valid_active["revision"] = 6
            await _ws_send(ws, valid_active)
            received_6 = [await _ws_recv(ws), await _ws_recv(ws)]
            by_type_6 = {m["type"]: m for m in received_6}
            assert by_type_6["frame.ack"]["frame_seq"] == 32
            assert by_type_6["transcript.final"]["text"] == "收到第32帧"
            assert by_type_6["transcript.final"]["applied_steer"] is True
            assert len(planner.audio_calls) == 3
            assert planner.audio_calls[-1][0].frame.frame_seq == 32
    finally:
        server.should_exit = True
        await srv_task


@pytest.mark.asyncio
async def test_gateway_e2e_r3_p0_1_cross_step_pointer_coord_lifecycle() -> None:
    """R3-P0-1: real Gateway + RealtimeDuplexPlanner(skydive_17) cross-step bare click/drag lifecycle."""
    scripted_deltas: list[str] = [
        "<|respond|>move 420,310",
        "<|respond|>click",
        "<|respond|>click right",
        "<|respond|>click\nclick",
        "<|respond|>drag\nmove 700,600\nrelease",
        "<|respond|>click",
        "<|respond|>move 300,400",
        "<|respond|>click",
    ]

    async def _mock_aura_ws(ws: Any) -> None:
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                delta = scripted_deltas.pop(0)
                await ws.send(
                    json.dumps({"type": "response.output_audio_transcript.delta", "delta": delta})
                )
                await ws.send(
                    json.dumps({"type": "response.done", "response": {"status": "completed"}})
                )

    async with websockets.serve(_mock_aura_ws, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        duplex_cfg = DuplexSettings(
            ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
            model="aura-r3-p0-mock",
            profile="aura_silent",
            action_format="skydive_17",
            persistent_session=True,
            force_respond=True,
            max_parse_retries=0,
        )
        planner = RealtimeDuplexPlanner(duplex_cfg)
        app_cfg = replace(AppSettings(), model=ModelSettings(provider="duplex"), duplex=duplex_cfg)
        server, srv_task, gport = await _start_gateway_server(
            create_gateway_app(app_cfg, planner=planner)
        )
        rt = VirtualDesktopRuntime()
        try:
            async with websockets.connect(f"ws://127.0.0.1:{gport}/ws/session") as ws:
                assert (await _ws_recv(ws))["type"] == "welcome"

                await _ws_send(ws, {"type": "goal.set", "goal": "Cross-step click", "revision": 1})
                assert (await _ws_recv(ws))["type"] == "goal.ack"
                await _ws_send(ws, _frame_push_msg(rt, 1, trigger="active"))
                assert (await _ws_recv(ws))["type"] == "frame.ack"

                # Step 1: move 420,310 -> ok receipt seeds session.last_pointer_coord = (420, 310).
                await _ws_send(ws, {"type": "turn.request", "revision": 1})
                p1 = await _ws_recv(ws)
                assert p1["type"] == "action.proposal"
                assert p1["action"] == {"action": "move", "x": 420, "y": 310}
                await _ws_send(
                    ws,
                    {
                        "type": "action.receipt",
                        "action_id": p1["action_id"],
                        "ok": True,
                        "blocked": False,
                        "detail": "ok",
                        "action": {"kind": "move", "x": 420, "y": 310},
                    },
                )

                # Step 2: bare `click` resolves cleanly to (420, 310)!
                await _ws_send(ws, {"type": "turn.request", "revision": 1})
                p2 = await _ws_recv(ws)
                assert p2["type"] == "action.proposal"
                assert p2["action"] == {"action": "click", "x": 420, "y": 310}

                # Failed, blocked, denied, or out-of-range receipts MUST NOT overwrite last_pointer_coord.
                for bad_receipt in (
                    {
                        "type": "action.receipt",
                        "action_id": "act-fail",
                        "ok": False,
                        "blocked": False,
                        "detail": "failed",
                        "action": {"kind": "move", "x": 900, "y": 900},
                    },
                    {
                        "type": "action.receipt",
                        "action_id": "act-blocked",
                        "ok": True,
                        "blocked": True,
                        "detail": "blocked:protected_foreground",
                        "action": {"kind": "move", "x": 910, "y": 910},
                    },
                    {
                        "type": "action.receipt",
                        "action_id": "act-denied",
                        "ok": True,
                        "blocked": False,
                        "denied": True,
                        "detail": "user_denied",
                        "action": {"kind": "move", "x": 920, "y": 920},
                    },
                    {
                        "type": "action.receipt",
                        "action_id": "act-oob",
                        "ok": True,
                        "blocked": False,
                        "detail": "ok",
                        "action": {"kind": "move", "x": 1500, "y": 10},
                    },
                ):
                    await _ws_send(ws, bad_receipt)

                # Step 3: bare `click right` still uses (420, 310).
                await _ws_send(ws, {"type": "turn.request", "revision": 1})
                p3 = await _ws_recv(ws)
                assert p3["type"] == "action.proposal"
                assert p3["action"] == {"action": "right_click", "x": 420, "y": 310}

                # Successful drag receipt updates last_pointer_coord to end_target (640, 520).
                await _ws_send(
                    ws,
                    {
                        "type": "action.receipt",
                        "action_id": "act-drag",
                        "ok": True,
                        "blocked": False,
                        "detail": "ok",
                        "action": {
                            "kind": "drag",
                            "x": 420,
                            "y": 310,
                            "end_x": 640,
                            "end_y": 520,
                        },
                    },
                )

                # Step 4: bare `click\nclick` resolves double_click at (640, 520).
                await _ws_send(ws, {"type": "turn.request", "revision": 1})
                p4 = await _ws_recv(ws)
                assert p4["type"] == "action.proposal"
                assert p4["action"] == {"action": "double_click", "x": 640, "y": 520}

                # Step 5: bare `drag\nmove 700,600\nrelease` resolves from (640, 520) -> (700, 600).
                await _ws_send(ws, {"type": "turn.request", "revision": 1})
                p5 = await _ws_recv(ws)
                assert p5["type"] == "action.proposal"
                assert p5["action"] == {
                    "action": "drag",
                    "x": 640,
                    "y": 520,
                    "end_x": 700,
                    "end_y": 600,
                }

                # goal.set resets last_pointer_coord -> bare `click` fails with ProtocolError.
                await _ws_send(ws, {"type": "goal.set", "goal": "Fresh goal", "revision": 2})
                assert (await _ws_recv(ws))["type"] == "goal.ack"
                await _ws_send(ws, _frame_push_msg(rt, 2, trigger="active"))
                assert (await _ws_recv(ws))["type"] == "frame.ack"
                await _ws_send(ws, {"type": "turn.request", "revision": 2})
                err2 = await _ws_recv(ws)
                assert err2["type"] == "error"
                assert "Skydive click requires a preceding move X,Y coordinate" in err2["detail"]

                # Seed pointer again, then verify goal.cancel clears last_pointer_coord too.
                await _ws_send(ws, {"type": "goal.set", "goal": "Cancel reset", "revision": 3})
                assert (await _ws_recv(ws))["type"] == "goal.ack"
                await _ws_send(ws, _frame_push_msg(rt, 3, trigger="active"))
                assert (await _ws_recv(ws))["type"] == "frame.ack"
                await _ws_send(ws, {"type": "turn.request", "revision": 3})
                p6 = await _ws_recv(ws)
                assert p6["action"] == {"action": "move", "x": 300, "y": 400}
                await _ws_send(
                    ws,
                    {
                        "type": "action.receipt",
                        "action_id": p6["action_id"],
                        "ok": True,
                        "blocked": False,
                        "detail": "ok",
                        "action": {"kind": "move", "x": 300, "y": 400},
                    },
                )
                await _ws_send(ws, {"type": "goal.cancel", "revision": 4})
                assert (await _ws_recv(ws))["type"] == "goal.cancelled"

                await _ws_send(ws, {"type": "goal.set", "goal": "Post-cancel", "revision": 5})
                assert (await _ws_recv(ws))["type"] == "goal.ack"
                await _ws_send(ws, _frame_push_msg(rt, 4, trigger="active"))
                assert (await _ws_recv(ws))["type"] == "frame.ack"
                await _ws_send(ws, {"type": "turn.request", "revision": 5})
                err5 = await _ws_recv(ws)
                assert err5["type"] == "error"
                assert "Skydive click requires a preceding move X,Y coordinate" in err5["detail"]
        finally:
            server.should_exit = True
            await srv_task


@pytest.mark.asyncio
async def test_gateway_e2e_r3_p0_1_scroll_and_open_app_pointer_coord_invalidation() -> None:
    """Targeted scroll updates pointer coord; targetless scroll & open_app clear it."""
    scripted_deltas: list[str] = [
        "<|respond|>move 500,500",
        "<|respond|>move 500,250\nscroll -4",
        "<|respond|>click",
        "<|respond|>move 500,500",
        "<|respond|>scroll -4",
        "<|respond|>click",
        "<|respond|>drag\nmove 600,600\nrelease",
        "<|respond|>move 500,500",
        "<|respond|>click",
        "<|respond|>hotkey spotlight\nsleep 300\ntext Calculator\npress enter",
        "<|respond|>click",
    ]

    async def _mock_aura_ws(ws: Any) -> None:
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                delta = scripted_deltas.pop(0)
                await ws.send(
                    json.dumps({"type": "response.output_audio_transcript.delta", "delta": delta})
                )
                await ws.send(
                    json.dumps({"type": "response.done", "response": {"status": "completed"}})
                )

    async with websockets.serve(_mock_aura_ws, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        duplex_cfg = DuplexSettings(
            ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
            model="aura-r3-scroll-mock",
            profile="aura_silent",
            action_format="skydive_17",
            persistent_session=True,
            force_respond=True,
            max_parse_retries=0,
        )
        planner = RealtimeDuplexPlanner(duplex_cfg)
        app_cfg = replace(AppSettings(), model=ModelSettings(provider="duplex"), duplex=duplex_cfg)
        server, srv_task, gport = await _start_gateway_server(
            create_gateway_app(app_cfg, planner=planner)
        )
        rt = VirtualDesktopRuntime()
        try:
            async with websockets.connect(f"ws://127.0.0.1:{gport}/ws/session") as ws:
                assert (await _ws_recv(ws))["type"] == "welcome"
                await _ws_send(
                    ws, {"type": "goal.set", "goal": "Scroll and app switch", "revision": 1}
                )
                assert (await _ws_recv(ws))["type"] == "goal.ack"
                await _ws_send(ws, _frame_push_msg(rt, 1, trigger="active"))
                assert (await _ws_recv(ws))["type"] == "frame.ack"

                # 1) move (500,500) -> targeted scroll at (500,250) -> bare click hits (500,250).
                await _ws_send(ws, {"type": "turn.request", "revision": 1})
                p1 = await _ws_recv(ws)
                assert p1["action"] == {"action": "move", "x": 500, "y": 500}
                await _ws_send(
                    ws,
                    {
                        "type": "action.receipt",
                        "action_id": p1["action_id"],
                        "ok": True,
                        "blocked": False,
                        "detail": "ok",
                        "action": {"kind": "move", "x": 500, "y": 500},
                    },
                )

                await _ws_send(ws, {"type": "turn.request", "revision": 1})
                p2 = await _ws_recv(ws)
                assert p2["action"] == {"action": "scroll", "x": 500, "y": 250, "delta_y": -4}
                await _ws_send(
                    ws,
                    {
                        "type": "action.receipt",
                        "action_id": p2["action_id"],
                        "ok": True,
                        "blocked": False,
                        "detail": "ok",
                        "action": {"kind": "scroll", "x": 500, "y": 250, "delta_y": -4},
                    },
                )

                # Blocked or failed bare scroll must NOT clear the valid (500,250) pointer coord.
                for ignored_scroll in (
                    {
                        "type": "action.receipt",
                        "action_id": "act-scroll-blocked",
                        "ok": True,
                        "blocked": True,
                        "detail": "blocked:protected_foreground",
                        "action": {"kind": "scroll", "delta_y": -4},
                    },
                    {
                        "type": "action.receipt",
                        "action_id": "act-scroll-failed",
                        "ok": False,
                        "blocked": False,
                        "detail": "failed",
                        "action": {"kind": "scroll", "delta_y": -4},
                    },
                ):
                    await _ws_send(ws, ignored_scroll)

                await _ws_send(ws, {"type": "turn.request", "revision": 1})
                p3 = await _ws_recv(ws)
                assert p3["type"] == "action.proposal"
                assert p3["action"] == {"action": "click", "x": 500, "y": 250}

                # 2) move (500,500) -> bare targetless scroll -4 -> clears last_pointer_coord,
                #    so subsequent bare click and bare drag both fail with ProtocolError!
                await _ws_send(ws, {"type": "turn.request", "revision": 1})
                p4 = await _ws_recv(ws)
                assert p4["action"] == {"action": "move", "x": 500, "y": 500}
                await _ws_send(
                    ws,
                    {
                        "type": "action.receipt",
                        "action_id": p4["action_id"],
                        "ok": True,
                        "blocked": False,
                        "detail": "ok",
                        "action": {"kind": "move", "x": 500, "y": 500},
                    },
                )

                await _ws_send(ws, {"type": "turn.request", "revision": 1})
                p5 = await _ws_recv(ws)
                assert p5["action"] == {"action": "scroll", "delta_y": -4}
                await _ws_send(
                    ws,
                    {
                        "type": "action.receipt",
                        "action_id": p5["action_id"],
                        "ok": True,
                        "blocked": False,
                        "detail": "ok",
                        "action": {"kind": "scroll", "delta_y": -4},
                    },
                )

                await _ws_send(ws, {"type": "turn.request", "revision": 1})
                err_click = await _ws_recv(ws)
                assert err_click["type"] == "error"
                assert (
                    "Skydive click requires a preceding move X,Y coordinate" in err_click["detail"]
                )

                await _ws_send(ws, {"type": "turn.request", "revision": 1})
                err_drag = await _ws_recv(ws)
                assert err_drag["type"] == "error"
                assert "Skydive drag requires a preceding move X,Y coordinate" in err_drag["detail"]

                # 3) move (500,500) -> failed open_app keeps coord, succeeded open_app clears it.
                await _ws_send(ws, {"type": "turn.request", "revision": 1})
                p6 = await _ws_recv(ws)
                assert p6["action"] == {"action": "move", "x": 500, "y": 500}
                await _ws_send(
                    ws,
                    {
                        "type": "action.receipt",
                        "action_id": p6["action_id"],
                        "ok": True,
                        "blocked": False,
                        "detail": "ok",
                        "action": {"kind": "move", "x": 500, "y": 500},
                    },
                )
                await _ws_send(
                    ws,
                    {
                        "type": "action.receipt",
                        "action_id": "act-open-failed",
                        "ok": False,
                        "blocked": False,
                        "detail": "app_not_found:try_canonical_name_or_https_url",
                        "action": {"kind": "open_app", "app": "NoSuchApp"},
                    },
                )
                await _ws_send(ws, {"type": "turn.request", "revision": 1})
                p7 = await _ws_recv(ws)
                assert p7["action"] == {"action": "click", "x": 500, "y": 500}

                await _ws_send(ws, {"type": "turn.request", "revision": 1})
                p8 = await _ws_recv(ws)
                assert p8["action"] == {"action": "open_app", "text": "Calculator"}
                await _ws_send(
                    ws,
                    {
                        "type": "action.receipt",
                        "action_id": p8["action_id"],
                        "ok": True,
                        "blocked": False,
                        "detail": "ok",
                        "action": {"kind": "open_app", "app": "Calculator"},
                    },
                )

                await _ws_send(ws, {"type": "turn.request", "revision": 1})
                err_after_open = await _ws_recv(ws)
                assert err_after_open["type"] == "error"
                assert (
                    "Skydive click requires a preceding move X,Y coordinate"
                    in err_after_open["detail"]
                )
        finally:
            server.should_exit = True
            await srv_task


@pytest.mark.asyncio
async def test_gateway_e2e_r3_p1_2_native_audio_steer_evicts_ws_and_preserves_state() -> None:
    """R3-P1-2: native audio steer (auto_plan=False) evicts polluted WS while preserving pointer/history."""
    ws_connections = 0
    disconnects = 0
    per_ws_updates: list[list[dict[str, Any]]] = []

    async def _mock_aura_ws(ws: Any) -> None:
        nonlocal ws_connections, disconnects
        ws_connections += 1
        conn_id = ws_connections
        conn_updates: list[dict[str, Any]] = []
        per_ws_updates.append(conn_updates)
        saw_silent_audio = False
        last_user_text = ""
        try:
            async for raw in ws:
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "session.update":
                    eb = msg["session"].get("extra_body") or {}
                    conn_updates.append(eb)
                    last_user_text = str(eb.get("aura_user_text") or "")
                    await ws.send(
                        json.dumps({"type": "session.updated", "session": msg["session"]})
                    )
                elif mtype == "input_audio_buffer.commit":
                    if msg.get("is_speech") is True:
                        if conn_id == 1:
                            # Reproduce P4A: native audio turn returns transcript + <|silent|>.
                            saw_silent_audio = True
                            await ws.send(
                                json.dumps(
                                    {
                                        "type": "conversation.item.input_audio_transcription.completed",
                                        "transcript": "点一下确定按钮",
                                    }
                                )
                            )
                            await ws.send(json.dumps({"type": "response.listen"}))
                        else:
                            # auto_plan=True turn emits direct Skydive action without needing eviction.
                            await ws.send(
                                json.dumps(
                                    {
                                        "type": "conversation.item.input_audio_transcription.completed",
                                        "transcript": "再点一次确认",
                                    }
                                )
                            )
                            await ws.send(
                                json.dumps(
                                    {
                                        "type": "response.output_audio_transcript.delta",
                                        "delta": "<|respond|>click",
                                    }
                                )
                            )
                            await ws.send(
                                json.dumps(
                                    {"type": "response.done", "response": {"status": "completed"}}
                                )
                            )
                        continue

                    # If a polluted WS is ever reused after silent audio, stay stuck in <|silent|>!
                    if saw_silent_audio:
                        await ws.send(json.dumps({"type": "response.listen"}))
                        continue

                    if conn_id == 1:
                        delta = "<|respond|>move 420,310"
                    else:
                        assert "aura_system_prompt" in conn_updates[0]
                        assert "[Live user steering]: 点一下确定按钮" in last_user_text
                        assert "move 420,310 [ok]" in last_user_text
                        delta = "<|respond|>click"
                    await ws.send(
                        json.dumps(
                            {"type": "response.output_audio_transcript.delta", "delta": delta}
                        )
                    )
                    await ws.send(
                        json.dumps({"type": "response.done", "response": {"status": "completed"}})
                    )
        finally:
            disconnects += 1

    pcm_b64 = base64.b64encode(b"\x02\x03" * 640).decode("ascii")
    async with websockets.serve(_mock_aura_ws, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        duplex_cfg = DuplexSettings(
            ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
            model="aura-r3-p1-mock",
            profile="aura_silent",
            action_format="skydive_17",
            persistent_session=True,
            native_audio_input=True,
            force_respond=True,
            max_parse_retries=0,
        )
        planner = RealtimeDuplexPlanner(duplex_cfg)
        app_cfg = replace(AppSettings(), model=ModelSettings(provider="duplex"), duplex=duplex_cfg)
        server, srv_task, gport = await _start_gateway_server(
            create_gateway_app(app_cfg, planner=planner)
        )
        rt = VirtualDesktopRuntime()
        try:
            async with websockets.connect(f"ws://127.0.0.1:{gport}/ws/session") as ws:
                welcome = await _ws_recv(ws)
                assert welcome["native_audio_stream"] is True

                await _ws_send(
                    ws, {"type": "goal.set", "goal": "Open dialog and wait", "revision": 1}
                )
                assert (await _ws_recv(ws))["type"] == "goal.ack"
                await _ws_send(ws, _frame_push_msg(rt, 1, trigger="active"))
                assert (await _ws_recv(ws))["type"] == "frame.ack"

                # Step 1: opens WS #1, moves pointer to (420, 310), records ok receipt.
                await _ws_send(ws, {"type": "turn.request", "revision": 1})
                p1 = await _ws_recv(ws)
                assert p1["type"] == "action.proposal"
                assert p1["action"] == {"action": "move", "x": 420, "y": 310}
                await _ws_send(
                    ws,
                    {
                        "type": "action.receipt",
                        "action_id": p1["action_id"],
                        "ok": True,
                        "blocked": False,
                        "detail": "ok",
                        "action": {"kind": "move", "x": 420, "y": 310},
                    },
                )
                assert ws_connections == 1

                # Native voice steer with auto_plan=False: audio turn returns <|silent|>,
                # gateway applies steer AND evicts WS #1 before sending transcript.final.
                await _ws_send(
                    ws,
                    {
                        "type": "audio.chunk",
                        "revision": 1,
                        "pcm16_b64": pcm_b64,
                        "sample_rate": 16000,
                        "utterance_id": "utt-p1-2-steer",
                    },
                )
                await _ws_send(
                    ws,
                    {
                        "type": "audio.commit",
                        "revision": 1,
                        "utterance_id": "utt-p1-2-steer",
                        "auto_plan": False,
                    },
                )
                tr = await _ws_recv(ws)
                assert tr["type"] == "transcript.final"
                assert tr["text"] == "点一下确定按钮"
                assert tr["applied_steer"] is True

                for _ in range(40):
                    if disconnects >= 1:
                        break
                    await asyncio.sleep(0.02)
                assert disconnects == 1

                # Immediate follow-up turn.request opens fresh WS #2 (zero silent collapse!),
                # preserves session.history & session.last_pointer_coord -> bare click resolves!
                await _ws_send(ws, {"type": "turn.request", "revision": 1})
                p2 = await _ws_recv(ws)
                assert p2["type"] == "action.proposal"
                assert p2["action"] == {"action": "click", "x": 420, "y": 310}
                assert ws_connections == 2

                # Direct auto_plan=True with actionable result keeps WS #2 alive (no extra eviction).
                await _ws_send(
                    ws,
                    {
                        "type": "audio.chunk",
                        "revision": 1,
                        "pcm16_b64": pcm_b64,
                        "sample_rate": 16000,
                        "utterance_id": "utt-p1-2-autoplan",
                    },
                )
                await _ws_send(
                    ws,
                    {
                        "type": "audio.commit",
                        "revision": 1,
                        "utterance_id": "utt-p1-2-autoplan",
                        "auto_plan": True,
                    },
                )
                tr2 = await _ws_recv(ws)
                assert tr2["type"] == "transcript.final"
                assert tr2["applied_steer"] is True
                p3 = await _ws_recv(ws)
                assert p3["type"] == "action.proposal"
                assert p3["action"] == {"action": "click", "x": 420, "y": 310}
                assert ws_connections == 2
                assert disconnects == 1
        finally:
            server.should_exit = True
            await srv_task
