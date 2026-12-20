"""End-to-end tests for FastAPI gateway HTTP/WS endpoints, audio stream, and MySkyController."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import replace

import numpy as np
import pytest
import uvicorn
from fastapi.testclient import TestClient

from mysky.audio import MockASRBackend
from mysky.client import MySkyController
from mysky.config import AppSettings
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
            "Click CONFIRM and settle", gateway_url=f"ws://127.0.0.1:{port}/ws/session"
        )
        assert summary.completed is True
        assert summary.steps == 3
        assert summary.reason == "duplex_silent_gate"
        assert rt.buttons[0].clicked_count == 1
        # Turn 2 must receive structured action summary from Turn 1 receipt plus platform_os.
        assert observed_contexts[1].platform_os
        assert observed_contexts[1].history[0]["action"]["kind"] == "click"
        assert observed_contexts[1].history[0]["action"]["x"] == 500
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

    cfg = replace(
        AppSettings(),
        safety=replace(
            AppSettings().safety, mode="supervised", require_confirm_for_destructive=True
        ),
    )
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
