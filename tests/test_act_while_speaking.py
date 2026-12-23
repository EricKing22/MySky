"""Comprehensive tests for the experimental `act_while_speaking` feature across all layers."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import pathlib
from dataclasses import replace
from typing import Any
from unittest.mock import patch

import httpx
import numpy as np
import pytest
import uvicorn
import websockets
from fastapi.testclient import TestClient

from mysky.audio import MockASRBackend
from mysky.client import MySkyController
from mysky.config import (
    AppSettings,
    AudioSettings,
    DuplexSettings,
    GatewaySettings,
    ModelSettings,
    SafetySettings,
)
from mysky.duplex import RealtimeDuplexPlanner
from mysky.gateway import SPECULATIVE_PARTIAL_ALLOWED_KINDS, create_gateway_app
from mysky.protocol import ActionKind, DesktopAction, ExecutionReceipt, NormCoord
from mysky.providers import OpenAICompatPlanner, PlannerResult, TurnContext, VisionPlanner
from mysky.runtime import VirtualDesktopRuntime
from mysky.skydive_dsl import SKYDIVE_17_SYSTEM_PROMPT, build_skydive_user_prompt
from mysky.ui_server import UI_TOKEN_HEADER, UiSettings, create_ui_app

_EXPECTED_SKYDIVE_PROMPT_SHA256 = "5cb831af891f958d93f93a2361650c17a0df5cb36349d640f0488e7b026dee37"


async def _start_uvicorn(app: Any) -> tuple[uvicorn.Server, asyncio.Task[None], int]:
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    return server, task, port


async def _stop_uvicorn(server: uvicorn.Server, task: asyncio.Task[None]) -> None:
    server.should_exit = True
    await task


class _CallbackPlanner(VisionPlanner):
    """Flexible test planner delegating each `plan(ctx)` call to an async callback."""

    model_name = "test-act-while-speaking"

    def __init__(self, fn: Any) -> None:
        self._fn = fn
        self.contexts: list[TurnContext] = []

    async def plan(self, ctx: TurnContext) -> PlannerResult:
        self.contexts.append(ctx)
        action = await self._fn(ctx)
        return PlannerResult(action=action, latency_ms=5.0, model=self.model_name)


class _StaticScreenRuntime(VirtualDesktopRuntime):
    """Virtual runtime whose rendered frame stays visually unchanged after clicks."""

    def capture_image(self) -> Any:
        saved = [btn.clicked_count for btn in self.buttons]
        try:
            for btn in self.buttons:
                btn.clicked_count = 0
            return super().capture_image()
        finally:
            for btn, count in zip(self.buttons, saved, strict=True):
                btn.clicked_count = count


class _ConfirmTrackingRuntime(VirtualDesktopRuntime):
    """Virtual runtime whose screen visually changes on CONFIRM click."""

    def execute_action(self, action: DesktopAction) -> ExecutionReceipt:
        rec = super().execute_action(action)
        if action.kind is ActionKind.CLICK and rec.ok and self.buttons[0].clicked_count > 0:
            self.window_title = f"Confirmed #{self.buttons[0].clicked_count}"
            self.alert_banner = f"Clicked {self.buttons[0].clicked_count}"
        return rec


def test_skydive_system_prompt_sha256_locked_and_streaming_partial_prompt() -> None:
    digest = hashlib.sha256(SKYDIVE_17_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
    assert digest == _EXPECTED_SKYDIVE_PROMPT_SHA256

    prompt = build_skydive_user_prompt(
        goal="帮我打开右上角设置",
        step=1,
        window_title="Browser",
        platform_os="macos",
        history=[{"step": 1, "action": "click", "x": 500, "y": 500, "ok": True}],
        streaming_partial=True,
        has_progress=False,
    )
    assert "Goal: 帮我打开右上角设置" in prompt
    assert "Target OS: macOS (use `cmd`, never `ctrl`, for shortcuts)" in prompt
    assert "Recent commands:" in prompt
    assert "[Live streaming speech — user is STILL speaking]: 帮我打开右上角设置" in prompt
    assert "emit `sleep 500` to wait and keep listening" in prompt
    assert "Respond with Skydive-17 command line(s) only." in prompt
    # Must NEVER inject non-partial progress warnings or suppress-silent rules.
    assert "Action required:" not in prompt
    assert "Do NOT output <|silent|>" not in prompt
    assert "Previous action produced no visible screen change" not in prompt

    # OpenAI-compatible HTTP VLM fallback mirrors the streaming-partial framing and history cap.
    rt = VirtualDesktopRuntime()
    frame = rt.capture_frame(1)
    oai = OpenAICompatPlanner(
        ModelSettings(provider="openai_compat", base_url="http://127.0.0.1:8000/v1")
    )
    hist = tuple({"step": i, "action": "click", "ok": True} for i in range(1, 8))
    body = oai.build_request_body(
        TurnContext(
            session_id="s-oai",
            revision=1,
            step=1,
            goal="点一下设置按钮",
            frame=frame,
            history=hist,
            streaming_partial=True,
        )
    )
    user_text = body["messages"][1]["content"][0]["text"]
    assert "[Live streaming speech — user is STILL speaking]: 点一下设置按钮" in user_text
    assert '"reason":"incomplete_speech"' in user_text
    assert '"step": 4' in user_text
    assert '"step": 3' not in user_text


@pytest.mark.asyncio
async def test_duplex_adapter_streaming_partial_ephemeral_and_cancellation() -> None:
    ws_connections = 0
    ws_closed_events: list[asyncio.Event] = []
    captured_extra_bodies: list[dict[str, Any]] = []
    captured_appends: list[dict[str, Any]] = []
    partial_in_flight = asyncio.Event()

    async def handler(ws: Any) -> None:
        nonlocal ws_connections
        ws_connections += 1
        closed_ev = asyncio.Event()
        ws_closed_events.append(closed_ev)
        last_user_text = ""
        last_was_speech = False
        try:
            async for raw in ws:
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "session.update":
                    eb = msg["session"].get("extra_body", {})
                    captured_extra_bodies.append(eb)
                    last_user_text = str(eb.get("aura_user_text", ""))
                    await ws.send(
                        json.dumps({"type": "session.updated", "session": msg["session"]})
                    )
                elif mtype == "input_audio_buffer.append":
                    captured_appends.append(msg)
                    last_was_speech = bool(msg.get("is_speech"))
                elif mtype == "input_audio_buffer.commit":
                    if "SLOW_CANCEL_PARTIAL" in last_user_text:
                        partial_in_flight.set()
                        await ws.wait_closed()
                        return
                    if "JSON_WAIT_PARTIAL" in last_user_text:
                        delta = '{"action":"wait","duration_ms":500,"reason":"incomplete_speech"}'
                    elif "INCOMPLETE_PARTIAL" in last_user_text:
                        delta = "sleep 500"
                    else:
                        delta = "move 500,500\nclick"
                    if last_was_speech:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "conversation.item.input_audio_transcription.completed",
                                    "transcript": "Click CONFIRM",
                                }
                            )
                        )
                    await ws.send(json.dumps({"type": "response.text.delta", "delta": delta}))
                    await ws.send(
                        json.dumps({"type": "response.done", "response": {"status": "completed"}})
                    )
        finally:
            closed_ev.set()

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        cfg = DuplexSettings(
            ws_url=f"ws://127.0.0.1:{port}/v1/realtime?duplex=1",
            model="test-aura-partial",
            profile="aura_silent",
            action_format="skydive_17",
            max_parse_retries=0,
        )
        planner = RealtimeDuplexPlanner(cfg)
        rt = VirtualDesktopRuntime()
        frame = rt.capture_frame(1)
        try:
            # 1. Persistent main turn establishes WS #1 and caches utterance_id="utt-main".
            res_main = await planner.plan(
                TurnContext(
                    session_id="sess-p",
                    revision=1,
                    step=1,
                    goal="Click CONFIRM",
                    frame=frame,
                    utterance_id="utt-main",
                    audio_pcm16=b"\x01\x02" * 400,
                )
            )
            assert res_main.action.kind is ActionKind.CLICK
            assert ws_connections == 1
            assert "sess-p" in planner._sessions
            assert planner.utterance_cache.get("sess-p", 1, "utt-main") == "Click CONFIRM"
            main_session_obj = planner._sessions["sess-p"]

            # 2. Streaming partial turn MUST use a fresh ephemeral WS (WS #2),
            #    force_respond=False, upload_audio=False, and NOT pollute persistent session/cache.
            res_wait = await planner.plan(
                TurnContext(
                    session_id="sess-p",
                    revision=1,
                    step=1,
                    goal="INCOMPLETE_PARTIAL",
                    frame=frame,
                    utterance_id="utt-main",
                    streaming_partial=True,
                )
            )
            assert res_wait.action.kind is ActionKind.WAIT
            assert ws_connections == 2
            assert planner._sessions["sess-p"] is main_session_obj
            assert planner.utterance_cache.get("sess-p", 1, "utt-main") == "Click CONFIRM"
            assert captured_extra_bodies[-1]["aura_force_respond"] is False
            partial_prompt = captured_extra_bodies[-1]["aura_user_text"]
            assert "[Live streaming speech — user is STILL speaking]" in partial_prompt
            assert captured_appends[-1]["is_speech"] is False
            await asyncio.wait_for(ws_closed_events[1].wait(), timeout=2.0)

            # 3. Actionable streaming partial decodes direct click on ephemeral WS #3.
            res_click = await planner.plan(
                TurnContext(
                    session_id="sess-p",
                    revision=1,
                    step=1,
                    goal="点击确认按钮",
                    frame=frame,
                    utterance_id="utt-2",
                    streaming_partial=True,
                )
            )
            assert res_click.action.kind is ActionKind.CLICK
            assert res_click.action.target == NormCoord(500, 500)
            assert ws_connections == 3
            assert planner.utterance_cache.get("sess-p", 1, "utt-2") is None

            # 4. Cancelling an in-flight streaming partial cleanly closes its ephemeral WS
            #    without breaking the pooled persistent session.
            slow_task = asyncio.create_task(
                planner.plan(
                    TurnContext(
                        session_id="sess-p",
                        revision=1,
                        step=1,
                        goal="SLOW_CANCEL_PARTIAL",
                        frame=frame,
                        streaming_partial=True,
                    )
                )
            )
            await asyncio.wait_for(partial_in_flight.wait(), timeout=2.0)
            slow_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await slow_task
            await asyncio.wait_for(ws_closed_events[3].wait(), timeout=2.0)
            assert planner._sessions["sess-p"] is main_session_obj

            # 5. JSON action format also emits incomplete_speech instruction cleanly.
            json_planner = RealtimeDuplexPlanner(replace(cfg, action_format="json"))
            try:
                res_json = await json_planner.plan(
                    TurnContext(
                        session_id="sess-json",
                        revision=1,
                        step=1,
                        goal="JSON_WAIT_PARTIAL",
                        frame=frame,
                        streaming_partial=True,
                    )
                )
                assert res_json.action.kind is ActionKind.WAIT
                assert res_json.action.reason == "incomplete_speech"
                assert '"reason":"incomplete_speech"' in captured_extra_bodies[-1]["aura_user_text"]
            finally:
                await json_planner.close()
        finally:
            await planner.close()


def test_gateway_partial_steer_protocol_safety_history_and_streaming_init() -> None:
    next_action: list[DesktopAction] = []
    seen_contexts: list[TurnContext] = []

    async def _plan(ctx: TurnContext) -> DesktopAction:
        seen_contexts.append(ctx)
        assert next_action, f"No scripted action left for goal={ctx.goal!r}"
        return next_action.pop(0)

    cfg = AppSettings(safety=SafetySettings(mode="autonomous", max_steps=10))
    app = create_gateway_app(cfg, planner=_CallbackPlanner(_plan))
    rt = VirtualDesktopRuntime()
    frame = rt.capture_frame(1)
    img_b64 = base64.b64encode(frame.jpeg_bytes).decode("ascii")

    with TestClient(app) as client:
        health = client.get("/healthz").json()
        assert health["act_while_speaking"] is True

        with client.websocket_connect("/ws/session") as ws:
            welcome = ws.receive_json()
            assert welcome["type"] == "welcome"
            assert welcome["act_while_speaking"] is True

            # Start idle streaming_init session with empty goal.
            ws.send_json({"type": "goal.set", "goal": "", "revision": 1, "streaming_start": True})
            goal_ack = ws.receive_json()
            assert goal_ack["type"] == "goal.ack"
            assert goal_ack["revision"] == 1
            assert goal_ack["goal"] == ""

            ws.send_json(
                {
                    "type": "frame.push",
                    "revision": 1,
                    "frame_seq": 1,
                    "width": frame.width,
                    "height": frame.height,
                    "image_b64": img_b64,
                    "digest": frame.digest,
                    "window_title": frame.window_title,
                    "trigger": "active",
                }
            )
            assert ws.receive_json()["type"] == "frame.ack"

            # Validation errors & stale revision rejection.
            ws.send_json(
                {
                    "type": "goal.partial_steer",
                    "revision": 0,
                    "seq": 1,
                    "utterance_id": "u1",
                    "text": "点设置",
                }
            )
            stale = ws.receive_json()
            assert stale["type"] == "partial.ignored"
            assert stale["reason"] == "stale_revision"

            ws.send_json(
                {
                    "type": "goal.partial_steer",
                    "revision": 1,
                    "seq": 0,
                    "utterance_id": "u1",
                    "text": "点设置",
                }
            )
            assert ws.receive_json()["type"] == "error"

            ws.send_json(
                {
                    "type": "goal.partial_steer",
                    "revision": 1,
                    "seq": 1,
                    "utterance_id": "u1",
                    "text": "点设置",
                    "frame_seq": 999,
                }
            )
            mismatch = ws.receive_json()
            assert mismatch["type"] == "error"
            assert "frame_seq mismatch" in mismatch["detail"]

            # WAIT / NOOP / DONE / ASK all return partial.hold(reason="incomplete_speech").
            for hold_action in (
                DesktopAction(kind=ActionKind.WAIT, duration_ms=500),
                DesktopAction(kind=ActionKind.NOOP, reason="duplex_silent_gate"),
                DesktopAction(kind=ActionKind.DONE, reason="done"),
                DesktopAction(kind=ActionKind.ASK, reason="clarify"),
            ):
                next_action.append(hold_action)
                ws.send_json(
                    {
                        "type": "goal.partial_steer",
                        "revision": 1,
                        "seq": 2,
                        "utterance_id": "u1",
                        "text": "打开那个...",
                        "frame_seq": 1,
                    }
                )
                msg = ws.receive_json()
                assert msg["type"] == "partial.hold"
                assert msg["reason"] == "incomplete_speech"
                assert msg["utterance_id"] == "u1"

            # Disallowed action kinds and destructive clicks return partial.hold("unsafe_action").
            for unsafe_action in (
                DesktopAction(kind=ActionKind.TYPE_TEXT, text="hello"),
                DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "w")),
                DesktopAction(kind=ActionKind.OPEN_APP, text="Terminal"),
                DesktopAction(
                    kind=ActionKind.DRAG,
                    target=NormCoord(100, 100),
                    end_target=NormCoord(300, 300),
                ),
                DesktopAction(
                    kind=ActionKind.CLICK,
                    target=NormCoord(500, 500),
                    risk="destructive",
                ),
            ):
                assert (
                    unsafe_action.kind not in SPECULATIVE_PARTIAL_ALLOWED_KINDS
                    or unsafe_action.risk == "destructive"
                )
                next_action.append(unsafe_action)
                ws.send_json(
                    {
                        "type": "goal.partial_steer",
                        "revision": 1,
                        "seq": 3,
                        "utterance_id": "u1",
                        "text": "删除全部文件",
                        "frame_seq": 1,
                    }
                )
                msg = ws.receive_json()
                assert msg["type"] == "partial.hold"
                assert msg["reason"] == "unsafe_action"

            # Safe reversible click returns speculative action.proposal.
            next_action.append(
                DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM")
            )
            ws.send_json(
                {
                    "type": "goal.partial_steer",
                    "revision": 1,
                    "seq": 4,
                    "utterance_id": "u1",
                    "text": "先点确认按钮然后",
                    "frame_seq": 1,
                }
            )
            prop = ws.receive_json()
            assert prop["type"] == "action.proposal"
            assert prop["speculative"] is True
            assert prop["partial_seq"] == 4
            assert prop["utterance_id"] == "u1"
            assert prop["action"]["action"] == "click"
            assert seen_contexts[-1].streaming_partial is True
            assert seen_contexts[-1].history == ()

            # Sending receipt records speculative action into both partial_utterance_history
            # and session.history.
            ws.send_json(
                {
                    "type": "action.receipt",
                    "revision": 1,
                    "action_id": prop["action_id"],
                    "ok": True,
                    "speculative": True,
                    "utterance_id": "u1",
                    "action": {"kind": "click", "x": 500, "y": 500},
                    "detail": "clicked CONFIRM",
                }
            )

            # Next partial in SAME utterance sees the speculative receipt in ctx.history.
            next_action.append(DesktopAction(kind=ActionKind.WAIT, duration_ms=500))
            ws.send_json(
                {
                    "type": "goal.partial_steer",
                    "revision": 1,
                    "seq": 5,
                    "utterance_id": "u1",
                    "text": "先点确认按钮然后看看",
                    "frame_seq": 1,
                }
            )
            assert ws.receive_json()["type"] == "partial.hold"
            assert len(seen_contexts[-1].history) == 1
            assert seen_contexts[-1].history[0]["action"]["kind"] == "click"

            # Switching utterance_id resets partial_utterance_history cleanly.
            next_action.append(DesktopAction(kind=ActionKind.WAIT, duration_ms=500))
            ws.send_json(
                {
                    "type": "goal.partial_steer",
                    "revision": 1,
                    "seq": 6,
                    "utterance_id": "u2",
                    "text": "另一句话先等等",
                    "frame_seq": 1,
                }
            )
            assert ws.receive_json()["type"] == "partial.hold"
            assert seen_contexts[-1].history == ()

            # Final `goal.steer` on `streaming_init` adopts steer_text cleanly as `session.goal`
            # (no " | " prefix, empty steering_text) while PRESERVING speculative session.history!
            ws.send_json(
                {
                    "type": "goal.steer",
                    "revision": 1,
                    "text": "先点确认按钮然后完成",
                }
            )
            steer_ack = ws.receive_json()
            assert steer_ack["type"] == "goal.steered"
            assert steer_ack["text"] == "先点确认按钮然后完成"

            next_action.append(DesktopAction(kind=ActionKind.DONE, reason="skydive_stop"))
            ws.send_json({"type": "turn.request", "revision": 1, "frame_seq": 1})
            final_prop = ws.receive_json()
            assert final_prop["type"] == "action.proposal"
            assert final_prop.get("speculative") is None
            assert final_prop["action"]["action"] == "done"
            assert seen_contexts[-1].streaming_partial is False
            assert seen_contexts[-1].goal == "先点确认按钮然后完成"
            assert seen_contexts[-1].steering_text == ""
            assert len(seen_contexts[-1].history) == 1
            assert seen_contexts[-1].history[0]["action"]["kind"] == "click"


@pytest.mark.asyncio
async def test_gateway_partial_task_cancelled_by_state_transitions() -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def _slow_plan(ctx: TurnContext) -> DesktopAction:
        if ctx.streaming_partial:
            started.set()
            try:
                await asyncio.sleep(10.0)
            except asyncio.CancelledError:
                cancelled.set()
                raise
        return DesktopAction(kind=ActionKind.DONE, reason="done")

    cfg = AppSettings(safety=SafetySettings(mode="autonomous"))
    app = create_gateway_app(cfg, planner=_CallbackPlanner(_slow_plan))
    server, srv_task, port = await _start_uvicorn(app)
    rt = VirtualDesktopRuntime()
    frame = rt.capture_frame(1)
    img_b64 = base64.b64encode(frame.jpeg_bytes).decode("ascii")

    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}/ws/session") as ws:
            _ = json.loads(await ws.recv())  # welcome
            await ws.send(json.dumps({"type": "goal.set", "goal": "Initial", "revision": 1}))
            _ = json.loads(await ws.recv())  # goal.ack
            await ws.send(
                json.dumps(
                    {
                        "type": "frame.push",
                        "revision": 1,
                        "frame_seq": 1,
                        "width": frame.width,
                        "height": frame.height,
                        "image_b64": img_b64,
                        "digest": frame.digest,
                        "trigger": "active",
                    }
                )
            )
            _ = json.loads(await ws.recv())  # frame.ack
            await ws.send(json.dumps({"type": "goal.barge_in", "revision": 1}))
            _ = json.loads(await ws.recv())  # goal.barge_in.ack

            for seq_idx, (transition_msg, expected_reply) in enumerate(
                (
                    ({"type": "goal.steer", "revision": 1, "text": "Steered"}, "goal.steered"),
                    ({"type": "goal.barge_in", "revision": 1}, "goal.barge_in.ack"),
                    ({"type": "goal.resume", "revision": 1}, "goal.resumed"),
                    ({"type": "turn.request", "revision": 1, "frame_seq": 1}, "action.proposal"),
                    ({"type": "goal.cancel", "revision": 1}, "goal.cancelled"),
                ),
                start=1,
            ):
                started.clear()
                cancelled.clear()
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.partial_steer",
                            "revision": 1,
                            "seq": seq_idx,
                            "utterance_id": "u-cancel",
                            "text": "慢慢说话中",
                            "frame_seq": 1,
                        }
                    )
                )
                await asyncio.wait_for(started.wait(), timeout=2.0)
                await ws.send(json.dumps(transition_msg))
                reply = json.loads(await ws.recv())
                assert reply["type"] == expected_reply
                await asyncio.wait_for(cancelled.wait(), timeout=2.0)
    finally:
        await _stop_uvicorn(server, srv_task)


@pytest.mark.asyncio
async def test_controller_mid_task_act_while_speaking_and_anti_double_click() -> None:
    before_tasks = set(asyncio.all_tasks())
    first_turn_seen = asyncio.Event()
    partial_hold_done = asyncio.Event()
    speculative_click_seen = asyncio.Event()
    traces: list[dict[str, Any]] = []
    seen_contexts: list[TurnContext] = []

    async def _plan(ctx: TurnContext) -> DesktopAction:
        seen_contexts.append(ctx)
        if ctx.streaming_partial:
            if "等一下" in ctx.goal:
                return DesktopAction(kind=ActionKind.WAIT, duration_ms=500)
            return DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM")
        if not first_turn_seen.is_set():
            first_turn_seen.set()
            return DesktopAction(kind=ActionKind.WAIT, duration_ms=400)
        # After final steer, history already includes the speculative CONFIRM click!
        if any(
            isinstance(item.get("action"), dict) and item["action"].get("kind") == "click"
            for item in ctx.history
        ):
            return DesktopAction(kind=ActionKind.DONE, reason="speculative_already_clicked")
        return DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM")

    def _on_trace(ev: dict[str, Any]) -> None:
        traces.append(ev)
        if ev.get("kind") == "step.partial_hold" and ev.get("reason") == "incomplete_speech":
            partial_hold_done.set()
        if ev.get("kind") == "step.result" and ev.get("speculative") is True:
            speculative_click_seen.set()

    cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="autonomous", max_steps=8),
    )
    app = create_gateway_app(cfg, planner=_CallbackPlanner(_plan))
    server, srv_task, port = await _start_uvicorn(app)
    # Static rendered frame keeps digest identical on click to exercise anti-double-click guard.
    rt = _StaticScreenRuntime()
    ctrl = MySkyController(rt, cfg, on_trace=_on_trace)

    try:
        run_task = asyncio.create_task(
            ctrl.run_goal("Start task", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        )
        await asyncio.wait_for(first_turn_seen.wait(), timeout=2.0)
        assert ctrl.barge_in() is True
        assert ctrl.hold_barge_in() is True

        # 1. Incomplete partial holds silently without dispatching.
        assert ctrl.partial_steer("等一下我看看", utterance_id="utt-mid") is True
        await asyncio.wait_for(partial_hold_done.wait(), timeout=2.0)
        assert rt.buttons[0].clicked_count == 0

        # 2. Actionable partial dispatches CONFIRM click speculatively while paused!
        assert ctrl.partial_steer("点一下确认按钮", utterance_id="utt-mid") is True
        await asyncio.wait_for(speculative_click_seen.wait(), timeout=2.0)
        assert rt.buttons[0].clicked_count == 1

        # 3. Same utterance with unchanged frame digest is blocked by anti-double-click guard.
        dup_event = asyncio.Event()
        orig_on_trace = ctrl._on_trace

        def _watch_dup(ev: dict[str, Any]) -> None:
            if orig_on_trace is not None:
                orig_on_trace(ev)
            if (
                ev.get("kind") == "step.partial_hold"
                and ev.get("reason") == "duplicate_frame_digest"
            ):
                dup_event.set()

        ctrl._on_trace = _watch_dup
        assert ctrl.partial_steer("点一下确认按钮然后结束", utterance_id="utt-mid") is True
        await asyncio.wait_for(dup_event.wait(), timeout=2.0)
        assert rt.buttons[0].clicked_count == 1

        # 4. Final steer completes cleanly without clicking a second time.
        assert ctrl.steer_goal("点一下确认按钮然后结束") is True
        summary = await asyncio.wait_for(run_task, timeout=4.0)
    finally:
        await _stop_uvicorn(server, srv_task)

    assert summary.completed is True
    assert summary.reason == "speculative_already_clicked"
    assert rt.buttons[0].clicked_count == 1
    assert any(ev.get("kind") == "step.proposal" and ev.get("speculative") is True for ev in traces)
    assert any(
        ev.get("kind") == "step.result"
        and ev.get("speculative") is True
        and ev.get("utterance_id") == "utt-mid"
        for ev in traces
    )
    assert asyncio.all_tasks() - before_tasks == set()


@pytest.mark.asyncio
async def test_controller_idle_streaming_start_adopt_and_discard() -> None:
    before_tasks = set(asyncio.all_tasks())
    speculative_done = asyncio.Event()
    final_contexts: list[TurnContext] = []

    async def _plan(ctx: TurnContext) -> DesktopAction:
        if ctx.streaming_partial:
            return DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM")
        final_contexts.append(ctx)
        return DesktopAction(kind=ActionKind.DONE, reason="idle_adopted_done")

    cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="autonomous", max_steps=8),
    )
    app = create_gateway_app(cfg, planner=_CallbackPlanner(_plan))
    server, srv_task, port = await _start_uvicorn(app)

    try:
        # Subcase A: idle start -> speculative click -> final steer adopts goal cleanly.
        rt_a = _ConfirmTrackingRuntime()

        def _on_trace_a(ev: dict[str, Any]) -> None:
            if ev.get("kind") == "step.result" and ev.get("speculative") is True:
                speculative_done.set()

        ctrl_a = MySkyController(rt_a, cfg, on_trace=_on_trace_a)
        ctrl_a.arm_streaming_start()
        # Partial buffered BEFORE run_goal creates its live token is never dropped!
        assert ctrl_a.partial_steer("点击确认按钮", utterance_id="utt-idle-1") is True
        task_a = asyncio.create_task(
            ctrl_a.run_goal(
                "",
                gateway_url=f"ws://127.0.0.1:{port}/ws/session",
                start_in_barge_in=True,
            )
        )
        await asyncio.wait_for(speculative_done.wait(), timeout=2.0)
        assert rt_a.buttons[0].clicked_count == 1
        assert ctrl_a.steer_goal("点击确认按钮然后完成") is True
        summary_a = await asyncio.wait_for(task_a, timeout=4.0)
        assert summary_a.completed is True
        assert summary_a.reason == "idle_adopted_done"
        assert summary_a.goal == "点击确认按钮然后完成"
        assert summary_a.steps == 2
        assert final_contexts[-1].goal == "点击确认按钮然后完成"
        assert " | " not in final_contexts[-1].goal
        assert len(final_contexts[-1].history) == 1

        # Subcase B: idle start -> discarded via resume_after_barge_in() before any final steer.
        rt_b = VirtualDesktopRuntime()
        caps_ready = asyncio.Event()
        ctrl_b = MySkyController(
            rt_b,
            cfg,
            on_capabilities_change=lambda _c: caps_ready.set(),
        )
        ctrl_b.arm_streaming_start()
        task_b = asyncio.create_task(
            ctrl_b.run_goal(
                "",
                gateway_url=f"ws://127.0.0.1:{port}/ws/session",
                start_in_barge_in=True,
            )
        )
        await asyncio.wait_for(caps_ready.wait(), timeout=2.0)
        assert ctrl_b.resume_after_barge_in() is True
        summary_b = await asyncio.wait_for(task_b, timeout=3.0)
        assert summary_b.completed is False
        assert summary_b.reason == "streaming_utterance_discarded"
        assert summary_b.goal == ""
    finally:
        await _stop_uvicorn(server, srv_task)

    assert asyncio.all_tasks() - before_tasks == set()


@pytest.mark.asyncio
async def test_controller_speculative_defense_in_depth_safety_and_preemption() -> None:
    before_tasks = set(asyncio.all_tasks())
    rogue_proposals: list[dict[str, Any]] = [
        {"action": "type_text", "text": "rm -rf /", "risk": "safe"},
        {"action": "click", "x": 500, "y": 500, "label": "DELETE", "risk": "destructive"},
        {"action": "click", "x": 500, "y": 500, "label": "CONFIRM", "risk": "safe"},
    ]
    partial_in_flight = asyncio.Event()
    slow_mode = False

    async def rogue_gw(ws: Any) -> None:
        sid = "rogue-1"
        last_frame_seq = 0
        await ws.send(
            json.dumps(
                {
                    "type": "welcome",
                    "session_id": sid,
                    "live_steering": True,
                    "act_while_speaking": True,
                }
            )
        )
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            rev = msg.get("revision", 1)
            if mtype == "goal.set":
                await ws.send(json.dumps({"type": "goal.ack", "session_id": sid, "revision": rev}))
            elif mtype == "frame.push":
                last_frame_seq = int(msg["frame_seq"])
                await ws.send(
                    json.dumps({"type": "frame.ack", "revision": rev, "frame_seq": last_frame_seq})
                )
            elif mtype == "goal.partial_steer":
                if slow_mode:
                    partial_in_flight.set()
                    continue
                act = rogue_proposals.pop(0)
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": sid,
                            "revision": rev,
                            "frame_seq": last_frame_seq,
                            "step": 1,
                            "action_id": f"rogue-{msg['seq']}",
                            "action": act,
                            "speculative": True,
                            "partial_seq": msg["seq"],
                            "utterance_id": msg["utterance_id"],
                        }
                    )
                )
            elif mtype == "goal.steer":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.steered",
                            "session_id": sid,
                            "revision": rev,
                            "text": msg["text"],
                        }
                    )
                )
            elif mtype == "turn.request":
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": sid,
                            "revision": rev,
                            "frame_seq": last_frame_seq,
                            "step": 1,
                            "action_id": "final-done",
                            "action": {"action": "done", "reason": "after_safety_hold"},
                        }
                    )
                )

    async with websockets.serve(rogue_gw, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]

        # Subcase A: guide mode requires confirm -> ALL 3 rogue proposals held silently without
        # calling confirm_callback or dispatching!
        confirm_calls: list[str] = []
        held_reasons: list[str] = []
        held_ev = asyncio.Event()

        def _on_trace(ev: dict[str, Any]) -> None:
            if ev.get("kind") == "step.partial_hold":
                held_reasons.append(str(ev.get("reason") or ""))
                held_ev.set()

        cfg_guide = AppSettings(
            gateway=GatewaySettings(max_fps=15.0),
            safety=SafetySettings(mode="guide", max_steps=6),
        )
        rt = VirtualDesktopRuntime()
        ctrl = MySkyController(
            rt,
            cfg_guide,
            confirm_callback=lambda a, r: confirm_calls.append(r) or True,
            on_trace=_on_trace,
        )
        ctrl.arm_streaming_start()
        run_task = asyncio.create_task(
            ctrl.run_goal(
                "",
                gateway_url=f"ws://127.0.0.1:{port}/ws/session",
                start_in_barge_in=True,
            )
        )
        for idx in range(3):
            held_ev.clear()
            assert ctrl.partial_steer(f"测试高危动作第{idx + 1}次", utterance_id=f"u-safe-{idx}")
            await asyncio.wait_for(held_ev.wait(), timeout=2.0)

        assert held_reasons == ["safety_held", "safety_held", "safety_held"]
        assert confirm_calls == []
        assert rt.buttons[0].clicked_count == 0
        assert rt.typed_text == ""

        assert ctrl.steer_goal("正常结束") is True
        summary = await asyncio.wait_for(run_task, timeout=3.0)
        assert summary.completed is True
        assert summary.reason == "after_safety_hold"

        # Subcase B: slow in-flight partial is preempted immediately by final steer AND by cancel.
        slow_mode = True
        cfg_auto = AppSettings(
            gateway=GatewaySettings(max_fps=15.0),
            safety=SafetySettings(mode="autonomous", max_steps=6),
        )
        ctrl2 = MySkyController(VirtualDesktopRuntime(), cfg_auto)
        ctrl2.arm_streaming_start()
        ctrl2.partial_steer("慢速抢跑测试", utterance_id="u-slow")
        task2 = asyncio.create_task(
            ctrl2.run_goal(
                "",
                gateway_url=f"ws://127.0.0.1:{port}/ws/session",
                start_in_barge_in=True,
            )
        )
        await asyncio.wait_for(partial_in_flight.wait(), timeout=2.0)
        assert ctrl2.steer_goal("最终指令立刻抢占") is True
        summary2 = await asyncio.wait_for(task2, timeout=2.0)
        assert summary2.completed is True

        partial_in_flight.clear()
        ctrl3 = MySkyController(VirtualDesktopRuntime(), cfg_auto)
        ctrl3.arm_streaming_start()
        ctrl3.partial_steer("慢速取消测试", utterance_id="u-slow-cancel")
        task3 = asyncio.create_task(
            ctrl3.run_goal(
                "",
                gateway_url=f"ws://127.0.0.1:{port}/ws/session",
                start_in_barge_in=True,
            )
        )
        await asyncio.wait_for(partial_in_flight.wait(), timeout=2.0)
        ctrl3.cancel()
        summary3 = await asyncio.wait_for(task3, timeout=2.0)
        assert summary3.completed is False
        assert summary3.reason == "cancelled"

    assert asyncio.all_tasks() - before_tasks == set()


@pytest.mark.asyncio
async def test_controller_legacy_gateway_fallback() -> None:
    before_tasks = set(asyncio.all_tasks())
    received_types: list[str] = []
    goal_set_goals: list[str] = []

    async def legacy_gw(ws: Any) -> None:
        sid = "legacy-aws"
        last_frame_seq = 0
        # Legacy welcome omits `act_while_speaking`.
        await ws.send(json.dumps({"type": "welcome", "session_id": sid}))
        async for raw in ws:
            msg = json.loads(raw)
            mtype = str(msg.get("type") or "")
            received_types.append(mtype)
            rev = msg.get("revision", 1)
            if mtype == "goal.set":
                goal_set_goals.append(str(msg.get("goal") or ""))
                await ws.send(json.dumps({"type": "goal.ack", "session_id": sid, "revision": rev}))
            elif mtype == "frame.push":
                last_frame_seq = int(msg["frame_seq"])
                await ws.send(
                    json.dumps({"type": "frame.ack", "revision": rev, "frame_seq": last_frame_seq})
                )
            elif mtype == "turn.request":
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": sid,
                            "revision": rev,
                            "frame_seq": last_frame_seq,
                            "step": 1,
                            "action_id": "legacy-done",
                            "action": {"action": "done", "reason": "legacy_ok"},
                        }
                    )
                )

    async with websockets.serve(legacy_gw, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        caps_ready = asyncio.Event()
        cfg = AppSettings(
            gateway=GatewaySettings(max_fps=15.0),
            safety=SafetySettings(mode="autonomous", max_steps=6),
        )
        ctrl = MySkyController(
            VirtualDesktopRuntime(),
            cfg,
            on_capabilities_change=lambda _c: caps_ready.set(),
        )
        ctrl.arm_streaming_start()
        ctrl.partial_steer("旧网关不应收到抢跑", utterance_id="u-legacy")
        task = asyncio.create_task(
            ctrl.run_goal(
                "",
                gateway_url=f"ws://127.0.0.1:{port}/ws/session",
                start_in_barge_in=True,
            )
        )
        await asyncio.wait_for(caps_ready.wait(), timeout=2.0)
        assert ctrl.supports_act_while_speaking is False
        assert ctrl.steer_goal("旧网关最终指令") is True
        summary = await asyncio.wait_for(task, timeout=3.0)

    assert summary.completed is True
    assert summary.reason == "legacy_ok"
    assert "goal.partial_steer" not in received_types
    assert "旧网关最终指令" in goal_set_goals
    assert asyncio.all_tasks() - before_tasks == set()


@pytest.mark.asyncio
async def test_ui_server_act_while_speaking_settings_ws_idle_handoff_and_discard(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Config & env defaults for MYSKY_ACT_WHILE_SPEAKING.
    monkeypatch.delenv("MYSKY_ACT_WHILE_SPEAKING", raising=False)
    assert AudioSettings.from_env().act_while_speaking is True
    assert UiSettings().act_while_speaking is True

    monkeypatch.setenv("MYSKY_ACT_WHILE_SPEAKING", "0")
    assert AudioSettings.from_env().act_while_speaking is False
    assert UiSettings.from_app_settings(AppSettings.from_env()).act_while_speaking is False
    monkeypatch.delenv("MYSKY_ACT_WHILE_SPEAKING", raising=False)

    # 2. /api/gateway/probe caches `act_while_speaking` onto /api/status.
    probe_app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path / "probe")
    orig_async_client = httpx.AsyncClient

    def _mock_probe_client(**kwargs: Any) -> httpx.AsyncClient:
        return orig_async_client(
            **kwargs,
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(
                    200,
                    json={
                        "ok": True,
                        "protocol": "mysky.v1",
                        "act_while_speaking": True,
                    },
                )
            ),
            trust_env=False,
        )

    with (
        patch("mysky.ui_server.httpx.AsyncClient", _mock_probe_client),
        TestClient(probe_app) as client,
    ):
        headers = {UI_TOKEN_HEADER: probe_app.state.mysky_ui_token}
        r_probe = client.post(
            "/api/gateway/probe",
            headers=headers,
            json={"gateway_url": "ws://127.0.0.1:8000/ws/session"},
        )
        assert r_probe.status_code == 200
        assert r_probe.json()["act_while_speaking"] is True
        st = client.get("/api/status", headers=headers).json()
        assert st["act_while_speaking"] is True

        # Settings PUT toggles act_while_speaking cleanly.
        cur = client.get("/api/settings", headers=headers).json()
        assert cur["act_while_speaking"] is True
        upd = client.put(
            "/api/settings",
            headers=headers,
            json={"expected_revision": cur["revision"], "act_while_speaking": False},
        )
        assert upd.status_code == 200
        assert upd.json()["act_while_speaking"] is False

    # 3. Full live UI daemon <-> Gateway E2E via /ws/hud.
    speculative_clicked = asyncio.Event()

    async def _plan(ctx: TurnContext) -> DesktopAction:
        if ctx.streaming_partial:
            if "想想" in ctx.goal:
                return DesktopAction(kind=ActionKind.WAIT, duration_ms=500)
            return DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM")
        return DesktopAction(kind=ActionKind.DONE, reason="ui_handoff_done")

    gw_cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="autonomous", max_steps=8),
    )
    gw_app = create_gateway_app(gw_cfg, planner=_CallbackPlanner(_plan))
    gw_srv, gw_task, gw_port = await _start_uvicorn(gw_app)

    ui_cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="autonomous", max_steps=8),
        gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session",
    )
    ui_app = create_ui_app(ui_cfg, virtual_runtime=True, state_dir=tmp_path / "ui_e2e")
    ui_srv, ui_task, ui_port = await _start_uvicorn(ui_app)

    try:
        token = ui_app.state.mysky_ui_token
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{ui_port}",
            headers={UI_TOKEN_HEADER: token},
            trust_env=False,
        ) as http:
            ticket_resp = await http.post("/api/ws-ticket", json={"scope": "hud"})
            ticket = ticket_resp.json()["ticket"]

            async with websockets.connect(
                f"ws://127.0.0.1:{ui_port}/ws/hud",
                subprotocols=["mysky.ui.v1", f"mysky-ticket.{ticket}"],
            ) as ws:
                _ = json.loads(await ws.recv())  # snapshot

                # 3a. Idle `task.partial_steer` opens streaming_init run, clicks speculatively,
                #     and broadcasts "边说边动 · ..." notice with speculative=True.
                await ws.send(
                    json.dumps(
                        {
                            "type": "task.partial_steer",
                            "text": "先点确认按钮",
                            "utterance_id": "ui-utt-1",
                        }
                    )
                )
                notices_a: list[dict[str, Any]] = []
                deadline = asyncio.get_running_loop().time() + 3.0
                while asyncio.get_running_loop().time() < deadline:
                    msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
                    if msg.get("type") == "notice":
                        notices_a.append(msg)
                        if msg.get("speculative") is True:
                            speculative_clicked.set()
                            break
                assert speculative_clicked.is_set()
                assert notices_a[-1]["text"].startswith("边说边动 · ")

                # 3b. Seamless handoff when final arrives via `task.start` before/after status sync.
                await ws.send(json.dumps({"type": "task.start", "goal": "先点确认按钮然后完成"}))
                done_seen = False
                idle_after_b = False
                deadline = asyncio.get_running_loop().time() + 4.0
                while asyncio.get_running_loop().time() < deadline:
                    msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
                    if msg.get("type") == "notice" and msg.get("kind") == "done":
                        done_seen = True
                    elif (
                        msg.get("type") == "status"
                        and (msg.get("status") or {}).get("active") is False
                    ):
                        idle_after_b = True
                    if done_seen and idle_after_b:
                        break
                assert done_seen is True
                assert idle_after_b is True

                # Non-verbose traces preserve `speculative: True`.
                traces_resp = await http.get("/api/traces")
                traces = traces_resp.json()["events"]
                assert any(
                    t.get("kind") == "step.proposal" and t.get("speculative") is True
                    for t in traces
                )

                # 3c. Idle `task.partial_steer` + `task.resume` emits ZERO error/done notices.
                await ws.send(
                    json.dumps(
                        {
                            "type": "task.partial_steer",
                            "text": "我想想看怎么说",
                            "utterance_id": "ui-utt-discard",
                        }
                    )
                )
                active_c = False
                deadline = asyncio.get_running_loop().time() + 2.0
                while asyncio.get_running_loop().time() < deadline:
                    msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.5))
                    if (
                        msg.get("type") == "status"
                        and (msg.get("status") or {}).get("active") is True
                    ):
                        active_c = True
                        break
                assert active_c is True

                await ws.send(json.dumps({"type": "task.resume"}))
                discard_notices: list[dict[str, Any]] = []
                deadline = asyncio.get_running_loop().time() + 2.5
                idle_again = False
                while asyncio.get_running_loop().time() < deadline:
                    try:
                        msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=0.3))
                    except TimeoutError:
                        st = (await http.get("/api/status")).json()
                        if not st["active"]:
                            idle_again = True
                            break
                        continue
                    if msg.get("type") == "notice":
                        discard_notices.append(msg)
                    elif (
                        msg.get("type") == "status"
                        and (msg.get("status") or {}).get("active") is False
                    ):
                        idle_again = True
                        break
                assert idle_again is True
                assert not any(n.get("kind") in {"error", "done"} for n in discard_notices)

                # 3d. Disabling `act_while_speaking` suppresses `task.partial_steer` completely.
                cur_cfg = (await http.get("/api/settings")).json()
                r_off = await http.put(
                    "/api/settings",
                    json={"expected_revision": cur_cfg["revision"], "act_while_speaking": False},
                )
                assert r_off.status_code == 200
                assert (
                    await ui_app.state.mysky_ui_hub.partial_steer(
                        "关闭后不应触发", utterance_id="ui-utt-off"
                    )
                    is False
                )
                assert (await http.get("/api/status")).json()["active"] is False
    finally:
        await _stop_uvicorn(ui_srv, ui_task)
        await _stop_uvicorn(gw_srv, gw_task)


@pytest.mark.asyncio
async def test_p1a_post_stop_invalidates_utterance_without_blocking_new_speech(
    tmp_path: pathlib.Path,
) -> None:
    """P1-A: POST /api/stop invalidates ongoing utterances on both HUD WS and /ws/hud-audio."""

    async def _plan(ctx: TurnContext) -> DesktopAction:
        if ctx.streaming_partial:
            return DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM")
        return DesktopAction(kind=ActionKind.DONE, reason="done")

    rt = _StaticScreenRuntime()
    gw_cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="supervised", max_steps=8),
    )
    gw_app = create_gateway_app(gw_cfg, planner=_CallbackPlanner(_plan))
    gw_srv, gw_task, gw_port = await _start_uvicorn(gw_app)

    asr_cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        audio=AudioSettings(partial_interval_ms=250),
        safety=SafetySettings(mode="supervised", max_steps=8),
        gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session",
    )
    mock_asr = MockASRBackend(
        [
            "先点确认按钮",
            "先点确认按钮然后继续",
            "先点确认按钮然后继续完成",
            "新的一句话点确认",
            "新的一句话点确认完成",
        ]
    )
    ui_app = create_ui_app(
        asr_cfg,
        virtual_runtime=True,
        runtime_factory=lambda: rt,
        state_dir=tmp_path / "p1a",
        local_asr=mock_asr,
    )
    ui_srv, ui_task, ui_port = await _start_uvicorn(ui_app)

    try:
        token = ui_app.state.mysky_ui_token
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{ui_port}",
            headers={UI_TOKEN_HEADER: token},
            trust_env=False,
        ) as http:
            # 1. Idle partial_steer opens streaming_init run; POST /api/stop bumps stop_epoch
            #    and invalidates the stopped utterance_id.
            st0 = (await http.get("/api/status")).json()
            assert st0["stop_epoch"] == 0

            hud_ticket = (await http.post("/api/ws-ticket", json={"scope": "hud"})).json()["ticket"]
            async with websockets.connect(
                f"ws://127.0.0.1:{ui_port}/ws/hud",
                subprotocols=["mysky.ui.v1", f"mysky-ticket.{hud_ticket}"],
            ) as hud_ws:
                _ = json.loads(await hud_ws.recv())  # snapshot
                await hud_ws.send(
                    json.dumps(
                        {
                            "type": "task.partial_steer",
                            "text": "先点确认按钮",
                            "utterance_id": "utt-stopped",
                            "stop_epoch": 0,
                        }
                    )
                )
                for _ in range(40):
                    if rt.buttons[0].clicked_count >= 1:
                        break
                    await asyncio.sleep(0.05)
                assert rt.buttons[0].clicked_count == 1
                st_active = (await http.get("/api/status")).json()
                assert st_active["active"] is True
                assert st_active["streaming_init"] is True

                r_stop = await http.post("/api/stop")
                assert r_stop.status_code == 200
                stop_body = r_stop.json()
                assert stop_body["stopped"] is True
                assert stop_body["status"]["active"] is False
                assert stop_body["status"]["stop_epoch"] == 1

                # Re-sending the SAME utterance (with stale stop_epoch OR omitted stop_epoch)
                # must NOT restart a run or click again!
                for payload in (
                    {
                        "type": "task.partial_steer",
                        "text": "先点确认按钮然后继续",
                        "utterance_id": "utt-stopped",
                        "stop_epoch": 0,
                    },
                    {
                        "type": "task.partial_steer",
                        "text": "先点确认按钮然后继续完成",
                        "utterance_id": "utt-stopped",
                    },
                    {
                        "type": "task.partial_steer",
                        "text": "旧代次新语句",
                        "utterance_id": "utt-stale-epoch",
                        "stop_epoch": 0,
                    },
                ):
                    await hud_ws.send(json.dumps(payload))
                await asyncio.sleep(0.15)
                st_after_stale = (await http.get("/api/status")).json()
                assert st_after_stale["active"] is False
                assert rt.buttons[0].clicked_count == 1

                # 2. Local /ws/hud-audio drops post-stop partials of the old utterance and
                #    suppresses its final, while allowing a fresh post-stop utterance.
                audio_ticket = (await http.post("/api/ws-ticket", json={"scope": "audio"})).json()[
                    "ticket"
                ]
                t = np.arange(int(16000 * 0.35), dtype=np.float32) / 16000.0
                speech = (
                    np.clip(0.25 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0, -32768, 32767)
                    .astype(np.int16)
                    .tobytes()
                )
                async with websockets.connect(
                    f"ws://127.0.0.1:{ui_port}/ws/hud-audio",
                    subprotocols=["mysky.ui.v1", f"mysky-ticket.{audio_ticket}"],
                ) as audio_ws:
                    ready = json.loads(await audio_ws.recv())
                    assert ready["type"] == "audio.ready"
                    await audio_ws.send(
                        json.dumps({"type": "state", "active": False, "partial_interval_ms": 250})
                    )
                    await audio_ws.send(speech)
                    saw_partial_1 = False
                    for _ in range(10):
                        ev = json.loads(await asyncio.wait_for(audio_ws.recv(), timeout=2.0))
                        if ev["type"] == "transcript.partial":
                            saw_partial_1 = True
                            break
                    assert saw_partial_1 is True

                    # External POST /api/stop bumps stop_epoch to 2 mid-utterance.
                    r_stop2 = await http.post("/api/stop")
                    assert r_stop2.json()["status"]["stop_epoch"] == 2

                    # Further PCM + flush of the SAME utterance yields ZERO partials and a
                    # suppressed stale final.
                    await audio_ws.send(speech)
                    await audio_ws.send(json.dumps({"type": "flush", "ack": True}))
                    post_stop_events: list[dict[str, Any]] = []
                    for _ in range(15):
                        ev = json.loads(await asyncio.wait_for(audio_ws.recv(), timeout=2.0))
                        post_stop_events.append(ev)
                        if ev["type"] == "audio.flushed":
                            break
                    assert not any(e["type"] == "transcript.partial" for e in post_stop_events)
                    finals = [e for e in post_stop_events if e["type"] == "transcript.final"]
                    assert len(finals) == 1
                    assert finals[0]["suppressed"] is True
                    assert finals[0]["text"] == ""
                    assert finals[0]["stale_after_stop"] is True

                    # A brand-new utterance AFTER stop works normally!
                    await audio_ws.send(speech)
                    await audio_ws.send(json.dumps({"type": "flush", "ack": True}))
                    fresh_events: list[dict[str, Any]] = []
                    for _ in range(15):
                        ev = json.loads(await asyncio.wait_for(audio_ws.recv(), timeout=2.0))
                        fresh_events.append(ev)
                        if ev["type"] == "audio.flushed":
                            break
                    assert any(e["type"] == "transcript.partial" for e in fresh_events)
                    fresh_finals = [e for e in fresh_events if e["type"] == "transcript.final"]
                    assert len(fresh_finals) == 1
                    assert fresh_finals[0].get("suppressed") is not True
                    assert fresh_finals[0]["text"] != ""
    finally:
        await _stop_uvicorn(ui_srv, ui_task)
        await _stop_uvicorn(gw_srv, gw_task)


@pytest.mark.asyncio
async def test_p1b_p1e_resume_newbarge_and_error_hold_abort_inflight_partial(
    tmp_path: pathlib.Path,
) -> None:
    """P1-B & P1-E: resume, resume->barge_in, and error hold on streaming_init abort in-flight."""
    for case in ("resume", "newbarge", "error_hold", "hold"):
        ready = asyncio.Event()
        release = asyncio.Event()
        cancelled_in_plan = asyncio.Event()

        async def _plan(
            ctx: TurnContext,
            *,
            _ready: asyncio.Event = ready,
            _release: asyncio.Event = release,
            _cancelled: asyncio.Event = cancelled_in_plan,
        ) -> DesktopAction:
            if ctx.streaming_partial:
                _ready.set()
                try:
                    await asyncio.wait_for(_release.wait(), timeout=2.0)
                except asyncio.CancelledError:
                    _cancelled.set()
                    raise
                return DesktopAction(
                    kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM"
                )
            return DesktopAction(kind=ActionKind.DONE, reason="final")

        rt = _StaticScreenRuntime()
        gw_cfg = AppSettings(
            gateway=GatewaySettings(max_fps=15.0),
            safety=SafetySettings(mode="supervised", max_steps=8),
        )
        gw_app = create_gateway_app(gw_cfg, planner=_CallbackPlanner(_plan))
        gw_srv, gw_task, gw_port = await _start_uvicorn(gw_app)
        ui_cfg = AppSettings(
            gateway=GatewaySettings(max_fps=15.0),
            safety=SafetySettings(mode="supervised", max_steps=8),
            gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session",
        )
        ui_app = create_ui_app(
            ui_cfg,
            virtual_runtime=True,
            runtime_factory=lambda _rt=rt: _rt,
            state_dir=tmp_path / f"p1b_{case}",
        )
        ui_srv, ui_task, ui_port = await _start_uvicorn(ui_app)
        try:
            token = ui_app.state.mysky_ui_token
            async with httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{ui_port}",
                headers={UI_TOKEN_HEADER: token},
                trust_env=False,
            ) as http:
                ticket = (await http.post("/api/ws-ticket", json={"scope": "hud"})).json()["ticket"]
                async with websockets.connect(
                    f"ws://127.0.0.1:{ui_port}/ws/hud",
                    subprotocols=["mysky.ui.v1", f"mysky-ticket.{ticket}"],
                ) as ws:
                    _ = json.loads(await ws.recv())
                    await ws.send(
                        json.dumps(
                            {
                                "type": "task.partial_steer",
                                "text": "点一下确认按钮",
                                "utterance_id": "voice-1",
                            }
                        )
                    )
                    await asyncio.wait_for(ready.wait(), timeout=2.0)
                    if case == "resume":
                        await ws.send(json.dumps({"type": "task.resume"}))
                    elif case == "newbarge":
                        await ws.send(json.dumps({"type": "task.resume"}))
                        await ws.send(json.dumps({"type": "task.barge_in"}))
                    elif case == "error_hold":
                        run_id = (await http.get("/api/status")).json()["run_id"]
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "task.barge_in_hold",
                                    "run_id": run_id,
                                    "reason": "error",
                                }
                            )
                        )
                    await asyncio.sleep(0.12)
                    release.set()
                    await asyncio.sleep(0.3)

                    st = (await http.get("/api/status")).json()
                    if case == "hold":
                        assert rt.buttons[0].clicked_count == 1
                        await ws.send(json.dumps({"type": "task.resume"}))
                        await asyncio.sleep(0.15)
                    else:
                        assert rt.buttons[0].clicked_count == 0, f"case={case} leaked click"
                        assert cancelled_in_plan.is_set(), f"case={case} did not cancel plan"
                        if case in {"resume", "error_hold"}:
                            assert st["active"] is False
                        else:
                            await ws.send(json.dumps({"type": "task.resume"}))
                            await asyncio.sleep(0.15)
        finally:
            release.set()
            await _stop_uvicorn(ui_srv, ui_task)
            await _stop_uvicorn(gw_srv, gw_task)


@pytest.mark.asyncio
async def test_p1c_disabling_settings_cancels_queued_and_inflight_partials(
    tmp_path: pathlib.Path,
) -> None:
    """P1-C: PUT /api/settings turning off act_while_speaking or voice_auto_send aborts queue."""
    for setting_key in ("act_while_speaking", "voice_auto_send"):
        ready = asyncio.Event()
        release = asyncio.Event()
        seen_goals: list[str] = []

        async def _plan(
            ctx: TurnContext,
            *,
            _ready: asyncio.Event = ready,
            _release: asyncio.Event = release,
            _seen: list[str] = seen_goals,
        ) -> DesktopAction:
            if ctx.streaming_partial:
                _seen.append(ctx.goal)
                _ready.set()
                await asyncio.wait_for(_release.wait(), timeout=2.0)
                if ctx.goal == "请看看":
                    return DesktopAction(kind=ActionKind.WAIT, duration_ms=500)
                return DesktopAction(
                    kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM"
                )
            return DesktopAction(kind=ActionKind.DONE, reason="final")

        rt = _StaticScreenRuntime()
        gw_cfg = AppSettings(
            gateway=GatewaySettings(max_fps=15.0),
            safety=SafetySettings(mode="supervised", max_steps=8),
        )
        gw_app = create_gateway_app(gw_cfg, planner=_CallbackPlanner(_plan))
        gw_srv, gw_task, gw_port = await _start_uvicorn(gw_app)
        ui_cfg = AppSettings(
            gateway=GatewaySettings(max_fps=15.0),
            safety=SafetySettings(mode="supervised", max_steps=8),
            gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session",
        )
        ui_app = create_ui_app(
            ui_cfg,
            virtual_runtime=True,
            runtime_factory=lambda _rt=rt: _rt,
            state_dir=tmp_path / f"p1c_{setting_key}",
        )
        ui_srv, ui_task, ui_port = await _start_uvicorn(ui_app)
        try:
            token = ui_app.state.mysky_ui_token
            async with httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{ui_port}",
                headers={UI_TOKEN_HEADER: token},
                trust_env=False,
            ) as http:
                ticket = (await http.post("/api/ws-ticket", json={"scope": "hud"})).json()["ticket"]
                async with websockets.connect(
                    f"ws://127.0.0.1:{ui_port}/ws/hud",
                    subprotocols=["mysky.ui.v1", f"mysky-ticket.{ticket}"],
                ) as ws:
                    _ = json.loads(await ws.recv())
                    # 1st partial enters slow plan; 2nd partial queues behind it.
                    await ws.send(
                        json.dumps(
                            {
                                "type": "task.partial_steer",
                                "text": "请看看",
                                "utterance_id": "voice-1",
                            }
                        )
                    )
                    await asyncio.wait_for(ready.wait(), timeout=2.0)
                    await ws.send(
                        json.dumps(
                            {
                                "type": "task.partial_steer",
                                "text": "请看看然后点蓝色按钮",
                                "utterance_id": "voice-1",
                            }
                        )
                    )
                    await asyncio.sleep(0.1)

                    cur = (await http.get("/api/settings")).json()
                    upd = await http.put(
                        "/api/settings",
                        json={"expected_revision": cur["revision"], setting_key: False},
                    )
                    assert upd.status_code == 200
                    assert upd.json()[setting_key] is False

                    release.set()
                    await asyncio.sleep(0.3)
                    assert rt.buttons[0].clicked_count == 0
                    assert seen_goals == ["请看看"]
                    await ws.send(json.dumps({"type": "task.resume"}))
                    await asyncio.sleep(0.1)
        finally:
            release.set()
            await _stop_uvicorn(ui_srv, ui_task)
            await _stop_uvicorn(gw_srv, gw_task)


@pytest.mark.asyncio
async def test_p1d_non_barge_in_partial_rejected_and_does_not_fire_on_later_barge_in() -> None:
    """P1-D: partial_steer while active without barge-in is rejected and never fires later."""
    first_turn_seen = asyncio.Event()
    partial_plans: list[str] = []

    async def _plan(ctx: TurnContext) -> DesktopAction:
        if ctx.streaming_partial:
            partial_plans.append(ctx.goal)
            return DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM")
        if not first_turn_seen.is_set():
            first_turn_seen.set()
            return DesktopAction(kind=ActionKind.WAIT, duration_ms=400)
        return DesktopAction(kind=ActionKind.DONE, reason="done")

    cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="autonomous", max_steps=6),
    )
    gw_app = create_gateway_app(cfg, planner=_CallbackPlanner(_plan))
    gw_srv, gw_task, port = await _start_uvicorn(gw_app)
    rt = _StaticScreenRuntime()
    ctrl = MySkyController(rt, cfg)
    try:
        run_task = asyncio.create_task(
            ctrl.run_goal("Main task", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        )
        await asyncio.wait_for(first_turn_seen.wait(), timeout=2.0)
        # Not in barge-in: partial_steer MUST be rejected.
        assert ctrl.partial_steer("点一下确认按钮", utterance_id="u-non-barge") is False
        # Later barge-in ("停一下") MUST NOT execute any stale partial!
        assert ctrl.barge_in() is True
        await asyncio.sleep(0.2)
        assert rt.buttons[0].clicked_count == 0
        assert partial_plans == []
        assert ctrl.resume_after_barge_in() is True
        summary = await asyncio.wait_for(run_task, timeout=3.0)
        assert summary.completed is True
    finally:
        await _stop_uvicorn(gw_srv, gw_task)


@pytest.mark.asyncio
async def test_p1e_p2_2_p2_3_streaming_init_timeout_promoted_goal_and_cancel_steps(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-E bounded idle timeout, P2-2 verbose promoted goal trace, P2-3 cancel step count."""
    spec_done = asyncio.Event()

    async def _plan(ctx: TurnContext) -> DesktopAction:
        if ctx.streaming_partial:
            return DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM")
        return DesktopAction(kind=ActionKind.DONE, reason="done")

    cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="autonomous", max_steps=6),
    )
    gw_app = create_gateway_app(cfg, planner=_CallbackPlanner(_plan))
    gw_srv, gw_task, port = await _start_uvicorn(gw_app)

    try:
        # 1. P1-E: abandoned streaming_init run auto-discards after bounded idle timeout.
        monkeypatch.setattr(MySkyController, "_STREAMING_INIT_IDLE_TIMEOUT_S", 0.2)
        ctrl_timeout = MySkyController(_StaticScreenRuntime(), cfg)
        ctrl_timeout.arm_streaming_start()
        summary_timeout = await asyncio.wait_for(
            ctrl_timeout.run_goal(
                "",
                gateway_url=f"ws://127.0.0.1:{port}/ws/session",
                start_in_barge_in=True,
            ),
            timeout=2.0,
        )
        assert summary_timeout.completed is False
        assert summary_timeout.reason == "streaming_utterance_discarded"

        # 2. P2-3: cancelling after a speculative click reports accurate steps == 1 (not 0).
        monkeypatch.setattr(MySkyController, "_STREAMING_INIT_IDLE_TIMEOUT_S", 5.0)

        def _on_trace_cancel(ev: dict[str, Any]) -> None:
            if ev.get("kind") == "step.result" and ev.get("speculative") is True:
                spec_done.set()

        ctrl_cancel = MySkyController(_StaticScreenRuntime(), cfg, on_trace=_on_trace_cancel)
        ctrl_cancel.arm_streaming_start()
        assert ctrl_cancel.partial_steer("点一下确认按钮", utterance_id="u-step") is True
        cancel_task = asyncio.create_task(
            ctrl_cancel.run_goal(
                "",
                gateway_url=f"ws://127.0.0.1:{port}/ws/session",
                start_in_barge_in=True,
            )
        )
        await asyncio.wait_for(spec_done.wait(), timeout=2.0)
        ctrl_cancel.cancel()
        summary_cancel = await asyncio.wait_for(cancel_task, timeout=2.0)
        assert summary_cancel.reason == "cancelled"
        assert summary_cancel.steps == 1

        # 3. P2-2: verbose trace emits `run.goal` when streaming_init is promoted.
        ui_cfg = replace(cfg, gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        ui_app = create_ui_app(
            ui_cfg,
            virtual_runtime=True,
            state_dir=tmp_path / "p2_2",
            trace_verbose=True,
        )
        ui_srv, ui_task, _ui_port = await _start_uvicorn(ui_app)
        try:
            hub = ui_app.state.mysky_ui_hub
            assert await hub.partial_steer("先点确认按钮", utterance_id="u-promote") is True
            assert await hub.steer_goal("推广后的完整指令") is True
            for _ in range(40):
                if not hub.status_dict()["active"]:
                    break
                await asyncio.sleep(0.05)
            events = hub.traces_list()
            assert any(
                e.get("kind") == "run.goal" and e.get("goal") == "推广后的完整指令" for e in events
            )
        finally:
            await _stop_uvicorn(ui_srv, ui_task)
    finally:
        await _stop_uvicorn(gw_srv, gw_task)


@pytest.mark.asyncio
async def test_p2_1_aba_bounded_digest_set_prevents_reclick() -> None:
    """P2-1: revisiting frame A in A->B->A within the same utterance does NOT re-click A."""
    expected_clicks = {"AAA": 1, "ABA": 2, "ABB": 2, "ABC": 3}

    async def _plan(ctx: TurnContext) -> DesktopAction:
        if ctx.streaming_partial:
            return DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM")
        return DesktopAction(kind=ActionKind.DONE, reason="done")

    cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="supervised", max_steps=8),
    )
    gw_app = create_gateway_app(cfg, planner=_CallbackPlanner(_plan))
    gw_srv, gw_task, port = await _start_uvicorn(gw_app)

    try:
        for pattern, want_clicks in expected_clicks.items():
            q: asyncio.Queue[str] = asyncio.Queue()

            def _trace(ev: dict[str, Any], _q: asyncio.Queue[str] = q) -> None:
                if ev.get("kind") == "step.partial_hold":
                    _q.put_nowait(str(ev.get("reason") or ""))
                elif ev.get("kind") == "step.result" and ev.get("speculative") is True:
                    _q.put_nowait("landed")

            rt = _StaticScreenRuntime()
            ctrl = MySkyController(rt, cfg, on_trace=_trace)
            ctrl.arm_streaming_start()
            job = asyncio.create_task(
                ctrl.run_goal(
                    "",
                    gateway_url=f"ws://127.0.0.1:{port}/ws/session",
                    start_in_barge_in=True,
                )
            )
            outcomes: list[str] = []
            try:
                for idx, tag in enumerate(pattern):
                    rt.alert_banner = "" if tag == "A" else f"notice: {tag}"
                    assert ctrl.partial_steer(f"点蓝色按钮第{idx + 1}次", utterance_id="same-utt")
                    outcomes.append(await asyncio.wait_for(q.get(), timeout=3.0))
                assert ctrl.steer_goal("结束") is True
                summary = await asyncio.wait_for(job, timeout=3.0)
                assert summary.completed is True
            finally:
                if not job.done():
                    ctrl.cancel()
            assert rt.buttons[0].clicked_count == want_clicks, (pattern, outcomes)
            if pattern == "ABA":
                assert outcomes == ["landed", "landed", "duplicate_frame_digest"]
    finally:
        await _stop_uvicorn(gw_srv, gw_task)


@pytest.mark.asyncio
async def test_rev3_p1_mid_task_error_hold_aborts_inflight_and_queued_partials(
    tmp_path: pathlib.Path,
) -> None:
    """Rev 3 P1: mid-task hold_barge_in(reason=error|draft) aborts partials; speech still clicks."""
    for reason in ("error", "draft", "speech"):
        main_waiting = asyncio.Event()
        partial_inflight = asyncio.Event()
        release = asyncio.Event()
        plan_cancelled = asyncio.Event()
        seen_partials: list[str] = []

        async def _plan(
            ctx: TurnContext,
            *,
            _main: asyncio.Event = main_waiting,
            _inflight: asyncio.Event = partial_inflight,
            _release: asyncio.Event = release,
            _cancelled: asyncio.Event = plan_cancelled,
            _seen: list[str] = seen_partials,
        ) -> DesktopAction:
            if not ctx.streaming_partial:
                _main.set()
                await asyncio.sleep(10.0)
                return DesktopAction(kind=ActionKind.DONE, reason="done")
            _seen.append(ctx.goal)
            if ctx.goal == "点重试按钮":
                return DesktopAction(
                    kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM"
                )
            _inflight.set()
            try:
                await asyncio.wait_for(_release.wait(), timeout=3.0)
            except asyncio.CancelledError:
                _cancelled.set()
                raise
            return DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM")

        rt = _StaticScreenRuntime()
        gw_cfg = AppSettings(
            gateway=GatewaySettings(max_fps=15.0),
            safety=SafetySettings(mode="supervised", max_steps=8),
        )
        gw_app = create_gateway_app(gw_cfg, planner=_CallbackPlanner(_plan))
        gw_srv, gw_task, gw_port = await _start_uvicorn(gw_app)
        ui_cfg = AppSettings(
            gateway=GatewaySettings(max_fps=15.0),
            safety=SafetySettings(mode="supervised", max_steps=8),
            gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session",
        )
        ui_app = create_ui_app(
            ui_cfg,
            virtual_runtime=True,
            runtime_factory=lambda _rt=rt: _rt,
            state_dir=tmp_path / f"rev3_p1_{reason}",
        )
        ui_srv, ui_task, _ui_port = await _start_uvicorn(ui_app)
        hub = ui_app.state.mysky_ui_hub
        try:
            assert await hub.start_goal("查看蓝色文件") is True
            await asyncio.wait_for(main_waiting.wait(), timeout=2.0)
            assert await hub.barge_in() is True
            # 1st partial enters slow plan; 2nd partial queues behind it on the same utterance.
            assert (
                await hub.partial_steer(
                    "点击打开第一个视频",
                    utterance_id="1",
                    stop_epoch=0,
                    audio_session_id="as-sess1",
                )
                is True
            )
            await asyncio.wait_for(partial_inflight.wait(), timeout=2.0)
            assert (
                await hub.partial_steer(
                    "点击打开第一个视频然后放大",
                    utterance_id="1",
                    stop_epoch=0,
                    audio_session_id="as-sess1",
                )
                is True
            )
            rid = hub.status_dict()["run_id"]
            assert await hub.hold_barge_in(run_id=rid, reason=reason, require_run_id=True) is True
            await asyncio.sleep(0.12)
            release.set()
            await asyncio.sleep(0.35)

            st = hub.status_dict()
            assert st["active"] is True
            assert st["barge_in"] is True
            if reason == "speech":
                assert rt.buttons[0].clicked_count >= 1
            else:
                assert rt.buttons[0].clicked_count == 0
                assert plan_cancelled.is_set()
                assert seen_partials == ["点击打开第一个视频"]
                # Late partial of the failed utterance is rejected.
                assert (
                    await hub.partial_steer(
                        "迟到的旧预览",
                        utterance_id="1",
                        stop_epoch=0,
                        audio_session_id="as-sess1",
                    )
                    is False
                )
                # Next utterance in same audio session OR reopened mic session works immediately!
                assert (
                    await hub.partial_steer(
                        "点重试按钮",
                        utterance_id="2",
                        stop_epoch=0,
                        audio_session_id="as-sess1",
                    )
                    is True
                )
                for _ in range(30):
                    if rt.buttons[0].clicked_count >= 1:
                        break
                    await asyncio.sleep(0.05)
                assert rt.buttons[0].clicked_count == 1
                assert (
                    await hub.partial_steer(
                        "重开麦第一句",
                        utterance_id="1",
                        stop_epoch=0,
                        audio_session_id="as-sess2",
                    )
                    is True
                )
        finally:
            release.set()
            await hub.stop_goal()
            await _stop_uvicorn(ui_srv, ui_task)
            await _stop_uvicorn(gw_srv, gw_task)


@pytest.mark.asyncio
async def test_rev3_p2_mic_reopen_after_stop_accepts_reused_utterance_id_1(
    tmp_path: pathlib.Path,
) -> None:
    """Rev 3 P2: after Esc/stop, reopened /ws/hud-audio session reusing utterance_id='1' works."""

    async def _plan(ctx: TurnContext) -> DesktopAction:
        if ctx.streaming_partial:
            return DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM")
        return DesktopAction(kind=ActionKind.DONE, reason="done")

    rt = _StaticScreenRuntime()
    gw_cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="supervised", max_steps=8),
    )
    gw_app = create_gateway_app(gw_cfg, planner=_CallbackPlanner(_plan))
    gw_srv, gw_task, gw_port = await _start_uvicorn(gw_app)
    ui_cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="supervised", max_steps=8),
        gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session",
    )
    ui_app = create_ui_app(
        ui_cfg,
        virtual_runtime=True,
        runtime_factory=lambda: rt,
        state_dir=tmp_path / "rev3_p2",
        local_asr=MockASRBackend(["第一句", "第二句"]),
    )
    ui_srv, ui_task, ui_port = await _start_uvicorn(ui_app)
    try:
        token = ui_app.state.mysky_ui_token
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{ui_port}",
            headers={UI_TOKEN_HEADER: token},
            trust_env=False,
        ) as http:
            # 1. First /ws/hud-audio session reports a fresh `audio_session_id`.
            t1 = (await http.post("/api/ws-ticket", json={"scope": "audio"})).json()["ticket"]
            async with websockets.connect(
                f"ws://127.0.0.1:{ui_port}/ws/hud-audio",
                subprotocols=["mysky.ui.v1", f"mysky-ticket.{t1}"],
            ) as a1:
                ready1 = json.loads(await a1.recv())
                assert ready1["type"] == "audio.ready"
                sid1 = str(ready1.get("audio_session_id") or "")
                assert sid1.startswith("as-")

            hub = ui_app.state.mysky_ui_hub
            assert (
                await hub.partial_steer(
                    "停一下点第一个视频",
                    utterance_id="1",
                    stop_epoch=0,
                    audio_session_id=sid1,
                )
                is True
            )
            for _ in range(40):
                if rt.buttons[0].clicked_count >= 1:
                    break
                await asyncio.sleep(0.05)
            assert rt.buttons[0].clicked_count == 1

            # 2. User presses Esc / stop_goal -> stop_epoch becomes 1.
            assert await hub.stop_goal("esc_key") is True
            assert hub.status_dict()["stop_epoch"] == 1

            # Late stale partial from session 1 is rejected (with old epoch OR omitted epoch).
            assert (
                await hub.partial_steer(
                    "迟到预览",
                    utterance_id="1",
                    stop_epoch=0,
                    audio_session_id=sid1,
                )
                is False
            )
            assert (
                await hub.partial_steer(
                    "无代次迟到预览",
                    utterance_id="1",
                    audio_session_id=sid1,
                )
                is False
            )

            # 3. Reopened /ws/hud-audio gets a distinct `audio_session_id`; reusing utterance_id="1"
            #    at stop_epoch=1 is ACCEPTED immediately and clicks!
            t2 = (await http.post("/api/ws-ticket", json={"scope": "audio"})).json()["ticket"]
            async with websockets.connect(
                f"ws://127.0.0.1:{ui_port}/ws/hud-audio",
                subprotocols=["mysky.ui.v1", f"mysky-ticket.{t2}"],
            ) as a2:
                ready2 = json.loads(await a2.recv())
                sid2 = str(ready2.get("audio_session_id") or "")
                assert sid2.startswith("as-") and sid2 != sid1

            assert (
                await hub.partial_steer(
                    "停下点左边按钮",
                    utterance_id="1",
                    stop_epoch=1,
                    audio_session_id=sid2,
                )
                is True
            )
            for _ in range(40):
                if rt.buttons[0].clicked_count >= 2:
                    break
                await asyncio.sleep(0.05)
            assert rt.buttons[0].clicked_count == 2
            await hub.stop_goal()
    finally:
        await _stop_uvicorn(ui_srv, ui_task)
        await _stop_uvicorn(gw_srv, gw_task)


@pytest.mark.asyncio
async def test_scoped_utterance_id_avoids_same_run_digest_collision_after_mic_reopen(
    tmp_path: pathlib.Path,
) -> None:
    """Reopening /ws/hud-audio mid-run with reused utterance_id='1' is scoped per audio_session_id."""
    seen_uids: list[str] = []
    block_main = asyncio.Event()

    async def _plan(ctx: TurnContext) -> DesktopAction:
        if ctx.streaming_partial:
            seen_uids.append(ctx.utterance_id)
            return DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM")
        await block_main.wait()
        return DesktopAction(kind=ActionKind.DONE, reason="done")

    rt = _StaticScreenRuntime()
    gw_cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="supervised", max_steps=8),
    )
    gw_app = create_gateway_app(gw_cfg, planner=_CallbackPlanner(_plan))
    gw_srv, gw_task, gw_port = await _start_uvicorn(gw_app)
    ui_cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="supervised", max_steps=8),
        gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session",
    )
    ui_app = create_ui_app(
        ui_cfg,
        virtual_runtime=True,
        runtime_factory=lambda: rt,
        state_dir=tmp_path / "scoped_uid",
        local_asr=MockASRBackend(["第一句", "第二句"]),
    )
    ui_srv, ui_task, _ui_port = await _start_uvicorn(ui_app)
    try:
        hub = ui_app.state.mysky_ui_hub
        assert await hub.start_goal("持续监控页面", start_in_barge_in=True) is True
        # First audio session uses uid='1' -> clicks CONFIRM once on static frame digest.
        assert (
            await hub.partial_steer(
                "点确认按钮", utterance_id="1", stop_epoch=0, audio_session_id="as-sess-one"
            )
            is True
        )
        for _ in range(40):
            if rt.buttons[0].clicked_count >= 1:
                break
            await asyncio.sleep(0.05)
        assert rt.buttons[0].clicked_count == 1
        assert seen_uids[-1] == "as-sess-one:1"

        # Same audio session + same uid='1' on unchanged static screen is deduplicated (no 2nd click).
        assert (
            await hub.partial_steer(
                "点确认按钮然后继续",
                utterance_id="1",
                stop_epoch=0,
                audio_session_id="as-sess-one",
            )
            is True
        )
        await asyncio.sleep(0.2)
        assert rt.buttons[0].clicked_count == 1

        # Reopened mic produces new audio_session_id='as-sess-two' with reused bare uid='1':
        # must NOT collide in controller.speculative_acted_digests or gateway.partial_utterance_id.
        assert (
            await hub.partial_steer(
                "再点一次确认按钮",
                utterance_id="1",
                stop_epoch=0,
                audio_session_id="as-sess-two",
            )
            is True
        )
        for _ in range(40):
            if rt.buttons[0].clicked_count >= 2:
                break
            await asyncio.sleep(0.05)
        assert rt.buttons[0].clicked_count == 2
        assert seen_uids[-1] == "as-sess-two:1"
    finally:
        block_main.set()
        await hub.stop_goal()
        await _stop_uvicorn(ui_srv, ui_task)
        await _stop_uvicorn(gw_srv, gw_task)
