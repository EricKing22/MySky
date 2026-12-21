"""Focused realtime full-duplex adapter tests for R3-P0-1 and R3-P1-2."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

import pytest
import uvicorn
import websockets

from mysky.config import AppSettings, DuplexSettings, ModelSettings, SafetySettings
from mysky.duplex import RealtimeDuplexPlanner
from mysky.duplex.realtime_adapter import _SKYDIVE_SILENT_RETRY_NOTE
from mysky.gateway import create_gateway_app
from mysky.protocol import ActionKind, FrameRecord, NormCoord
from mysky.providers import PlannerError, TurnContext
from mysky.runtime import VirtualDesktopRuntime


@pytest.mark.asyncio
async def test_realtime_adapter_forwards_last_pointer_coord_for_plan_and_audio() -> None:
    """R3-P0-1: `plan()` and `stream_audio_turn()` pass `ctx.last_pointer_coord` to Skydive-17."""
    scripted_outputs: list[tuple[str | None, str]] = [
        (None, "<|respond|>click"),
        (None, "<|respond|>click right"),
        (None, "<|respond|>click\nclick"),
        (None, "<|respond|>drag\nmove 620,510\nrelease"),
        (None, "<|respond|>move +30,-10"),
        (None, "<|respond|>click"),
        ("Click now", "<|respond|>click"),
        ("Right click after prose", "<|respond|>Sure, clicking now!"),
        (None, "<|respond|>click right"),
    ]

    async def _handler(ws: Any) -> None:
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                transcript, delta = scripted_outputs.pop(0)
                if transcript is not None:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "conversation.item.input_audio_transcription.completed",
                                "transcript": transcript,
                            }
                        )
                    )
                await ws.send(
                    json.dumps({"type": "response.output_audio_transcript.delta", "delta": delta})
                )
                await ws.send(
                    json.dumps({"type": "response.done", "response": {"status": "completed"}})
                )

    frame = VirtualDesktopRuntime().capture_frame(1)
    origin = NormCoord(420, 310)
    pcm16 = b"\x01\x02" * 640

    async with websockets.serve(_handler, "127.0.0.1", 0) as backend:
        port = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{port}/v1/realtime?duplex=1",
                profile="aura_silent",
                mode="single",
                action_format="skydive_17",
                persistent_session=True,
                native_audio_input=True,
                max_parse_retries=0,
            )
        )
        try:
            r_click = await planner.plan(
                TurnContext("s-ptr", 1, 2, "Click hovered item", frame, last_pointer_coord=origin)
            )
            assert r_click.action.kind is ActionKind.CLICK
            assert r_click.action.target == origin

            r_rclick = await planner.plan(
                TurnContext("s-ptr", 1, 3, "Open context menu", frame, last_pointer_coord=origin)
            )
            assert r_rclick.action.kind is ActionKind.RIGHT_CLICK
            assert r_rclick.action.target == origin

            r_dbl = await planner.plan(
                TurnContext("s-ptr", 1, 4, "Open hovered file", frame, last_pointer_coord=origin)
            )
            assert r_dbl.action.kind is ActionKind.DOUBLE_CLICK
            assert r_dbl.action.target == origin

            r_drag = await planner.plan(
                TurnContext("s-ptr", 1, 5, "Drag item", frame, last_pointer_coord=origin)
            )
            assert r_drag.action.kind is ActionKind.DRAG
            assert r_drag.action.target == origin
            assert r_drag.action.end_target == NormCoord(620, 510)

            r_rel = await planner.plan(
                TurnContext("s-ptr", 1, 6, "Nudge pointer", frame, last_pointer_coord=origin)
            )
            assert r_rel.action.kind is ActionKind.MOVE
            assert r_rel.action.target == NormCoord(450, 300)

            # Without last_pointer_coord, bare click still fails closed with original ProtocolError.
            with pytest.raises(
                PlannerError, match="Skydive click requires a preceding move X,Y coordinate"
            ):
                await planner.plan(
                    TurnContext("s-ptr-none", 1, 1, "Bare click", frame, last_pointer_coord=None)
                )

            # stream_audio_turn direct parse AND parse-retry both forward last_pointer_coord.
            t1, a1 = await planner.stream_audio_turn(
                TurnContext("s-ptr-aud", 1, 2, "Click now", frame, last_pointer_coord=origin),
                pcm16=pcm16,
            )
            assert t1 == "Click now"
            assert a1 is not None and a1.action.kind is ActionKind.CLICK
            assert a1.action.target == origin

            t2, a2 = await planner.stream_audio_turn(
                TurnContext(
                    "s-ptr-aud", 1, 3, "Right click after prose", frame, last_pointer_coord=origin
                ),
                pcm16=pcm16,
            )
            assert t2 == "Right click after prose"
            assert a2 is not None and a2.action.kind is ActionKind.RIGHT_CLICK
            assert a2.action.target == origin
        finally:
            await planner.close()


@pytest.mark.asyncio
async def test_stream_audio_turn_silent_does_not_pollute_last_goal() -> None:
    """R3-P1-2: silent `stream_audio_turn()` leaves `sess.last_goal` unpolluted for next `plan()`."""
    seen_updates: list[dict[str, Any]] = []
    step_idx = 0

    async def _handler(ws: Any) -> None:
        nonlocal step_idx
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                seen_updates.append(msg["session"].get("extra_body") or {})
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                step_idx += 1
                if step_idx == 1:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.output_audio_transcript.delta",
                                "delta": "<|respond|>move 420,310",
                            }
                        )
                    )
                    await ws.send(
                        json.dumps({"type": "response.done", "response": {"status": "completed"}})
                    )
                elif step_idx == 2:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "conversation.item.input_audio_transcription.completed",
                                "transcript": "Click Save instead",
                            }
                        )
                    )
                    await ws.send(json.dumps({"type": "response.listen"}))
                else:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.output_audio_transcript.delta",
                                "delta": "<|respond|>click",
                            }
                        )
                    )
                    await ws.send(
                        json.dumps({"type": "response.done", "response": {"status": "completed"}})
                    )

    frame = FrameRecord(1, 1000, 640, 480, b"jpeg-frame", "d1", window_title="Notes")
    async with websockets.serve(_handler, "127.0.0.1", 0) as backend:
        port = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{port}/v1/realtime?duplex=1",
                profile="aura_silent",
                mode="single",
                action_format="skydive_17",
                persistent_session=True,
                native_audio_input=True,
            )
        )
        try:
            r1 = await planner.plan(TurnContext("s-nogp", 1, 1, "Open Notes", frame))
            assert r1.action.kind is ActionKind.MOVE
            assert planner._sessions["s-nogp"].last_goal == "Open Notes"

            transcript, audio_res = await planner.stream_audio_turn(
                TurnContext("s-nogp", 1, 1, "Open Notes", frame),
                pcm16=b"\x01\x02" * 640,
            )
            assert transcript == "Click Save instead"
            assert audio_res is not None
            assert audio_res.action.kind is ActionKind.NOOP
            assert audio_res.action.reason == "duplex_silent_gate"
            # Silent audio turn MUST NOT overwrite last_goal.
            assert planner._sessions["s-nogp"].last_goal == "Open Notes"

            r2 = await planner.plan(
                TurnContext(
                    "s-nogp",
                    1,
                    2,
                    "Click Save instead",
                    frame,
                    last_pointer_coord=NormCoord(420, 310),
                )
            )
            assert r2.action.kind is ActionKind.CLICK
            assert r2.action.target == NormCoord(420, 310)
            assert "Goal: Click Save instead" in seen_updates[2]["aura_user_text"]
        finally:
            await planner.close()


@pytest.mark.asyncio
async def test_plan_evicts_persistent_ws_before_silent_retry_and_recovers() -> None:
    """R3-P1-2: `plan()` evicts polluted persistent WS before silent retry so fresh WS emits action."""
    ws_connections = 0
    disconnects = 0
    per_ws_updates: list[list[dict[str, Any]]] = []

    async def _handler(ws: Any) -> None:
        nonlocal ws_connections, disconnects
        ws_connections += 1
        conn_id = ws_connections
        conn_updates: list[dict[str, Any]] = []
        per_ws_updates.append(conn_updates)
        conn_saw_silent = False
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
                    # Simulate AURA KV-cache contamination: once a WS connection emits silence,
                    # any subsequent turn on that SAME WS stays stuck returning silence!
                    if conn_saw_silent:
                        await ws.send(json.dumps({"type": "response.listen"}))
                        continue
                    if conn_id == 1:
                        # Step 1 explicit goal initially returns <|silent|> on WS #1.
                        conn_saw_silent = True
                        await ws.send(json.dumps({"type": "response.listen"}))
                        continue
                    if conn_id == 2 and len(conn_updates) == 1:
                        # Fresh WS #2 retry succeeds with move 420,310!
                        assert "aura_system_prompt" in conn_updates[0]
                        assert "Previous turn returned silence" in last_user_text
                        delta = "<|respond|>move 420,310"
                    elif conn_id == 2 and len(conn_updates) == 2:
                        # Steered turn on reused WS #2 initially emits <|silent|>.
                        conn_saw_silent = True
                        await ws.send(json.dumps({"type": "response.listen"}))
                        continue
                    else:
                        # Fresh WS #3 retry for steering succeeds with bare click!
                        assert conn_id == 3
                        assert "aura_system_prompt" in conn_updates[0]
                        assert "has NOT been executed yet" in last_user_text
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

    frame = VirtualDesktopRuntime().capture_frame(1)
    async with websockets.serve(_handler, "127.0.0.1", 0) as backend:
        port = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{port}/v1/realtime?duplex=1",
                profile="aura_silent",
                mode="single",
                action_format="skydive_17",
                persistent_session=True,
                force_respond=False,
                max_parse_retries=0,
            )
        )
        try:
            # 1) Step 1 explicit goal gets silence on WS #1 -> evicts WS #1 -> fresh WS #2 succeeds.
            r1 = await planner.plan(TurnContext("s-evict", 1, 1, "Move to Save", frame))
            assert r1.action.kind is ActionKind.MOVE
            assert r1.action.target == NormCoord(420, 310)
            assert ws_connections == 2
            for _ in range(40):
                if disconnects >= 1:
                    break
                await asyncio.sleep(0.02)
            assert disconnects >= 1

            # 2) Mid-task steer gets silence on WS #2 -> evicts WS #2 -> fresh WS #3 succeeds with bare click.
            r2 = await planner.plan(
                TurnContext(
                    "s-evict",
                    1,
                    2,
                    "Move to Save | Click it now",
                    frame,
                    history=({"action": {"kind": "move", "x": 420, "y": 310}, "ok": True},),
                    steering_text="Click it now",
                    last_pointer_coord=NormCoord(420, 310),
                )
            )
            assert r2.action.kind is ActionKind.CLICK
            assert r2.action.target == NormCoord(420, 310)
            assert ws_connections == 3
            assert per_ws_updates[1][0]["aura_force_respond"] is True
            assert per_ws_updates[2][0]["aura_force_respond"] is True
        finally:
            await planner.close()


@pytest.mark.asyncio
async def test_issue19_skydive_silent_retry_note_distinguishes_websites_vs_native_apps() -> None:
    """Issue #19: `_SKYDIVE_SILENT_RETRY_NOTE` steers foreground browser websites away from Spotlight."""
    assert "{" not in _SKYDIVE_SILENT_RETRY_NOTE and "}" not in _SKYDIVE_SILENT_RETRY_NOTE
    assert "`hold cmd\\npress t\\nrelease`" in _SKYDIVE_SILENT_RETRY_NOTE
    assert "address bar for a website in a foreground browser" in _SKYDIVE_SILENT_RETRY_NOTE
    assert (
        "`hotkey spotlight\\nsleep 300\\ntext <app>\\npress enter` ONLY for a native desktop app"
        in _SKYDIVE_SILENT_RETRY_NOTE
    )

    seen_updates: list[dict[str, Any]] = []
    attempt = 0

    async def _handler(ws: Any) -> None:
        nonlocal attempt
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                seen_updates.append(msg["session"].get("extra_body") or {})
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                attempt += 1
                if attempt == 1:
                    await ws.send(json.dumps({"type": "response.listen"}))
                else:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.output_audio_transcript.delta",
                                "delta": "<|respond|>hold cmd\npress l\nrelease",
                            }
                        )
                    )
                    await ws.send(
                        json.dumps({"type": "response.done", "response": {"status": "completed"}})
                    )

    frame = FrameRecord(
        1, 1000, 1280, 720, b"chrome-jpeg", "d-chrome", window_title="Google Chrome"
    )
    async with websockets.serve(_handler, "127.0.0.1", 0) as backend:
        port = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{port}/v1/realtime?duplex=1",
                profile="aura_silent",
                mode="single",
                action_format="skydive_17",
                persistent_session=True,
                force_respond=False,
                max_parse_retries=0,
            )
        )
        try:
            res = await planner.plan(
                TurnContext("s-issue19", 1, 1, "打开小红书", frame, platform_os="Darwin")
            )
            assert res.action.kind is ActionKind.HOTKEY
            assert res.action.keys == ("cmd", "l")
        finally:
            await planner.close()

    assert len(seen_updates) == 2
    assert "NEVER search a website in Spotlight" in seen_updates[0]["aura_user_text"]
    assert "address bar for a website in a foreground browser" in seen_updates[1]["aura_user_text"]
    assert "ONLY for a native desktop app" in seen_updates[1]["aura_user_text"]
    assert "{" not in seen_updates[1]["aura_user_text"]
    assert "}" not in seen_updates[1]["aura_user_text"]


@pytest.mark.asyncio
async def test_r4_p0_2a_aura_timestamp_tag_gating_silent_retry_prefix_and_fail_closed() -> None:
    """R4-P0-2a: `<N seconds>` strips as silent/prefix while malformed tags fail closed."""
    scripted_deltas: list[str] = [
        # 1) Task with prior progress: `<0 seconds>`, `<1 second>`, `<2.5 seconds>`,
        #    and `<|respond|><0 seconds></|respond|>` settle cleanly to NOOP(duplex_silent_gate).
        "<0 seconds>",
        "<1 second>",
        "<2.5 seconds>",
        "<|respond|><0 seconds></|respond|>",
        # 2) Zero-progress Step 1: `<0 seconds>` triggers silent retry; retry returns prefixed click.
        "<0 seconds>",
        "<0 seconds>\nmove 500,500\nclick",
        # 3) Gateway passive frame: `<0 seconds>` returns wire `turn.silent`.
        "<0 seconds>",
        # 4) Malformed tags: strictly fail closed with PlannerError.
        "<-1 seconds>",
        "<foo seconds>",
        "<abc seconds>",
        "<script>",
        "<1e309 seconds>",
        "move 500,500\n<0 seconds>\nclick",
    ]
    ws_connections = 0
    seen_updates: list[dict[str, Any]] = []

    async def _handler(ws: Any) -> None:
        nonlocal ws_connections
        ws_connections += 1
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                seen_updates.append(msg["session"].get("extra_body") or {})
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                delta = scripted_deltas.pop(0)
                await ws.send(
                    json.dumps({"type": "response.output_audio_transcript.delta", "delta": delta})
                )
                await ws.send(
                    json.dumps({"type": "response.done", "response": {"status": "completed"}})
                )

    rt = VirtualDesktopRuntime()
    frame = rt.capture_frame(1)
    prior_progress = ({"action": {"kind": "open_app", "app": "Calculator"}, "ok": True},)

    async with websockets.serve(_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        duplex_cfg = DuplexSettings(
            ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
            profile="aura_silent",
            mode="single",
            action_format="skydive_17",
            persistent_session=True,
            force_respond=False,
            max_parse_retries=0,
        )
        planner = RealtimeDuplexPlanner(duplex_cfg)
        try:
            # 1) With prior mutating progress, timestamp-only outputs cleanly gate to NOOP.
            for step_no in range(2, 6):
                res = await planner.plan(
                    TurnContext(
                        "s-ts-progress",
                        1,
                        step_no,
                        "Open Calculator",
                        frame,
                        history=prior_progress,
                    )
                )
                assert res.action.kind is ActionKind.NOOP
                assert res.action.reason == "duplex_silent_gate"

            # 2) Zero-progress Step 1 retries on `<0 seconds>` and parses prefixed `<0 seconds>\nmove...`.
            ws_before_retry = ws_connections
            r_retry = await planner.plan(TurnContext("s-ts-retry", 1, 1, "Click CONFIRM", frame))
            assert r_retry.action.kind is ActionKind.CLICK
            assert r_retry.action.target == NormCoord(500, 500)
            assert ws_connections == ws_before_retry + 2
            assert seen_updates[-1]["aura_force_respond"] is True

            # 3) Passive frame through gateway emits `turn.silent` when model returns `<0 seconds>`.
            gw_cfg = AppSettings(
                model=ModelSettings(provider="duplex"),
                duplex=duplex_cfg,
                safety=SafetySettings(mode="autonomous"),
            )
            app = create_gateway_app(gw_cfg, planner=planner)
            server = uvicorn.Server(
                uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
            )
            srv_task = asyncio.create_task(server.serve())
            while not server.started:
                await asyncio.sleep(0.01)
            try:
                gport = server.servers[0].sockets[0].getsockname()[1]
                async with websockets.connect(f"ws://127.0.0.1:{gport}/ws/session") as ws:
                    welcome = json.loads(await ws.recv())
                    assert welcome["type"] == "welcome"
                    await ws.send(
                        json.dumps(
                            {
                                "type": "goal.set",
                                "goal": "Monitor Calculator",
                                "revision": 1,
                                "stream_frames": True,
                            }
                        )
                    )
                    assert json.loads(await ws.recv())["type"] == "goal.ack"
                    await ws.send(
                        json.dumps(
                            {
                                "type": "frame.push",
                                "frame_seq": 2,
                                "captured_ms": frame.captured_ms,
                                "width": frame.width,
                                "height": frame.height,
                                "image_b64": base64.b64encode(frame.jpeg_bytes).decode("ascii"),
                                "digest": frame.digest,
                                "window_title": frame.window_title,
                                "trigger": "passive",
                            }
                        )
                    )
                    assert json.loads(await ws.recv())["type"] == "frame.ack"
                    silent_msg = json.loads(await ws.recv())
                    assert silent_msg["type"] == "turn.silent"
                    assert silent_msg["frame_seq"] == 2
            finally:
                server.should_exit = True
                await srv_task

            # 4) Malformed or interior tags MUST NOT be stripped and MUST fail closed.
            for idx in range(6):
                with pytest.raises(PlannerError, match="invalid Skydive-17 action"):
                    await planner.plan(
                        TurnContext(
                            f"s-ts-bad-{idx}",
                            1,
                            2,
                            "Open Calculator",
                            frame,
                            history=prior_progress,
                        )
                    )
        finally:
            await planner.close()

    assert scripted_deltas == []
