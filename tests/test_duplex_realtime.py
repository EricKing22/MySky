"""Focused realtime full-duplex adapter tests for R3-P0-1 and R3-P1-2."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
from typing import Any

import pytest
import uvicorn
import websockets

from mysky.config import AppSettings, DuplexSettings, ModelSettings, SafetySettings
from mysky.duplex import RealtimeDuplexPlanner
from mysky.gateway import create_gateway_app
from mysky.protocol import ActionKind, FrameRecord, NormCoord, ProtocolError
from mysky.providers import PlannerError, TurnContext
from mysky.runtime import VirtualDesktopRuntime
from mysky.skydive_dsl import SKYDIVE_17_SYSTEM_PROMPT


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
    ]
    commit_count = 0

    async def _handler(ws: Any) -> None:
        nonlocal commit_count
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                commit_count += 1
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

            # stream_audio_turn direct parse forwards last_pointer_coord; prose returns
            # (transcript, None) directly in 1 WS turn with no second retry turn.
            t1, a1 = await planner.stream_audio_turn(
                TurnContext("s-ptr-aud", 1, 2, "Click now", frame, last_pointer_coord=origin),
                pcm16=pcm16,
            )
            assert t1 == "Click now"
            assert a1 is not None and a1.action.kind is ActionKind.CLICK
            assert a1.action.target == origin

            commits_before_prose = commit_count
            t2, a2 = await planner.stream_audio_turn(
                TurnContext(
                    "s-ptr-aud", 1, 3, "Right click after prose", frame, last_pointer_coord=origin
                ),
                pcm16=pcm16,
            )
            assert t2 == "Right click after prose"
            assert a2 is None
            assert commit_count == commits_before_prose + 1
            assert scripted_outputs == []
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
async def test_plan_returns_silent_noop_directly_without_evicting_or_retrying() -> None:
    """`<|silent|>` / `response.listen` returns NOOP(duplex_silent_gate) in 1 turn without WS eviction."""
    ws_connections = 0
    disconnects = 0
    commit_count = 0
    seen_updates: list[dict[str, Any]] = []

    async def _handler(ws: Any) -> None:
        nonlocal ws_connections, disconnects, commit_count
        ws_connections += 1
        try:
            async for raw in ws:
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "session.update":
                    eb = msg["session"].get("extra_body") or {}
                    seen_updates.append(eb)
                    await ws.send(
                        json.dumps({"type": "session.updated", "session": msg["session"]})
                    )
                elif mtype == "input_audio_buffer.commit":
                    commit_count += 1
                    if commit_count in (1, 2):
                        await ws.send(json.dumps({"type": "response.listen"}))
                        continue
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
        finally:
            disconnects += 1

    frame = VirtualDesktopRuntime().capture_frame(1)
    async with websockets.serve(_handler, "127.0.0.1", 0) as backend:
        port = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{port}/v1/realtime?duplex=1",
                profile="aura_silent",
                action_format="skydive_17",
                persistent_session=True,
                force_respond=False,
                max_parse_retries=0,
            )
        )
        try:
            # 1) Step 1 explicit goal receiving silence returns NOOP directly in 1 turn (no eviction).
            r1 = await planner.plan(TurnContext("s-no-evict", 1, 1, "Move to Save", frame))
            assert r1.action.kind is ActionKind.NOOP
            assert r1.action.reason == "duplex_silent_gate"
            assert ws_connections == 1
            assert disconnects == 0
            assert commit_count == 1
            assert "aura_system_prompt" in seen_updates[0]

            # 2) Mid-task steer receiving silence sets aura_force_respond=True and still returns
            #    NOOP directly in 1 turn without evicting or retrying on the persistent WS.
            r2 = await planner.plan(
                TurnContext(
                    "s-no-evict",
                    1,
                    2,
                    "Move to Save | Click it now",
                    frame,
                    history=({"action": {"kind": "move", "x": 420, "y": 310}, "ok": True},),
                    steering_text="Click it now",
                    last_pointer_coord=NormCoord(420, 310),
                )
            )
            assert r2.action.kind is ActionKind.NOOP
            assert r2.action.reason == "duplex_silent_gate"
            assert ws_connections == 1
            assert disconnects == 0
            assert commit_count == 2
            assert seen_updates[1]["aura_force_respond"] is True
            assert "aura_system_prompt" not in seen_updates[1]

            # 3) Next turn reuses the exact same persistent WS #1 and resolves bare click cleanly.
            r3 = await planner.plan(
                TurnContext(
                    "s-no-evict",
                    1,
                    3,
                    "Move to Save | Click it now",
                    frame,
                    history=({"action": {"kind": "move", "x": 420, "y": 310}, "ok": True},),
                    steering_text="Click it now",
                    last_pointer_coord=NormCoord(420, 310),
                )
            )
            assert r3.action.kind is ActionKind.CLICK
            assert r3.action.target == NormCoord(420, 310)
            assert ws_connections == 1
            assert disconnects == 0
            assert commit_count == 3
        finally:
            await planner.close()


@pytest.mark.asyncio
async def test_issue19_skydive_prompt_distinguishes_websites_and_silent_returns_noop() -> None:
    """Issue #19: Skydive user prompt keeps website guidance while silence returns NOOP in 1 turn."""
    seen_updates: list[dict[str, Any]] = []
    ws_connections = 0
    attempt = 0

    async def _handler(ws: Any) -> None:
        nonlocal ws_connections, attempt
        ws_connections += 1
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
                action_format="skydive_17",
                persistent_session=True,
                force_respond=False,
                max_parse_retries=0,
            )
        )
        try:
            r1 = await planner.plan(
                TurnContext("s-issue19", 1, 1, "打开小红书", frame, platform_os="Darwin")
            )
            assert r1.action.kind is ActionKind.NOOP
            assert r1.action.reason == "duplex_silent_gate"
            assert len(seen_updates) == 1
            assert ws_connections == 1

            r2 = await planner.plan(
                TurnContext("s-issue19", 1, 2, "打开小红书", frame, platform_os="Darwin")
            )
            assert r2.action.kind is ActionKind.HOTKEY
            assert r2.action.keys == ("cmd", "l")
            assert ws_connections == 1
        finally:
            await planner.close()

    assert len(seen_updates) == 2
    assert "NEVER search a website in Spotlight" in seen_updates[0]["aura_user_text"]
    assert "{" not in seen_updates[0]["aura_user_text"]
    assert "}" not in seen_updates[0]["aura_user_text"]
    assert "{" not in seen_updates[1]["aura_user_text"]
    assert "}" not in seen_updates[1]["aura_user_text"]


@pytest.mark.asyncio
async def test_r4_p0_2a_aura_timestamp_tag_gating_silent_noop_prefix_and_fail_closed() -> None:
    """R4-P0-2a: `<N seconds>` strips as silent/prefix while malformed tags fail closed."""
    scripted_deltas: list[str] = [
        # 1) Task with prior progress: `<0 seconds>`, `<1 second>`, `<2.5 seconds>`,
        #    and `<|respond|><0 seconds></|respond|>` settle cleanly to NOOP(duplex_silent_gate).
        "<0 seconds>",
        "<1 second>",
        "<2.5 seconds>",
        "<|respond|><0 seconds></|respond|>",
        # 2) Zero-progress Step 1: `<0 seconds>` returns NOOP directly in 1 turn without eviction;
        #    subsequent turn on the same WS parses prefixed `<0 seconds>\nmove 500,500\nclick`.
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

            # 2) Zero-progress Step 1 returns NOOP on `<0 seconds>` without evicting WS;
            #    next turn on same WS parses prefixed `<0 seconds>\nmove...`.
            ws_before = ws_connections
            r_silent = await planner.plan(TurnContext("s-ts-retry", 1, 1, "Click CONFIRM", frame))
            assert r_silent.action.kind is ActionKind.NOOP
            assert r_silent.action.reason == "duplex_silent_gate"
            assert ws_connections == ws_before + 1

            r_prefixed = await planner.plan(TurnContext("s-ts-retry", 1, 2, "Click CONFIRM", frame))
            assert r_prefixed.action.kind is ActionKind.CLICK
            assert r_prefixed.action.target == NormCoord(500, 500)
            assert ws_connections == ws_before + 1
            assert "aura_system_prompt" not in seen_updates[-1]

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


async def _wait_uvicorn_started(
    server: uvicorn.Server, srv_task: asyncio.Task[None], *, timeout_s: float = 5.0
) -> None:
    deadline = asyncio.get_running_loop().time() + timeout_s
    while not server.started:
        if srv_task.done():
            exc = None if srv_task.cancelled() else srv_task.exception()
            raise RuntimeError(f"uvicorn test server exited before starting: {exc!r}") from exc
        if asyncio.get_running_loop().time() >= deadline:
            server.should_exit = True
            srv_task.cancel()
            with contextlib.suppress(BaseException):
                await srv_task
            raise RuntimeError("Timed out waiting for uvicorn test server to start")
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_exp2_p1_2_gateway_realtime_suppresses_hallucinations() -> None:
    """EXP2-P1-2: Real Gateway + RealtimeDuplexPlanner suppresses whitelisted fillers without false positives."""
    suppressed_audio_cases: list[tuple[str, str, str, bool]] = [
        ("utt-thai-en", "เอ็น", "<|respond|>Sure, noted!", False),
        ("utt-thai-en-dot", "เอ็น.", "<|respond|>move 110,220\nclick", False),
        ("utt-thai-er", "เอ่อ", "<|respond|>Okay!", False),
        ("utt-thai-uem", "อืม", "<|respond|>move 130,230\nclick", True),
        ("utt-thai-ue-rep", "อือออ", "<|respond|>Sure!", True),
        ("utt-cn-en", "嗯。", "<|respond|>move 120,340\nclick", False),
        ("utt-cn-rep", "嗯嗯嗯！", "<|respond|>move 220,240\nclick", True),
        ("utt-en-hmm", "hmm...", "<|respond|>Hmm okay.", True),
        ("utt-ja-n", "ん", "<|respond|>move 140,240\nclick", False),
        ("utt-ko-eung", "응", "<|respond|>Sure!", True),
        ("utt-ru-em", "эм", "<|respond|>move 150,250\nclick", False),
        ("utt-ar-em", "إم", "<|respond|>Okay!", True),
        ("utt-hi-hmm", "हम्म", "<|respond|>move 160,260\nclick", False),
    ]
    positive_steer_cases: list[tuple[str, str, str, str]] = [
        ("utt-ja-stop", "ストップ", "<|respond|>stop", "done"),
        ("utt-ja-yamete", "やめて", "<|respond|>stop", "done"),
        ("utt-ko-cancel", "취소", "<|respond|>stop", "done"),
        ("utt-ko-stop", "멈춰", "<|respond|>stop", "done"),
        ("utt-ru-stop", "стоп", "<|respond|>stop", "done"),
        ("utt-ru-cancel", "отмена", "<|respond|>stop", "done"),
        ("utt-th-stop", "หยุด", "<|respond|>stop", "done"),
        ("utt-ja-scroll", "スクロール", "<|respond|>scroll -5", "scroll"),
        ("utt-ko-scroll", "스크롤", "<|respond|>scroll -5", "scroll"),
        ("utt-ru-down", "вниз", "<|respond|>scroll -5", "scroll"),
        ("utt-brand-hm", "H&M", "<|respond|>scroll -3", "scroll"),
        ("utt-th-khrap", "ครับ", "<|respond|>scroll -2", "scroll"),
        ("utt-ja-ee", "ええ", "<|respond|>scroll -2", "scroll"),
        ("utt-cn-down", "下", "<|respond|>scroll -5", "scroll"),
        ("utt-ko-long", "아래로 스크롤해 주세요", "<|respond|>scroll -4", "scroll"),
    ]
    scripted_turns: list[tuple[str | None, str]] = [
        # 1) Initial active plan turn opens persistent WS #1 and sets last_goal = "打开 Bilibili".
        (None, "<|respond|>move 500,500\nclick"),
        # 2..14) Whitelisted active fillers/hallucinations (mix of prose and action Stage-1).
        *((transcript, delta) for _, transcript, delta, _ in suppressed_audio_cases),
        # 15) Subsequent turn.request confirms unpolluted goal/steering on SAME persistent WS #1.
        (None, "<|respond|>scroll -3"),
        # 16..30) Real foreign stop/scroll commands, H&M, ครับ, ええ, CN/KR commands MUST steer cleanly.
        *((transcript, delta) for _, transcript, delta, _ in positive_steer_cases),
        # 31) Deterministic stop phrase ("停") is NOT suppressed and sets is_stop=True.
        ("停", "<|respond|>stop"),
        # 32) Idle stream_audio_turn (active=False, empty goal) does NOT suppress "啊".
        ("啊", "<|respond|>move 100,100\nclick"),
    ]
    ws_connections = 0
    commit_count = 0
    seen_updates: list[dict[str, Any]] = []

    async def _handler(ws: Any) -> None:
        nonlocal ws_connections, commit_count
        ws_connections += 1
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                seen_updates.append(msg["session"].get("extra_body") or {})
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                commit_count += 1
                transcript, delta = scripted_turns.pop(0)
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

    rt = VirtualDesktopRuntime()
    frame = rt.capture_frame(1)
    frame_b64 = base64.b64encode(frame.jpeg_bytes).decode("ascii")
    pcm_b64 = base64.b64encode(b"\x01\x02" * 640).decode("ascii")

    async with websockets.serve(_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        duplex_cfg = DuplexSettings(
            ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
            profile="aura_silent",
            action_format="skydive_17",
            persistent_session=True,
            native_audio_input=True,
            max_parse_retries=1,
        )
        planner = RealtimeDuplexPlanner(duplex_cfg)
        close_calls: list[str] = []
        plan_contexts: list[TurnContext] = []
        orig_on_close = planner.on_session_close
        orig_plan = planner.plan

        def _spy_on_close(session_id: str) -> None:
            close_calls.append(session_id)
            orig_on_close(session_id)

        async def _spy_plan(ctx: TurnContext) -> Any:
            plan_contexts.append(ctx)
            return await orig_plan(ctx)

        planner.on_session_close = _spy_on_close  # type: ignore[method-assign]
        planner.plan = _spy_plan  # type: ignore[method-assign]

        gw_cfg = AppSettings(
            model=ModelSettings(provider="duplex"),
            duplex=duplex_cfg,
            safety=SafetySettings(mode="autonomous"),
        )
        app = create_gateway_app(gw_cfg, planner=planner)
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        srv_task = asyncio.create_task(server.serve())
        await _wait_uvicorn_started(server, srv_task)
        try:
            gport = server.servers[0].sockets[0].getsockname()[1]
            async with websockets.connect(f"ws://127.0.0.1:{gport}/ws/session") as ws:
                welcome = json.loads(await ws.recv())
                assert welcome["type"] == "welcome"
                sid = welcome["session_id"]

                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.set",
                            "goal": "打开 Bilibili",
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
                            "frame_seq": 1,
                            "captured_ms": frame.captured_ms,
                            "width": frame.width,
                            "height": frame.height,
                            "image_b64": frame_b64,
                            "digest": frame.digest,
                            "window_title": frame.window_title,
                            "trigger": "active",
                        }
                    )
                )
                assert json.loads(await ws.recv())["type"] == "frame.ack"

                # Run Step 1 plan so persistent WS #1 is active with last_goal == "打开 Bilibili".
                await ws.send(json.dumps({"type": "turn.request", "revision": 1, "frame_seq": 1}))
                step1 = json.loads(await ws.recv())
                assert step1["type"] == "action.proposal"
                assert step1["action"]["action"] == "click"
                assert ws_connections == 1
                assert planner._sessions[sid].last_goal == "打开 Bilibili"

                # Feed all 13 whitelisted fillers/hallucinations (mix of auto_plan=False/True).
                commits_before = commit_count
                for idx, (utt_id, _text, _delta, auto_plan) in enumerate(
                    suppressed_audio_cases, start=1
                ):
                    await ws.send(
                        json.dumps(
                            {
                                "type": "audio.chunk",
                                "revision": 1,
                                "pcm16_b64": pcm_b64,
                                "sample_rate": 16000,
                                "utterance_id": utt_id,
                            }
                        )
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "type": "audio.commit",
                                "revision": 1,
                                "utterance_id": utt_id,
                                "auto_steer": True,
                                "auto_plan": auto_plan,
                            }
                        )
                    )
                    final_msg = json.loads(await ws.recv())
                    assert final_msg == {
                        "type": "transcript.final",
                        "text": "",
                        "suppressed": True,
                        "is_stop": False,
                        "utterance_id": utt_id,
                        "revision": 1,
                        "native_audio": True,
                        "applied_steer": False,
                    }
                    # Zero parse retries (1 commit per utterance), zero cache/last_goal pollution, zero WS eviction.
                    assert commit_count == commits_before + idx
                    assert planner.utterance_cache.get(sid, 1, utt_id) is None
                    assert planner._sessions[sid].last_goal == "打开 Bilibili"
                    assert close_calls == []
                    assert ws_connections == 1

                # Next turn.request proves Gateway session.goal & pending_steering stayed intact.
                await ws.send(json.dumps({"type": "turn.request", "revision": 1, "frame_seq": 1}))
                step2 = json.loads(await ws.recv())
                assert step2["type"] == "action.proposal"
                assert step2["action"]["action"] == "scroll"
                assert plan_contexts[-1].goal == "打开 Bilibili"
                assert plan_contexts[-1].steering_text == ""
                assert "[Live user steering]" not in seen_updates[-1]["aura_user_text"]
                for bad in ("เอ็น", "เอ่อ", "อืม", "อือ", "嗯", "hmm", "эм", "إم", "हम्म"):
                    assert bad not in seen_updates[-1]["aura_user_text"]
                assert close_calls == []
                assert ws_connections == 1

                # Positive controls: all 10 multilingual commands + H&M + ครับ + ええ + CN/KR steer cleanly.
                for utt_id, expected_text, _delta, expected_action in positive_steer_cases:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "audio.chunk",
                                "revision": 1,
                                "pcm16_b64": pcm_b64,
                                "sample_rate": 16000,
                                "utterance_id": utt_id,
                            }
                        )
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "type": "audio.commit",
                                "revision": 1,
                                "utterance_id": utt_id,
                                "auto_steer": True,
                                "auto_plan": True,
                            }
                        )
                    )
                    pos_final = json.loads(await ws.recv())
                    assert pos_final["type"] == "transcript.final"
                    assert pos_final["suppressed"] is False, expected_text
                    assert pos_final["text"] == expected_text
                    assert pos_final["applied_steer"] is True, expected_text
                    assert pos_final["is_stop"] is False
                    pos_prop = json.loads(await ws.recv())
                    assert pos_prop["type"] == "action.proposal"
                    assert pos_prop["action"]["action"] == expected_action
                    assert planner.utterance_cache.get(sid, 1, utt_id) == expected_text

                # Deterministic stop phrase ("停") is NOT suppressed and sets is_stop=True.
                await ws.send(
                    json.dumps(
                        {
                            "type": "audio.chunk",
                            "revision": 1,
                            "pcm16_b64": pcm_b64,
                            "sample_rate": 16000,
                            "utterance_id": "utt-stop",
                        }
                    )
                )
                await ws.send(
                    json.dumps(
                        {
                            "type": "audio.commit",
                            "revision": 1,
                            "utterance_id": "utt-stop",
                            "auto_steer": True,
                            "auto_plan": True,
                        }
                    )
                )
                stop_final = json.loads(await ws.recv())
                assert stop_final["suppressed"] is False
                assert stop_final["is_stop"] is True
                assert stop_final["text"] == "停"
                assert stop_final["applied_steer"] is False

            # Idle check (active=False, empty ctx.goal): "啊" is NOT suppressed by stream_audio_turn.
            idle_t, idle_res = await planner.stream_audio_turn(
                TurnContext("s-idle-ok", 1, 0, "", frame, utterance_id="utt-idle-ah"),
                pcm16=b"\x01\x02" * 640,
            )
            assert idle_t == "啊"
            assert idle_res is not None and idle_res.action.kind is ActionKind.CLICK
            assert planner.utterance_cache.get("s-idle-ok", 1, "utt-idle-ah") == "啊"
        finally:
            server.should_exit = True
            await srv_task
            await planner.close()

    assert scripted_turns == []


@pytest.mark.asyncio
async def test_r5_p2_2_parse_retry_note_guides_completed_goal_to_stop_and_done() -> None:
    """R5-P2-2: `_parse_retry_note` steers completed-screen parse retries cleanly to DONE."""
    # Verify retry-note error wording stays out of SKYDIVE_17_SYSTEM_PROMPT.
    assert "Previous output failed Skydive-17 validation" not in SKYDIVE_17_SYSTEM_PROMPT

    scripted_deltas: list[str] = [
        # Skydive-17 Case 1: bare URL prose -> retry emits `stop` -> ActionKind.DONE.
        "<|respond|>bilibili.com",
        "<|respond|>stop",
        # Skydive-17 Case 2: status prose -> retry emits `stop` -> ActionKind.DONE.
        "<|respond|>launch success",
        "<|respond|>stop",
        # JSON mode Case 3: status prose -> retry emits `{"action": "done"}` -> ActionKind.DONE.
        "<|respond|>launch success",
        '<|respond|>{"action": "done"}',
    ]
    seen_updates: list[dict[str, Any]] = []

    async def _handler(ws: Any) -> None:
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

    frame = FrameRecord(1, 1000, 1280, 720, b"bili-jpeg", "d-bili", window_title="Bilibili")
    async with websockets.serve(_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        skydive_planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                profile="aura_silent",
                action_format="skydive_17",
                persistent_session=True,
                max_parse_retries=1,
            )
        )
        json_planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                profile="aura_silent",
                action_format="json",
                persistent_session=True,
                max_parse_retries=1,
            )
        )
        try:
            skydive_note = skydive_planner._parse_retry_note(ProtocolError("bad"))
            assert skydive_note == (
                "Previous output failed Skydive-17 validation (bad). "
                "Output ONLY valid Skydive-17 command line(s) (or `stop` if done)."
            )
            assert "{" not in skydive_note and "}" not in skydive_note

            json_note = json_planner._parse_retry_note(ProtocolError("bad"))
            assert json_note == (
                "Previous output failed schema validation (bad). "
                "Output ONLY one valid mysky.v1 JSON action object."
            )

            r_url = await skydive_planner.plan(
                TurnContext("s-r5-url", 1, 2, "打开 Bilibili", frame)
            )
            assert r_url.action.kind is ActionKind.DONE
            assert r_url.action.reason == "skydive_stop"
            assert (
                "Output ONLY valid Skydive-17 command line(s) (or `stop` if done)."
                in seen_updates[-1]["aura_user_text"]
            )

            r_ok = await skydive_planner.plan(TurnContext("s-r5-ok", 1, 2, "打开 Bilibili", frame))
            assert r_ok.action.kind is ActionKind.DONE
            assert r_ok.action.reason == "skydive_stop"

            r_json = await json_planner.plan(TurnContext("s-r5-json", 1, 2, "打开 Bilibili", frame))
            assert r_json.action.kind is ActionKind.DONE
            assert (
                "Output ONLY one valid mysky.v1 JSON action object."
                in seen_updates[-1]["aura_user_text"]
            )
        finally:
            await skydive_planner.close()
            await json_planner.close()

    assert scripted_deltas == []


@pytest.mark.asyncio
async def test_duplex_parse_retry_default_zero_fails_fast_and_opt_in_retries_once() -> None:
    """Default `max_parse_retries=0` fails fast in 1 turn; opt-in `1` retries once; audio never retries."""
    assert DuplexSettings().max_parse_retries == 0
    assert ModelSettings().max_parse_retries == 1

    scripted_turns: list[tuple[str | None, str]] = [
        # 1) Default max_parse_retries=0: fails fast in 1 WS turn with PlannerError.
        (None, "<|respond|>Sure, clicking now!"),
        # 2) Explicit max_parse_retries=1: retries once and succeeds.
        (None, "<|respond|>Sure, clicking now!"),
        (None, "<|respond|>move 500,500\nclick"),
        # 3) stream_audio_turn on invalid action output: returns (transcript, None) in 1 WS turn
        #    even when max_parse_retries=1.
        ("Open Settings", "<|respond|>Sure, opening Settings!"),
    ]
    commit_count = 0

    async def _handler(ws: Any) -> None:
        nonlocal commit_count
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                commit_count += 1
                transcript, delta = scripted_turns.pop(0)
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
    async with websockets.serve(_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        default_planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                profile="aura_silent",
                action_format="skydive_17",
            )
        )
        opt_in_planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                profile="aura_silent",
                action_format="skydive_17",
                max_parse_retries=1,
            )
        )
        try:
            with pytest.raises(PlannerError, match="invalid Skydive-17 action"):
                await default_planner.plan(TurnContext("s-fail-fast", 1, 1, "Click CONFIRM", frame))
            assert commit_count == 1

            r_opt = await opt_in_planner.plan(TurnContext("s-opt-in", 1, 1, "Click CONFIRM", frame))
            assert r_opt.action.kind is ActionKind.CLICK
            assert r_opt.action.target == NormCoord(500, 500)
            assert commit_count == 3

            t_aud, r_aud = await opt_in_planner.stream_audio_turn(
                TurnContext("s-opt-in", 1, 2, "Click CONFIRM", frame),
                pcm16=b"\x01\x02" * 640,
            )
            assert t_aud == "Open Settings"
            assert r_aud is None
            assert commit_count == 4
            assert opt_in_planner._sessions["s-opt-in"].last_goal == "Click CONFIRM"
        finally:
            await default_planner.close()
            await opt_in_planner.close()

    assert scripted_turns == []
