"""Unit and live mock-WebSocket integration tests for full-duplex Omni adapters."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
import uvicorn
import websockets
from fastapi.testclient import TestClient

from mysky.client import MySkyController
from mysky.config import AppSettings, ModelSettings, SafetySettings
from mysky.duplex import DuplexSettings, RealtimeDuplexPlanner, UtteranceCache, is_silent_output
from mysky.duplex.bench import run_duplex_bench
from mysky.gateway import create_gateway_app
from mysky.protocol import ActionKind
from mysky.providers import ScriptedPlanner, TurnContext
from mysky.runtime import VirtualDesktopRuntime


def test_silent_token_detection_and_utterance_cache_lifecycle() -> None:
    assert is_silent_output("") is True
    assert is_silent_output("<|silent|>") is True
    assert is_silent_output("  <|LISTEN|> ") is True
    assert is_silent_output('{"action":"click","x":1,"y":1}') is False

    cache = UtteranceCache(max_entries=4)
    cache.put("s1", 1, "utt-1", "Click CONFIRM")
    assert cache.get("s1", 1, "utt-1") == "Click CONFIRM"
    assert cache.get("s1", 2, "utt-1") is None

    # Session invalidation clears s1 without affecting s2.
    cache.put("s2", 1, "utt-a", "Other session")
    removed = cache.invalidate_session("s1")
    assert removed == 1
    assert cache.get("s1", 1, "utt-1") is None
    assert cache.get("s2", 1, "utt-a") == "Other session"


def test_duplex_settings_reject_invalid_profile_or_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MYSKY_DUPLEX_PROFILE", "bad_profile")
    with pytest.raises(ValueError, match="MYSKY_DUPLEX_PROFILE"):
        DuplexSettings.from_env()
    monkeypatch.delenv("MYSKY_DUPLEX_PROFILE")

    monkeypatch.setenv("MYSKY_DUPLEX_MODE", "triple")
    with pytest.raises(ValueError, match="MYSKY_DUPLEX_MODE"):
        DuplexSettings.from_env()


@pytest.mark.asyncio
async def test_aura_silent_profile_protocol_skips_session_created_and_caches_utterance() -> None:
    captured_turns: list[list[dict[str, Any]]] = []

    async def handler(ws: Any) -> None:
        turn_msgs: list[dict[str, Any]] = []
        captured_turns.append(turn_msgs)
        # Emit session.created upon connect; client must skip it and wait for session.updated.
        await ws.send(json.dumps({"type": "session.created", "session": {"ready": True}}))
        async for raw in ws:
            msg = json.loads(raw)
            turn_msgs.append(msg)
            mtype = msg.get("type")
            if mtype == "session.update":
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "response.create":
                if any(m.get("type") == "input_audio_buffer.append" for m in turn_msgs):
                    await ws.send(
                        json.dumps(
                            {
                                "type": "conversation.item.input_audio_transcription.completed",
                                "transcript": "Click the green CONFIRM button",
                            }
                        )
                    )
                    reply = json.dumps({"action": "click", "x": 500, "y": 500, "label": "CONFIRM"})
                else:
                    reply = json.dumps({"action": "done", "reason": "Reused cached ASR text"})
                await ws.send(json.dumps({"type": "response.text.delta", "delta": reply}))
                await ws.send(
                    json.dumps({"type": "response.done", "response": {"status": "completed"}})
                )

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        cfg = DuplexSettings(
            ws_url=f"ws://127.0.0.1:{port}/v1/realtime?duplex=1",
            model="aura-test-model",
            profile="aura_silent",
            mode="single",
            temperature=0.0,
            force_respond=True,
        )
        planner = RealtimeDuplexPlanner(cfg)
        rt = VirtualDesktopRuntime()
        frame1 = rt.capture_frame(1)

        # Step 1: uploads audio once and caches decoded ASR text
        r1 = await planner.plan(
            TurnContext(
                session_id="sess-1",
                revision=1,
                step=1,
                goal="voice turn",
                frame=frame1,
                utterance_id="utt-42",
                audio_pcm16=b"\x01\x02" * 160,
            )
        )
        assert r1.action.kind is ActionKind.CLICK
        assert len(planner.utterance_cache) == 1

        # Step 2: same utterance_id reuses cached ASR text and skips audio re-upload
        r2 = await planner.plan(
            TurnContext(
                session_id="sess-1",
                revision=1,
                step=2,
                goal="voice turn",
                frame=rt.capture_frame(2),
                utterance_id="utt-42",
                audio_pcm16=b"\x01\x02" * 160,
            )
        )
        assert r2.action.kind is ActionKind.DONE

        # Verify wire payloads strictly adhere to aura_silent contract
        assert len(captured_turns) == 2
        turn1_types = [m["type"] for m in captured_turns[0]]
        turn2_types = [m["type"] for m in captured_turns[1]]
        assert "input_audio_buffer.append" in turn1_types
        assert "input_audio_buffer.append" not in turn2_types

        turn1_resp = next(m for m in captured_turns[0] if m["type"] == "response.create")[
            "response"
        ]
        turn2_resp = next(m for m in captured_turns[1] if m["type"] == "response.create")[
            "response"
        ]
        assert turn1_resp["modalities"] == ["text"]
        assert turn1_resp["aura_force_respond"] is True
        assert turn1_resp["temperature"] == 0.0
        assert "Click the green CONFIRM button" in turn2_resp["aura_user_text"]

        # Revision reset invalidates the cached utterance immediately
        planner.on_revision_reset("sess-1", revision=2)
        assert planner.utterance_cache.get("sess-1", 1, "utt-42") is None


@pytest.mark.asyncio
async def test_minicpm_tdm_silent_gate_and_dual_grounding_mode() -> None:
    async def handler(ws: Any) -> None:
        item_text = ""
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "conversation.item.create":
                item_text = msg["item"]["content"][0]["text"]
            elif mtype == "response.create":
                delta = "<|listen|>" if "IDLE_SCREEN" in item_text else "Click CONFIRM now"
                await ws.send(json.dumps({"type": "response.text.delta", "delta": delta}))
                await ws.send(
                    json.dumps({"type": "response.done", "response": {"status": "completed"}})
                )

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        grounder = ScriptedPlanner()
        cfg = DuplexSettings(
            ws_url=f"ws://127.0.0.1:{port}/v1/realtime?duplex=1",
            model="minicpm-tdm-test",
            profile="minicpm_tdm",
            mode="dual",
        )
        planner = RealtimeDuplexPlanner(cfg, grounding_planner=grounder)
        rt = VirtualDesktopRuntime()
        frame = rt.capture_frame(1)

        # Silent gate must short-circuit as NOOP without calling grounding_planner
        silent_res = await planner.plan(
            TurnContext(session_id="s-dual", revision=1, step=1, goal="IDLE_SCREEN", frame=frame)
        )
        assert silent_res.action.kind is ActionKind.NOOP
        assert silent_res.action.reason == "duplex_silent_gate"

        # Actionable turn delegates precision coordinates to ScriptedPlanner
        action_res = await planner.plan(
            TurnContext(session_id="s-dual", revision=1, step=1, goal="Run task", frame=frame)
        )
        assert action_res.action.kind is ActionKind.CLICK
        assert action_res.action.target is not None
        assert action_res.action.target.x == 500
        assert action_res.action.target.y == 500
        assert "+mock-scripted" in action_res.model


@pytest.mark.asyncio
async def test_offline_duplex_bench_single_and_dual_profiles() -> None:
    single_aura = await run_duplex_bench(profile="aura_silent", mode="single")
    assert single_aura["silent_gate_noop"] is True
    assert single_aura["confirm_clicks"] == 1
    assert single_aura["audio_uploads"] == 1
    assert single_aura["utterance_cache_entries"] == 1
    assert single_aura["step1_action"] == "click"
    assert single_aura["step2_action"] == "done"

    dual_tdm = await run_duplex_bench(profile="minicpm_tdm", mode="dual")
    assert dual_tdm["silent_gate_noop"] is True
    assert dual_tdm["confirm_clicks"] == 1
    assert dual_tdm["audio_uploads"] == 1
    assert dual_tdm["utterance_cache_entries"] == 1
    assert dual_tdm["step1_action"] == "click"
    assert dual_tdm["step2_action"] == "done"


def test_gateway_healthz_reports_duplex_metadata() -> None:
    cfg = AppSettings(
        model=ModelSettings(provider="duplex"),
        duplex=DuplexSettings(profile="aura_silent", mode="dual", model="duplex-omni"),
    )
    app = create_gateway_app(cfg)
    with TestClient(app) as client:
        data = client.get("/healthz").json()
        assert data["ok"] is True
        assert data["provider"] == "duplex"
        assert data["duplex_profile"] == "aura_silent"
        assert data["duplex_mode"] == "dual"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "done_event",
    [
        {"type": "response.done", "response": {"status": "cancelled"}},
        {"type": "response.done", "response": {"status": "failed"}},
        {"type": "response.done", "response": {"status": "incomplete"}},
        {"type": "response.done", "response": {"status": None}},
        {"type": "response.done", "response": {"status": ""}},
        {"type": "response.done", "response": {"status": False}},
        {"type": "response.done", "response": {}},
        {"type": "response.done"},
    ],
)
async def test_non_completed_response_status_blocks_click_with_clean_close(
    done_event: dict[str, Any],
) -> None:
    close_codes: list[int | None] = []

    async def bad_status_handler(ws: Any) -> None:
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "response.create":
                await ws.send(
                    json.dumps(
                        {
                            "type": "response.text.delta",
                            "delta": json.dumps(
                                {"action": "click", "x": 500, "y": 500, "label": "CONFIRM"}
                            ),
                        }
                    )
                )
                await ws.send(json.dumps(done_event))
        close_code = getattr(ws, "close_code", None)
        if close_code is None and getattr(ws, "protocol", None) is not None:
            close_code = ws.protocol.close_code
        close_codes.append(close_code)

    async with websockets.serve(bad_status_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        cfg = AppSettings(
            model=ModelSettings(provider="duplex"),
            duplex=DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                model="aura-status-test",
                profile="aura_silent",
                mode="single",
            ),
            safety=SafetySettings(mode="autonomous"),
        )
        app = create_gateway_app(cfg)
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        task = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.01)
        try:
            gport = server.servers[0].sockets[0].getsockname()[1]
            rt = VirtualDesktopRuntime()
            ctrl = MySkyController(rt, cfg)
            summary = await ctrl.run_goal(
                "Click CONFIRM", gateway_url=f"ws://127.0.0.1:{gport}/ws/session"
            )
            assert summary.completed is False
            assert "explicit completed status" in summary.reason
            assert rt.buttons[0].clicked_count == 0
        finally:
            server.should_exit = True
            await task
    assert close_codes == [1000]


def test_utterance_cache_purged_on_same_revision_cancel_and_disconnect() -> None:
    planner = RealtimeDuplexPlanner(DuplexSettings(model="cache-test"))
    app = create_gateway_app(AppSettings(model=ModelSettings(provider="duplex")), planner=planner)

    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            welcome = ws.receive_json()
            sid = welcome["session_id"]
            ws.send_json({"type": "goal.set", "goal": "Open app", "revision": 1})
            assert ws.receive_json()["type"] == "goal.ack"
            planner.utterance_cache.put(sid, 1, "utt-1", "synthetic-old")
            assert planner.utterance_cache.get(sid, 1, "utt-1") == "synthetic-old"

            # Same-revision cancel must purge cached utterance immediately.
            ws.send_json({"type": "goal.cancel", "revision": 1})
            cancelled = ws.receive_json()
            assert cancelled["type"] == "goal.cancelled"
            assert planner.utterance_cache.get(sid, 1, "utt-1") is None

            # Re-populate cache, then disconnect: session close must purge all entries.
            planner.utterance_cache.put(sid, 2, "utt-2", "synthetic-next")
            assert len(planner.utterance_cache) == 1

        assert len(planner.utterance_cache) == 0


@pytest.mark.asyncio
async def test_response_id_mismatch_is_rejected_while_matching_id_succeeds() -> None:
    from mysky.providers import PlannerError

    cases: list[tuple[dict[str, Any], bool]] = [
        ({"type": "response.done", "response": {"status": "completed", "id": "resp-A"}}, True),
        (
            {
                "type": "response.done",
                "response_id": "resp-A",
                "response": {"status": "completed", "id": "resp-A"},
            },
            True,
        ),
        ({"type": "response.done", "response": {"status": "completed", "id": "resp-B"}}, False),
        ({"type": "response.done", "response": {"status": "completed"}}, False),
        (
            {
                "type": "response.done",
                "response_id": "resp-A",
                "response": {"status": "completed", "id": "resp-B"},
            },
            False,
        ),
    ]

    for done_payload, expect_ok in cases:
        close_codes: list[int | None] = []

        async def handler(
            ws: Any,
            terminal: dict[str, Any] = done_payload,
            codes: list[int | None] = close_codes,
        ) -> None:
            async for raw in ws:
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "session.update":
                    await ws.send(json.dumps({"type": "session.updated"}))
                elif mtype == "response.create":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.output_text.delta",
                                "response_id": "resp-A",
                                "delta": '{"action":"click","x":500,"y":500}',
                            }
                        )
                    )
                    await ws.send(json.dumps(terminal))
            code = getattr(ws, "close_code", None)
            if code is None and getattr(ws, "protocol", None) is not None:
                code = ws.protocol.close_code
            codes.append(code)

        async with websockets.serve(handler, "127.0.0.1", 0) as backend:
            bport = backend.sockets[0].getsockname()[1]
            planner = RealtimeDuplexPlanner(
                DuplexSettings(ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1")
            )
            frame = VirtualDesktopRuntime().capture_frame(1)
            ctx = TurnContext("s-id", 1, 1, "Click", frame)
            if expect_ok:
                res = await planner.plan(ctx)
                assert res.action.kind is ActionKind.CLICK
            else:
                with pytest.raises(PlannerError):
                    await planner.plan(ctx)
            await planner.close()
        assert close_codes == [1000]


@pytest.mark.asyncio
async def test_duplex_retry_preserves_asr_across_multiple_retries_or_audio_without_asr() -> None:
    for emit_asr in (True, False):
        seen_turns: list[dict[str, Any]] = []

        async def _handler(
            ws: Any,
            turns: list[dict[str, Any]] = seen_turns,
            send_asr: bool = emit_asr,
        ) -> None:
            info: dict[str, Any] = {"audio": False, "user_text": ""}
            turns.append(info)
            async for raw in ws:
                msg = json.loads(raw)
                t = msg.get("type")
                if t == "session.update":
                    await ws.send(json.dumps({"type": "session.updated"}))
                elif t == "input_audio_buffer.append":
                    info["audio"] = True
                elif t == "response.create":
                    info["user_text"] = msg.get("response", {}).get("aura_user_text", "")
                    if len(turns) == 1:
                        if send_asr:
                            await ws.send(
                                json.dumps(
                                    {
                                        "type": "conversation.item.input_audio_transcription.completed",
                                        "transcript": "Click CONFIRM",
                                    }
                                )
                            )
                        delta = '{"action":"click","x":9999,"y":0}'
                    elif len(turns) == 2:
                        # Second attempt intentionally omits ASR event and fails schema once more.
                        delta = '{"action":"click","x":2020,"y":0}'
                    else:
                        delta = '{"action":"click","x":500,"y":500}'
                    await ws.send(json.dumps({"type": "response.text.delta", "delta": delta}))
                    await ws.send(
                        json.dumps({"type": "response.done", "response": {"status": "completed"}})
                    )

        async with websockets.serve(_handler, "127.0.0.1", 0) as backend:
            bport = backend.sockets[0].getsockname()[1]
            planner = RealtimeDuplexPlanner(
                DuplexSettings(
                    ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1", max_parse_retries=2
                )
            )
            frame = VirtualDesktopRuntime().capture_frame(1)
            res = await planner.plan(
                TurnContext(
                    session_id="s-retry",
                    revision=1,
                    step=1,
                    goal="voice_turn",
                    frame=frame,
                    utterance_id="",
                    audio_pcm16=b"\x01\x02" * 160,
                    platform_os="linux",
                )
            )
            await planner.close()

        assert res.action.kind is ActionKind.CLICK
        assert len(seen_turns) == 3
        assert seen_turns[0]["audio"] is True
        assert "Target OS: linux" in seen_turns[0]["user_text"]
        if emit_asr:
            assert seen_turns[1]["audio"] is False
            assert seen_turns[2]["audio"] is False
            assert "Goal: Click CONFIRM" in seen_turns[1]["user_text"]
            assert "Goal: Click CONFIRM" in seen_turns[2]["user_text"]
        else:
            assert seen_turns[1]["audio"] is True
            assert seen_turns[2]["audio"] is True
