"""Unit and live mock-WebSocket integration tests for full-duplex Omni adapters."""

from __future__ import annotations

import asyncio
import base64
import json
import time
from typing import Any

import httpx
import pytest
import uvicorn
import websockets
from fastapi.testclient import TestClient

from mysky.client import MySkyController
from mysky.config import AppSettings, ModelSettings, SafetySettings
from mysky.duplex import (
    DuplexSettings,
    RealtimeDuplexPlanner,
    UtteranceCache,
    is_silent_output,
    strip_duplex_control_tags,
)
from mysky.duplex.bench import run_duplex_bench
from mysky.gateway import create_gateway_app
from mysky.protocol import ActionKind
from mysky.providers import PlannerError, ScriptedPlanner, TurnContext
from mysky.runtime import VirtualDesktopRuntime


def test_silent_token_detection_and_utterance_cache_lifecycle() -> None:
    assert is_silent_output("") is True
    assert is_silent_output("<|silent|>") is True
    assert is_silent_output("<|respond|><|silent|>") is True
    assert is_silent_output("<|respond|>") is True
    assert is_silent_output("  <|LISTEN|> ") is True
    assert is_silent_output('{"action":"click","x":1,"y":1}') is False
    assert strip_duplex_control_tags('<|respond|>{"action":"click","x":1,"y":1}') == (
        '{"action":"click","x":1,"y":1}'
    )
    assert strip_duplex_control_tags('{"action":"click","x":1,"y":1}<|silent|>') == (
        '{"action":"click","x":1,"y":1}<|silent|>'
    )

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
        # Emit an unsolicited audio-enabled session.created on connect;
        # aura_silent must skip it and wait for explicit text-only session.updated.
        await ws.send(
            json.dumps(
                {
                    "type": "session.created",
                    "session": {"ready": True, "modalities": ["text", "audio"]},
                }
            )
        )
        async for raw in ws:
            msg = json.loads(raw)
            turn_msgs.append(msg)
            mtype = msg.get("type")
            if mtype == "session.update":
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit" and msg.get("create_response") is True:
                append_msg = next(
                    m for m in turn_msgs if m.get("type") == "input_audio_buffer.append"
                )
                if append_msg.get("is_speech") is True:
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
        speech_pcm = b"\x01\x02" * 160

        # Step 1: uploads speech PCM16 + latest frame once and caches decoded ASR text
        r1 = await planner.plan(
            TurnContext(
                session_id="sess-1",
                revision=1,
                step=1,
                goal="voice turn",
                frame=frame1,
                utterance_id="utt-42",
                audio_pcm16=speech_pcm,
            )
        )
        assert r1.action.kind is ActionKind.CLICK
        assert len(planner.utterance_cache) == 1

        # Step 2: same utterance_id reuses cached ASR text and sends 120ms silent pad (is_speech=False)
        r2 = await planner.plan(
            TurnContext(
                session_id="sess-1",
                revision=1,
                step=2,
                goal="voice turn",
                frame=rt.capture_frame(2),
                utterance_id="utt-42",
                audio_pcm16=speech_pcm,
            )
        )
        assert r2.action.kind is ActionKind.DONE

        # Verify wire payloads strictly adhere to AURA_2 aura_silent contract
        assert len(captured_turns) == 2
        turn1_types = [m["type"] for m in captured_turns[0]]
        turn2_types = [m["type"] for m in captured_turns[1]]
        assert turn1_types == [
            "session.update",
            "input_audio_buffer.append",
            "input_audio_buffer.commit",
        ]
        assert turn2_types == turn1_types

        turn1_sess = captured_turns[0][0]["session"]
        turn2_sess = captured_turns[1][0]["session"]
        assert turn1_sess["modalities"] == ["text"]
        eb1 = turn1_sess["extra_body"]
        eb2 = turn2_sess["extra_body"]
        assert eb1["auto_response"] is True
        assert eb1["disable_tts"] is True
        assert eb1["aura_force_respond"] is True
        assert eb1["aura_temperature"] == 0.0
        assert eb1["aura_system_prompt"] == turn1_sess["instructions"]
        assert "Click the green CONFIRM button" in eb2["aura_user_text"]

        app1 = captured_turns[0][1]
        app2 = captured_turns[1][1]
        assert app1["is_speech"] is True
        assert app1["format"] == "pcm16"
        assert app1["sample_rate_hz"] == 16000
        assert isinstance(app1["video_frames"], list) and len(app1["video_frames"]) == 1
        assert app2["is_speech"] is False
        assert len(base64.b64decode(app2["audio"])) == 3840
        assert captured_turns[0][2]["create_response"] is True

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

        # Passive monitoring (step=0) silent gate must short-circuit as NOOP without calling grounder.
        silent_res = await planner.plan(
            TurnContext(session_id="s-dual", revision=1, step=0, goal="IDLE_SCREEN", frame=frame)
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

    dual_aura = await run_duplex_bench(profile="aura_silent", mode="dual")
    assert dual_aura["silent_gate_noop"] is True
    assert dual_aura["confirm_clicks"] == 1
    assert dual_aura["audio_uploads"] == 1
    assert dual_aura["utterance_cache_entries"] == 1
    assert dual_aura["step1_action"] == "click"
    assert dual_aura["step2_action"] == "done"

    dual_tdm = await run_duplex_bench(profile="minicpm_tdm", mode="dual")
    assert dual_tdm["silent_gate_noop"] is True
    assert dual_tdm["confirm_clicks"] == 1
    assert dual_tdm["audio_uploads"] == 1
    assert dual_tdm["utterance_cache_entries"] == 1
    assert dual_tdm["step1_action"] == "click"
    assert dual_tdm["step2_action"] == "done"


def test_gateway_healthz_reports_duplex_metadata() -> None:
    # Default single mode with a configured grounding model supports both single and dual.
    cfg_both = AppSettings(
        model=ModelSettings(
            provider="duplex",
            base_url="http://127.0.0.1:8000/v1",
            model="precision-grounder",
        ),
        duplex=DuplexSettings(profile="aura_silent", mode="single", model="duplex-omni"),
    )
    with TestClient(create_gateway_app(cfg_both)) as client:
        data = client.get("/healthz").json()
        assert data["ok"] is True
        assert data["provider"] == "duplex"
        assert data["duplex_profile"] == "aura_silent"
        assert data["duplex_mode"] == "single"
        assert data["duplex_modes"] == ["single", "dual"]
        assert data["grounding_model"] == "precision-grounder"

    # Single mode without a real grounding model advertises only ["single"].
    cfg_single_only = AppSettings(
        model=ModelSettings(provider="duplex"),
        duplex=DuplexSettings(profile="aura_silent", mode="single", model="duplex-omni"),
    )
    with TestClient(create_gateway_app(cfg_single_only)) as client:
        data = client.get("/healthz").json()
        assert data["duplex_mode"] == "single"
        assert data["duplex_modes"] == ["single"]
        assert "grounding_model" not in data

    # Explicit dual default keeps dual grounding enabled.
    cfg_dual = AppSettings(
        model=ModelSettings(provider="duplex"),
        duplex=DuplexSettings(profile="aura_silent", mode="dual", model="duplex-omni"),
    )
    with TestClient(create_gateway_app(cfg_dual)) as client:
        data = client.get("/healthz").json()
        assert data["duplex_mode"] == "dual"
        assert data["duplex_modes"] == ["single", "dual"]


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
        {"type": "response.done", "response": None},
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
            elif mtype == "input_audio_buffer.commit":
                await ws.send(
                    json.dumps(
                        {
                            "type": "response.output_audio_transcript.delta",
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
            assert welcome["duplex_mode"] == "single"
            assert welcome["duplex_modes"] == ["single"]
            ws.send_json({"type": "goal.set", "goal": "Open app", "revision": 1})
            ack = ws.receive_json()
            assert ack["type"] == "goal.ack"
            assert ack["duplex_mode"] == "single"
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
                    await ws.send(
                        json.dumps({"type": "session.updated", "session": msg["session"]})
                    )
                elif mtype == "input_audio_buffer.commit":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.output_audio_transcript.delta",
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
                    eb = msg.get("session", {}).get("extra_body", {})
                    info["user_text"] = eb.get("aura_user_text", "")
                    await ws.send(
                        json.dumps({"type": "session.updated", "session": msg["session"]})
                    )
                elif t == "input_audio_buffer.append":
                    info["audio"] = bool(msg.get("is_speech"))
                elif t == "input_audio_buffer.commit":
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
                    await ws.send(
                        json.dumps(
                            {"type": "response.output_audio_transcript.delta", "delta": delta}
                        )
                    )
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


@pytest.mark.asyncio
async def test_aura_silent_fail_closed_on_audio_leak_malformed_events_and_partial_listen() -> None:
    frame = VirtualDesktopRuntime().capture_frame(1)

    fail_sequences: list[tuple[str, list[dict[str, Any]], str]] = [
        (
            "audio_leak",
            [{"type": "response.output_audio.delta", "delta": "AAAA"}],
            "unexpected audio",
        ),
        (
            "non_string_delta",
            [
                {"type": "response.output_audio_transcript.delta", "delta": 123},
                {"type": "response.done", "response": {"status": "completed"}},
            ],
            "missing string 'delta'",
        ),
        (
            "non_string_transcript",
            [
                {"type": "conversation.item.input_audio_transcription.completed", "transcript": 42},
                {"type": "response.done", "response": {"status": "completed"}},
            ],
            "non-string transcript",
        ),
        (
            "partial_then_listen",
            [
                {"type": "response.output_audio_transcript.delta", "delta": '{"action":"click"'},
                {"type": "response.listen"},
            ],
            "returned to listen after partial text",
        ),
        (
            "trailing_silent_tag_not_stripped",
            [
                {
                    "type": "response.output_audio_transcript.delta",
                    "delta": '{"action":"click","x":500,"y":500}<|silent|>',
                },
                {"type": "response.done", "response": {"status": "completed"}},
            ],
            "invalid action JSON",
        ),
    ]

    for label, events, match_err in fail_sequences:
        close_codes: list[int | None] = []

        async def _handler(
            ws: Any,
            evts: list[dict[str, Any]] = events,
            codes: list[int | None] = close_codes,
        ) -> None:
            async for raw in ws:
                msg = json.loads(raw)
                if msg.get("type") == "session.update":
                    await ws.send(
                        json.dumps({"type": "session.updated", "session": msg["session"]})
                    )
                elif msg.get("type") == "input_audio_buffer.commit":
                    for item in evts:
                        await ws.send(json.dumps(item))
            code = getattr(ws, "close_code", None)
            if code is None and getattr(ws, "protocol", None) is not None:
                code = ws.protocol.close_code
            codes.append(code)

        async with websockets.serve(_handler, "127.0.0.1", 0) as backend:
            bport = backend.sockets[0].getsockname()[1]
            planner = RealtimeDuplexPlanner(
                DuplexSettings(
                    ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                    max_parse_retries=0,
                )
            )
            with pytest.raises(PlannerError, match=match_err):
                await planner.plan(TurnContext(f"s-{label}", 1, 1, "Click CONFIRM", frame))
            await planner.close()
        assert close_codes == [1000], f"{label} did not close cleanly with 1000"

    # Clean response.listen and explicit null transcript succeed without error or cache pollution.
    async def _listen_handler(ws: Any) -> None:
        async for raw in ws:
            msg = json.loads(raw)
            if msg.get("type") == "session.update":
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif msg.get("type") == "input_audio_buffer.commit":
                await ws.send(
                    json.dumps(
                        {
                            "type": "conversation.item.input_audio_transcription.completed",
                            "transcript": None,
                        }
                    )
                )
                await ws.send(json.dumps({"type": "response.listen"}))

    async with websockets.serve(_listen_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1")
        )
        res = await planner.plan(
            TurnContext("s-listen", 1, 1, "Watch screen", frame, utterance_id="utt-null")
        )
        assert res.action.kind is ActionKind.NOOP
        assert res.action.reason == "duplex_silent_gate"
        assert len(planner.utterance_cache) == 0
        await planner.close()

    # Reject session.updated that never acknowledges text-only modalities on aura_silent.
    async def _audio_mod_handler(ws: Any) -> None:
        async for raw in ws:
            msg = json.loads(raw)
            if msg.get("type") == "session.update":
                await ws.send(
                    json.dumps(
                        {"type": "session.updated", "session": {"modalities": ["text", "audio"]}}
                    )
                )

    async with websockets.serve(_audio_mod_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                turn_timeout_s=0.3,
            )
        )
        with pytest.raises(PlannerError, match=r"timed out|session\.updated"):
            await planner.plan(TurnContext("s-mod", 1, 1, "Click CONFIRM", frame))
        await planner.close()


@pytest.mark.asyncio
async def test_single_gateway_dynamic_switching_between_single_aura_and_dual_brain() -> None:
    seen_prompts: list[str] = []

    async def _aura_handler(ws: Any) -> None:
        is_dual = False
        user_text = ""
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                eb = msg["session"]["extra_body"]
                prompt = str(eb["aura_system_prompt"])
                seen_prompts.append(prompt)
                is_dual = "watcher" in prompt.lower()
                user_text = str(eb["aura_user_text"])
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                if is_dual:
                    delta = "<|respond|>Click CONFIRM button now"
                elif "Step: 1" in user_text:
                    delta = '<|respond|>{"action":"click","x":500,"y":500,"label":"CONFIRM"}'
                else:
                    delta = '<|respond|>{"action":"done","reason":"Single AURA done"}'
                await ws.send(
                    json.dumps({"type": "response.output_audio_transcript.delta", "delta": delta})
                )
                await ws.send(
                    json.dumps({"type": "response.done", "response": {"status": "completed"}})
                )

    async with websockets.serve(_aura_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        grounder = ScriptedPlanner()
        duplex_cfg = DuplexSettings(
            ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
            model="AURA_2",
            profile="aura_silent",
            mode="single",
        )
        planner = RealtimeDuplexPlanner(duplex_cfg, grounding_planner=grounder)
        gw_cfg = AppSettings(
            model=ModelSettings(provider="duplex", model="mock-scripted"),
            duplex=duplex_cfg,
            safety=SafetySettings(mode="autonomous"),
        )
        app = create_gateway_app(gw_cfg, planner=planner)

        # Verify stateless /v1/plan supports both single and dual on the same gateway.
        rt_http = VirtualDesktopRuntime()
        frame_http = rt_http.capture_frame(1)
        http_body = {
            "goal": "Click CONFIRM",
            "image_b64": base64.b64encode(frame_http.jpeg_bytes).decode("ascii"),
            "width": frame_http.width,
            "height": frame_http.height,
        }
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as client:
            r_single = await client.post("/v1/plan", json={**http_body, "duplex_mode": "single"})
            assert r_single.status_code == 200
            assert r_single.json()["model"] == "AURA_2"
            assert len(grounder.seen_turns) == 0

            r_dual = await client.post("/v1/plan", json={**http_body, "duplex_mode": "dual"})
            assert r_dual.status_code == 200
            assert r_dual.json()["model"] == "AURA_2+mock-scripted"
            assert len(grounder.seen_turns) == 1

            r_bad = await client.post("/v1/plan", json={**http_body, "duplex_mode": "triple"})
            assert r_bad.status_code == 400

        # Verify live /ws/session controller switching single -> dual -> single on the same gateway.
        grounder.seen_turns.clear()
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        task = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.01)
        try:
            gport = server.servers[0].sockets[0].getsockname()[1]
            gw_url = f"ws://127.0.0.1:{gport}/ws/session"

            # 1) Default single mode (AURA directly) -> grounder NOT called.
            rt1 = VirtualDesktopRuntime()
            ctrl_single = MySkyController(rt1, gw_cfg)
            s1 = await ctrl_single.run_goal("Click CONFIRM", gateway_url=gw_url)
            assert s1.completed is True
            assert s1.reason == "Single AURA done"
            assert rt1.buttons[0].clicked_count == 1
            assert len(grounder.seen_turns) == 0

            # 2) Client switches to dual mode -> grounder called for both steps.
            rt2 = VirtualDesktopRuntime()
            dual_client_cfg = AppSettings(
                duplex=DuplexSettings(mode="dual"),
                safety=SafetySettings(mode="autonomous"),
            )
            ctrl_dual = MySkyController(rt2, dual_client_cfg)
            s2 = await ctrl_dual.run_goal("Click CONFIRM", gateway_url=gw_url)
            assert s2.completed is True
            assert s2.reason == "Target confirmed"
            assert rt2.buttons[0].clicked_count == 1
            assert len(grounder.seen_turns) == 2

            # 3) Client switches back to single mode -> grounder NOT called again.
            rt3 = VirtualDesktopRuntime()
            s3 = await MySkyController(rt3, gw_cfg).run_goal("Click CONFIRM", gateway_url=gw_url)
            assert s3.completed is True
            assert s3.reason == "Single AURA done"
            assert rt3.buttons[0].clicked_count == 1
            assert len(grounder.seen_turns) == 2
        finally:
            server.should_exit = True
            await task


@pytest.mark.asyncio
async def test_dual_mode_fails_closed_when_gateway_unsupported() -> None:
    # 1) Single-only duplex gateway rejects dual requests on /v1/plan and /ws/session.
    single_only_cfg = AppSettings(
        model=ModelSettings(provider="duplex"),
        duplex=DuplexSettings(mode="single", model="AURA_2"),
        safety=SafetySettings(mode="autonomous"),
    )
    app_single = create_gateway_app(single_only_cfg)
    rt_http = VirtualDesktopRuntime()
    f_http = rt_http.capture_frame(1)
    with TestClient(app_single) as client:
        resp = client.post(
            "/v1/plan",
            json={
                "goal": "Click CONFIRM",
                "image_b64": base64.b64encode(f_http.jpeg_bytes).decode("ascii"),
                "duplex_mode": "dual",
            },
        )
        assert resp.status_code == 400
        assert "not available" in resp.json()["detail"]

    # 2) Non-duplex mock gateway works with default single and fails closed on dual.
    mock_cfg = AppSettings(
        model=ModelSettings(provider="mock"),
        safety=SafetySettings(mode="autonomous"),
    )
    app_mock = create_gateway_app(mock_cfg)
    server = uvicorn.Server(uvicorn.Config(app_mock, host="127.0.0.1", port=0, log_level="error"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    try:
        gport = server.servers[0].sockets[0].getsockname()[1]
        gw_url = f"ws://127.0.0.1:{gport}/ws/session"

        rt_ok = VirtualDesktopRuntime()
        ok_summary = await MySkyController(
            rt_ok,
            AppSettings(
                duplex=DuplexSettings(mode="single"), safety=SafetySettings(mode="autonomous")
            ),
        ).run_goal("Click CONFIRM", gateway_url=gw_url)
        assert ok_summary.completed is True
        assert rt_ok.buttons[0].clicked_count == 1

        rt_fail = VirtualDesktopRuntime()
        fail_summary = await MySkyController(
            rt_fail,
            AppSettings(
                duplex=DuplexSettings(mode="dual"), safety=SafetySettings(mode="autonomous")
            ),
        ).run_goal("Click CONFIRM", gateway_url=gw_url)
        assert fail_summary.completed is False
        assert "dual_mode_unsupported" in fail_summary.reason
        assert rt_fail.buttons[0].clicked_count == 0
    finally:
        server.should_exit = True
        await task


@pytest.mark.asyncio
async def test_aura_silent_fail_closed_on_null_done_handshake_output_and_strict_decode() -> None:
    frame = VirtualDesktopRuntime().capture_frame(1)
    click_json = '{"action":"click","x":500,"y":500}'
    tagged_click = f"<|respond|>{click_json}"

    # 1) Explicit null / non-string / contradicting text-done events must fail closed.
    done_cases: list[tuple[str, list[dict[str, Any]], str]] = [
        (
            "output_audio_transcript_done_null",
            [
                {
                    "type": "response.output_audio_transcript.delta",
                    "response_id": "t1",
                    "delta": tagged_click,
                },
                {
                    "type": "response.output_audio_transcript.done",
                    "response_id": "t1",
                    "transcript": None,
                },
                {"type": "response.done", "response": {"id": "t1", "status": "completed"}},
            ],
            "non-string 'transcript'",
        ),
        (
            "transcript_done_text_cannot_mask_null_transcript",
            [
                {
                    "type": "response.output_audio_transcript.delta",
                    "response_id": "t1",
                    "delta": tagged_click,
                },
                {
                    "type": "response.output_audio_transcript.done",
                    "response_id": "t1",
                    "text": tagged_click,
                    "transcript": None,
                },
                {"type": "response.done", "response": {"id": "t1", "status": "completed"}},
            ],
            "non-string 'transcript'",
        ),
        (
            "legacy_audio_transcript_done_null",
            [
                {
                    "type": "response.audio_transcript.delta",
                    "response_id": "t1",
                    "delta": tagged_click,
                },
                {
                    "type": "response.audio_transcript.done",
                    "response_id": "t1",
                    "transcript": None,
                },
                {"type": "response.done", "response": {"id": "t1", "status": "completed"}},
            ],
            "non-string 'transcript'",
        ),
        (
            "text_done_null",
            [
                {"type": "response.text.delta", "response_id": "t1", "delta": click_json},
                {"type": "response.text.done", "response_id": "t1", "text": None},
                {"type": "response.done", "response": {"id": "t1", "status": "completed"}},
            ],
            "non-string 'text'",
        ),
        (
            "done_contradicts_deltas_silent",
            [
                {
                    "type": "response.output_audio_transcript.delta",
                    "response_id": "t1",
                    "delta": tagged_click,
                },
                {
                    "type": "response.output_audio_transcript.done",
                    "response_id": "t1",
                    "transcript": "<|silent|>",
                },
                {"type": "response.done", "response": {"id": "t1", "status": "completed"}},
            ],
            "contradicted streamed deltas",
        ),
        (
            "done_contradicts_deltas_risk_flag",
            [
                {
                    "type": "response.output_audio_transcript.delta",
                    "response_id": "t1",
                    "delta": tagged_click,
                },
                {
                    "type": "response.output_audio_transcript.done",
                    "response_id": "t1",
                    "transcript": '<|respond|>{"action":"click","x":500,"y":500,"risk":"destructive"}',
                },
                {"type": "response.done", "response": {"id": "t1", "status": "completed"}},
            ],
            "contradicted streamed deltas",
        ),
    ]

    for label, evts, match_err in done_cases:
        close_codes: list[int | None] = []

        async def _done_handler(
            ws: Any,
            seq: list[dict[str, Any]] = evts,
            codes: list[int | None] = close_codes,
        ) -> None:
            async for raw in ws:
                msg = json.loads(raw)
                if msg.get("type") == "session.update":
                    await ws.send(
                        json.dumps({"type": "session.updated", "session": msg["session"]})
                    )
                elif msg.get("type") == "input_audio_buffer.commit":
                    for item in seq:
                        await ws.send(json.dumps(item))
            code = getattr(ws, "close_code", None)
            if code is None and getattr(ws, "protocol", None) is not None:
                code = ws.protocol.close_code
            codes.append(code)

        async with websockets.serve(_done_handler, "127.0.0.1", 0) as backend:
            bport = backend.sockets[0].getsockname()[1]
            planner = RealtimeDuplexPlanner(
                DuplexSettings(
                    ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                    max_parse_retries=0,
                )
            )
            with pytest.raises(PlannerError, match=match_err):
                await planner.plan(TurnContext(f"s-{label}", 1, 1, "Click CONFIRM", frame))
            await planner.close()
        assert close_codes == [1000], label

    # 2) Premature audio/text/done/failed output before session.updated fails BEFORE uploading any frame.
    handshake_cases: list[tuple[str, list[dict[str, Any]], str]] = [
        (
            "audio_before_session_ack",
            [
                {"type": "session.created"},
                {"type": "response.output_audio.delta", "delta": "AAAA"},
                {"type": "session.updated", "session": {"modalities": ["text"]}},
            ],
            r"premature output.*response\.output_audio\.delta",
        ),
        (
            "bad_delta_before_session_ack",
            [
                {"type": "session.created"},
                {"type": "response.output_audio_transcript.delta", "delta": 3},
                {"type": "session.updated", "session": {"modalities": ["text"]}},
            ],
            r"premature output.*response\.output_audio_transcript\.delta",
        ),
        (
            "text_done_before_session_ack",
            [
                {"type": "session.created"},
                {"type": "response.output_audio_transcript.done", "transcript": "premature"},
                {"type": "session.updated", "session": {"modalities": ["text"]}},
            ],
            r"premature output.*response\.output_audio_transcript\.done",
        ),
        (
            "response_done_before_session_ack",
            [
                {"type": "session.created"},
                {"type": "response.done", "response": {"status": "completed"}},
                {"type": "session.updated", "session": {"modalities": ["text"]}},
            ],
            r"premature output.*response\.done",
        ),
        (
            "cancelled_before_session_ack",
            [
                {"type": "session.created"},
                {"type": "response.cancelled"},
                {"type": "session.updated", "session": {"modalities": ["text"]}},
            ],
            r"premature output.*response\.cancelled",
        ),
        (
            "duplicate_text_modality_rejected",
            [
                {"type": "session.created"},
                {"type": "session.updated", "session": {"modalities": ["text", "text"]}},
            ],
            r"session\.updated.*non-text-only modalities",
        ),
    ]

    for label, pre_evts, match_err in handshake_cases:
        seen_client_types: list[str] = []
        close_codes = []

        async def _hs_handler(
            ws: Any,
            seq: list[dict[str, Any]] = pre_evts,
            seen: list[str] = seen_client_types,
            codes: list[int | None] = close_codes,
        ) -> None:
            async for raw in ws:
                msg = json.loads(raw)
                seen.append(str(msg.get("type")))
                if msg.get("type") == "session.update":
                    for item in seq:
                        await ws.send(json.dumps(item))
            code = getattr(ws, "close_code", None)
            if code is None and getattr(ws, "protocol", None) is not None:
                code = ws.protocol.close_code
            codes.append(code)

        async with websockets.serve(_hs_handler, "127.0.0.1", 0) as backend:
            bport = backend.sockets[0].getsockname()[1]
            planner = RealtimeDuplexPlanner(
                DuplexSettings(
                    ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                    max_parse_retries=0,
                    turn_timeout_s=0.25,
                )
            )
            with pytest.raises(PlannerError, match=match_err):
                await planner.plan(TurnContext(f"s-{label}", 1, 1, "Click CONFIRM", frame))
            await planner.close()
        assert seen_client_types == ["session.update"], label
        assert close_codes == [1000], label

    # 3) Strict UTF-8 binary event decode and duplicate JSON key rejection.
    raw_cases: list[tuple[str, bytes | str, str]] = [
        (
            "invalid_utf8_bytes",
            b'{"type":"response.done","response":{"status":"compl\xffeted"}}',
            "invalid UTF-8",
        ),
        (
            "duplicate_status_key",
            '{"type":"response.done","response":{"status":"failed","status":"completed"}}',
            "malformed JSON",
        ),
    ]

    for label, raw_event, match_err in raw_cases:

        async def _raw_handler(ws: Any, payload: bytes | str = raw_event) -> None:
            async for raw in ws:
                msg = json.loads(raw)
                if msg.get("type") == "session.update":
                    await ws.send(
                        json.dumps({"type": "session.updated", "session": msg["session"]})
                    )
                elif msg.get("type") == "input_audio_buffer.commit":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.output_audio_transcript.delta",
                                "delta": tagged_click,
                            }
                        )
                    )
                    await ws.send(payload)

        async with websockets.serve(_raw_handler, "127.0.0.1", 0) as backend:
            bport = backend.sockets[0].getsockname()[1]
            planner = RealtimeDuplexPlanner(
                DuplexSettings(
                    ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                    max_parse_retries=0,
                )
            )
            with pytest.raises(PlannerError, match=match_err):
                await planner.plan(TurnContext(f"s-{label}", 1, 1, "Click CONFIRM", frame))
            await planner.close()


@pytest.mark.asyncio
async def test_demo_ignores_env_dual_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    from mysky.cli import _run_demo

    monkeypatch.setenv("MYSKY_DUPLEX_MODE", "dual")
    rc = await _run_demo()
    assert rc == 0


@pytest.mark.asyncio
async def test_issue12_explicit_active_goal_guards_silent_gate_in_single_and_dual() -> None:
    """Issue #12: explicit active goals never stall on Step-1 silence or post-click dual silence."""
    from mysky.protocol import DesktopAction

    seen_updates: list[dict[str, Any]] = []

    async def _silent_on_first_handler(ws: Any) -> None:
        user_text = ""
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                seen_updates.append(msg["session"])
                extra = msg["session"].get("extra_body") or {}
                user_text = str(extra.get("aura_user_text") or "")
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                if "Previous turn returned silence" in user_text:
                    delta = '<|respond|>{"action":"open_app","text":"https://www.xiaohongshu.com"}'
                    await ws.send(
                        json.dumps(
                            {"type": "response.output_audio_transcript.delta", "delta": delta}
                        )
                    )
                    await ws.send(
                        json.dumps({"type": "response.done", "response": {"status": "completed"}})
                    )
                else:
                    await ws.send(json.dumps({"type": "response.listen"}))

    frame = VirtualDesktopRuntime().capture_frame(1)
    async with websockets.serve(_silent_on_first_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]

        # 1) Single mode Step 1 explicit goal: retries once with force_respond=True + non-silent
        #    guidance and recovers open_app instead of returning NOOP(duplex_silent_gate).
        single_planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                profile="aura_silent",
                mode="single",
                force_respond=False,
                max_parse_retries=0,
            )
        )
        r_single = await single_planner.plan(
            TurnContext(session_id="s12-single", revision=1, step=1, goal="打开小红书", frame=frame)
        )
        assert r_single.action.kind is ActionKind.OPEN_APP
        assert r_single.action.text == "https://www.xiaohongshu.com"
        assert len(seen_updates) == 2
        assert "Do NOT output <|silent|>" in seen_updates[0]["extra_body"]["aura_user_text"]
        assert seen_updates[1]["extra_body"]["aura_force_respond"] is True
        await single_planner.close()

        # 2) Dual mode Step 1 AND Step 2 (after a preparatory focus click): even when the duplex
        #    watcher emits response.listen, active explicit goals delegate directly to the grounder.
        grounder_calls: list[TurnContext] = []

        class _RecordingGrounder(ScriptedPlanner):
            async def plan(self, ctx: TurnContext) -> Any:
                grounder_calls.append(ctx)
                return await super().plan(ctx)

        grounder = _RecordingGrounder(
            actions=[
                DesktopAction(kind=ActionKind.OPEN_APP, text="https://www.xiaohongshu.com"),
                DesktopAction(kind=ActionKind.TYPE_TEXT, text="人工智能", replace=False),
            ]
        )
        dual_planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                profile="aura_silent",
                mode="dual",
            ),
            grounding_planner=grounder,
        )
        r_dual_step1 = await dual_planner.plan(
            TurnContext(session_id="s12-dual", revision=1, step=1, goal="打开小红书", frame=frame)
        )
        assert r_dual_step1.action.kind is ActionKind.OPEN_APP
        assert grounder_calls[0].goal == "打开小红书"

        click_receipt = ({"action": {"kind": "click", "x": 500, "y": 200}, "ok": True},)
        r_dual_step2 = await dual_planner.plan(
            TurnContext(
                session_id="s12-dual",
                revision=1,
                step=2,
                goal="在搜索框输入 人工智能 并回车搜索",
                frame=frame,
                history=click_receipt,
            )
        )
        assert r_dual_step2.action.kind is ActionKind.TYPE_TEXT
        assert r_dual_step2.action.text == "人工智能"
        assert grounder_calls[1].goal == "在搜索框输入 人工智能 并回车搜索"

        # 3) Passive step=0 or empty-goal noise still short-circuits to NOOP without grounder.
        r_passive = await dual_planner.plan(
            TurnContext(session_id="s12-dual", revision=1, step=0, goal="SILENT_CHECK", frame=frame)
        )
        assert r_passive.action.kind is ActionKind.NOOP
        assert r_passive.action.reason == "duplex_silent_gate"
        assert len(grounder_calls) == 2

        r_empty = await dual_planner.plan(
            TurnContext(session_id="s12-dual", revision=1, step=1, goal="", frame=frame)
        )
        assert r_empty.action.kind is ActionKind.NOOP
        assert r_empty.action.reason == "duplex_silent_gate"
        assert len(grounder_calls) == 2
        await dual_planner.close()


@pytest.mark.asyncio
async def test_aura_silent_fast_fails_on_audio_modalities_without_waiting_for_timeout() -> None:
    """`aura_silent` fails fast when `session.updated` returns audio modalities (no 5s stall)."""
    seen_client_types: list[str] = []
    close_codes: list[int | None] = []

    async def _audio_session_handler(ws: Any) -> None:
        async for raw in ws:
            msg = json.loads(raw)
            seen_client_types.append(str(msg.get("type")))
            if msg.get("type") == "session.update":
                await ws.send(
                    json.dumps(
                        {"type": "session.updated", "session": {"modalities": ["text", "audio"]}}
                    )
                )
        code = getattr(ws, "close_code", None)
        if code is None and getattr(ws, "protocol", None) is not None:
            code = ws.protocol.close_code
        close_codes.append(code)

    frame = VirtualDesktopRuntime().capture_frame(1)
    async with websockets.serve(_audio_session_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                profile="aura_silent",
                mode="single",
                turn_timeout_s=5.0,
            )
        )
        t0 = time.monotonic()
        with pytest.raises(PlannerError, match=r"session\.updated.*non-text-only.*audio"):
            await planner.plan(TurnContext("s-fast-fail", 1, 1, "Click CONFIRM", frame))
        elapsed = time.monotonic() - t0
        await planner.close()

    assert elapsed < 1.5, f"Expected fast-fail well below 5s timeout, took {elapsed:.2f}s"
    assert seen_client_types == ["session.update"]
    assert close_codes == [1000]
