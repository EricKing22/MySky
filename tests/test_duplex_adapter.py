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
from mysky.config import ActionFormat, AppSettings, ModelSettings, SafetySettings
from mysky.duplex import (
    DuplexMode,
    DuplexProfile,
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

    # R4-P0-2a: outer non-negative `<N seconds>` duplex timestamp tags strip cleanly;
    # inner or malformed tags remain intact and fail closed.
    for silent_tag in (
        "<0 seconds>",
        "<1 second>",
        "<2.5 seconds>",
        "< 0.125  SECONDS >",
        "<|respond|><0 seconds></|respond|>",
        "<0 seconds><|respond|><1 second></|respond|>",
    ):
        assert strip_duplex_control_tags(silent_tag) == ""
        assert is_silent_output(silent_tag) is True

    assert strip_duplex_control_tags("<0 seconds>\nmove 500,500\nclick") == "move 500,500\nclick"
    assert is_silent_output("<0 seconds>\nmove 500,500\nclick") is False
    assert (
        strip_duplex_control_tags("<|respond|><0 seconds>\nmove 500,500\nclick</|respond|>")
        == "move 500,500\nclick"
    )
    assert strip_duplex_control_tags("move 500,500\nclick\n<0 seconds>") == "move 500,500\nclick"
    assert (
        strip_duplex_control_tags("move 500,500\n<0 seconds>\nclick")
        == "move 500,500\n<0 seconds>\nclick"
    )

    for bad_tag in (
        "<-1 seconds>",
        "<abc seconds>",
        "<foo seconds>",
        "<script>",
        "<1e309 seconds>",
        "<1000000 seconds>",
        "<1.2345 seconds>",
    ):
        assert strip_duplex_control_tags(bad_tag) == bad_tag
        assert is_silent_output(bad_tag) is False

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
    ws_connections = 0

    async def handler(ws: Any) -> None:
        nonlocal ws_connections
        ws_connections += 1
        current_turn: list[dict[str, Any]] = []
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
            mtype = msg.get("type")
            if mtype == "session.update":
                current_turn = [msg]
                captured_turns.append(current_turn)
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            else:
                current_turn.append(msg)
                if mtype == "input_audio_buffer.commit" and msg.get("create_response") is True:
                    append_msg = next(
                        m for m in current_turn if m.get("type") == "input_audio_buffer.append"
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
                        reply = json.dumps(
                            {"action": "click", "x": 500, "y": 500, "label": "CONFIRM"}
                        )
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
            action_format="json",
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

        # Step 2: same utterance_id reuses the persistent WS + cached ASR text and sends 120ms silent pad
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

        # Verify wire payloads strictly adhere to AURA_2 persistent aura_silent contract
        assert ws_connections == 1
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
        assert turn2_sess["modalities"] == ["text"]
        eb1 = turn1_sess["extra_body"]
        eb2 = turn2_sess["extra_body"]
        assert eb1["auto_response"] is True
        assert eb1["disable_tts"] is True
        assert eb1["aura_force_respond"] is True
        assert eb1["aura_temperature"] == 0.0
        assert eb1["aura_system_prompt"] == turn1_sess["instructions"]
        # Turn 2 uses lightweight incremental session.update (does not resend system prompt).
        assert "aura_system_prompt" not in eb2
        assert eb2["aura_force_respond"] is True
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

        # Revision reset invalidates the cached utterance and closes the pooled WS immediately
        planner.on_revision_reset("sess-1", revision=2)
        assert planner.utterance_cache.get("sess-1", 1, "utt-42") is None
        await planner.close()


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
        await planner.close()


@pytest.mark.asyncio
async def test_offline_duplex_bench_single_and_dual_profiles() -> None:
    cases: tuple[tuple[DuplexProfile, DuplexMode], ...] = (
        ("aura_silent", "single"),
        ("aura_silent", "dual"),
        ("minicpm_tdm", "single"),
        ("minicpm_tdm", "dual"),
    )
    formats: tuple[ActionFormat, ...] = ("skydive_17", "json")
    for action_format in formats:
        for profile, mode in cases:
            report = await run_duplex_bench(profile=profile, mode=mode, action_format=action_format)
            assert report["action_format"] == action_format
            assert report["silent_gate_noop"] is True
            assert report["confirm_clicks"] == 1
            assert report["audio_uploads"] == 1
            assert report["ws_connections"] == 1
            assert report["utterance_cache_entries"] == 1
            assert report["step1_action"] == "click"
            assert report["step2_action"] == "done"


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
                DuplexSettings(
                    ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                    action_format="json",
                )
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
        ws_count = [0]

        async def _handler(
            ws: Any,
            turns: list[dict[str, Any]] = seen_turns,
            send_asr: bool = emit_asr,
            connections: list[int] = ws_count,
        ) -> None:
            connections[0] += 1
            cur_info: dict[str, Any] = {"audio": False, "user_text": ""}
            async for raw in ws:
                msg = json.loads(raw)
                t = msg.get("type")
                if t == "session.update":
                    eb = msg.get("session", {}).get("extra_body", {})
                    cur_info = {"audio": False, "user_text": eb.get("aura_user_text", "")}
                    await ws.send(
                        json.dumps({"type": "session.updated", "session": msg["session"]})
                    )
                elif t == "input_audio_buffer.append":
                    cur_info["audio"] = bool(msg.get("is_speech"))
                elif t == "input_audio_buffer.commit":
                    turns.append(dict(cur_info))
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
                    ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                    action_format="json",
                    max_parse_retries=2,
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
        assert ws_count[0] == 1
        assert len(seen_turns) == 3
        assert seen_turns[0]["audio"] is True
        assert "Target OS: Linux" in seen_turns[0]["user_text"]
        if emit_asr:
            assert seen_turns[1]["audio"] is False
            assert seen_turns[2]["audio"] is False
            assert "Goal: Click CONFIRM" in seen_turns[1]["user_text"]
            assert "Previous output failed schema validation" in seen_turns[2]["user_text"]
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
                    action_format="json",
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

    # Reject session.updated that omits 'text' modality on aura_silent.
    async def _audio_only_mod_handler(ws: Any) -> None:
        async for raw in ws:
            msg = json.loads(raw)
            if msg.get("type") == "session.update":
                await ws.send(
                    json.dumps({"type": "session.updated", "session": {"modalities": ["audio"]}})
                )

    async with websockets.serve(_audio_only_mod_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                turn_timeout_s=0.3,
            )
        )
        with pytest.raises(PlannerError, match=r"session\.updated.*invalid modalities"):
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
                if "aura_system_prompt" in eb:
                    prompt = str(eb["aura_system_prompt"])
                    seen_prompts.append(prompt)
                    is_dual = "watcher" in prompt.lower()
                user_text = str(eb.get("aura_user_text") or "")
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
            action_format="json",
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
                    action_format="json",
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
            r"session\.updated.*invalid modalities",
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
                    action_format="json",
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
                action_format="json",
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
async def test_aura_silent_fast_fails_on_invalid_modalities_without_waiting_for_timeout() -> None:
    """`aura_silent` fails fast when `session.updated` omits text modality (no 5s stall)."""
    seen_client_types: list[str] = []
    close_codes: list[int | None] = []

    async def _audio_only_session_handler(ws: Any) -> None:
        async for raw in ws:
            msg = json.loads(raw)
            seen_client_types.append(str(msg.get("type")))
            if msg.get("type") == "session.update":
                await ws.send(
                    json.dumps({"type": "session.updated", "session": {"modalities": ["audio"]}})
                )
        code = getattr(ws, "close_code", None)
        if code is None and getattr(ws, "protocol", None) is not None:
            code = ws.protocol.close_code
        close_codes.append(code)

    frame = VirtualDesktopRuntime().capture_frame(1)
    async with websockets.serve(_audio_only_session_handler, "127.0.0.1", 0) as backend:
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
        with pytest.raises(PlannerError, match=r"session\.updated.*invalid modalities.*audio"):
            await planner.plan(TurnContext("s-fast-fail", 1, 1, "Click CONFIRM", frame))
        elapsed = time.monotonic() - t0
        await planner.close()

    assert elapsed < 1.5, f"Expected fast-fail well below 5s timeout, took {elapsed:.2f}s"
    assert seen_client_types == ["session.update"]
    assert close_codes == [1000]


def test_duplex_persistent_config_env_cli_and_sync_hooks_without_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mysky.cli import build_parser, main
    from mysky.duplex.realtime_adapter import _PersistentDuplexSession

    monkeypatch.delenv("MYSKY_DUPLEX_PERSISTENT_SESSION", raising=False)
    monkeypatch.delenv("MYSKY_DUPLEX_MAX_SESSION_TURNS", raising=False)
    defaults = DuplexSettings.from_env()
    assert defaults.persistent_session is True
    assert defaults.max_session_turns == 20

    monkeypatch.setenv("MYSKY_DUPLEX_PERSISTENT_SESSION", "false")
    monkeypatch.setenv("MYSKY_DUPLEX_MAX_SESSION_TURNS", "0")
    clamped = DuplexSettings.from_env()
    assert clamped.persistent_session is False
    assert clamped.max_session_turns == 1

    monkeypatch.setenv("MYSKY_DUPLEX_PERSISTENT_SESSION", "1")
    monkeypatch.setenv("MYSKY_DUPLEX_MAX_SESSION_TURNS", "12")
    custom = DuplexSettings.from_env()
    assert custom.persistent_session is True
    assert custom.max_session_turns == 12

    parser = build_parser()
    args_off = parser.parse_args(
        ["gateway", "--no-duplex-persistent-session", "--duplex-max-session-turns", "7"]
    )
    assert args_off.duplex_persistent_session is False
    assert args_off.duplex_max_session_turns == 7

    args_on = parser.parse_args(["gateway", "--duplex-persistent-session"])
    assert args_on.duplex_persistent_session is True
    assert args_on.duplex_max_session_turns is None
    assert main(["gateway", "--duplex-max-session-turns", "0"]) == 2

    assert ScriptedPlanner().supports_persistent_stream() is False
    assert (
        RealtimeDuplexPlanner(DuplexSettings(persistent_session=True)).supports_persistent_stream()
        is True
    )
    assert (
        RealtimeDuplexPlanner(DuplexSettings(persistent_session=False)).supports_persistent_stream()
        is False
    )

    # Calling sync reset/close hooks with active sessions and no running loop must not raise.
    planner = RealtimeDuplexPlanner(DuplexSettings())
    s1 = _PersistentDuplexSession(ws=object(), revision=1, mode="single")
    s2 = _PersistentDuplexSession(ws=object(), revision=1, mode="single")
    planner._sessions["no-loop-1"] = s1
    planner._sessions["no-loop-2"] = s2
    planner.on_revision_reset("no-loop-1", 2)
    planner.on_session_close("no-loop-2")
    assert s1.closed is True and s2.closed is True
    assert planner._sessions == {}


@pytest.mark.asyncio
async def test_persistent_ws_reuses_single_connection_for_aura_and_tdm_with_delta_prompt() -> None:
    rt = VirtualDesktopRuntime()
    frame = rt.capture_frame(1)

    # 1) aura_silent: 3 steps reuse 1 WS, skip benign rate_limits.updated, send compact delta
    #    with only the latest single receipt on Turn 2+.
    aura_ws_count = 0
    aura_updates: list[dict[str, Any]] = []

    async def _aura_handler(ws: Any) -> None:
        nonlocal aura_ws_count
        aura_ws_count += 1
        turn_idx = 0
        await ws.send(json.dumps({"type": "session.created", "session": {"ready": True}}))
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                turn_idx += 1
                aura_updates.append(msg["session"])
                if turn_idx >= 2:
                    # Benign server notice before session.updated must be skipped cleanly.
                    await ws.send(json.dumps({"type": "rate_limits.updated", "rate_limits": []}))
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                reply = (
                    '{"action":"click","x":500,"y":500}'
                    if turn_idx < 3
                    else '{"action":"done","reason":"Completed on 1 WS"}'
                )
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

    async with websockets.serve(_aura_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                profile="aura_silent",
                mode="single",
                action_format="json",
            )
        )
        old_receipt = {
            "action": {"kind": "click", "x": 10, "y": 10},
            "ok": True,
            "detail": "old-step",
        }
        new_receipt = {
            "action": {"kind": "click", "x": 500, "y": 500},
            "ok": True,
            "detail": "latest-step",
        }
        r1 = await planner.plan(TurnContext("s-aura", 1, 1, "Complete workflow", frame))
        r2 = await planner.plan(
            TurnContext("s-aura", 1, 2, "Complete workflow", frame, history=(old_receipt,))
        )
        r3 = await planner.plan(
            TurnContext(
                "s-aura", 1, 3, "Complete workflow", frame, history=(old_receipt, new_receipt)
            )
        )
        await planner.close()

    assert aura_ws_count == 1
    assert r1.action.kind is ActionKind.CLICK
    assert r2.action.kind is ActionKind.CLICK
    assert r3.action.kind is ActionKind.DONE
    assert len(aura_updates) == 3
    assert "aura_system_prompt" in aura_updates[0]["extra_body"]
    assert "aura_system_prompt" not in aura_updates[1]["extra_body"]
    assert "aura_system_prompt" not in aura_updates[2]["extra_body"]
    delta3 = aura_updates[2]["extra_body"]["aura_user_text"]
    assert "Step: 3" in delta3
    assert "latest-step" in delta3
    assert "old-step" not in delta3

    # 2) minicpm_tdm: 3 steps reuse 1 WS and send session.update only once on Turn 1.
    tdm_ws_count = 0
    tdm_msg_types: list[str] = []

    async def _tdm_handler(ws: Any) -> None:
        nonlocal tdm_ws_count
        tdm_ws_count += 1
        step_seen = 0
        async for raw in ws:
            msg = json.loads(raw)
            mtype = str(msg.get("type"))
            tdm_msg_types.append(mtype)
            if mtype == "session.update":
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "response.create":
                step_seen += 1
                delta = (
                    '{"action":"click","x":500,"y":500}'
                    if step_seen < 3
                    else '{"action":"done","reason":"TDM reused"}'
                )
                await ws.send(json.dumps({"type": "response.text.delta", "delta": delta}))
                await ws.send(
                    json.dumps({"type": "response.done", "response": {"status": "completed"}})
                )

    async with websockets.serve(_tdm_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                profile="minicpm_tdm",
                mode="single",
                action_format="json",
            )
        )
        for step in (1, 2, 3):
            await planner.plan(TurnContext("s-tdm", 1, step, "TDM flow", frame))
        await planner.close()

    assert tdm_ws_count == 1
    assert tdm_msg_types.count("session.update") == 1
    assert tdm_msg_types.count("input_video_frame.append") == 3
    assert tdm_msg_types.count("conversation.item.create") == 3
    assert tdm_msg_types.count("response.create") == 3


@pytest.mark.asyncio
async def test_persistent_ws_rebases_on_revision_mode_max_turns_and_cleans_up_on_hooks() -> None:
    rt = VirtualDesktopRuntime()
    frame = rt.capture_frame(1)
    conn_updates: list[list[dict[str, Any]]] = []
    close_codes: list[int | None] = []

    async def _handler(ws: Any) -> None:
        updates: list[dict[str, Any]] = []
        conn_updates.append(updates)
        is_dual = False
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                eb = msg["session"].get("extra_body") or {}
                updates.append(msg["session"])
                if "aura_system_prompt" in eb:
                    is_dual = "watcher" in str(eb["aura_system_prompt"]).lower()
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                delta = (
                    "<|respond|>Click CONFIRM"
                    if is_dual
                    else '<|respond|>{"action":"click","x":500,"y":500}'
                )
                await ws.send(
                    json.dumps({"type": "response.output_audio_transcript.delta", "delta": delta})
                )
                await ws.send(
                    json.dumps({"type": "response.done", "response": {"status": "completed"}})
                )
        code = getattr(ws, "close_code", None)
        if code is None and getattr(ws, "protocol", None) is not None:
            code = ws.protocol.close_code
        close_codes.append(code)

    async with websockets.serve(_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                profile="aura_silent",
                mode="single",
                action_format="json",
                max_session_turns=2,
            ),
            grounding_planner=ScriptedPlanner(),
        )
        # WS #1: Turns 1 & 2 share the same connection (max_session_turns=2).
        await planner.plan(TurnContext("s-rebase", 1, 1, "Goal A", frame))
        await planner.plan(TurnContext("s-rebase", 1, 2, "Goal A", frame))
        assert len(conn_updates) == 1
        assert "aura_system_prompt" in conn_updates[0][0]["extra_body"]
        assert "aura_system_prompt" not in conn_updates[0][1]["extra_body"]

        # WS #2: Turn 3 hits max_session_turns=2 -> cleanly closes WS #1 and rebases with full prompt.
        await planner.plan(TurnContext("s-rebase", 1, 3, "Goal A", frame))
        assert len(conn_updates) == 2
        assert "aura_system_prompt" in conn_updates[1][0]["extra_body"]

        # WS #3: Revision change (1 -> 2) -> cleanly closes WS #2 and opens fresh WS #3.
        await planner.plan(TurnContext("s-rebase", 2, 1, "Goal B", frame))
        assert len(conn_updates) == 3
        assert "aura_system_prompt" in conn_updates[2][0]["extra_body"]

        # WS #4: Mode change (single -> dual) -> cleanly closes WS #3 and opens WS #4 with watcher prompt.
        r_dual = await planner.plan(
            TurnContext("s-rebase", 2, 2, "Goal B", frame, duplex_mode="dual")
        )
        assert "+mock-scripted" in r_dual.model
        assert len(conn_updates) == 4
        assert "watcher" in conn_updates[3][0]["extra_body"]["aura_system_prompt"].lower()

        # on_revision_reset immediately evicts WS #4 -> next turn opens WS #5.
        planner.on_revision_reset("s-rebase", 3)
        await planner.plan(TurnContext("s-rebase", 3, 1, "Goal C", frame))
        assert len(conn_updates) == 5

        # on_session_close immediately evicts WS #5 -> next turn opens WS #6.
        planner.on_session_close("s-rebase")
        await planner.plan(TurnContext("s-rebase", 3, 2, "Goal C", frame))
        assert len(conn_updates) == 6

        await planner.close()

    assert close_codes == [1000] * 6


@pytest.mark.asyncio
async def test_persistent_ws_reconnects_once_on_pre_response_drop_but_fails_closed_on_protocol_errors() -> (
    None
):
    rt = VirtualDesktopRuntime()
    frame = rt.capture_frame(1)

    # 1) Pre-response disconnect on reused WS transparently rebuilds once with full context.
    reconnect_conns: list[list[dict[str, Any]]] = []

    async def _drop_on_reuse_handler(ws: Any) -> None:
        conn_idx = len(reconnect_conns)
        updates: list[dict[str, Any]] = []
        reconnect_conns.append(updates)
        turns_on_conn = 0
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                updates.append(msg["session"])
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                turns_on_conn += 1
                if conn_idx == 0 and turns_on_conn == 2:
                    # Simulate abrupt disconnect on reused WS before any response event.
                    await ws.close(code=1011, reason="stale backend restart")
                    return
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

    async with websockets.serve(_drop_on_reuse_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                action_format="json",
            )
        )
        r1 = await planner.plan(TurnContext("s-drop", 1, 1, "Click CONFIRM", frame))
        r2 = await planner.plan(TurnContext("s-drop", 1, 2, "Click CONFIRM", frame))
        await planner.close()

    assert r1.action.kind is ActionKind.CLICK
    assert r2.action.kind is ActionKind.CLICK
    assert len(reconnect_conns) == 2
    # Rebuilt WS #2 must receive the full initial session.update with system prompt.
    assert "aura_system_prompt" in reconnect_conns[1][0]["extra_body"]

    # 2) Mid-stream disconnect AFTER a partial response event must fail closed (no silent retry).
    midstream_conns = 0

    async def _midstream_drop_handler(ws: Any) -> None:
        nonlocal midstream_conns
        midstream_conns += 1
        turn_no = 0
        async for raw in ws:
            msg = json.loads(raw)
            if msg.get("type") == "session.update":
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif msg.get("type") == "input_audio_buffer.commit":
                turn_no += 1
                if turn_no == 1:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.output_audio_transcript.delta",
                                "delta": '{"action":"click","x":500,"y":500}',
                            }
                        )
                    )
                    await ws.send(
                        json.dumps({"type": "response.done", "response": {"status": "completed"}})
                    )
                else:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.output_audio_transcript.delta",
                                "delta": '{"action":"click"',
                            }
                        )
                    )
                    await ws.close(code=1011, reason="mid-stream drop")
                    return

    async with websockets.serve(_midstream_drop_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                action_format="json",
            )
        )
        await planner.plan(TurnContext("s-mid", 1, 1, "Click CONFIRM", frame))
        with pytest.raises(PlannerError, match="connection failed"):
            await planner.plan(TurnContext("s-mid", 1, 2, "Click CONFIRM", frame))
        await planner.close()
    assert midstream_conns == 1

    # 3) Protocol violations on a reused WS must immediately close(1000), evict, and NEVER retry.
    proto_violations: list[tuple[str, str, list[dict[str, Any]], str]] = [
        (
            "bad_modalities",
            "update",
            [{"type": "session.updated", "session": {"modalities": ["audio"]}}],
            r"invalid modalities",
        ),
        (
            "tts_enabled",
            "update",
            [
                {
                    "type": "session.updated",
                    "session": {
                        "modalities": ["text", "audio"],
                        "extra_body": {"disable_tts": False},
                    },
                }
            ],
            r"disable_tts=False",
        ),
        (
            "premature_output",
            "update",
            [{"type": "response.output_audio.delta", "delta": "AAAA"}],
            r"premature output",
        ),
        (
            "unexpected_audio",
            "commit",
            [{"type": "response.output_audio.delta", "delta": "AAAA"}],
            r"unexpected audio",
        ),
        (
            "failed_status",
            "commit",
            [{"type": "response.done", "response": {"status": "failed"}}],
            r"explicit completed status",
        ),
        (
            "partial_listen",
            "commit",
            [
                {"type": "response.output_audio_transcript.delta", "delta": '{"action":"click"'},
                {"type": "response.listen"},
            ],
            r"returned to listen after partial text",
        ),
    ]

    for label, stage, bad_events, match_err in proto_violations:
        conns = 0
        codes: list[int | None] = []

        async def _proto_handler(
            ws: Any,
            bad_stage: str = stage,
            evts: list[dict[str, Any]] = bad_events,
            c_list: list[int | None] = codes,
        ) -> None:
            nonlocal conns
            conns += 1
            tnum = 0
            async for raw in ws:
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "session.update":
                    tnum += 1
                    if tnum == 2 and bad_stage == "update":
                        for item in evts:
                            await ws.send(json.dumps(item))
                    else:
                        await ws.send(
                            json.dumps({"type": "session.updated", "session": msg["session"]})
                        )
                elif mtype == "input_audio_buffer.commit":
                    if tnum == 2 and bad_stage == "commit":
                        for item in evts:
                            await ws.send(json.dumps(item))
                    else:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "response.output_audio_transcript.delta",
                                    "delta": '{"action":"click","x":500,"y":500}',
                                }
                            )
                        )
                        await ws.send(
                            json.dumps(
                                {"type": "response.done", "response": {"status": "completed"}}
                            )
                        )
            code = getattr(ws, "close_code", None)
            if code is None and getattr(ws, "protocol", None) is not None:
                code = ws.protocol.close_code
            c_list.append(code)

        async with websockets.serve(_proto_handler, "127.0.0.1", 0) as backend:
            bport = backend.sockets[0].getsockname()[1]
            planner = RealtimeDuplexPlanner(
                DuplexSettings(
                    ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                    action_format="json",
                    max_parse_retries=0,
                )
            )
            await planner.plan(TurnContext(f"s-p-{label}", 1, 1, "Click CONFIRM", frame))
            with pytest.raises(PlannerError, match=match_err):
                await planner.plan(TurnContext(f"s-p-{label}", 1, 2, "Click CONFIRM", frame))
            # Verify evicted: a fresh turn after error opens a brand-new WS (#2).
            res_after = await planner.plan(
                TurnContext(f"s-p-{label}", 1, 3, "Click CONFIRM", frame)
            )
            assert res_after.action.kind is ActionKind.CLICK
            await planner.close()
        assert conns == 2, label
        assert codes == [1000, 1000], label


@pytest.mark.asyncio
async def test_passive_frame_allows_native_silent_gate_without_retry_and_steering_overrides() -> (
    None
):
    from mysky.protocol import DesktopAction

    rt = VirtualDesktopRuntime()
    frame = rt.capture_frame(1)
    seen_updates: list[dict[str, Any]] = []
    commit_count = 0

    async def _handler(ws: Any) -> None:
        nonlocal commit_count
        user_text = ""
        force_resp = False
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                eb = msg["session"].get("extra_body") or {}
                seen_updates.append(eb)
                user_text = str(eb.get("aura_user_text") or "")
                force_resp = bool(eb.get("aura_force_respond"))
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                commit_count += 1
                if "Previous turn returned silence" in user_text and force_resp:
                    reply = '{"action":"click","x":123,"y":456,"label":"Cancel"}'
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
                else:
                    await ws.send(json.dumps({"type": "response.listen"}))

    async with websockets.serve(_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                profile="aura_silent",
                mode="single",
                action_format="json",
                force_respond=True,
                max_parse_retries=0,
            )
        )
        # 1) Fresh WS passive_frame=True: sends force_respond=False and returns NOOP with NO retry.
        p1 = await planner.plan(
            TurnContext("s-pass", 1, 1, "Wait for page load", frame, passive_frame=True)
        )
        assert p1.action.kind is ActionKind.NOOP
        assert p1.action.reason == "duplex_silent_gate"
        assert commit_count == 1
        assert seen_updates[0]["aura_force_respond"] is False
        assert "Do NOT output <|silent|>" not in seen_updates[0]["aura_user_text"]

        # 2) Reused WS passive_frame=True: sends empty delta text + force_respond=False, NO retry.
        p2 = await planner.plan(
            TurnContext("s-pass", 1, 2, "Wait for page load", frame, passive_frame=True)
        )
        assert p2.action.kind is ActionKind.NOOP
        assert p2.action.reason == "duplex_silent_gate"
        assert commit_count == 2
        assert seen_updates[1]["aura_user_text"] == ""
        assert seen_updates[1]["aura_force_respond"] is False

        # 3) Live steering_text overrides passive silence even when has_progress=True and passive_frame=True!
        done_receipt = ({"action": {"kind": "click", "x": 500, "y": 500}, "ok": True},)
        steered = await planner.plan(
            TurnContext(
                "s-pass",
                1,
                3,
                "Wait for page load",
                frame,
                history=done_receipt,
                steering_text="Click Cancel instead",
                passive_frame=True,
            )
        )
        assert steered.action.kind is ActionKind.CLICK
        assert steered.action.target is not None
        assert steered.action.target.x == 123
        assert commit_count == 4  # 1st silent + 1 retry with force_respond=True
        assert "[Live user steering]: Click Cancel instead" in seen_updates[2]["aura_user_text"]
        assert seen_updates[3]["aura_force_respond"] is True
        await planner.close()

        # 4) Dual mode forwards steering_text into grounding_planner TurnContext.
        grounded_ctxs: list[TurnContext] = []

        class _SteerGrounder(ScriptedPlanner):
            async def plan(self, ctx: TurnContext) -> Any:
                grounded_ctxs.append(ctx)
                return await super().plan(ctx)

        grounder = _SteerGrounder(actions=[DesktopAction(kind=ActionKind.CLICK, text="Cancel")])
        dual_planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                profile="aura_silent",
                mode="dual",
            ),
            grounding_planner=grounder,
        )
        r_dual = await dual_planner.plan(
            TurnContext(
                "s-steer-dual",
                1,
                2,
                "Submit form",
                frame,
                steering_text="Actually click Cancel",
            )
        )
        assert r_dual.action.kind is ActionKind.CLICK
        assert len(grounded_ctxs) == 1
        assert grounded_ctxs[0].steering_text == "Actually click Cancel"
        assert "Actually click Cancel" in (
            f"{grounded_ctxs[0].goal}\n{grounded_ctxs[0].extra_instructions}"
        )
        await dual_planner.close()


@pytest.mark.asyncio
async def test_cancel_inflight_and_cancelled_error_drain_keep_or_evict_ws() -> None:
    rt = VirtualDesktopRuntime()
    frame = rt.capture_frame(1)

    # 1) CancelledError during generation sends response.cancel, drains cleanly, and REUSES WS #1!
    ws_count = 0
    cancel_events_seen = 0
    in_generation = asyncio.Event()

    async def _cancellable_handler(ws: Any) -> None:
        nonlocal ws_count, cancel_events_seen
        ws_count += 1
        user_text = ""
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                eb = msg["session"].get("extra_body") or {}
                user_text = str(eb.get("aura_user_text") or "")
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                if "SLOW_GEN" in user_text:
                    in_generation.set()
                    # Wait for response.cancel from client rather than finishing immediately.
                else:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.output_audio_transcript.delta",
                                "delta": '<|respond|>{"action":"click","x":321,"y":654}',
                            }
                        )
                    )
                    await ws.send(
                        json.dumps({"type": "response.done", "response": {"status": "completed"}})
                    )
            elif mtype == "response.cancel":
                cancel_events_seen += 1
                await ws.send(
                    json.dumps({"type": "response.done", "response": {"status": "cancelled"}})
                )

    async with websockets.serve(_cancellable_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                action_format="json",
            )
        )
        slow_task = asyncio.create_task(
            planner.plan(TurnContext("s-cancel", 1, 1, "SLOW_GEN task", frame))
        )
        await asyncio.wait_for(in_generation.wait(), timeout=2.0)
        slow_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await slow_task

        assert cancel_events_seen == 1
        assert ws_count == 1

        # Immediate follow-up steer turn must reuse the SAME WS (#1)!
        res_steer = await planner.plan(
            TurnContext("s-cancel", 1, 2, "Steered task", frame, steering_text="Click 321,654")
        )
        assert res_steer.action.kind is ActionKind.CLICK
        assert res_steer.action.target is not None
        assert res_steer.action.target.x == 321
        assert ws_count == 1

        # Explicit cancel_inflight() sends response.cancel, raises PlannerError, and preserves WS!
        in_generation.clear()
        slow_task2 = asyncio.create_task(
            planner.plan(TurnContext("s-cancel", 1, 3, "SLOW_GEN again", frame))
        )
        await asyncio.wait_for(in_generation.wait(), timeout=2.0)
        await planner.cancel_inflight("s-cancel")
        with pytest.raises(PlannerError, match="cancelled"):
            await slow_task2
        assert cancel_events_seen == 2
        res_after = await planner.plan(TurnContext("s-cancel", 1, 4, "Continue", frame))
        assert res_after.action.kind is ActionKind.CLICK
        assert ws_count == 1

        # If on_revision_reset marked closed BEFORE CancelledError, WS must be evicted, not kept!
        in_generation.clear()
        slow_task3 = asyncio.create_task(
            planner.plan(TurnContext("s-cancel", 1, 5, "SLOW_GEN reset", frame))
        )
        await asyncio.wait_for(in_generation.wait(), timeout=2.0)
        planner.on_revision_reset("s-cancel", 2)
        slow_task3.cancel()
        with pytest.raises(asyncio.CancelledError):
            await slow_task3
        res_rev2 = await planner.plan(TurnContext("s-cancel", 2, 1, "Fresh rev 2", frame))
        assert res_rev2.action.kind is ActionKind.CLICK
        assert ws_count == 2
        await planner.close()

    # 2) Drain timeout on CancelledError (server ignores response.cancel) must close(1000) & evict!
    hang_ws_count = 0
    hang_codes: list[int | None] = []
    hang_ready = asyncio.Event()

    async def _hanging_cancel_handler(ws: Any) -> None:
        nonlocal hang_ws_count
        hang_ws_count += 1
        user_text = ""
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                eb = msg["session"].get("extra_body") or {}
                user_text = str(eb.get("aura_user_text") or "")
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                if "HANG_CANCEL" in user_text:
                    hang_ready.set()
                else:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.output_audio_transcript.delta",
                                "delta": '{"action":"done","reason":"fresh ws"}',
                            }
                        )
                    )
                    await ws.send(
                        json.dumps({"type": "response.done", "response": {"status": "completed"}})
                    )
            elif mtype == "response.cancel":
                # Intentionally ignore response.cancel to trigger drain timeout.
                pass
        code = getattr(ws, "close_code", None)
        if code is None and getattr(ws, "protocol", None) is not None:
            code = ws.protocol.close_code
        hang_codes.append(code)

    async with websockets.serve(_hanging_cancel_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                action_format="json",
            )
        )
        hang_task = asyncio.create_task(
            planner.plan(TurnContext("s-hang", 1, 1, "HANG_CANCEL", frame))
        )
        await asyncio.wait_for(hang_ready.wait(), timeout=2.0)
        hang_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await hang_task

        res_fresh = await planner.plan(TurnContext("s-hang", 1, 2, "After evict", frame))
        assert res_fresh.action.kind is ActionKind.DONE
        await planner.close()

    assert hang_ws_count == 2
    assert hang_codes == [1000, 1000]


@pytest.mark.asyncio
async def test_persistent_session_disabled_and_stateless_fallback_to_ephemeral_ws() -> None:
    rt = VirtualDesktopRuntime()
    frame = rt.capture_frame(1)
    ws_count = 0
    close_codes: list[int | None] = []

    async def _handler(ws: Any) -> None:
        nonlocal ws_count
        ws_count += 1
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
                            "delta": '{"action":"click","x":500,"y":500}',
                        }
                    )
                )
                await ws.send(
                    json.dumps({"type": "response.done", "response": {"status": "completed"}})
                )
        code = getattr(ws, "close_code", None)
        if code is None and getattr(ws, "protocol", None) is not None:
            code = ws.protocol.close_code
        close_codes.append(code)

    async with websockets.serve(_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        # 1) persistent_session=False uses short-lived per-turn connections.
        ephemeral_planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                persistent_session=False,
                action_format="json",
            )
        )
        await ephemeral_planner.plan(TurnContext("s-eph", 1, 1, "Turn 1", frame))
        await ephemeral_planner.plan(TurnContext("s-eph", 1, 2, "Turn 2", frame))
        await ephemeral_planner.close()
        assert ws_count == 2

        # 2) persistent_session=True still falls back to short-lived WS for empty or stateless session_id.
        persistent_planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                persistent_session=True,
                action_format="json",
            )
        )
        await persistent_planner.plan(TurnContext("", 1, 1, "Empty sid", frame))
        await persistent_planner.plan(TurnContext("stateless", 1, 1, "Stateless sid", frame))
        await persistent_planner.close()
        assert ws_count == 4

    assert close_codes == [1000] * 4


@pytest.mark.asyncio
async def test_aura_silent_accepts_static_text_audio_capability_and_enforces_runtime_guards() -> (
    None
):
    rt = VirtualDesktopRuntime()
    frame = rt.capture_frame(1)

    # 1) Real AURA_2 echoes static capabilities ["text", "audio"] (or ["audio", "text"]) in
    #    session.updated while honoring disable_tts=True (zero runtime audio delta).
    for echoed_mods in (["text", "audio"], ["audio", "text"]):
        ws_count = 0
        turns_seen = 0

        async def _static_cap_handler(ws: Any, mods: list[str] = echoed_mods) -> None:
            nonlocal ws_count, turns_seen
            ws_count += 1
            async for raw in ws:
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "session.update":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "session.updated",
                                "session": {
                                    "modalities": mods,
                                    "extra_body": {"disable_tts": True},
                                },
                            }
                        )
                    )
                elif mtype == "input_audio_buffer.commit":
                    turns_seen += 1
                    reply = (
                        '{"action":"click","x":500,"y":500}'
                        if turns_seen == 1
                        else '{"action":"done","reason":"Multi-turn static cap ok"}'
                    )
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

        async with websockets.serve(_static_cap_handler, "127.0.0.1", 0) as backend:
            bport = backend.sockets[0].getsockname()[1]
            planner = RealtimeDuplexPlanner(
                DuplexSettings(
                    ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                    action_format="json",
                )
            )
            r1 = await planner.plan(TurnContext("s-cap", 1, 1, "Click CONFIRM", frame))
            r2 = await planner.plan(TurnContext("s-cap", 1, 2, "Click CONFIRM", frame))
            await planner.close()

        assert ws_count == 1
        assert turns_seen == 2
        assert r1.action.kind is ActionKind.CLICK
        assert r2.action.kind is ActionKind.DONE

    # 2) If server echoes ["text", "audio"] and then actually streams runtime audio delta,
    #    adapter immediately aborts, closes(1000), evicts from pool, and raises PlannerError.
    audio_leak_conns = 0
    audio_leak_codes: list[int | None] = []

    async def _cap_then_audio_leak_handler(ws: Any) -> None:
        nonlocal audio_leak_conns
        audio_leak_conns += 1
        conn_no = audio_leak_conns
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                await ws.send(
                    json.dumps(
                        {"type": "session.updated", "session": {"modalities": ["text", "audio"]}}
                    )
                )
            elif mtype == "input_audio_buffer.commit":
                if conn_no == 1:
                    await ws.send(
                        json.dumps({"type": "response.output_audio.delta", "delta": "AAAA"})
                    )
                else:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.output_audio_transcript.delta",
                                "delta": '{"action":"done","reason":"Clean after eviction"}',
                            }
                        )
                    )
                    await ws.send(
                        json.dumps({"type": "response.done", "response": {"status": "completed"}})
                    )
        code = getattr(ws, "close_code", None)
        if code is None and getattr(ws, "protocol", None) is not None:
            code = ws.protocol.close_code
        audio_leak_codes.append(code)

    async with websockets.serve(_cap_then_audio_leak_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                action_format="json",
            )
        )
        with pytest.raises(PlannerError, match="unexpected audio"):
            await planner.plan(TurnContext("s-leak", 1, 1, "Click CONFIRM", frame))
        # Evicted from pool: next turn opens a brand-new WS (#2).
        r_clean = await planner.plan(TurnContext("s-leak", 1, 2, "Click CONFIRM", frame))
        assert r_clean.action.kind is ActionKind.DONE
        await planner.close()

    assert audio_leak_conns == 2
    assert audio_leak_codes == [1000, 1000]

    # 3) Invalid modalities, missing/non-dict session, or explicit disable_tts=False must fail
    #    fast during handshake with zero frames uploaded and clean 1000 close.
    bad_handshakes: list[tuple[str, dict[str, Any], str]] = [
        ("missing_session", {"type": "session.updated"}, r"missing 'session' object"),
        ("non_dict_session", {"type": "session.updated", "session": "bad"}, r"missing 'session'"),
        (
            "audio_only",
            {"type": "session.updated", "session": {"modalities": ["audio"]}},
            r"invalid modalities",
        ),
        (
            "empty_modalities",
            {"type": "session.updated", "session": {"modalities": []}},
            r"invalid modalities",
        ),
        (
            "duplicate_text",
            {"type": "session.updated", "session": {"modalities": ["text", "text"]}},
            r"invalid modalities",
        ),
        (
            "unknown_video",
            {"type": "session.updated", "session": {"modalities": ["text", "video"]}},
            r"invalid modalities",
        ),
        (
            "non_string_entry",
            {"type": "session.updated", "session": {"modalities": ["text", 123]}},
            r"invalid modalities",
        ),
        (
            "disable_tts_false",
            {
                "type": "session.updated",
                "session": {
                    "modalities": ["text", "audio"],
                    "extra_body": {"disable_tts": False},
                },
            },
            r"disable_tts=False",
        ),
    ]

    for label, reply_event, match_err in bad_handshakes:
        seen_client_types: list[str] = []
        close_codes_hs: list[int | None] = []

        async def _bad_hs_handler(
            ws: Any,
            ev: dict[str, Any] = reply_event,
            seen: list[str] = seen_client_types,
            codes: list[int | None] = close_codes_hs,
        ) -> None:
            async for raw in ws:
                msg = json.loads(raw)
                seen.append(str(msg.get("type")))
                if msg.get("type") == "session.update":
                    await ws.send(json.dumps(ev))
            code = getattr(ws, "close_code", None)
            if code is None and getattr(ws, "protocol", None) is not None:
                code = ws.protocol.close_code
            codes.append(code)

        async with websockets.serve(_bad_hs_handler, "127.0.0.1", 0) as backend:
            bport = backend.sockets[0].getsockname()[1]
            planner = RealtimeDuplexPlanner(
                DuplexSettings(
                    ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                    turn_timeout_s=5.0,
                )
            )
            t0 = time.monotonic()
            with pytest.raises(PlannerError, match=match_err):
                await planner.plan(TurnContext(f"s-hs-{label}", 1, 1, "Click CONFIRM", frame))
            elapsed = time.monotonic() - t0
            await planner.close()

        assert elapsed < 1.5, label
        assert seen_client_types == ["session.update"], label
        assert close_codes_hs == [1000], label


@pytest.mark.asyncio
async def test_persistent_ws_rejects_replayed_retired_response_ids_and_keeps_idless_compat() -> (
    None
):
    rt = VirtualDesktopRuntime()
    frame = rt.capture_frame(1)

    # 1) After Turn 1 completes with response ID r1, Turn 2 receives response.created(r2) followed
    #    by replayed delta(r1) + done(r1): must reject, close(1000), evict, and never return r1!
    conns_completed = 0
    codes_completed: list[int | None] = []

    async def _replay_completed_handler(ws: Any) -> None:
        nonlocal conns_completed
        conns_completed += 1
        conn_idx = conns_completed
        turn_no = 0
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                turn_no += 1
                if conn_idx == 1 and turn_no == 1:
                    await ws.send(
                        json.dumps({"type": "response.created", "response": {"id": "r1"}})
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.output_audio_transcript.delta",
                                "response_id": "r1",
                                "delta": '{"action":"click","x":500,"y":500,"label":"CONFIRM"}',
                            }
                        )
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.done",
                                "response": {"id": "r1", "status": "completed"},
                            }
                        )
                    )
                elif conn_idx == 1 and turn_no == 2:
                    await ws.send(
                        json.dumps({"type": "response.created", "response": {"id": "r2"}})
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.output_audio_transcript.delta",
                                "response_id": "r1",
                                "delta": '{"action":"click","x":500,"y":500,"label":"CONFIRM"}',
                            }
                        )
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.done",
                                "response": {"id": "r1", "status": "completed"},
                            }
                        )
                    )
                else:
                    await ws.send(
                        json.dumps({"type": "response.created", "response": {"id": "r3"}})
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.output_audio_transcript.delta",
                                "response_id": "r3",
                                "delta": '{"action":"done","reason":"Clean fresh WS"}',
                            }
                        )
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.done",
                                "response": {"id": "r3", "status": "completed"},
                            }
                        )
                    )
        code = getattr(ws, "close_code", None)
        if code is None and getattr(ws, "protocol", None) is not None:
            code = ws.protocol.close_code
        codes_completed.append(code)

    async with websockets.serve(_replay_completed_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                action_format="json",
            )
        )
        r1 = await planner.plan(TurnContext("s-rid-1", 1, 1, "Click CONFIRM", frame))
        assert r1.action.kind is ActionKind.CLICK
        with pytest.raises(PlannerError, match="retired response ID 'r1'"):
            await planner.plan(TurnContext("s-rid-1", 1, 2, "Click CONFIRM", frame))
        # Evicted from pool: next turn opens a brand-new WS (#2).
        r3 = await planner.plan(TurnContext("s-rid-1", 1, 3, "Click CONFIRM", frame))
        assert r3.action.kind is ActionKind.DONE
        await planner.close()

    assert conns_completed == 2
    assert codes_completed == [1000, 1000]

    # 2) After Turn 1 (r1) is cancelled and cleanly drained, Turn 2 receives response.created(r2)
    #    followed by replayed r1 -> must reject, close(1000), and evict!
    conns_cancelled = 0
    codes_cancelled: list[int | None] = []
    cancel_ready = asyncio.Event()

    async def _replay_cancelled_handler(ws: Any) -> None:
        nonlocal conns_cancelled
        conns_cancelled += 1
        conn_idx = conns_cancelled
        turn_no = 0
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                turn_no += 1
                if conn_idx == 1 and turn_no == 1:
                    await ws.send(
                        json.dumps({"type": "response.created", "response": {"id": "r1"}})
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.output_audio_transcript.delta",
                                "response_id": "r1",
                                "delta": '{"action":"click"',
                            }
                        )
                    )
                    cancel_ready.set()
                elif conn_idx == 1 and turn_no == 2:
                    await ws.send(
                        json.dumps({"type": "response.created", "response": {"id": "r2"}})
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.output_audio_transcript.delta",
                                "response_id": "r1",
                                "delta": '{"action":"click","x":1,"y":1}',
                            }
                        )
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.done",
                                "response": {"id": "r1", "status": "completed"},
                            }
                        )
                    )
                else:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.output_audio_transcript.delta",
                                "delta": '{"action":"done","reason":"Recovered after cancel replay"}',
                            }
                        )
                    )
                    await ws.send(
                        json.dumps({"type": "response.done", "response": {"status": "completed"}})
                    )
            elif mtype == "response.cancel":
                # Even if response.done omits id, r1 was already captured before cancellation.
                await ws.send(
                    json.dumps({"type": "response.done", "response": {"status": "cancelled"}})
                )
        code = getattr(ws, "close_code", None)
        if code is None and getattr(ws, "protocol", None) is not None:
            code = ws.protocol.close_code
        codes_cancelled.append(code)

    async with websockets.serve(_replay_cancelled_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                action_format="json",
            )
        )
        t1 = asyncio.create_task(planner.plan(TurnContext("s-rid-2", 1, 1, "Initial goal", frame)))
        await asyncio.wait_for(cancel_ready.wait(), timeout=2.0)
        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1
        assert conns_cancelled == 1
        with pytest.raises(PlannerError, match="retired response ID 'r1'"):
            await planner.plan(TurnContext("s-rid-2", 1, 2, "Steered goal", frame))
        r_fresh = await planner.plan(TurnContext("s-rid-2", 1, 3, "Steered goal", frame))
        assert r_fresh.action.kind is ActionKind.DONE
        await planner.close()

    assert conns_cancelled == 2
    assert codes_cancelled == [1000, 1000]

    # 3) Control: legitimate ID-less server continues reusing a single persistent WS across turns.
    idless_conns = 0

    async def _idless_handler(ws: Any) -> None:
        nonlocal idless_conns
        idless_conns += 1
        turn_no = 0
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                turn_no += 1
                delta = (
                    '{"action":"click","x":500,"y":500}'
                    if turn_no < 3
                    else '{"action":"done","reason":"ID-less reuse ok"}'
                )
                await ws.send(
                    json.dumps({"type": "response.output_audio_transcript.delta", "delta": delta})
                )
                await ws.send(
                    json.dumps({"type": "response.done", "response": {"status": "completed"}})
                )

    async with websockets.serve(_idless_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                action_format="json",
            )
        )
        a1 = await planner.plan(TurnContext("s-idless", 1, 1, "Click", frame))
        a2 = await planner.plan(TurnContext("s-idless", 1, 2, "Click", frame))
        a3 = await planner.plan(TurnContext("s-idless", 1, 3, "Click", frame))
        await planner.close()

    assert idless_conns == 1
    assert a1.action.kind is ActionKind.CLICK
    assert a2.action.kind is ActionKind.CLICK
    assert a3.action.kind is ActionKind.DONE


@pytest.mark.asyncio
async def test_cancel_drain_rejects_malformed_or_audio_payloads_and_first_turn_cancel_preserves_last_goal() -> (
    None
):
    rt = VirtualDesktopRuntime()
    frame = rt.capture_frame(1)

    # 1) Malformed text-done (transcript: null), bad delta, or audio.delta during cancel drain
    #    must evict and close(1000) the WS instead of keeping a dirty connection alive.
    dirty_drain_cases: list[tuple[str, list[dict[str, Any]]]] = [
        (
            "null_transcript_done",
            [
                {"type": "response.output_audio_transcript.done", "transcript": None},
                {"type": "response.done", "response": {"status": "cancelled"}},
            ],
        ),
        (
            "audio_delta_during_drain",
            [
                {"type": "response.output_audio.delta", "delta": "AAAA"},
                {"type": "response.done", "response": {"status": "cancelled"}},
            ],
        ),
        (
            "non_string_delta_during_drain",
            [
                {"type": "response.output_audio_transcript.delta", "delta": 999},
                {"type": "response.done", "response": {"status": "cancelled"}},
            ],
        ),
    ]

    for label, drain_events in dirty_drain_cases:
        conns = 0
        codes: list[int | None] = []
        ready = asyncio.Event()

        async def _dirty_drain_handler(
            ws: Any,
            evts: list[dict[str, Any]] = drain_events,
            c_list: list[int | None] = codes,
            ev_ready: asyncio.Event = ready,
        ) -> None:
            nonlocal conns
            conns += 1
            conn_no = conns
            async for raw in ws:
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "session.update":
                    await ws.send(
                        json.dumps({"type": "session.updated", "session": msg["session"]})
                    )
                elif mtype == "input_audio_buffer.commit":
                    if conn_no == 1:
                        ev_ready.set()
                    else:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "response.output_audio_transcript.delta",
                                    "delta": '{"action":"done","reason":"Clean WS #2"}',
                                }
                            )
                        )
                        await ws.send(
                            json.dumps(
                                {"type": "response.done", "response": {"status": "completed"}}
                            )
                        )
                elif mtype == "response.cancel":
                    for item in evts:
                        await ws.send(json.dumps(item))
            code = getattr(ws, "close_code", None)
            if code is None and getattr(ws, "protocol", None) is not None:
                code = ws.protocol.close_code
            c_list.append(code)

        async with websockets.serve(_dirty_drain_handler, "127.0.0.1", 0) as backend:
            bport = backend.sockets[0].getsockname()[1]
            planner = RealtimeDuplexPlanner(
                DuplexSettings(
                    ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                    action_format="json",
                )
            )
            task = asyncio.create_task(
                planner.plan(TurnContext(f"s-dirty-{label}", 1, 1, "Slow goal", frame))
            )
            await asyncio.wait_for(ready.wait(), timeout=2.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            # Evicted from pool: next turn must open WS #2.
            res = await planner.plan(TurnContext(f"s-dirty-{label}", 1, 2, "Next goal", frame))
            assert res.action.kind is ActionKind.DONE
            await planner.close()

        assert conns == 2, label
        assert codes == [1000, 1000], label

    # 2) Cancelling Turn 1 must NOT pollute sess.last_goal, so Turn 2 still transmits Goal:.
    seen_texts: list[str] = []
    t1_ready = asyncio.Event()

    async def _first_turn_cancel_handler(ws: Any) -> None:
        turn_no = 0
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                eb = msg["session"].get("extra_body") or {}
                seen_texts.append(str(eb.get("aura_user_text") or ""))
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                turn_no += 1
                if turn_no == 1:
                    t1_ready.set()
                else:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.output_audio_transcript.delta",
                                "delta": '{"action":"click","x":500,"y":500}',
                            }
                        )
                    )
                    await ws.send(
                        json.dumps({"type": "response.done", "response": {"status": "completed"}})
                    )
            elif mtype == "response.cancel":
                await ws.send(
                    json.dumps({"type": "response.done", "response": {"status": "cancelled"}})
                )

    async with websockets.serve(_first_turn_cancel_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                action_format="json",
            )
        )
        t1 = asyncio.create_task(
            planner.plan(TurnContext("s-goal-keep", 1, 1, "Open Settings", frame))
        )
        await asyncio.wait_for(t1_ready.wait(), timeout=2.0)
        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1
        assert planner._sessions["s-goal-keep"].last_goal == ""

        r2 = await planner.plan(TurnContext("s-goal-keep", 1, 2, "Open Settings", frame))
        assert r2.action.kind is ActionKind.CLICK
        assert len(seen_texts) == 2
        assert "Goal: Open Settings" in seen_texts[1]
        assert planner._sessions["s-goal-keep"].last_goal == "Open Settings"
        await planner.close()


def test_openai_compat_build_request_body_renders_steering_text() -> None:
    from mysky.providers import OpenAICompatPlanner

    frame = VirtualDesktopRuntime().capture_frame(1)
    planner = OpenAICompatPlanner(ModelSettings(model="vision-test"))

    body_with_steer = planner.build_request_body(
        TurnContext(
            session_id="s-oai",
            revision=1,
            step=2,
            goal="Submit form",
            frame=frame,
            steering_text="  Click Cancel instead  ",
        )
    )
    prompt_with_steer = body_with_steer["messages"][1]["content"][0]["text"]
    assert "Live user steering: Click Cancel instead" in prompt_with_steer

    body_no_steer = planner.build_request_body(
        TurnContext(session_id="s-oai", revision=1, step=2, goal="Submit form", frame=frame)
    )
    prompt_no_steer = body_no_steer["messages"][1]["content"][0]["text"]
    assert "Live user steering:" not in prompt_no_steer


def test_duplex_action_format_native_audio_and_video_fps_config_and_cli(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mysky.cli import build_parser, main

    for key in (
        "MYSKY_DUPLEX_ACTION_FORMAT",
        "MYSKY_DUPLEX_NATIVE_AUDIO",
        "MYSKY_VIDEO_STREAM_FPS",
    ):
        monkeypatch.delenv(key, raising=False)

    defaults = DuplexSettings.from_env()
    assert defaults.action_format == "skydive_17"
    assert defaults.native_audio_input is True
    assert defaults.video_stream_fps == 1.5

    monkeypatch.setenv("MYSKY_DUPLEX_ACTION_FORMAT", "json")
    monkeypatch.setenv("MYSKY_DUPLEX_NATIVE_AUDIO", "false")
    monkeypatch.setenv("MYSKY_VIDEO_STREAM_FPS", "9.5")
    custom = DuplexSettings.from_env()
    assert custom.action_format == "json"
    assert custom.native_audio_input is False
    assert custom.video_stream_fps == 4.0

    monkeypatch.setenv("MYSKY_VIDEO_STREAM_FPS", "-2.0")
    assert DuplexSettings.from_env().video_stream_fps == 0.0

    monkeypatch.setenv("MYSKY_VIDEO_STREAM_FPS", "nan")
    with pytest.raises(ValueError, match="MYSKY_VIDEO_STREAM_FPS"):
        DuplexSettings.from_env()
    monkeypatch.delenv("MYSKY_VIDEO_STREAM_FPS")

    monkeypatch.setenv("MYSKY_DUPLEX_ACTION_FORMAT", "xml")
    with pytest.raises(ValueError, match="MYSKY_DUPLEX_ACTION_FORMAT"):
        DuplexSettings.from_env()
    monkeypatch.delenv("MYSKY_DUPLEX_ACTION_FORMAT")

    parser = build_parser()
    gw_args = parser.parse_args(
        [
            "gateway",
            "--duplex-action-format",
            "json",
            "--no-duplex-native-audio",
            "--duplex-video-stream-fps",
            "2.5",
        ]
    )
    assert gw_args.duplex_action_format == "json"
    assert gw_args.duplex_native_audio is False
    assert gw_args.duplex_video_stream_fps == 2.5

    bench_args = parser.parse_args(
        [
            "duplex-bench",
            "--duplex-action-format",
            "json",
            "--no-duplex-native-audio",
            "--duplex-video-stream-fps",
            "0.5",
        ]
    )
    assert bench_args.duplex_action_format == "json"
    assert bench_args.duplex_native_audio is False
    assert bench_args.duplex_video_stream_fps == 0.5

    assert main(["gateway", "--duplex-video-stream-fps", "5.0"]) == 2
    assert main(["duplex-bench", "--duplex-video-stream-fps", "-0.1"]) == 2

    # supports_native_audio_stream truth table
    assert ScriptedPlanner().supports_native_audio_stream() is False
    assert (
        RealtimeDuplexPlanner(
            DuplexSettings(profile="aura_silent", persistent_session=True, native_audio_input=True)
        ).supports_native_audio_stream()
        is True
    )
    assert (
        RealtimeDuplexPlanner(
            DuplexSettings(profile="aura_silent", persistent_session=True, native_audio_input=False)
        ).supports_native_audio_stream()
        is False
    )
    assert (
        RealtimeDuplexPlanner(
            DuplexSettings(profile="aura_silent", persistent_session=False, native_audio_input=True)
        ).supports_native_audio_stream()
        is False
    )
    assert (
        RealtimeDuplexPlanner(
            DuplexSettings(profile="minicpm_tdm", persistent_session=True, native_audio_input=True)
        ).supports_native_audio_stream()
        is False
    )


@pytest.mark.asyncio
async def test_skydive17_single_brain_default_prompt_float_coords_and_bare_click_retry() -> None:
    seen_updates: list[dict[str, Any]] = []
    commit_count = 0

    async def _skydive_handler(ws: Any) -> None:
        nonlocal commit_count
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                seen_updates.append(msg["session"])
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                commit_count += 1
                if commit_count == 1:
                    # Bare click without move X,Y must trigger auto-retry!
                    delta = "<|respond|>click"
                elif commit_count == 2:
                    # Float coordinates (e.g. 498.0,731.0) must parse cleanly to (498, 731).
                    delta = "<|respond|>move 498.0,731.0\nclick"
                else:
                    delta = "<|respond|>stop"
                await ws.send(
                    json.dumps({"type": "response.output_audio_transcript.delta", "delta": delta})
                )
                await ws.send(
                    json.dumps({"type": "response.done", "response": {"status": "completed"}})
                )

    rt = VirtualDesktopRuntime()
    frame1 = rt.capture_frame(1)
    frame2 = rt.capture_frame(2)

    async with websockets.serve(_skydive_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        # Default action_format is skydive_17!
        planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                profile="aura_silent",
                mode="single",
                max_parse_retries=1,
            )
        )
        r1 = await planner.plan(
            TurnContext(
                session_id="s-sky",
                revision=1,
                step=1,
                goal="Click CONFIRM",
                frame=frame1,
                platform_os="Darwin",
            )
        )
        assert r1.action.kind is ActionKind.CLICK
        assert r1.action.target is not None
        assert (r1.action.target.x, r1.action.target.y) == (498, 731)

        receipt = {"action": {"kind": "click", "x": 498, "y": 731}, "ok": True, "detail": "ok"}
        r2 = await planner.plan(
            TurnContext(
                session_id="s-sky",
                revision=1,
                step=2,
                goal="Click CONFIRM",
                frame=frame2,
                history=(receipt,),
                platform_os="Darwin",
            )
        )
        assert r2.action.kind is ActionKind.DONE
        await planner.close()

    assert commit_count == 3
    sys_prompt = seen_updates[0]["extra_body"]["aura_system_prompt"]
    assert "Skydive-17" in sys_prompt
    assert "{" not in sys_prompt and "}" not in sys_prompt
    assert seen_updates[0]["extra_body"]["disable_tts"] is True
    # Turn 1 user prompt and retry/step-2 delta prompts contain zero JSON braces
    for upd in seen_updates:
        u_txt = upd["extra_body"]["aura_user_text"]
        assert "{" not in u_txt and "}" not in u_txt
        assert upd["extra_body"]["disable_tts"] is True
    assert "preceding move X,Y" in seen_updates[1]["extra_body"]["aura_user_text"]
    assert "move 498,731; click [ok]" in seen_updates[2]["extra_body"]["aura_user_text"]


@pytest.mark.asyncio
async def test_push_video_frame_two_frame_ring_dedup_lru_and_cleanup() -> None:
    from mysky.protocol import FrameRecord

    seen_video_frames: list[list[str]] = []

    async def _handler(ws: Any) -> None:
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.append":
                seen_video_frames.append(list(msg["video_frames"]))
            elif mtype == "input_audio_buffer.commit":
                await ws.send(
                    json.dumps(
                        {
                            "type": "response.output_audio_transcript.delta",
                            "delta": "<|respond|>move 500,500\nclick",
                        }
                    )
                )
                await ws.send(
                    json.dumps({"type": "response.done", "response": {"status": "completed"}})
                )

    def _mk_frame(seq: int, payload: bytes, digest: str) -> FrameRecord:
        return FrameRecord(
            frame_seq=seq,
            captured_ms=seq * 1000,
            width=640,
            height=480,
            jpeg_bytes=payload,
            digest=digest,
        )

    f1 = _mk_frame(1, b"frame-one", "d1")
    f2 = _mk_frame(2, b"frame-two", "d2")
    f3 = _mk_frame(3, b"frame-three", "d3")
    f4 = _mk_frame(4, b"frame-four", "d4")

    # Base VisionPlanner default returns False
    assert await ScriptedPlanner().push_video_frame("s", f1) is False

    async with websockets.serve(_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1")
        )
        # Pre-session pending LRU cap (max 16 sessions)
        for i in range(18):
            assert await planner.push_video_frame(f"lru-{i}", f1) is True
        assert len(planner._pending_video_rings) == 16
        assert "lru-0" not in planner._pending_video_rings
        assert "lru-1" not in planner._pending_video_rings
        assert "lru-17" in planner._pending_video_rings

        # Push 3 distinct frames + 1 duplicate before session starts -> ring keeps latest 2 [f2, f3]
        assert await planner.push_video_frame("s-vid", f1) is True
        assert await planner.push_video_frame("s-vid", f2) is True
        assert await planner.push_video_frame("s-vid", f2) is False  # deduplicated
        assert await planner.push_video_frame("s-vid", f3) is True

        await planner.plan(TurnContext("s-vid", 1, 1, "Click button", f3))
        assert len(seen_video_frames) == 1
        assert seen_video_frames[0] == [
            base64.b64encode(b"frame-two").decode("ascii"),
            base64.b64encode(b"frame-three").decode("ascii"),
        ]

        # Push f4 onto active session, then duplicate f4 -> next turn sends ONLY unsent [f4]
        # (f3 was already ingested in Turn 1 and must NOT be re-sent).
        assert await planner.push_video_frame("s-vid", f3) is False  # already sent in Turn 1
        assert await planner.push_video_frame("s-vid", f4) is True
        assert await planner.push_video_frame("s-vid", f4) is False
        await planner.plan(TurnContext("s-vid", 1, 2, "Click button", f4))
        assert seen_video_frames[1] == [
            base64.b64encode(b"frame-four").decode("ascii"),
        ]

        # Reset / close clears pending rings
        assert await planner.push_video_frame("s-temp", f1) is True
        planner.on_revision_reset("s-temp", 2)
        assert "s-temp" not in planner._pending_video_rings
        await planner.close()
        assert len(planner._pending_video_rings) == 0


@pytest.mark.asyncio
async def test_stream_audio_turn_chunking_video_frames_stage0_stage1_and_retry() -> None:
    from mysky.protocol import FrameRecord

    ws_connections = 0
    append_msgs: list[dict[str, Any]] = []
    commit_msgs: list[dict[str, Any]] = []
    update_msgs: list[dict[str, Any]] = []
    scenario = ["open_app"]

    async def _audio_handler(ws: Any) -> None:
        nonlocal ws_connections
        ws_connections += 1
        retry_seen = False
        last_user_text = ""
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                update_msgs.append(msg["session"])
                eb = msg["session"].get("extra_body") or {}
                last_user_text = str(eb.get("aura_user_text") or "")
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.append":
                # Mirror real AURA_2 requirement: every append chunk MUST carry video_frames!
                if not msg.get("video_frames"):
                    await ws.send(
                        json.dumps(
                            {
                                "type": "error",
                                "error": {
                                    "code": "invalid_input_modality",
                                    "message": "This duplex model requires video_frames on input_audio_buffer.append",
                                },
                            }
                        )
                    )
                    return
                append_msgs.append(msg)
            elif mtype == "input_audio_buffer.commit":
                commit_msgs.append(msg)
                mode = scenario[0]
                if mode == "empty_asr":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "conversation.item.input_audio_transcription.completed",
                                "transcript": "",
                            }
                        )
                    )
                    await ws.send(json.dumps({"type": "response.listen"}))
                elif mode == "silent":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "conversation.item.input_audio_transcription.completed",
                                "transcript": "Just watching",
                            }
                        )
                    )
                    await ws.send(json.dumps({"type": "response.listen"}))
                elif mode == "open_app":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "conversation.item.input_audio_transcription.completed",
                                "transcript": "Open Safari",
                            }
                        )
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.output_audio_transcript.delta",
                                "response_id": "resp-open",
                                "delta": "<|respond|>hotkey spotlight\nsleep 300\ntext Safari\npress enter",
                            }
                        )
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.done",
                                "response": {"id": "resp-open", "status": "completed"},
                            }
                        )
                    )
                elif mode == "prose_then_retry_ok":
                    if not retry_seen and msg.get("is_speech") is True:
                        retry_seen = True
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "conversation.item.input_audio_transcription.completed",
                                    "transcript": "Click the save button",
                                }
                            )
                        )
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "response.output_audio_transcript.delta",
                                    "response_id": "resp-prose",
                                    "delta": "<|respond|>Sure, I will click the save button for you!",
                                }
                            )
                        )
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "response.done",
                                    "response": {"id": "resp-prose", "status": "completed"},
                                }
                            )
                        )
                    else:
                        assert "Goal: Click the save button" in last_user_text
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "response.output_audio_transcript.delta",
                                    "response_id": "resp-fixed",
                                    "delta": "<|respond|>move 640.0,120.0\nclick",
                                }
                            )
                        )
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "response.done",
                                    "response": {"id": "resp-fixed", "status": "completed"},
                                }
                            )
                        )
                elif mode == "prose_always":
                    if msg.get("is_speech") is True:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "conversation.item.input_audio_transcription.completed",
                                    "transcript": "Say hi",
                                }
                            )
                        )
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.output_audio_transcript.delta",
                                "delta": "<|respond|>Hello there!",
                            }
                        )
                    )
                    await ws.send(
                        json.dumps({"type": "response.done", "response": {"status": "completed"}})
                    )
                elif mode == "audio_leak":
                    await ws.send(
                        json.dumps({"type": "response.output_audio.delta", "delta": "AAAA"})
                    )
                elif mode == "json_mode":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "conversation.item.input_audio_transcription.completed",
                                "transcript": "Click confirm",
                            }
                        )
                    )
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

    frame_prev = FrameRecord(1, 1000, 640, 480, b"prev-jpeg", "d-prev", window_title="Desktop")
    frame_now = FrameRecord(2, 2000, 640, 480, b"now-jpeg", "d-now", window_title="Desktop")
    # 28000 bytes at 16kHz -> 12800 + 12800 + 2400 (3 chunks of <= 400ms each)
    pcm16_clip = b"\x01\x02" * 14000

    # Unsupported planner raises PlannerError
    with pytest.raises(PlannerError, match="not supported"):
        await ScriptedPlanner().stream_audio_turn(
            TurnContext("s", 1, 1, "", frame_now), pcm16=pcm16_clip
        )

    async with websockets.serve(_audio_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                profile="aura_silent",
                mode="single",
                action_format="skydive_17",
                persistent_session=True,
                native_audio_input=True,
            )
        )
        # Seed previous frame into ring so chunk 0 carries 2 frames and chunks 1..2 carry latest!
        await planner.push_video_frame("s-aud", frame_prev)

        # 1) Valid Stage-1 Skydive-17 OPEN_APP + 3 chunked appends with video_frames on EVERY chunk
        scenario[0] = "open_app"
        transcript, res = await planner.stream_audio_turn(
            TurnContext("s-aud", 1, 1, "", frame_now, utterance_id="utt-a1"),
            pcm16=pcm16_clip,
            sample_rate_hz=16000,
        )
        assert transcript == "Open Safari"
        assert res is not None and res.action.kind is ActionKind.OPEN_APP
        assert res.action.text == "Safari"
        assert ws_connections == 1
        assert len(append_msgs) == 3
        chunk_lens = [len(base64.b64decode(m["audio"])) for m in append_msgs]
        assert chunk_lens == [12800, 12800, 2400]
        for idx, m in enumerate(append_msgs):
            assert m["format"] == "pcm16"
            assert m["sample_rate_hz"] == 16000
            assert m["is_speech"] is True
            assert isinstance(m["video_frames"], list) and len(m["video_frames"]) >= 1
            assert m["video_frames"][-1] == base64.b64encode(b"now-jpeg").decode("ascii")
            if idx == 0:
                assert len(m["video_frames"]) == 2
            else:
                assert len(m["video_frames"]) == 1
        assert commit_msgs[-1] == {"type": "input_audio_buffer.commit", "is_speech": True}

        # 2) Stage-0 empty transcript -> ("", None) on the SAME persistent WS
        scenario[0] = "empty_asr"
        t_empty, r_empty = await planner.stream_audio_turn(
            TurnContext("s-aud", 1, 2, "", frame_now), pcm16=b"\x01\x02" * 600
        )
        assert (t_empty, r_empty) == ("", None)
        assert ws_connections == 1

        # 3) Stage-1 silent -> (transcript, NOOP("duplex_silent_gate"))
        scenario[0] = "silent"
        t_sil, r_sil = await planner.stream_audio_turn(
            TurnContext("s-aud", 1, 3, "", frame_now), pcm16=b"\x01\x02" * 600
        )
        assert t_sil == "Just watching"
        assert r_sil is not None and r_sil.action.kind is ActionKind.NOOP
        assert r_sil.action.reason == "duplex_silent_gate"
        assert ws_connections == 1

        # 4) Stage-1 natural-language prose -> 1 automatic retry on SAME persistent WS -> CLICK(640, 120)
        scenario[0] = "prose_then_retry_ok"
        t_fix, r_fix = await planner.stream_audio_turn(
            TurnContext("s-aud", 1, 4, "", frame_now), pcm16=b"\x01\x02" * 600
        )
        assert t_fix == "Click the save button"
        assert r_fix is not None and r_fix.action.kind is ActionKind.CLICK
        assert r_fix.action.target is not None
        assert (r_fix.action.target.x, r_fix.action.target.y) == (640, 120)
        assert ws_connections == 1

        # 5) Stage-1 prose still unparseable after retry -> preserves transcript and returns None
        scenario[0] = "prose_always"
        t_prose, r_prose = await planner.stream_audio_turn(
            TurnContext("s-aud", 1, 5, "", frame_now), pcm16=b"\x01\x02" * 600
        )
        assert t_prose == "Say hi"
        assert r_prose is None
        assert ws_connections == 1

        # 6) Runtime zero-audio output guard still fails closed in stream_audio_turn
        scenario[0] = "audio_leak"
        with pytest.raises(PlannerError, match="unexpected audio"):
            await planner.stream_audio_turn(
                TurnContext("s-aud", 1, 6, "", frame_now), pcm16=b"\x01\x02" * 600
            )
        await planner.close()

        # 7) Backward-compatible action_format="json" in stream_audio_turn
        json_planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                profile="aura_silent",
                mode="single",
                action_format="json",
            )
        )
        scenario[0] = "json_mode"
        t_json, r_json = await json_planner.stream_audio_turn(
            TurnContext("s-aud-json", 1, 1, "", frame_now), pcm16=b"\x01\x02" * 600
        )
        assert t_json == "Click confirm"
        assert r_json is not None and r_json.action.kind is ActionKind.CLICK
        await json_planner.close()


@pytest.mark.asyncio
async def test_p1_1_single_mode_steering_forces_respond_and_retries_silent_with_history() -> None:
    """P1-1: live steering with prior mutating history forces aura_force_respond=True and retries silence."""
    seen_updates: list[dict[str, Any]] = []
    commit_count = 0

    async def _steer_handler(ws: Any) -> None:
        nonlocal commit_count
        last_user_text = ""
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                eb = msg["session"].get("extra_body") or {}
                seen_updates.append(eb)
                last_user_text = str(eb.get("aura_user_text") or "")
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                commit_count += 1
                if commit_count == 1:
                    delta = "<|respond|>move 500,500\nclick"
                elif commit_count == 2:
                    # Simulate model erroneously emitting silence on steered turn despite progress
                    await ws.send(json.dumps({"type": "response.listen"}))
                    continue
                else:
                    assert "has NOT been executed yet" in last_user_text
                    delta = "<|respond|>press enter\ntext 第二行测试内容"
                await ws.send(
                    json.dumps({"type": "response.output_audio_transcript.delta", "delta": delta})
                )
                await ws.send(
                    json.dumps({"type": "response.done", "response": {"status": "completed"}})
                )

    rt = VirtualDesktopRuntime()
    frame = rt.capture_frame(1)
    prior_receipt = ({"action": {"kind": "click", "x": 500, "y": 500}, "ok": True},)

    async with websockets.serve(_steer_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                profile="aura_silent",
                mode="single",
                action_format="skydive_17",
                force_respond=False,
                max_parse_retries=0,
            )
        )
        r1 = await planner.plan(TurnContext("s-steer-p1", 1, 1, "Write line 1", frame))
        assert r1.action.kind is ActionKind.CLICK

        # Mid-task live steering with existing mutating progress and settings.force_respond=False:
        # must force aura_force_respond=True, include Action required in delta prompt, and retry silence.
        r2 = await planner.plan(
            TurnContext(
                "s-steer-p1",
                1,
                2,
                "Write line 1 | 换行并继续输入 第二行测试内容",
                frame,
                history=prior_receipt,
                steering_text="换行并继续输入 第二行测试内容",
            )
        )
        assert r2.action.kind is ActionKind.HOTKEY
        assert r2.action.keys == ("enter",)
        await planner.close()

    assert commit_count == 3
    assert seen_updates[1]["aura_force_respond"] is True
    assert "Do NOT output <|silent|>" in seen_updates[1]["aura_user_text"]
    assert seen_updates[2]["aura_force_respond"] is True
    assert "has NOT been executed yet" in seen_updates[2]["aura_user_text"]


@pytest.mark.asyncio
async def test_p0_2_reused_ws_drains_stale_terminal_before_session_updated_while_cold_fails_fast() -> (
    None
):
    """P0-2: reused persistent WS drains stale trailing response.done/listen; cold/audio/new-response fail fast."""
    frame = VirtualDesktopRuntime().capture_frame(1)

    # 1) Reused WS: Turn 2 receives stale trailing response.done (retired + id-less) & response.listen
    #    before session.updated -> safely drained, single WS reused, Turn 2 succeeds!
    ws_count = 0

    async def _stale_drain_handler(ws: Any) -> None:
        nonlocal ws_count
        ws_count += 1
        turn_no = 0
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                turn_no += 1
                if turn_no == 2:
                    # Interleaved trailing terminal events from previous passive/wait turn
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.done",
                                "response": {"id": "resp-prev-1", "status": "completed"},
                            }
                        )
                    )
                    await ws.send(
                        json.dumps({"type": "response.done", "response": {"status": "completed"}})
                    )
                    await ws.send(json.dumps({"type": "response.listen"}))
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                rid = f"resp-prev-{turn_no}"
                delta = "<|respond|>move 500,500\nclick" if turn_no == 1 else "<|respond|>stop"
                await ws.send(json.dumps({"type": "response.created", "response": {"id": rid}}))
                await ws.send(
                    json.dumps(
                        {
                            "type": "response.output_audio_transcript.delta",
                            "response_id": rid,
                            "delta": delta,
                        }
                    )
                )
                await ws.send(
                    json.dumps(
                        {"type": "response.done", "response": {"id": rid, "status": "completed"}}
                    )
                )

    async with websockets.serve(_stale_drain_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1")
        )
        r1 = await planner.plan(TurnContext("s-stale-ok", 1, 1, "Click CONFIRM", frame))
        r2 = await planner.plan(TurnContext("s-stale-ok", 1, 2, "Click CONFIRM", frame))
        assert r1.action.kind is ActionKind.CLICK
        assert r2.action.kind is ActionKind.DONE
        assert ws_count == 1
        await planner.close()

    # 2) Reused WS MUST still fail fast if a brand-new response.created precedes response.done
    #    before session.updated, or if cold connection emits response.listen/response.done.
    async def _new_resp_before_ack_handler(ws: Any) -> None:
        turn_no = 0
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                turn_no += 1
                if turn_no == 2:
                    await ws.send(
                        json.dumps(
                            {"type": "response.created", "response": {"id": "resp-brand-new"}}
                        )
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.done",
                                "response": {"id": "resp-brand-new", "status": "completed"},
                            }
                        )
                    )
                    await ws.send(
                        json.dumps({"type": "session.updated", "session": msg["session"]})
                    )
                else:
                    await ws.send(
                        json.dumps({"type": "session.updated", "session": msg["session"]})
                    )
            elif mtype == "input_audio_buffer.commit":
                await ws.send(
                    json.dumps(
                        {
                            "type": "response.output_audio_transcript.delta",
                            "delta": "<|respond|>move 500,500\nclick",
                        }
                    )
                )
                await ws.send(
                    json.dumps({"type": "response.done", "response": {"status": "completed"}})
                )

    async with websockets.serve(_new_resp_before_ack_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1")
        )
        await planner.plan(TurnContext("s-new-premature", 1, 1, "Click CONFIRM", frame))
        with pytest.raises(PlannerError, match=r"premature output.*response\.done"):
            await planner.plan(TurnContext("s-new-premature", 1, 2, "Click CONFIRM", frame))
        await planner.close()

    # 3) Cold connection emitting response.listen before session.updated still fails fast!
    async def _cold_listen_handler(ws: Any) -> None:
        async for raw in ws:
            msg = json.loads(raw)
            if msg.get("type") == "session.update":
                await ws.send(json.dumps({"type": "response.listen"}))
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))

    async with websockets.serve(_cold_listen_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1")
        )
        with pytest.raises(PlannerError, match=r"premature output.*response\.listen"):
            await planner.plan(TurnContext("s-cold-listen", 1, 1, "Click CONFIRM", frame))
        await planner.close()

    # 4) Cold connection emitting response.created before session.updated fails fast immediately!
    async def _cold_created_handler(ws: Any) -> None:
        async for raw in ws:
            msg = json.loads(raw)
            if msg.get("type") == "session.update":
                await ws.send(
                    json.dumps({"type": "response.created", "response": {"id": "resp-cold"}})
                )
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))

    async with websockets.serve(_cold_created_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1")
        )
        with pytest.raises(PlannerError, match=r"premature output.*response\.created"):
            await planner.plan(TurnContext("s-cold-created", 1, 1, "Click CONFIRM", frame))
        await planner.close()


@pytest.mark.asyncio
async def test_neon_b3_and_p2_empty_video_frame_rejected_and_stop_phrase_short_circuits() -> None:
    """Neon B3 & P2: never send empty video_frames=[''], and stop-phrase ASR skips Stage-1 retry."""
    from mysky.protocol import FrameRecord

    seen_client_msgs: list[dict[str, Any]] = []
    commit_count = 0

    async def _handler(ws: Any) -> None:
        nonlocal commit_count
        async for raw in ws:
            msg = json.loads(raw)
            seen_client_msgs.append(msg)
            mtype = msg.get("type")
            if mtype == "session.update":
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                commit_count += 1
                await ws.send(
                    json.dumps(
                        {
                            "type": "conversation.item.input_audio_transcription.completed",
                            "transcript": "停下",
                        }
                    )
                )
                await ws.send(
                    json.dumps(
                        {
                            "type": "response.output_audio_transcript.delta",
                            "delta": "<|respond|>好的，我马上停下来。",
                        }
                    )
                )
                await ws.send(
                    json.dumps({"type": "response.done", "response": {"status": "completed"}})
                )

    empty_frame = FrameRecord(1, 1000, 640, 480, b"", "d-empty", window_title="Desktop")
    valid_frame = FrameRecord(2, 2000, 640, 480, b"valid-jpeg", "d-valid", window_title="Desktop")

    async with websockets.serve(_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1")
        )

        # 1) Empty jpeg_bytes with no buffered video frame must fail fast without sending video_frames=[""]
        with pytest.raises(PlannerError, match="without a valid video frame"):
            await planner.stream_audio_turn(
                TurnContext("s-empty-vid", 1, 1, "", empty_frame),
                pcm16=b"\x01\x02" * 600,
            )
        assert seen_client_msgs == []

        with pytest.raises(PlannerError, match="without a valid video frame"):
            await planner.plan(TurnContext("s-empty-plan", 1, 1, "Click", empty_frame))
        assert seen_client_msgs == []

        # 2) If a valid frame was previously pushed into ring, empty_frame does NOT pollute ring with ""
        assert await planner.push_video_frame("s-stop-sc", valid_frame) is True
        transcript, res = await planner.stream_audio_turn(
            TurnContext("s-stop-sc", 1, 1, "", empty_frame, utterance_id="utt-stop"),
            pcm16=b"\x01\x02" * 600,
        )
        # 3) Stop-phrase transcript ("停下") short-circuits to ("停下", None) with zero parse retry!
        assert transcript == "停下"
        assert res is None
        assert commit_count == 1
        appends = [m for m in seen_client_msgs if m.get("type") == "input_audio_buffer.append"]
        assert len(appends) == 1
        assert appends[0]["video_frames"] == [base64.b64encode(b"valid-jpeg").decode("ascii")]
        assert planner.utterance_cache.get("s-stop-sc", 1, "utt-stop") is None
        await planner.close()


@pytest.mark.asyncio
async def test_issue23_persistent_duplex_no_duplicate_video_frames_and_goal_anchor() -> None:
    """Issue #23: persistent turns never re-send prior video frames and keep `Goal:` anchored."""
    from mysky.protocol import FrameRecord

    seen_updates: list[dict[str, Any]] = []
    seen_video_frames: list[list[str]] = []
    concurrent_hook_done = False

    def _mk_frame(seq: int, payload: bytes, digest: str) -> FrameRecord:
        return FrameRecord(
            frame_seq=seq,
            captured_ms=seq * 1000,
            width=640,
            height=480,
            jpeg_bytes=payload,
            digest=digest,
            window_title="Google Chrome",
        )

    f1 = _mk_frame(1, b"img-1", "d1")
    f2 = _mk_frame(2, b"img-2", "d2")
    f3 = _mk_frame(3, b"img-3", "d3")
    f4 = _mk_frame(4, b"img-4", "d4")
    f5 = _mk_frame(5, b"img-5", "d5")
    f6 = _mk_frame(6, b"img-6", "d6")
    f7 = _mk_frame(7, b"img-7", "d7")
    f8 = _mk_frame(8, b"img-8", "d8")

    def _b64(data: bytes) -> str:
        return base64.b64encode(data).decode("ascii")

    planner_box: list[RealtimeDuplexPlanner] = []

    async def _handler(ws: Any) -> None:
        nonlocal concurrent_hook_done
        turn_idx = 0
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                turn_idx += 1
                seen_updates.append(msg["session"].get("extra_body") or {})
                # On Turn 5 (sending f6), simulate concurrent stream pushes arriving while
                # awaiting session.updated: duplicate f6 must be drained, newer f7 preserved.
                if turn_idx == 5 and not concurrent_hook_done and planner_box:
                    concurrent_hook_done = True
                    await planner_box[0].push_video_frame("s-i23", f6)
                    await planner_box[0].push_video_frame("s-i23", f7)
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.append":
                seen_video_frames.append(list(msg["video_frames"]))
            elif mtype == "input_audio_buffer.commit":
                if msg.get("is_speech") is True:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "conversation.item.input_audio_transcription.completed",
                                "transcript": "打开小红书搜索咖啡",
                            }
                        )
                    )
                await ws.send(
                    json.dumps(
                        {
                            "type": "response.output_audio_transcript.delta",
                            "delta": "<|respond|>move 500,500\nclick",
                        }
                    )
                )
                await ws.send(
                    json.dumps({"type": "response.done", "response": {"status": "completed"}})
                )

    async with websockets.serve(_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                profile="aura_silent",
                mode="single",
                action_format="skydive_17",
                persistent_session=True,
                native_audio_input=True,
            )
        )
        planner_box.append(planner)
        try:
            goal = "用 Chrome 打开小红书并搜索咖啡"
            receipt = {"action": {"kind": "click", "x": 500, "y": 500}, "ok": True}

            # 1) Consecutive turns with changing frames f1 -> f2 -> f3: each sends ONLY 1 new frame.
            await planner.plan(TurnContext("s-i23", 1, 1, goal, f1, platform_os="darwin"))
            await planner.plan(
                TurnContext("s-i23", 1, 2, goal, f2, history=(receipt,), platform_os="darwin")
            )
            await planner.plan(
                TurnContext("s-i23", 1, 3, goal, f3, history=(receipt,), platform_os="darwin")
            )
            assert seen_video_frames[0] == [_b64(b"img-1")]
            assert seen_video_frames[1] == [_b64(b"img-2")]
            assert seen_video_frames[2] == [_b64(b"img-3")]

            # Step 2 and Step 3 delta turns MUST keep `Goal:` anchored even when goal is unchanged.
            assert f"Goal: {goal}" in seen_updates[0]["aura_user_text"]
            assert f"Goal: {goal}" in seen_updates[1]["aura_user_text"]
            assert f"Goal: {goal}" in seen_updates[2]["aura_user_text"]
            assert "{" not in seen_updates[1]["aura_user_text"]
            assert "}" not in seen_updates[1]["aura_user_text"]

            # 2) Interleaved push_video_frame: already-sent f3 is ignored; unseen f4+f5 sent cleanly.
            assert await planner.push_video_frame("s-i23", f3) is False
            assert await planner.push_video_frame("s-i23", f4) is True
            assert await planner.push_video_frame("s-i23", f5) is True
            await planner.plan(
                TurnContext("s-i23", 1, 4, goal, f5, history=(receipt,), platform_os="darwin")
            )
            assert seen_video_frames[3] == [_b64(b"img-4"), _b64(b"img-5")]

            # 3) Concurrent push during Turn 5 (sending f6): duplicate f6 is drained, f7 preserved.
            await planner.plan(
                TurnContext("s-i23", 1, 5, goal, f6, history=(receipt,), platform_os="darwin")
            )
            assert seen_video_frames[4] == [_b64(b"img-6")]

            # Turn 6 with f8 sends [f7, f8]: proves concurrent f7 was preserved and duplicate f6 drained!
            await planner.plan(
                TurnContext("s-i23", 1, 6, goal, f8, history=(receipt,), platform_os="darwin")
            )
            assert seen_video_frames[5] == [_b64(b"img-7"), _b64(b"img-8")]

            # 4) Unchanged screen turn (f8 again): sends exactly 1 frame [f8] (NOT 2 duplicates).
            assert await planner.push_video_frame("s-i23", f8) is False
            await planner.plan(
                TurnContext("s-i23", 1, 7, goal, f8, history=(receipt,), platform_os="darwin")
            )
            assert seen_video_frames[6] == [_b64(b"img-8")]

            # 5) stream_audio_turn also drains video_ring so subsequent plan never re-sends prior frame.
            assert await planner.push_video_frame("s-i23", f1) is True
            await planner.stream_audio_turn(
                TurnContext("s-i23", 1, 8, goal, f2, platform_os="darwin"),
                pcm16=b"\x01\x02" * 600,
            )
            assert seen_video_frames[7] == [_b64(b"img-1"), _b64(b"img-2")]
            await planner.plan(
                TurnContext("s-i23", 1, 9, goal, f3, history=(receipt,), platform_os="darwin")
            )
            assert seen_video_frames[8] == [_b64(b"img-3")]

            # 6) Direct _format_delta_turn unit checks: keeps Goal when unchanged, omits on passive/empty.
            delta_same = planner._format_delta_turn(
                TurnContext("s-i23", 1, 5, goal, f3, history=(receipt,), platform_os="darwin"),
                goal,
                last_goal=goal,
                has_speech=False,
            )
            assert f"Goal: {goal}" in delta_same
            assert "Step: 5" in delta_same
            assert "Recent command:" in delta_same

            delta_passive = planner._format_delta_turn(
                TurnContext("s-i23", 1, 5, goal, f3, passive_frame=True),
                goal,
                last_goal=goal,
                has_speech=False,
            )
            assert delta_passive == ""

            delta_empty_goal = planner._format_delta_turn(
                TurnContext("s-i23", 1, 5, "", f3),
                "   ",
                last_goal=goal,
                has_speech=False,
            )
            assert "Goal:" not in delta_empty_goal
        finally:
            await planner.close()
