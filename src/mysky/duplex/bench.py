"""Self-contained synthetic offline benchmark for full-duplex streaming profiles."""

from __future__ import annotations

import json
import time
from typing import Any

import websockets

from ..config import ActionFormat, DuplexMode, DuplexProfile, DuplexSettings
from ..protocol import ActionKind
from ..providers.base import TurnContext
from ..providers.mock import ScriptedPlanner
from ..runtime.virtual import VirtualDesktopRuntime
from .realtime_adapter import RealtimeDuplexPlanner


async def _emit_mock_response(
    ws: Any,
    *,
    is_aura: bool,
    is_dual: bool,
    action_format: ActionFormat,
    saw_speech: bool,
    user_text: str,
) -> None:
    if saw_speech:
        await ws.send(
            json.dumps(
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "transcript": "Click CONFIRM button",
                }
            )
        )
    if "SILENT_CHECK" in user_text:
        if is_aura:
            await ws.send(json.dumps({"type": "response.listen"}))
            return
        delta = "<|silent|>"
    elif is_dual:
        delta = "Click CONFIRM button"
    elif action_format == "skydive_17":
        delta = "move 500,500\nclick" if "Step: 1" in user_text else "stop"
    elif "Step: 1" in user_text:
        delta = json.dumps({"action": "click", "x": 500, "y": 500, "label": "CONFIRM"})
    else:
        delta = json.dumps({"action": "done", "reason": "Confirmed via duplex"})

    if is_aura:
        event = {"type": "response.output_audio_transcript.delta", "delta": f"<|respond|>{delta}"}
    else:
        event = {"type": "response.text.delta", "delta": delta}
    await ws.send(json.dumps(event))
    await ws.send(json.dumps({"type": "response.done", "response": {"status": "completed"}}))


def _make_mock_realtime_handler(
    stats: dict[str, int], *, action_format: ActionFormat = "skydive_17"
) -> Any:
    """Create an in-process mock `/v1/realtime?duplex=1` server supporting `aura_silent` & `minicpm_tdm`."""

    async def _handler(ws: Any) -> None:
        stats["ws_connections"] = stats.get("ws_connections", 0) + 1
        # Emit an unsolicited session.created to verify handshake resilience.
        await ws.send(json.dumps({"type": "session.created", "session": {"ready": True}}))

        saw_speech = False
        is_dual = False
        is_aura = False
        aura_user_text = ""
        last_item_text = ""
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                session_cfg = msg.get("session") or {}
                extra_body = session_cfg.get("extra_body")
                if isinstance(extra_body, dict):
                    if "aura_system_prompt" in extra_body:
                        is_aura = True
                        instructions = str(extra_body.get("aura_system_prompt") or "")
                        is_dual = "watcher" in instructions.lower()
                    if "aura_user_text" in extra_body:
                        aura_user_text = str(extra_body.get("aura_user_text") or "")
                elif "instructions" in session_cfg:
                    instructions = str(session_cfg.get("instructions") or "")
                    is_dual = "watcher" in instructions.lower()
                await ws.send(json.dumps({"type": "session.updated", "session": session_cfg}))
            elif mtype == "input_audio_buffer.append":
                if not is_aura or msg.get("is_speech") is True:
                    saw_speech = True
                    stats["audio_uploads"] += 1
            elif mtype == "conversation.item.create":
                item = msg.get("item") or {}
                parts = item.get("content") or []
                if parts and isinstance(parts[0], dict):
                    last_item_text = str(parts[0].get("text") or "")
            elif mtype == "response.cancel":
                await ws.send(
                    json.dumps({"type": "response.done", "response": {"status": "cancelled"}})
                )
            elif (
                mtype == "input_audio_buffer.commit"
                and is_aura
                and msg.get("create_response") is True
            ) or mtype == "response.create":
                await _emit_mock_response(
                    ws,
                    is_aura=is_aura,
                    is_dual=is_dual,
                    action_format=action_format,
                    saw_speech=saw_speech,
                    user_text=aura_user_text if is_aura else last_item_text,
                )
                saw_speech = False

    return _handler


async def run_duplex_bench(
    *,
    profile: DuplexProfile = "aura_silent",
    mode: DuplexMode = "single",
    action_format: ActionFormat = "skydive_17",
    native_audio_input: bool = True,
    video_stream_fps: float = 1.5,
) -> dict[str, Any]:
    """Run an offline 3-turn benchmark (silent gate + Step 1 audio + Step 2 cached visual)."""
    stats = {"audio_uploads": 0, "ws_connections": 0}
    async with websockets.serve(
        _make_mock_realtime_handler(stats, action_format=action_format), "127.0.0.1", 0
    ) as server:
        port = server.sockets[0].getsockname()[1]
        cfg = DuplexSettings(
            ws_url=f"ws://127.0.0.1:{port}/v1/realtime?duplex=1",
            model=f"synthetic-{profile}",
            profile=profile,
            mode=mode,
            action_format=action_format,
            native_audio_input=native_audio_input,
            video_stream_fps=max(0.0, min(4.0, video_stream_fps)),
        )
        grounder = ScriptedPlanner() if mode == "dual" else None
        planner = RealtimeDuplexPlanner(cfg, grounding_planner=grounder)
        runtime = VirtualDesktopRuntime()

        t0 = time.perf_counter()
        frame1 = runtime.capture_frame(1)
        # Non-zero synthetic PCM16 utterance clip (RMS > 0.002) for realistic speech detection.
        synthetic_speech = b"\x00\x04" * 320

        # Turn 0: cognitive silent gate check
        silent_res = await planner.plan(
            TurnContext(session_id="bench", revision=1, step=0, goal="SILENT_CHECK", frame=frame1)
        )

        # Turn 1: initial spoken utterance (uploads synthetic PCM16 once)
        step1_res = await planner.plan(
            TurnContext(
                session_id="bench",
                revision=1,
                step=1,
                goal="Click CONFIRM button",
                frame=frame1,
                utterance_id="utt-1",
                audio_pcm16=synthetic_speech,
            )
        )
        runtime.dispatch(step1_res.action, "bench-1")

        # Turn 2: visual follow-up reuses cached ASR transcript without re-uploading audio
        frame2 = runtime.capture_frame(2)
        step2_res = await planner.plan(
            TurnContext(
                session_id="bench",
                revision=1,
                step=2,
                goal="Click CONFIRM button",
                frame=frame2,
                utterance_id="utt-1",
                audio_pcm16=synthetic_speech,
            )
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        cache_entries = len(planner.utterance_cache)
        await planner.close()

        return {
            "profile": profile,
            "mode": mode,
            "action_format": action_format,
            "silent_gate_noop": silent_res.action.kind is ActionKind.NOOP,
            "step1_action": step1_res.action.kind.value,
            "step2_action": step2_res.action.kind.value,
            "confirm_clicks": runtime.buttons[0].clicked_count,
            "audio_uploads": stats["audio_uploads"],
            "ws_connections": stats["ws_connections"],
            "utterance_cache_entries": cache_entries,
            "total_ms": round(total_ms, 2),
        }
