"""Realtime WebSocket full-duplex Omni planner (`aura_silent` and `minicpm_tdm` profiles)."""

from __future__ import annotations

import asyncio
import base64
import json
import time
from dataclasses import replace
from typing import Any

import websockets

from ..config import DuplexSettings
from ..protocol import ActionKind, DesktopAction, ProtocolError, parse_action_payload
from ..providers.base import PlannerError, PlannerResult, TurnContext, VisionPlanner
from ..providers.openai_compat import SYSTEM_PROMPT
from .gating import UtteranceCache, is_silent_output

_SILENT_MODALITIES: tuple[str, ...] = ("text",)

DUPLEX_DUAL_PROMPT = (
    "You are MySky's full-duplex visual/audio watcher. "
    "If no desktop action is needed right now, output exactly <|silent|>. "
    "Otherwise output a concise one-line actionable desktop goal describing what to execute next."
)


class RealtimeDuplexPlanner(VisionPlanner):
    """Per-turn adapter targeting an external OpenAI-Realtime / vLLM-Omni `/v1/realtime?duplex=1` server.

    Supports two clean protocol profiles:
      - `aura_silent`: Silent text-only CUA (`modalities=["text"]`, single latest frame,
        greedy `temperature=0.0`, continuous `(session, revision, utterance_id)` ASR caching).
        Note: `aura_force_respond` and `aura_user_text` inside `response.create` are
        AURA / vLLM-Omni server-specific extensions, not standard OpenAI Realtime fields.
      - `minicpm_tdm`: Standard Realtime `conversation.item.create` text turns plus audio/video
        slices with cognitive `<|listen|>` / `<|silent|>` gating mapped to `ActionKind.NOOP`.

    Supports two execution modes:
      - `single`: Duplex model emits canonical MySky JSON actions directly.
      - `dual`: Duplex model handles silent gating/intent extraction and delegates
        precision `0..1000` coordinate grounding to `grounding_planner`.
    """

    def __init__(
        self,
        settings: DuplexSettings,
        *,
        grounding_planner: VisionPlanner | None = None,
    ) -> None:
        self.settings = settings
        self.model_name = settings.model
        self.grounding_planner = grounding_planner
        self.utterance_cache = UtteranceCache()

    def on_revision_reset(self, session_id: str, revision: int) -> None:
        self.utterance_cache.invalidate_session(session_id)

    def on_session_close(self, session_id: str) -> None:
        self.utterance_cache.invalidate_session(session_id)

    async def close(self) -> None:
        if self.grounding_planner is not None:
            await self.grounding_planner.close()

    def _build_session_update(self) -> dict[str, Any]:
        instructions = DUPLEX_DUAL_PROMPT if self.settings.mode == "dual" else SYSTEM_PROMPT
        session: dict[str, Any] = {
            "model": self.settings.model,
            "modalities": list(_SILENT_MODALITIES),
            "temperature": self.settings.temperature,
            "max_response_output_tokens": self.settings.max_tokens,
            "instructions": instructions,
        }
        return {"type": "session.update", "session": session}

    def _resolve_turn_text(self, ctx: TurnContext) -> tuple[str, bool]:
        """Return `(effective_text, should_upload_audio)` using `UtteranceCache`."""
        cached = self.utterance_cache.get(ctx.session_id, ctx.revision, ctx.utterance_id)
        if cached is not None:
            return cached, False
        return ctx.goal, bool(ctx.audio_pcm16)

    def _format_user_turn(self, ctx: TurnContext, effective_goal: str) -> str:
        lines = [
            f"Goal: {effective_goal}",
            f"Step: {ctx.step}",
            f"Foreground window: {ctx.frame.window_title or 'unknown'}",
        ]
        if ctx.platform_os:
            lines.append(f"Target OS: {ctx.platform_os}")
        if ctx.extra_instructions:
            lines.append(f"Constraints: {ctx.extra_instructions}")
        if ctx.history:
            lines.append(
                f"Recent receipts: {json.dumps(list(ctx.history[-4:]), ensure_ascii=False)}"
            )
        return "\n".join(lines)

    async def _run_realtime_turn(self, ctx: TurnContext) -> tuple[str, str]:
        """Execute one Realtime WS turn and return `(raw_text, asr_text)` with clean 1000 close."""
        headers: dict[str, str] = {}
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"

        effective_goal, upload_audio = self._resolve_turn_text(ctx)
        user_text = self._format_user_turn(ctx, effective_goal)
        frame_b64 = base64.b64encode(ctx.frame.jpeg_bytes).decode("ascii")

        try:
            ws_conn = websockets.connect(
                self.settings.ws_url,
                additional_headers=headers,
                open_timeout=self.settings.connect_timeout_s,
            )
            if hasattr(ws_conn, "process_redirect"):
                ws_conn.process_redirect = lambda exc: exc  # type: ignore[method-assign]
            async with ws_conn as ws:
                try:
                    await ws.send(json.dumps(self._build_session_update()))
                    await self._await_session_updated(ws)

                    # Single latest visual frame (1f) for minimal prefill latency.
                    await ws.send(
                        json.dumps(
                            {
                                "type": "input_video_frame.append",
                                "mime_type": "image/jpeg",
                                "image": frame_b64,
                                "width": ctx.frame.width,
                                "height": ctx.frame.height,
                            }
                        )
                    )

                    if upload_audio and ctx.audio_pcm16:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "input_audio_buffer.append",
                                    "audio": base64.b64encode(ctx.audio_pcm16).decode("ascii"),
                                }
                            )
                        )
                        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))

                    response_payload: dict[str, Any] = {
                        "modalities": list(_SILENT_MODALITIES),
                        "temperature": self.settings.temperature,
                        "max_output_tokens": self.settings.max_tokens,
                    }
                    if self.settings.profile == "aura_silent":
                        # AURA / vLLM-Omni server extensions for silent single-turn CUA.
                        response_payload["aura_force_respond"] = self.settings.force_respond
                        response_payload["aura_user_text"] = user_text
                    else:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "conversation.item.create",
                                    "item": {
                                        "type": "message",
                                        "role": "user",
                                        "content": [{"type": "input_text", "text": user_text}],
                                    },
                                }
                            )
                        )

                    await ws.send(
                        json.dumps({"type": "response.create", "response": response_payload})
                    )
                    return await self._collect_turn_response(ws)
                finally:
                    await ws.close(code=1000)
        except asyncio.TimeoutError as exc:
            raise PlannerError("Duplex realtime turn timed out") from exc
        except PlannerError:
            raise
        except Exception as exc:
            raise PlannerError(f"Duplex realtime connection failed: {exc}") from exc

    async def _await_session_updated(self, ws: Any) -> None:
        """Wait for `session.updated` while skipping initial `session.created` notices."""
        deadline = time.monotonic() + min(3.0, self.settings.turn_timeout_s)
        while time.monotonic() < deadline:
            remaining = max(0.05, deadline - time.monotonic())
            raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
            msg = _decode_ws_json(raw)
            mtype = str(msg.get("type") or "")
            if mtype == "session.updated":
                return
            if mtype == "error":
                raise PlannerError(f"Duplex session.update failed: {msg}")
        raise PlannerError("Timed out waiting for duplex session.updated acknowledgement")

    async def _collect_turn_response(self, ws: Any) -> tuple[str, str]:
        chunks_by_id: dict[str | None, list[str]] = {}
        seen_text_ids: set[str] = set()
        asr_text = ""
        deadline = time.monotonic() + self.settings.turn_timeout_s

        while time.monotonic() < deadline:
            remaining = max(0.05, deadline - time.monotonic())
            raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
            msg = _decode_ws_json(raw)
            mtype = str(msg.get("type") or "")

            if mtype in {"conversation.item.input_audio_transcription.completed", "asr.text"}:
                transcript = str(msg.get("transcript") or msg.get("text") or "").strip()
                if transcript:
                    asr_text = transcript
            elif mtype in {"response.text.delta", "response.output_text.delta"}:
                delta = str(msg.get("delta") or "")
                if delta:
                    rid = _extract_response_id(msg)
                    if rid is not None:
                        seen_text_ids.add(rid)
                    chunks_by_id.setdefault(rid, []).append(delta)
            elif mtype in {"response.text.done", "response.output_text.done"}:
                rid = _extract_response_id(msg)
                if rid is not None:
                    seen_text_ids.add(rid)
                if not chunks_by_id.get(rid) and msg.get("text"):
                    chunks_by_id.setdefault(rid, []).append(str(msg["text"]))
            elif mtype == "response.done":
                resp_obj = msg.get("response")
                raw_status = resp_obj.get("status") if isinstance(resp_obj, dict) else None
                if not isinstance(raw_status, str) or raw_status.strip().lower() != "completed":
                    raise PlannerError(
                        f"Duplex response ended without explicit completed status: {raw_status!r}"
                    )
                done_id = _extract_response_id(msg)
                if done_id is not None:
                    if seen_text_ids and seen_text_ids != {done_id}:
                        raise PlannerError(
                            f"Duplex response ID mismatch: text IDs {sorted(seen_text_ids)} "
                            f"do not match completed response {done_id!r}"
                        )
                    chosen = chunks_by_id.get(done_id) or (
                        chunks_by_id.get(None, []) if not seen_text_ids else []
                    )
                else:
                    if seen_text_ids:
                        raise PlannerError(
                            f"Duplex response.done missing id for text IDs {sorted(seen_text_ids)}"
                        )
                    chosen = chunks_by_id.get(None, [])
                return "".join(chosen).strip(), asr_text
            elif mtype in {"response.cancelled", "response.failed"}:
                raise PlannerError(f"Duplex response interrupted ({mtype}): {msg}")
            elif mtype == "error":
                raise PlannerError(f"Duplex server error: {msg}")

        raise PlannerError("Duplex realtime turn timed out waiting for response.done")

    async def plan(self, ctx: TurnContext) -> PlannerResult:
        t0 = time.perf_counter()
        max_attempts = 1 + max(0, self.settings.max_parse_retries)
        turn_ctx = ctx
        latest_asr = ""
        last_exc: ProtocolError | None = None

        for attempt in range(max_attempts):
            raw_text, asr_text = await self._run_realtime_turn(turn_ctx)
            if asr_text:
                latest_asr = asr_text
                if ctx.utterance_id:
                    self.utterance_cache.put(
                        ctx.session_id, ctx.revision, ctx.utterance_id, asr_text
                    )

            if is_silent_output(raw_text):
                return PlannerResult(
                    action=DesktopAction(kind=ActionKind.NOOP, reason="duplex_silent_gate"),
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    model=self.settings.model,
                    raw_text=raw_text,
                )

            if self.settings.mode == "dual":
                if self.grounding_planner is None:
                    raise PlannerError("Duplex mode='dual' requires a configured grounding_planner")
                enriched_goal = latest_asr or raw_text or ctx.goal
                grounded_ctx = replace(ctx, goal=enriched_goal)
                grounded = await self.grounding_planner.plan(grounded_ctx)
                return PlannerResult(
                    action=grounded.action,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    model=f"{self.settings.model}+{grounded.model}",
                    raw_text=grounded.raw_text,
                )

            try:
                action = parse_action_payload(raw_text)
                return PlannerResult(
                    action=action,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    model=self.settings.model,
                    raw_text=raw_text,
                )
            except ProtocolError as exc:
                last_exc = exc
                if attempt + 1 >= max_attempts:
                    break
                retry_note = (
                    f"Previous output failed schema validation ({exc}). "
                    "Respond with ONLY one valid mysky.v1 JSON action object using integer "
                    "coordinates in [0, 1000]."
                )
                extra = f"{ctx.extra_instructions}\n{retry_note}".strip()
                cached_asr = (
                    self.utterance_cache.get(ctx.session_id, ctx.revision, ctx.utterance_id)
                    if ctx.utterance_id
                    else None
                )
                if latest_asr:
                    turn_ctx = replace(
                        ctx, goal=latest_asr, extra_instructions=extra, audio_pcm16=None
                    )
                elif cached_asr is not None:
                    turn_ctx = replace(ctx, extra_instructions=extra, audio_pcm16=None)
                else:
                    turn_ctx = replace(ctx, extra_instructions=extra)

        raise PlannerError(f"Duplex model emitted invalid action JSON: {last_exc}") from last_exc


def _extract_response_id(msg: dict[str, Any]) -> str | None:
    raw_top = msg.get("response_id")
    top = raw_top.strip() if isinstance(raw_top, str) and raw_top.strip() else None
    nested: str | None = None
    resp = msg.get("response")
    if isinstance(resp, dict):
        raw_nested = resp.get("id")
        if isinstance(raw_nested, str) and raw_nested.strip():
            nested = raw_nested.strip()
    if top is not None and nested is not None and top != nested:
        raise PlannerError(
            f"Conflicting response IDs in duplex event: response_id={top!r} vs response.id={nested!r}"
        )
    return top or nested


def _decode_ws_json(raw: Any) -> dict[str, Any]:
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="ignore")
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}
