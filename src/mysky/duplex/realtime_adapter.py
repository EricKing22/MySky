"""Realtime WebSocket full-duplex Omni planner (`aura_silent` and `minicpm_tdm` profiles)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import math
import struct
import time
from dataclasses import replace
from typing import Any, cast

import websockets

from ..config import DuplexMode, DuplexSettings
from ..protocol import ActionKind, DesktopAction, ProtocolError, parse_action_payload
from ..providers.base import PlannerError, PlannerResult, TurnContext, VisionPlanner
from ..providers.openai_compat import SYSTEM_PROMPT
from .gating import UtteranceCache, is_silent_output, strip_duplex_control_tags

_SILENT_MODALITIES: tuple[str, ...] = ("text",)
_AURA_SAMPLE_RATE_HZ = 16000
_AURA_SILENT_PAD_BYTES = int(_AURA_SAMPLE_RATE_HZ * 0.12) * 2  # 120ms PCM16 silence (3840 bytes)
_AURA_SILENT_PAD_B64 = base64.b64encode(b"\x00" * _AURA_SILENT_PAD_BYTES).decode("ascii")
_AURA_MIN_SPEECH_BYTES = 320
_AURA_MIN_SPEECH_RMS = 0.002

_TEXT_DELTA_EVENTS: frozenset[str] = frozenset(
    {
        "response.text.delta",
        "response.output_text.delta",
        "response.audio_transcript.delta",
        "response.output_audio_transcript.delta",
    }
)
_TEXT_ONLY_DONE_EVENTS: frozenset[str] = frozenset(
    {
        "response.text.done",
        "response.output_text.done",
    }
)
_TRANSCRIPT_DONE_EVENTS: frozenset[str] = frozenset(
    {
        "response.audio_transcript.done",
        "response.output_audio_transcript.done",
    }
)
_TEXT_DONE_EVENTS: frozenset[str] = _TEXT_ONLY_DONE_EVENTS | _TRANSCRIPT_DONE_EVENTS
_AUDIO_DELTA_EVENTS: frozenset[str] = frozenset(
    {
        "response.output_audio.delta",
        "response.audio.delta",
    }
)
_LISTEN_EVENTS: frozenset[str] = frozenset({"response.listen", "response.model_listen"})
_DONE_EVENTS: frozenset[str] = frozenset({"response.done", "response.completed"})
_FAILED_EVENTS: frozenset[str] = frozenset(
    {"response.cancelled", "response.failed", "response.incomplete"}
)

DUPLEX_DUAL_PROMPT = (
    "You are MySky's full-duplex visual/audio watcher. "
    "Only output <|silent|> during passive monitoring (step 0 / no active goal) or when "
    "recent receipts confirm every part of the user's goal is already complete. "
    "Whenever an explicit user goal still requires action, do NOT output <|silent|>: "
    "output a concise one-line actionable desktop instruction describing the next step "
    "(direct open_app with a canonical app name or https://... URL when the target app "
    "or website is not currently visible)."
)

_NON_MUTATING_RECEIPT_KINDS: frozenset[str] = frozenset({"wait", "annotate", "noop", "done", "ask"})


def _has_succeeded_mutating_history(history: tuple[dict[str, Any], ...]) -> bool:
    """Return True when `history` already records at least one succeeded mutating action."""
    for item in history:
        if not isinstance(item, dict) or item.get("ok") is not True:
            continue
        action = item.get("action")
        kind = ""
        if isinstance(action, dict):
            kind = str(action.get("kind") or "").strip().lower()
        elif isinstance(action, str):
            kind = action.strip().split(" ", 1)[0].lower()
        if kind and kind not in _NON_MUTATING_RECEIPT_KINDS:
            return True
    return False


def _pcm16_rms(pcm16: bytes) -> float:
    """Compute normalized RMS amplitude in `[0.0, 1.0]` for little-endian signed 16-bit PCM."""
    n_samples = len(pcm16) // 2
    if n_samples <= 0:
        return 0.0
    samples = struct.unpack(f"<{n_samples}h", pcm16[: n_samples * 2])
    mean_sq = sum(s * s for s in samples) / n_samples
    return math.sqrt(mean_sq) / 32768.0


class RealtimeDuplexPlanner(VisionPlanner):
    """Per-turn adapter targeting an external OpenAI-Realtime / vLLM-Omni `/v1/realtime?duplex=1` server.

    Supports two clean protocol profiles:
      - `aura_silent`: Silent text-only CUA compatible with AURA / vLLM-Omni Realtime servers:
        passes `auto_response`, `aura_system_prompt`, `disable_tts=True`, `aura_force_respond`,
        `aura_user_text`, and `aura_temperature` in `session.update.session.extra_body`, verifies
        returned `session.modalities == ["text"]`, submits latest frame + PCM16 audio (or 120ms
        silence pad) via `input_audio_buffer.append` + `input_audio_buffer.commit(create_response=True)`,
        accepts `response.output_audio_transcript.delta` / `response.audio_transcript.delta`,
        handles `<|respond|>` / `<|silent|>` / `response.listen`, and rejects unexpected audio.
      - `minicpm_tdm`: Standard Realtime `conversation.item.create` text turns plus audio/video
        slices with cognitive `<|listen|>` / `<|silent|>` gating mapped to `ActionKind.NOOP`.

    Supports dynamic per-turn switching between two execution modes:
      - `single` (default): Duplex model emits canonical MySky JSON actions directly.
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

    def supported_duplex_modes(self) -> tuple[str, ...]:
        if self.grounding_planner is not None:
            return ("single", "dual")
        return ("single",)

    def default_duplex_mode(self) -> str:
        return self.settings.mode

    def on_revision_reset(self, session_id: str, revision: int) -> None:
        self.utterance_cache.invalidate_session(session_id)

    def on_session_close(self, session_id: str) -> None:
        self.utterance_cache.invalidate_session(session_id)

    async def close(self) -> None:
        if self.grounding_planner is not None:
            await self.grounding_planner.close()

    def _resolve_turn_mode(self, ctx: TurnContext) -> DuplexMode:
        raw = (ctx.duplex_mode or "").strip().lower()
        effective = raw or self.settings.mode
        if effective not in {"single", "dual"}:
            raise PlannerError(
                f"Unsupported duplex_mode {ctx.duplex_mode!r}; expected 'single' or 'dual'"
            )
        if effective == "dual" and self.grounding_planner is None:
            raise PlannerError("Duplex mode='dual' requires a configured grounding_planner")
        return cast(DuplexMode, effective)

    def _build_session_update(
        self,
        *,
        mode: DuplexMode | None = None,
        user_text: str = "",
        force_respond: bool | None = None,
    ) -> dict[str, Any]:
        effective_mode = mode or self.settings.mode
        instructions = DUPLEX_DUAL_PROMPT if effective_mode == "dual" else SYSTEM_PROMPT
        effective_force_respond = (
            self.settings.force_respond if force_respond is None else bool(force_respond)
        )
        if self.settings.profile == "aura_silent":
            extra_body: dict[str, Any] = {
                "auto_response": True,
                "aura_system_prompt": instructions,
                "disable_tts": True,
                "aura_force_respond": bool(effective_force_respond),
                "aura_user_text": user_text,
                "aura_temperature": float(self.settings.temperature),
            }
            session: dict[str, Any] = {
                "modalities": list(_SILENT_MODALITIES),
                "instructions": instructions,
                "extra_body": extra_body,
            }
            return {"type": "session.update", "session": session}

        session = {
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
        if ctx.step >= 1 and effective_goal.strip():
            if not _has_succeeded_mutating_history(ctx.history):
                lines.append(
                    "Action required: no mutating action has succeeded yet for this explicit user "
                    "goal. Do NOT output <|silent|>. If the target app or website is not visible "
                    "on screen, use open_app (canonical macOS app name or https://... URL)."
                )
            else:
                lines.append(
                    "Verify Recent receipts against the full Goal: if any requested step (such "
                    "as typing text, pressing Enter, scrolling, or clicking a result) is still "
                    "pending, execute the next step now instead of stopping."
                )
        return "\n".join(lines)

    async def _run_realtime_turn(
        self,
        ctx: TurnContext,
        *,
        mode: DuplexMode,
        force_respond: bool | None = None,
    ) -> tuple[str, str]:
        """Execute one Realtime WS turn and return `(raw_text, asr_text)` with clean 1000 close."""
        headers: dict[str, str] = {}
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"

        effective_goal, upload_audio = self._resolve_turn_text(ctx)
        user_text = self._format_user_turn(ctx, effective_goal)
        frame_b64 = base64.b64encode(ctx.frame.jpeg_bytes).decode("ascii")
        turn_deadline = time.monotonic() + self.settings.turn_timeout_s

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
                    await ws.send(
                        json.dumps(
                            self._build_session_update(
                                mode=mode, user_text=user_text, force_respond=force_respond
                            )
                        )
                    )
                    await self._await_session_updated(ws, deadline=turn_deadline)

                    if self.settings.profile == "aura_silent":
                        has_speech = bool(
                            upload_audio
                            and ctx.audio_pcm16
                            and len(ctx.audio_pcm16) >= _AURA_MIN_SPEECH_BYTES
                            and _pcm16_rms(ctx.audio_pcm16) > _AURA_MIN_SPEECH_RMS
                        )
                        audio_b64 = (
                            base64.b64encode(ctx.audio_pcm16).decode("ascii")
                            if has_speech and ctx.audio_pcm16
                            else _AURA_SILENT_PAD_B64
                        )
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "input_audio_buffer.append",
                                    "audio": audio_b64,
                                    "format": "pcm16",
                                    "sample_rate_hz": _AURA_SAMPLE_RATE_HZ,
                                    "is_speech": has_speech,
                                    "video_frames": [frame_b64],
                                }
                            )
                        )
                        await ws.send(
                            json.dumps(
                                {"type": "input_audio_buffer.commit", "create_response": True}
                            )
                        )
                    else:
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
                        response_payload: dict[str, Any] = {
                            "modalities": list(_SILENT_MODALITIES),
                            "temperature": self.settings.temperature,
                            "max_output_tokens": self.settings.max_tokens,
                        }
                        await ws.send(
                            json.dumps({"type": "response.create", "response": response_payload})
                        )

                    return await self._collect_turn_response(ws, deadline=turn_deadline)
                finally:
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(ws.close(code=1000), timeout=2.0)
        except asyncio.TimeoutError as exc:
            raise PlannerError("Duplex realtime turn timed out") from exc
        except PlannerError:
            raise
        except Exception as exc:
            raise PlannerError(f"Duplex realtime connection failed: {exc}") from exc

    async def _await_session_updated(self, ws: Any, *, deadline: float) -> None:
        """Wait for `session.updated` while skipping initial `session.created` notices.

        For `aura_silent`, explicitly requires returned `session.modalities == ["text"]`
        so unsolicited connect events or audio-enabled sessions are never silently accepted.
        Unexpected response output (audio deltas, premature/malformed text events, or
        failure notices) received before session confirmation is rejected immediately
        before uploading any frame or audio.
        """
        update_deadline = min(deadline, time.monotonic() + min(5.0, self.settings.turn_timeout_s))
        while time.monotonic() < update_deadline:
            remaining = max(0.05, update_deadline - time.monotonic())
            raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
            msg = _decode_ws_json(raw)
            mtype = _extract_event_type(msg)
            if mtype == "session.updated":
                if self.settings.profile == "aura_silent":
                    sess_obj = msg.get("session")
                    mods = sess_obj.get("modalities") if isinstance(sess_obj, dict) else None
                    if not (isinstance(mods, list) and mods == list(_SILENT_MODALITIES)):
                        continue
                return
            if mtype in _AUDIO_DELTA_EVENTS:
                raise PlannerError(
                    f"Duplex server emitted unexpected audio ({mtype}) before session confirmation"
                )
            if mtype in _TEXT_DELTA_EVENTS:
                if "delta" not in msg or not isinstance(msg["delta"], str):
                    raise PlannerError(
                        f"Duplex text event {mtype!r} missing string 'delta' before session ack"
                    )
                raise PlannerError(
                    f"Duplex server emitted premature output ({mtype}) before session confirmation"
                )
            if mtype in _TEXT_DONE_EVENTS:
                _extract_text_done_payload(msg, mtype)
                raise PlannerError(
                    f"Duplex server emitted premature output ({mtype}) before session confirmation"
                )
            if mtype in _FAILED_EVENTS:
                raise PlannerError(
                    f"Duplex response interrupted ({mtype}) before session confirmation: {msg}"
                )
            if mtype == "error":
                raise PlannerError(f"Duplex session.update failed: {msg}")
        raise PlannerError("Timed out waiting for duplex session.updated acknowledgement")

    async def _collect_turn_response(self, ws: Any, *, deadline: float) -> tuple[str, str]:
        chunks_by_id: dict[str | None, list[str]] = {}
        seen_text_ids: set[str] = set()
        asr_text = ""

        while time.monotonic() < deadline:
            remaining = max(0.05, deadline - time.monotonic())
            raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
            msg = _decode_ws_json(raw)
            mtype = _extract_event_type(msg)

            if mtype in {"conversation.item.input_audio_transcription.completed", "asr.text"}:
                raw_transcript = msg.get("transcript") if "transcript" in msg else msg.get("text")
                if raw_transcript is not None and not isinstance(raw_transcript, str):
                    raise PlannerError(
                        f"Duplex ASR event emitted non-string transcript: {type(raw_transcript).__name__}"
                    )
                transcript = (raw_transcript or "").strip()
                if transcript:
                    asr_text = transcript
            elif mtype in _AUDIO_DELTA_EVENTS:
                raise PlannerError(
                    f"Duplex server emitted unexpected audio ({mtype}) on text-only session"
                )
            elif mtype in _LISTEN_EVENTS:
                if any(chunks_by_id.values()):
                    raise PlannerError("Duplex server returned to listen after partial text")
                return "", asr_text
            elif mtype in _TEXT_DELTA_EVENTS:
                if "delta" not in msg or not isinstance(msg["delta"], str):
                    raise PlannerError(f"Duplex text event {mtype!r} missing string 'delta'")
                delta = msg["delta"]
                if delta:
                    rid = _extract_response_id(msg)
                    if rid is not None:
                        seen_text_ids.add(rid)
                    chunks_by_id.setdefault(rid, []).append(delta)
            elif mtype in _TEXT_DONE_EVENTS:
                rid = _extract_response_id(msg)
                if rid is not None:
                    seen_text_ids.add(rid)
                raw_done = _extract_text_done_payload(msg, mtype)
                existing = chunks_by_id.get(rid)
                if not existing and rid is None and len(seen_text_ids) == 1:
                    existing = chunks_by_id.get(next(iter(seen_text_ids)))
                elif not existing and rid is not None and not (seen_text_ids - {rid}):
                    existing = chunks_by_id.get(None)
                if raw_done is not None:
                    if existing:
                        streamed_norm = strip_duplex_control_tags("".join(existing)).strip()
                        final_norm = strip_duplex_control_tags(raw_done).strip()
                        if streamed_norm != final_norm:
                            raise PlannerError(
                                f"Duplex text-done event {mtype!r} contradicted streamed deltas"
                            )
                    if not chunks_by_id.get(rid) and raw_done:
                        chunks_by_id.setdefault(rid, []).append(raw_done)
            elif mtype in _DONE_EVENTS:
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
            elif mtype in _FAILED_EVENTS:
                raise PlannerError(f"Duplex response interrupted ({mtype}): {msg}")
            elif mtype == "error":
                raise PlannerError(f"Duplex server error: {msg}")

        raise PlannerError("Duplex realtime turn timed out waiting for response.done")

    async def plan(self, ctx: TurnContext) -> PlannerResult:
        t0 = time.perf_counter()
        effective_mode = self._resolve_turn_mode(ctx)
        max_parse_retries = (
            0 if effective_mode == "dual" else max(0, self.settings.max_parse_retries)
        )
        has_progress = _has_succeeded_mutating_history(ctx.history)
        turn_ctx = ctx
        latest_asr = ""
        last_exc: ProtocolError | None = None
        parse_attempts = 0
        silent_retried = False
        force_respond_override: bool | None = None

        while True:
            raw_text, asr_text = await self._run_realtime_turn(
                turn_ctx, mode=effective_mode, force_respond=force_respond_override
            )
            if asr_text:
                latest_asr = asr_text
                if ctx.utterance_id:
                    self.utterance_cache.put(
                        ctx.session_id, ctx.revision, ctx.utterance_id, asr_text
                    )

            cached_asr = (
                self.utterance_cache.get(ctx.session_id, ctx.revision, ctx.utterance_id)
                if ctx.utterance_id
                else None
            )
            effective_goal = (latest_asr or cached_asr or ctx.goal).strip()
            explicit_active_goal = ctx.step >= 1 and bool(effective_goal)

            cleaned_text = strip_duplex_control_tags(raw_text)
            if is_silent_output(cleaned_text):
                if not explicit_active_goal:
                    return PlannerResult(
                        action=DesktopAction(kind=ActionKind.NOOP, reason="duplex_silent_gate"),
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        model=self.settings.model,
                        raw_text=raw_text,
                    )
                if effective_mode == "dual":
                    # Active explicit goal in dual mode: delegate directly to the grounding
                    # planner rather than letting the watcher prematurely short-circuit Step 1
                    # or mid-task multi-step flows (the grounder emits `done` when finished).
                    cleaned_text = effective_goal
                elif not has_progress and not silent_retried:
                    silent_retried = True
                    force_respond_override = True
                    retry_note = (
                        "Previous turn returned silence while this explicit user goal still has "
                        "zero completed actions. Do NOT output <|silent|>. Output exactly one "
                        "valid mysky.v1 JSON action now (use open_app with a canonical app name "
                        "or https://... URL if the target is not visible, or ask if impossible)."
                    )
                    extra = f"{ctx.extra_instructions}\n{retry_note}".strip()
                    retry_audio = (
                        None if (latest_asr or cached_asr is not None) else ctx.audio_pcm16
                    )
                    turn_ctx = replace(
                        ctx,
                        goal=effective_goal,
                        extra_instructions=extra,
                        audio_pcm16=retry_audio,
                    )
                    continue
                else:
                    return PlannerResult(
                        action=DesktopAction(kind=ActionKind.NOOP, reason="duplex_silent_gate"),
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        model=self.settings.model,
                        raw_text=raw_text,
                    )

            if effective_mode == "dual":
                if self.grounding_planner is None:
                    raise PlannerError("Duplex mode='dual' requires a configured grounding_planner")
                enriched_goal = cleaned_text or effective_goal
                orig_intent = effective_goal
                extra = ctx.extra_instructions
                if orig_intent and orig_intent != enriched_goal:
                    note = f"Original user goal: {orig_intent}"
                    extra = f"{extra}\n{note}".strip() if extra else note
                grounded_ctx = replace(
                    ctx, goal=enriched_goal, extra_instructions=extra, duplex_mode=""
                )
                grounded = await self.grounding_planner.plan(grounded_ctx)
                return PlannerResult(
                    action=grounded.action,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    model=f"{self.settings.model}+{grounded.model}",
                    raw_text=grounded.raw_text,
                )

            try:
                action = parse_action_payload(cleaned_text)
                return PlannerResult(
                    action=action,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    model=self.settings.model,
                    raw_text=raw_text,
                )
            except ProtocolError as exc:
                last_exc = exc
                if parse_attempts >= max_parse_retries:
                    break
                parse_attempts += 1
                retry_note = (
                    f"Previous output failed schema validation ({exc}). "
                    "Respond with ONLY one valid mysky.v1 JSON action object using integer "
                    "coordinates in [0, 1000]."
                )
                extra = f"{ctx.extra_instructions}\n{retry_note}".strip()
                if latest_asr:
                    turn_ctx = replace(
                        ctx, goal=latest_asr, extra_instructions=extra, audio_pcm16=None
                    )
                elif cached_asr is not None:
                    turn_ctx = replace(ctx, extra_instructions=extra, audio_pcm16=None)
                else:
                    turn_ctx = replace(ctx, extra_instructions=extra)

        raise PlannerError(f"Duplex model emitted invalid action JSON: {last_exc}") from last_exc


def _extract_event_type(msg: dict[str, Any]) -> str:
    raw = msg.get("type")
    if not isinstance(raw, str) or not raw.strip():
        raise PlannerError(f"Duplex event missing valid string 'type': {raw!r}")
    return raw.strip()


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


def _extract_text_done_payload(msg: dict[str, Any], mtype: str) -> str | None:
    """Validate and extract the final text payload from a `*.done` text/transcript event."""
    primary, fallback = (
        ("transcript", "text") if mtype in _TRANSCRIPT_DONE_EVENTS else ("text", "transcript")
    )
    if primary in msg:
        val = msg[primary]
        if not isinstance(val, str):
            raise PlannerError(
                f"Duplex text-done event {mtype!r} emitted non-string {primary!r} payload"
            )
        if fallback in msg and not isinstance(msg[fallback], str):
            raise PlannerError(
                f"Duplex text-done event {mtype!r} emitted non-string {fallback!r} payload"
            )
        return val
    if fallback in msg:
        val = msg[fallback]
        if not isinstance(val, str):
            raise PlannerError(
                f"Duplex text-done event {mtype!r} emitted non-string {fallback!r} payload"
            )
        return val
    return None


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _decode_ws_json(raw: Any) -> dict[str, Any]:
    if isinstance(raw, bytes):
        try:
            raw = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise PlannerError(f"Duplex server emitted invalid UTF-8 event: {exc}") from exc
    elif not isinstance(raw, str):
        raise PlannerError(
            f"Duplex server emitted unsupported event frame type: {type(raw).__name__}"
        )
    try:
        parsed = json.loads(raw, object_pairs_hook=_reject_duplicate_json_keys)
    except Exception as exc:
        raise PlannerError(f"Duplex server emitted malformed JSON event: {exc}") from exc
    if not isinstance(parsed, dict):
        raise PlannerError("Duplex server emitted non-object JSON event")
    return parsed
