"""FastAPI + WebSocket gateway (`mysky.v1`) decoupled from desktop execution."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hmac
import json
import logging
import math
import re
import secrets
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

from .. import __version__
from ..audio import (
    ASRBackend,
    AudioGatePipeline,
    AudioStreamSession,
    HttpASRBackend,
    is_asr_hallucination,
    is_stop_phrase,
    should_suppress_transcript,
)
from ..audio.pipeline import MIN_PARTIAL_INTERVAL_MS
from ..config import AppSettings
from ..duplex import RealtimeDuplexPlanner
from ..protocol import (
    PROTOCOL_VERSION,
    SPECULATIVE_PARTIAL_ALLOWED_KINDS,
    WIRE_REJECTION_CODES,
    ActionKind,
    ActionProposal,
    FrameRecord,
    NormCoord,
    ProtocolError,
    now_ms,
    parse_strict_int,
    parse_wire_ax_tree,
)
from ..providers import (
    OpenAICompatPlanner,
    PlannerError,
    PlannerResult,
    ScriptedPlanner,
    TurnContext,
    VisionPlanner,
)
from ..skydive_dsl import last_mutating_action_unchanged


class StatelessPlanRequest(BaseModel):
    goal: str = Field(min_length=1, max_length=2000)
    image_b64: str = Field(min_length=8)
    width: int = Field(default=1280, ge=1)
    height: int = Field(default=720, ge=1)
    window_title: str = ""
    platform_os: str = ""
    ax_tree: str = Field(default="", max_length=65536)
    step: int = Field(default=1, ge=1)
    history: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("ax_tree")
    @classmethod
    def _validate_ax_tree_utf8(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("ax_tree must not contain NUL bytes")
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError("ax_tree contains invalid UTF-8 surrogate") from exc
        return value


_LOGGER = logging.getLogger(__name__)
_MAX_SESSION_GOAL_CHARS = 2000
_ORIGINAL_GOAL_HEAD_CHARS = 240
_MAX_NATIVE_AUDIO_BYTES = 480_000  # 15s @ 16kHz mono PCM16
_MIN_AUDIO_SAMPLE_RATE = 8000
_MAX_AUDIO_SAMPLE_RATE = 48000
_AUDIO_FIRST_FRAME_WAIT_S = 1.5
_VALID_FRAME_TRIGGERS: frozenset[str] = frozenset({"active", "passive", "stream"})
_NON_MUTATING_RECEIPT_KINDS: frozenset[str] = frozenset({"wait", "annotate", "noop", "done", "ask"})
_MAX_PROPOSAL_FRAMES = 32


def _sanitize_json_utf8(obj: Any) -> Any:
    """Ensure validation error payloads never crash JSONResponse with lone surrogates or non-finite floats."""
    if isinstance(obj, str):
        return obj.encode("utf-8", errors="replace").decode("utf-8")
    if isinstance(obj, dict):
        return {str(_sanitize_json_utf8(k)): _sanitize_json_utf8(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_sanitize_json_utf8(item) for item in obj]
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else str(obj)
    if isinstance(obj, int | bool) or obj is None:
        return obj
    return _sanitize_json_utf8(str(obj))


@dataclass
class SessionState:
    session_id: str
    goal: str = ""
    revision: int = 0
    step: int = 0
    latest_frame: FrameRecord | None = None
    latest_stream_frame: FrameRecord | None = None
    frame_rx_seq: int = 0
    latest_frame_rx_seq: int = 0
    latest_stream_frame_rx_seq: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)
    steer_history_floor: int = 0
    pending_effect_check: tuple[int, str, str] | None = None
    last_unchanged_effect: tuple[int, str, str] | None = None
    proposal_frames: dict[str, tuple[str, str]] = field(default_factory=dict)
    streaming_enabled: bool = False
    streaming_init: bool = False
    platform_os: str = ""
    barge_in_paused: bool = False
    pending_steering: str = ""
    active_plan_task: asyncio.Task[None] | None = None
    active_plan_is_passive: bool = False
    plan_seq: int = 0
    partial_utterance_id: str = ""
    partial_utterance_history: list[dict[str, Any]] = field(default_factory=list)
    active_partial_task: asyncio.Task[None] | None = None
    partial_plan_seq: int = 0
    speculative_proposal_utts: dict[str, str] = field(default_factory=dict)
    dirty_passive_frame: bool = False
    audio_buffer: bytearray = field(default_factory=bytearray)
    audio_sample_rate: int = 16000
    audio_utterance_id: str = ""
    audio_chunk_errors: int = 0
    last_stream_frame_mono: float = 0.0
    last_pointer_coord: NormCoord | None = None
    first_frame_event: asyncio.Event = field(default_factory=asyncio.Event)
    ws_send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass
class GatewayAppState:
    settings: AppSettings
    planner: VisionPlanner
    asr: ASRBackend | None = None


def _build_default_planner(settings: AppSettings) -> VisionPlanner:
    if settings.model.provider == "mock":
        return ScriptedPlanner()
    if settings.model.provider == "duplex":
        return RealtimeDuplexPlanner(settings.duplex)
    return OpenAICompatPlanner(settings.model)


def _build_default_asr(settings: AppSettings) -> ASRBackend | None:
    if settings.audio.asr_url:
        return HttpASRBackend(
            settings.audio.asr_url,
            api_key=settings.audio.asr_api_key,
            model=settings.audio.asr_model,
        )
    return None


def _check_bearer(expected_token: str, auth_header: str | None) -> bool:
    if not expected_token:
        return True
    if not auth_header or not auth_header.startswith("Bearer "):
        return False
    supplied = auth_header[len("Bearer ") :].strip()
    return hmac.compare_digest(supplied, expected_token)


def _opt_strict_int(
    msg: dict[str, Any], key: str, default: int, *, min_value: int | None = None
) -> int:
    val = parse_strict_int(msg[key], key) if key in msg else default
    if min_value is not None and val < min_value:
        raise ProtocolError(f"Wire field '{key}' must be >= {min_value}, got {val}")
    return val


_VALID_ACTION_KINDS: frozenset[str] = frozenset(kind.value for kind in ActionKind)
_DISPATCH_EXIT_RC_RE = re.compile(r"^-?\d{1,6}$")
_DISPATCH_EXC_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")

_SAFE_RECEIPT_DETAIL_RE = re.compile(
    r"^(?:"
    r"(?:x11|macos) (?:click|double_click|right_click|move) \(-?\d+, -?\d+\)"
    r"|(?:x11|macos) drag \(-?\d+,-?\d+\)->\(-?\d+,-?\d+\)"
    r"|(?:x11|macos) scroll dx=-?\d+ dy=-?\d+"
    r"|(?:x11|macos) (?:type|paste|replace) \d+ chars"
    r"|(?:x11|macos) hotkey [A-Za-z0-9_+.-]{1,48}"
    r"|moved to \(-?\d+, -?\d+\)"
    r"|(?:click|double_click|right_click) (?:hit '[A-Za-z0-9 _-]{1,32}' )?"
    r"at \(-?\d+, -?\d+\)(?: \(no button hit\))?"
    r"|dragged \(-?\d+, -?\d+\) -> \(-?\d+, -?\d+\)"
    r"|scrolled dx=-?\d+ dy=-?\d+"
    r"|(?:typed|replaced with) \d+ chars"
    r"|hotkey [A-Za-z0-9_+.-]{1,48}"
    r"|waited \d+ms"
    r"|aborted before input"
    r"|app_not_found:try_canonical_name_or_https_url"
    r"|done|ask|noop|annotate|ok|blocked|failed"
    r")$"
)


_SAFE_TYPE_TEXT_DETAIL_RE = re.compile(
    r"^(?:"
    r"(?:x11|macos) (?:type|paste|replace) \d+ chars"
    r"|(?:typed|replaced with) \d+ chars"
    r"|aborted before input"
    r"|ok|blocked|failed"
    r")$"
)


def _is_valid_dispatch_error_detail(detail: str) -> bool:
    if detail.startswith("dispatch_timeout:"):
        return detail[len("dispatch_timeout:") :] in _VALID_ACTION_KINDS
    if detail.startswith("dispatch_exit_error:"):
        parts = detail.split(":")
        if len(parts) != 3 or not parts[2].startswith("rc="):
            return False
        return parts[1] in _VALID_ACTION_KINDS and bool(
            _DISPATCH_EXIT_RC_RE.fullmatch(parts[2][3:])
        )
    if detail.startswith("dispatch_error:"):
        parts = detail.split(":")
        if len(parts) != 3:
            return False
        return parts[1] in _VALID_ACTION_KINDS and bool(_DISPATCH_EXC_NAME_RE.fullmatch(parts[2]))
    return False


def _sanitize_receipt_detail(raw: Any, *, ok: bool, blocked: bool, action_kind: str = "") -> str:
    """Keep only bounded, allowlisted receipt details in session history (never raw argv/stderr)."""
    detail = str(raw or "").strip()[:160]
    pattern = _SAFE_TYPE_TEXT_DETAIL_RE if action_kind == "type_text" else _SAFE_RECEIPT_DETAIL_RE
    if detail and (
        detail in WIRE_REJECTION_CODES
        or _is_valid_dispatch_error_detail(detail)
        or pattern.fullmatch(detail)
    ):
        return detail
    if ok:
        return "ok"
    return "blocked" if blocked else "failed"


def _reset_session(
    session: SessionState,
    *,
    revision: int,
    goal: str,
    planner: VisionPlanner,
) -> None:
    session.revision = revision
    session.goal = goal
    session.step = 0
    session.latest_frame = None
    session.latest_stream_frame = None
    session.frame_rx_seq = 0
    session.latest_frame_rx_seq = 0
    session.latest_stream_frame_rx_seq = 0
    session.first_frame_event.clear()
    session.history.clear()
    session.steer_history_floor = 0
    session.pending_effect_check = None
    session.last_unchanged_effect = None
    session.proposal_frames.clear()
    session.streaming_enabled = False
    session.streaming_init = False
    session.barge_in_paused = False
    session.pending_steering = ""
    session.partial_utterance_id = ""
    session.partial_utterance_history.clear()
    session.speculative_proposal_utts.clear()
    session.dirty_passive_frame = False
    session.audio_buffer.clear()
    session.audio_sample_rate = 16000
    session.audio_utterance_id = ""
    session.audio_chunk_errors = 0
    session.last_stream_frame_mono = 0.0
    session.last_pointer_coord = None
    planner.on_revision_reset(session.session_id, session.revision)


def _merge_steered_goal(
    current_goal: str, steer_text: str, *, max_chars: int = _MAX_SESSION_GOAL_CHARS
) -> str:
    """Merge live steering into `session.goal` while guaranteeing the latest steer stays intact."""
    base = current_goal.strip()
    steer = steer_text.strip()
    if not base:
        return steer[-max_chars:]
    sep = " | "
    merged = f"{base}{sep}{steer}"
    if len(merged) <= max_chars:
        return merged
    if len(steer) >= max_chars:
        return steer[-max_chars:]
    ellipsis = " | ... | "
    parts = [p.strip() for p in base.split(sep) if p.strip() and p.strip() != "..."]
    raw_head = parts[0] if parts else base
    max_head = max_chars - len(ellipsis) - len(steer)
    if max_head <= 0:
        return steer
    head_cap = min(
        len(raw_head), max_head, _ORIGINAL_GOAL_HEAD_CHARS if len(parts) > 1 else max_head
    )
    head = raw_head[:head_cap].rstrip()
    tail: list[str] = [steer]
    used = len(head) + len(ellipsis) + len(steer)
    for item in reversed(parts[1:]):
        needed = len(sep) + len(item)
        if used + needed > max_chars:
            break
        tail.append(item)
        used += needed
    tail.reverse()
    return f"{head}{ellipsis}{sep.join(tail)}"


def _record_platform_os(session: SessionState, msg: dict[str, Any]) -> None:
    raw = msg.get("platform_os")
    if isinstance(raw, str):
        cleaned = raw.strip()[:32]
        if cleaned:
            session.platform_os = cleaned


async def _send_ws_json(ws: WebSocket, session: SessionState, payload: dict[str, Any]) -> None:
    async with session.ws_send_lock:
        await ws.send_json(payload)


def _is_plan_current(session: SessionState, *, plan_seq: int, revision: int) -> bool:
    return (
        session.plan_seq == plan_seq
        and session.revision == revision
        and not session.barge_in_paused
    )


def _remember_proposal_frame(session: SessionState, action_id: str, frame: FrameRecord) -> None:
    if not action_id:
        return
    session.proposal_frames.pop(action_id, None)
    session.proposal_frames[action_id] = (frame.digest, frame.window_title)
    while len(session.proposal_frames) > _MAX_PROPOSAL_FRAMES:
        session.proposal_frames.pop(next(iter(session.proposal_frames)))


def _remember_speculative_proposal_utt(
    session: SessionState, action_id: str, utterance_id: str
) -> None:
    if not action_id or not utterance_id:
        return
    session.speculative_proposal_utts.pop(action_id, None)
    session.speculative_proposal_utts[action_id] = utterance_id
    while len(session.speculative_proposal_utts) > _MAX_PROPOSAL_FRAMES:
        session.speculative_proposal_utts.pop(next(iter(session.speculative_proposal_utts)))


def _clear_partial_utterance_state(session: SessionState) -> None:
    session.partial_utterance_id = ""
    session.partial_utterance_history.clear()
    session.speculative_proposal_utts.clear()


def _should_suppress_unchanged_warning(session: SessionState) -> bool:
    start = max(session.steer_history_floor, max(0, len(session.history) - 8))
    return not last_mutating_action_unchanged(session.history[start:])


async def _send_plan_payload(
    ws: WebSocket,
    session: SessionState,
    *,
    plan_seq: int,
    revision: int,
    payload: dict[str, Any],
    increment_step: bool = False,
    proposal_frame: FrameRecord | None = None,
) -> bool:
    async with session.ws_send_lock:
        if not _is_plan_current(session, plan_seq=plan_seq, revision=revision):
            return False
        if increment_step:
            session.step += 1
        if proposal_frame is not None and payload.get("type") == "action.proposal":
            _remember_proposal_frame(session, str(payload.get("action_id") or ""), proposal_frame)
        try:
            await ws.send_json(payload)
        except (WebSocketDisconnect, RuntimeError):
            return False
        return True


async def _cancel_active_plan(session: SessionState, planner: VisionPlanner) -> None:
    session.plan_seq += 1
    task = session.active_plan_task
    session.active_plan_task = None
    session.active_plan_is_passive = False
    session.dirty_passive_frame = False
    if task is None:
        return
    if not task.done():
        with contextlib.suppress(Exception):
            await planner.cancel_inflight(session.session_id)
    if not task.done():
        task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


async def _cancel_active_partial(session: SessionState) -> None:
    session.partial_plan_seq += 1
    task = session.active_partial_task
    session.active_partial_task = None
    if task is None:
        return
    if not task.done():
        task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


def _is_silent_gate_result(res: PlannerResult) -> bool:
    return (
        res.action.kind is ActionKind.NOOP
        and (res.action.reason or "").strip().lower() == "duplex_silent_gate"
    )


_CONSOLE_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>MySky Gateway Console</title>
  <style>
    body { font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 2rem; }
    .card { background: #1e293b; border-radius: 10px; padding: 1.25rem; max-width: 720px; }
    code { background: #0f172a; padding: 0.15rem 0.4rem; border-radius: 4px; }
  </style>
</head>
<body>
  <div class="card">
    <h1>MySky Gateway</h1>
    <p>Protocol: <code>mysky.v1</code> · Endpoints: <code>GET /healthz</code>, <code>POST /v1/plan</code>, <code>WS /ws/session</code>, <code>WS /ws/audio</code>.</p>
    <pre id="status">Loading /healthz ...</pre>
  </div>
  <script>
    fetch('/healthz').then(r => r.json()).then(d => {
      document.getElementById('status').textContent = JSON.stringify(d, null, 2);
    }).catch(e => {
      document.getElementById('status').textContent = 'Error: ' + e;
    });
  </script>
</body>
</html>
"""


def _supports_native_audio_stream(planner: VisionPlanner) -> bool:
    fn = getattr(planner, "supports_native_audio_stream", None)
    return bool(fn()) if callable(fn) else False


def _action_format(cfg: AppSettings) -> str:
    if cfg.model.provider != "duplex":
        return "json"
    raw = getattr(cfg.duplex, "action_format", "json")
    return str(raw) if isinstance(raw, str) and raw else "json"


def _video_stream_fps(state: GatewayAppState) -> float:
    if not state.planner.supports_persistent_stream():
        return 0.0
    return float(getattr(state.settings.duplex, "video_stream_fps", 1.5))


def _build_healthz_payload(state: GatewayAppState) -> dict[str, Any]:
    cfg = state.settings
    native_audio = _supports_native_audio_stream(state.planner)
    external_asr = state.asr is not None
    info: dict[str, Any] = {
        "ok": True,
        "version": __version__,
        "protocol": PROTOCOL_VERSION,
        "provider": cfg.model.provider,
        "model": state.planner.model_name,
        "asr_configured": bool(external_asr or native_audio),
        "external_asr_configured": external_asr,
        "max_fps": cfg.gateway.max_fps,
        "max_frame_width": cfg.gateway.max_frame_width,
        "live_steering": True,
        "act_while_speaking": True,
        "duplex_streaming": bool(state.planner.supports_persistent_stream()),
        "action_format": _action_format(cfg),
        "native_audio_stream": native_audio,
        "video_stream_fps": _video_stream_fps(state),
    }
    if cfg.model.provider == "duplex":
        info["duplex_profile"] = cfg.duplex.profile
    return info


async def _handle_stateless_plan(
    state: GatewayAppState,
    req: StatelessPlanRequest,
    authorization: str | None,
) -> dict[str, Any]:
    if not _check_bearer(state.settings.gateway.auth_token, authorization):
        raise HTTPException(status_code=401, detail="Unauthorized")
    try:
        jpeg_bytes = base64.b64decode(req.image_b64, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}") from exc

    try:
        ax_tree = parse_wire_ax_tree(req.ax_tree, max_chars=state.settings.ax_tree.max_chars)
    except ProtocolError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not state.settings.ax_tree.gateway_accept:
        ax_tree = ""

    frame = FrameRecord(
        frame_seq=req.step,
        captured_ms=now_ms(),
        width=req.width,
        height=req.height,
        jpeg_bytes=jpeg_bytes,
        digest=f"http-{req.step}",
        window_title=req.window_title,
        ax_tree=ax_tree,
    )
    ctx = TurnContext(
        session_id="stateless",
        revision=1,
        step=req.step,
        goal=req.goal,
        frame=frame,
        history=tuple(req.history[-8:]),
        platform_os=req.platform_os[:32],
    )
    try:
        result = await state.planner.plan(ctx)
    except PlannerError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    proposal = ActionProposal(
        session_id="stateless",
        revision=1,
        frame_seq=frame.frame_seq,
        action_id=f"act-{secrets.token_hex(6)}",
        action=result.action,
        latency_ms=result.latency_ms,
        model=result.model,
        raw_text=result.raw_text,
    )
    return proposal.to_wire()


def _build_plan_payload(
    session: SessionState, ctx: TurnContext, res: PlannerResult
) -> tuple[dict[str, Any], bool]:
    """Return `(wire_payload, should_increment_step)` for a completed plan result."""
    if ctx.passive_frame and _is_silent_gate_result(res):
        return (
            {
                "type": "turn.silent",
                "session_id": session.session_id,
                "revision": ctx.revision,
                "frame_seq": ctx.frame.frame_seq,
                "latency_ms": round(res.latency_ms, 2),
                "model": res.model,
            },
            False,
        )
    proposal = ActionProposal(
        session_id=session.session_id,
        revision=ctx.revision,
        frame_seq=ctx.frame.frame_seq,
        action_id=f"act-{secrets.token_hex(6)}",
        action=res.action,
        latency_ms=res.latency_ms,
        model=res.model,
        raw_text=res.raw_text,
    )
    return proposal.to_wire(), ctx.passive_frame


async def _run_plan_task(
    ws: WebSocket,
    session: SessionState,
    state: GatewayAppState,
    *,
    plan_seq: int,
    ctx: TurnContext,
) -> None:
    current_task = asyncio.current_task()
    req_rev = ctx.revision
    delivered = False
    try:
        res = await state.planner.plan(ctx)
    except PlannerError as exc:
        await _send_plan_payload(
            ws,
            session,
            plan_seq=plan_seq,
            revision=req_rev,
            payload={"type": "error", "detail": str(exc)},
        )
    else:
        payload, inc_step = _build_plan_payload(session, ctx, res)
        delivered = await _send_plan_payload(
            ws,
            session,
            plan_seq=plan_seq,
            revision=req_rev,
            payload=payload,
            increment_step=inc_step,
            proposal_frame=ctx.frame,
        )
    finally:
        if session.active_plan_task is current_task:
            session.active_plan_task = None
            session.active_plan_is_passive = False
    if not delivered:
        if _is_plan_current(session, plan_seq=plan_seq, revision=req_rev):
            session.dirty_passive_frame = False
        return
    if (
        session.dirty_passive_frame
        and _is_plan_current(session, plan_seq=plan_seq, revision=req_rev)
        and session.streaming_enabled
        and session.goal
        and session.latest_frame is not None
    ):
        session.dirty_passive_frame = False
        _start_plan_task(ws, session, state, passive_frame=True)


def _start_plan_task(
    ws: WebSocket,
    session: SessionState,
    state: GatewayAppState,
    *,
    passive_frame: bool,
    steering_text: str = "",
    extra_instructions: str = "",
    utterance_id: str = "",
    audio_pcm16: bytes | None = None,
) -> None:
    frame = session.latest_frame
    if frame is None:
        return
    if not passive_frame:
        session.step += 1
    session.plan_seq += 1
    plan_seq = session.plan_seq
    ctx = TurnContext(
        session_id=session.session_id,
        revision=session.revision,
        step=session.step,
        goal=session.goal,
        frame=frame,
        history=tuple(session.history[-8:]),
        extra_instructions=extra_instructions,
        utterance_id=utterance_id,
        audio_pcm16=audio_pcm16,
        platform_os=session.platform_os,
        steering_text=steering_text,
        passive_frame=passive_frame,
        last_pointer_coord=session.last_pointer_coord,
        suppress_unchanged_warning=_should_suppress_unchanged_warning(session),
    )
    session.active_plan_is_passive = passive_frame
    session.active_plan_task = asyncio.create_task(
        _run_plan_task(ws, session, state, plan_seq=plan_seq, ctx=ctx)
    )


_PARTIAL_HOLD_KINDS: frozenset[ActionKind] = frozenset(
    {ActionKind.WAIT, ActionKind.NOOP, ActionKind.DONE, ActionKind.ASK}
)


async def _run_partial_plan_task(
    ws: WebSocket,
    session: SessionState,
    state: GatewayAppState,
    *,
    partial_seq: int,
    client_seq: int,
    utterance_id: str,
    ctx: TurnContext,
) -> None:
    current_task = asyncio.current_task()
    req_rev = ctx.revision
    frame = ctx.frame
    try:
        try:
            res = await state.planner.plan(ctx)
        except PlannerError:
            async with session.ws_send_lock:
                if session.partial_plan_seq != partial_seq or session.revision != req_rev:
                    return
                with contextlib.suppress(WebSocketDisconnect, RuntimeError):
                    await ws.send_json(
                        {
                            "type": "partial.hold",
                            "session_id": session.session_id,
                            "revision": req_rev,
                            "seq": client_seq,
                            "utterance_id": utterance_id,
                            "frame_seq": frame.frame_seq,
                            "reason": "planner_error",
                        }
                    )
            return

        async with session.ws_send_lock:
            if session.partial_plan_seq != partial_seq or session.revision != req_rev:
                return
            if res.action.kind in _PARTIAL_HOLD_KINDS:
                payload: dict[str, Any] = {
                    "type": "partial.hold",
                    "session_id": session.session_id,
                    "revision": req_rev,
                    "seq": client_seq,
                    "utterance_id": utterance_id,
                    "frame_seq": frame.frame_seq,
                    "reason": "incomplete_speech",
                    "latency_ms": round(res.latency_ms, 2),
                    "model": res.model,
                }
            elif (
                res.action.kind not in SPECULATIVE_PARTIAL_ALLOWED_KINDS
                or res.action.risk == "destructive"
            ):
                payload = {
                    "type": "partial.hold",
                    "session_id": session.session_id,
                    "revision": req_rev,
                    "seq": client_seq,
                    "utterance_id": utterance_id,
                    "frame_seq": frame.frame_seq,
                    "reason": "unsafe_action",
                    "latency_ms": round(res.latency_ms, 2),
                    "model": res.model,
                }
            else:
                session.step += 1
                action_id = f"act-{secrets.token_hex(6)}"
                proposal = ActionProposal(
                    session_id=session.session_id,
                    revision=req_rev,
                    frame_seq=frame.frame_seq,
                    action_id=action_id,
                    action=res.action,
                    latency_ms=res.latency_ms,
                    model=res.model,
                    raw_text=res.raw_text,
                )
                _remember_proposal_frame(session, action_id, frame)
                _remember_speculative_proposal_utt(session, action_id, utterance_id)
                payload = proposal.to_wire()
                payload["speculative"] = True
                payload["partial_seq"] = client_seq
                payload["utterance_id"] = utterance_id
            with contextlib.suppress(WebSocketDisconnect, RuntimeError):
                await ws.send_json(payload)
    finally:
        if session.active_partial_task is current_task:
            session.active_partial_task = None


def _start_partial_plan_task(
    ws: WebSocket,
    session: SessionState,
    state: GatewayAppState,
    *,
    client_seq: int,
    utterance_id: str,
    partial_text: str,
) -> None:
    frame = session.latest_frame
    if frame is None:
        return
    session.partial_plan_seq += 1
    partial_seq = session.partial_plan_seq
    ctx = TurnContext(
        session_id=session.session_id,
        revision=session.revision,
        step=session.step + 1,
        goal=partial_text,
        frame=frame,
        history=tuple(session.partial_utterance_history[-4:]),
        utterance_id=utterance_id,
        platform_os=session.platform_os,
        steering_text="",
        passive_frame=False,
        last_pointer_coord=session.last_pointer_coord,
        suppress_unchanged_warning=True,
        streaming_partial=True,
    )
    session.active_partial_task = asyncio.create_task(
        _run_partial_plan_task(
            ws,
            session,
            state,
            partial_seq=partial_seq,
            client_seq=client_seq,
            utterance_id=utterance_id,
            ctx=ctx,
        )
    )


def _parse_frame_trigger(raw: Any) -> str:
    if raw is None or raw == "":
        return "active"
    if not isinstance(raw, str):
        raise ProtocolError(f"Wire field 'trigger' must be a string, got {raw!r}")
    cleaned = raw.strip().lower()
    if cleaned not in _VALID_FRAME_TRIGGERS:
        raise ProtocolError(
            f"Wire field 'trigger' must be one of 'active', 'passive', 'stream', got {raw!r}"
        )
    return cleaned


async def _reject_if_stale(
    ws: WebSocket,
    session: SessionState,
    msg: dict[str, Any],
    *,
    ignored_type: str,
) -> bool:
    """Validate optional `revision` against `session.revision`; emit `*.ignored` when stale."""
    req_rev = _opt_strict_int(msg, "revision", session.revision)
    if req_rev != session.revision:
        await _send_ws_json(
            ws,
            session,
            {
                "type": ignored_type,
                "reason": "stale_revision",
                "revision": req_rev,
                "current_revision": session.revision,
            },
        )
        return True
    return False


async def _handle_frame_push(
    ws: WebSocket, session: SessionState, state: GatewayAppState, msg: dict[str, Any]
) -> None:
    raw_b64 = msg.get("image_b64", "")
    if not isinstance(raw_b64, str) or not raw_b64:
        await _send_ws_json(
            ws, session, {"type": "error", "detail": "frame.push missing image_b64"}
        )
        return
    frame_seq = _opt_strict_int(msg, "frame_seq", 0, min_value=0)
    captured_ms = _opt_strict_int(msg, "captured_ms", now_ms(), min_value=0)
    width = _opt_strict_int(msg, "width", 1280, min_value=1)
    height = _opt_strict_int(msg, "height", 720, min_value=1)
    trigger = _parse_frame_trigger(msg.get("trigger"))
    ax_tree = parse_wire_ax_tree(msg.get("ax_tree"), max_chars=state.settings.ax_tree.max_chars)
    if not state.settings.ax_tree.gateway_accept:
        ax_tree = ""
    try:
        jpeg_bytes = base64.b64decode(raw_b64, validate=True)
    except Exception as exc:
        await _send_ws_json(
            ws, session, {"type": "error", "detail": f"Invalid base64 frame: {exc}"}
        )
        return
    digest = str(msg.get("digest") or "")
    if await _reject_if_stale(ws, session, msg, ignored_type="turn.ignored"):
        return
    if trigger == "stream":
        now_mono = time.monotonic()
        min_interval_s = 1.0 / max(0.5, float(state.settings.gateway.max_fps))
        if (
            session.last_stream_frame_mono > 0.0
            and (now_mono - session.last_stream_frame_mono) < min_interval_s
        ):
            await _send_ws_json(
                ws,
                session,
                {
                    "type": "frame.ack",
                    "frame_seq": frame_seq,
                    "digest": digest,
                    "trigger": "stream",
                    "dropped": True,
                },
            )
            return
        session.last_stream_frame_mono = now_mono
        _record_platform_os(session, msg)
        frame = FrameRecord(
            frame_seq=frame_seq,
            captured_ms=captured_ms,
            width=width,
            height=height,
            jpeg_bytes=jpeg_bytes,
            digest=digest,
            window_title=str(msg.get("window_title") or ""),
        )
        session.latest_stream_frame = frame
        if frame.jpeg_bytes:
            session.frame_rx_seq += 1
            session.latest_stream_frame_rx_seq = session.frame_rx_seq
        _reconcile_action_effect(session, frame, is_stream=True)
        push_fn = getattr(state.planner, "push_video_frame", None)
        if callable(push_fn):
            try:
                await push_fn(session.session_id, frame)
            except Exception as exc:
                _LOGGER.warning(
                    "push_video_frame failed session=%s frame_seq=%d err=%s",
                    session.session_id,
                    frame.frame_seq,
                    type(exc).__name__,
                )
        if frame.jpeg_bytes:
            session.first_frame_event.set()
        await _send_ws_json(
            ws,
            session,
            {
                "type": "frame.ack",
                "frame_seq": frame.frame_seq,
                "digest": frame.digest,
                "trigger": "stream",
            },
        )
        return
    if trigger == "active" and (session.active_plan_is_passive or session.dirty_passive_frame):
        await _cancel_active_plan(session, state.planner)
    _record_platform_os(session, msg)
    session.latest_frame = FrameRecord(
        frame_seq=frame_seq,
        captured_ms=captured_ms,
        width=width,
        height=height,
        jpeg_bytes=jpeg_bytes,
        digest=digest,
        window_title=str(msg.get("window_title") or ""),
        ax_tree=ax_tree,
    )
    _reconcile_action_effect(session, session.latest_frame, is_stream=False)
    if session.latest_frame.jpeg_bytes:
        session.frame_rx_seq += 1
        session.latest_frame_rx_seq = session.frame_rx_seq
        session.first_frame_event.set()
    await _send_ws_json(
        ws,
        session,
        {
            "type": "frame.ack",
            "frame_seq": session.latest_frame.frame_seq,
            "digest": session.latest_frame.digest,
        },
    )
    if (
        trigger == "passive"
        and session.streaming_enabled
        and session.goal
        and not session.barge_in_paused
    ):
        if session.active_plan_task is not None and not session.active_plan_task.done():
            session.dirty_passive_frame = True
        else:
            session.dirty_passive_frame = False
            _start_plan_task(ws, session, state, passive_frame=True)


async def _handle_goal_set(
    ws: WebSocket, session: SessionState, state: GatewayAppState, msg: dict[str, Any]
) -> None:
    req_rev = _opt_strict_int(msg, "revision", session.revision + 1)
    if req_rev <= session.revision:
        await _send_ws_json(
            ws,
            session,
            {
                "type": "error",
                "detail": "revision must strictly increase",
                "current_revision": session.revision,
            },
        )
        return
    goal_text = str(msg.get("goal") or "").strip()
    stream_frames = msg.get("stream_frames") is True
    streaming_start = msg.get("streaming_start") is True
    await _cancel_active_plan(session, state.planner)
    await _cancel_active_partial(session)
    _reset_session(
        session,
        revision=req_rev,
        goal=goal_text,
        planner=state.planner,
    )
    session.streaming_enabled = stream_frames
    if streaming_start and not goal_text:
        session.streaming_init = True
        session.barge_in_paused = True
    _record_platform_os(session, msg)
    ack_payload: dict[str, Any] = {
        "type": "goal.ack",
        "session_id": session.session_id,
        "revision": session.revision,
        "goal": session.goal,
    }
    await _send_ws_json(ws, session, ack_payload)


async def _handle_goal_cancel(
    ws: WebSocket, session: SessionState, state: GatewayAppState, msg: dict[str, Any]
) -> None:
    req_rev = _opt_strict_int(msg, "revision", session.revision + 1)
    if req_rev < session.revision:
        await _send_ws_json(
            ws,
            session,
            {
                "type": "error",
                "detail": "cancel revision cannot move backward",
                "current_revision": session.revision,
            },
        )
        return
    await _cancel_active_plan(session, state.planner)
    await _cancel_active_partial(session)
    next_rev = max(req_rev, session.revision + 1)
    _reset_session(session, revision=next_rev, goal="", planner=state.planner)
    await _send_ws_json(
        ws,
        session,
        {
            "type": "goal.cancelled",
            "session_id": session.session_id,
            "revision": session.revision,
        },
    )


async def _handle_goal_barge_in(
    ws: WebSocket, session: SessionState, state: GatewayAppState, msg: dict[str, Any]
) -> None:
    if await _reject_if_stale(ws, session, msg, ignored_type="barge_in.ignored"):
        return
    session.barge_in_paused = True
    await _cancel_active_plan(session, state.planner)
    await _cancel_active_partial(session)
    await _send_ws_json(
        ws,
        session,
        {
            "type": "goal.barge_in.ack",
            "session_id": session.session_id,
            "revision": session.revision,
        },
    )


async def _handle_goal_resume(ws: WebSocket, session: SessionState, msg: dict[str, Any]) -> None:
    if await _reject_if_stale(ws, session, msg, ignored_type="resume.ignored"):
        return
    await _cancel_active_partial(session)
    _clear_partial_utterance_state(session)
    session.barge_in_paused = False
    await _send_ws_json(
        ws,
        session,
        {
            "type": "goal.resumed",
            "session_id": session.session_id,
            "revision": session.revision,
        },
    )


async def _handle_goal_partial_steer(
    ws: WebSocket, session: SessionState, state: GatewayAppState, msg: dict[str, Any]
) -> None:
    if await _reject_if_stale(ws, session, msg, ignored_type="partial.ignored"):
        return
    if not session.goal and not session.streaming_init:
        await _send_ws_json(ws, session, {"type": "error", "detail": "No active goal set"})
        return
    seq = parse_strict_int(msg.get("seq"), "seq")
    if seq < 1:
        raise ProtocolError(f"Wire field 'seq' must be >= 1, got {seq}")
    raw_uid = msg.get("utterance_id")
    if not isinstance(raw_uid, str) or not raw_uid.strip():
        raise ProtocolError("Wire field 'utterance_id' must be a non-empty string")
    utterance_id = raw_uid.strip()
    if len(utterance_id) > 130:
        raise ProtocolError("Wire field 'utterance_id' exceeds maximum length (130)")
    raw_text = msg.get("text")
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ProtocolError("Wire field 'text' must be a non-empty string")
    partial_text = raw_text.strip()
    if len(partial_text) > _MAX_SESSION_GOAL_CHARS:
        raise ProtocolError(f"Wire field 'text' exceeds maximum length ({_MAX_SESSION_GOAL_CHARS})")
    if "\x00" in partial_text:
        raise ProtocolError("Wire field 'text' must not contain NUL bytes")
    if session.latest_frame is None:
        await _send_ws_json(ws, session, {"type": "error", "detail": "No frame received yet"})
        return
    if "frame_seq" in msg:
        req_seq = _opt_strict_int(msg, "frame_seq", session.latest_frame.frame_seq, min_value=0)
        if req_seq != session.latest_frame.frame_seq:
            await _send_ws_json(
                ws,
                session,
                {
                    "type": "error",
                    "detail": f"frame_seq mismatch ({req_seq} != {session.latest_frame.frame_seq})",
                },
            )
            return
    _record_platform_os(session, msg)
    if utterance_id != session.partial_utterance_id:
        session.partial_utterance_id = utterance_id
        session.partial_utterance_history.clear()
    await _cancel_active_partial(session)
    _start_partial_plan_task(
        ws,
        session,
        state,
        client_seq=seq,
        utterance_id=utterance_id,
        partial_text=partial_text,
    )


async def _handle_goal_steer(
    ws: WebSocket, session: SessionState, state: GatewayAppState, msg: dict[str, Any]
) -> None:
    if await _reject_if_stale(ws, session, msg, ignored_type="steer.ignored"):
        return
    if not session.goal and not session.streaming_init:
        await _send_ws_json(ws, session, {"type": "error", "detail": "No active goal set"})
        return
    steer_text = str(msg.get("text") or "").strip()
    if not steer_text:
        await _send_ws_json(
            ws, session, {"type": "error", "detail": "Steering text must be non-empty"}
        )
        return
    await _cancel_active_plan(session, state.planner)
    await _cancel_active_partial(session)
    _clear_partial_utterance_state(session)
    _record_platform_os(session, msg)
    session.barge_in_paused = False
    session.steer_history_floor = len(session.history)
    session.pending_effect_check = None
    session.last_unchanged_effect = None
    if session.streaming_init and not session.goal:
        session.goal = steer_text[-_MAX_SESSION_GOAL_CHARS:]
        session.streaming_init = False
        session.pending_steering = ""
    else:
        session.goal = _merge_steered_goal(session.goal, steer_text)
        session.pending_steering = (
            f"{session.pending_steering}\n{steer_text}" if session.pending_steering else steer_text
        )
    await _send_ws_json(
        ws,
        session,
        {
            "type": "goal.steered",
            "session_id": session.session_id,
            "revision": session.revision,
            "text": steer_text,
        },
    )
    if msg.get("auto_plan") is True and session.latest_frame is not None:
        steering_payload = session.pending_steering
        session.pending_steering = ""
        _start_plan_task(
            ws,
            session,
            state,
            passive_frame=False,
            steering_text=steering_payload,
        )


_POINTER_COORD_TARGET_KINDS: frozenset[str] = frozenset(
    {"move", "click", "double_click", "right_click"}
)


def _parse_receipt_coord(rx: Any, ry: Any) -> NormCoord | None:
    if (
        isinstance(rx, bool)
        or isinstance(ry, bool)
        or not isinstance(rx, int)
        or not isinstance(ry, int)
    ):
        return None
    try:
        return NormCoord(rx, ry)
    except ProtocolError:
        return None


def _update_session_pointer_coord(
    session: SessionState, act_summary: dict[str, Any] | None
) -> None:
    """Update or clear `session.last_pointer_coord` from a succeeded receipt action summary."""
    if act_summary is None:
        return
    kind = str(act_summary.get("kind") or "").strip().lower()
    if kind in _POINTER_COORD_TARGET_KINDS:
        coord = _parse_receipt_coord(act_summary.get("x"), act_summary.get("y"))
        if coord is not None:
            session.last_pointer_coord = coord
    elif kind == "drag":
        coord = _parse_receipt_coord(act_summary.get("end_x"), act_summary.get("end_y"))
        if coord is not None:
            session.last_pointer_coord = coord
    elif kind == "scroll":
        session.last_pointer_coord = _parse_receipt_coord(
            act_summary.get("x"), act_summary.get("y")
        )
    elif kind == "open_app":
        session.last_pointer_coord = None


def _reconcile_action_effect(session: SessionState, frame: FrameRecord, *, is_stream: bool) -> None:
    """Annotate a prior mutating receipt when the next frame shows zero screen/window change."""
    if session.pending_effect_check is not None:
        idx, before_digest, before_window = session.pending_effect_check
        if (
            not before_digest
            or not frame.digest
            or frame.digest != before_digest
            or frame.window_title != before_window
        ):
            session.pending_effect_check = None
        elif not is_stream:
            session.pending_effect_check = None
            if 0 <= idx < len(session.history):
                session.history[idx] = {**session.history[idx], "screen_changed": False}
                session.last_unchanged_effect = (idx, before_digest, before_window)
    if session.last_unchanged_effect is not None:
        idx, before_digest, before_window = session.last_unchanged_effect
        if (
            frame.digest
            and before_digest
            and (frame.digest != before_digest or frame.window_title != before_window)
        ):
            session.last_unchanged_effect = None
            if 0 <= idx < len(session.history) and "screen_changed" in session.history[idx]:
                session.history[idx] = {
                    k: v for k, v in session.history[idx].items() if k != "screen_changed"
                }


def _record_action_receipt(session: SessionState, msg: dict[str, Any]) -> None:
    ok_val = bool(msg.get("ok"))
    blocked_val = bool(msg.get("blocked", False))
    denied_val = bool(msg.get("denied", False))
    raw_act = msg.get("action")
    act_summary = _sanitize_action_summary(raw_act) if isinstance(raw_act, dict) else None
    act_kind = str(act_summary.get("kind") or "") if act_summary is not None else ""
    entry: dict[str, Any] = {
        "action_id": str(msg.get("action_id") or "")[:64],
        "ok": ok_val,
        "detail": _sanitize_receipt_detail(
            msg.get("detail"), ok=ok_val, blocked=blocked_val, action_kind=act_kind
        ),
        "blocked": blocked_val,
    }
    if act_summary is not None:
        entry["action"] = act_summary
    session.history.append(entry)
    aid = entry["action_id"]
    spec_utt = session.speculative_proposal_utts.pop(aid, None) if aid else None
    if spec_utt is None and msg.get("speculative") is True:
        raw_utt = msg.get("utterance_id")
        if isinstance(raw_utt, str) and raw_utt.strip():
            spec_utt = raw_utt.strip()[:64]
    if spec_utt and spec_utt == session.partial_utterance_id:
        session.partial_utterance_history.append(entry)
        if len(session.partial_utterance_history) > 8:
            del session.partial_utterance_history[:-8]
    bound_ref = session.proposal_frames.pop(aid, None) if aid else None
    is_mutating = bool(act_kind and act_kind not in _NON_MUTATING_RECEIPT_KINDS)
    if msg.get("ok") is True and not blocked_val and not denied_val:
        _update_session_pointer_coord(session, act_summary)
        if is_mutating:
            session.last_unchanged_effect = None
            if bound_ref is not None:
                before_digest, before_window = bound_ref
                session.pending_effect_check = (
                    (len(session.history) - 1, before_digest, before_window)
                    if before_digest
                    else None
                )
            else:
                ref = session.latest_frame
                session.pending_effect_check = (
                    (len(session.history) - 1, ref.digest, ref.window_title)
                    if ref is not None and ref.digest
                    else None
                )
        else:
            session.pending_effect_check = None
    elif is_mutating:
        session.pending_effect_check = None
        session.last_unchanged_effect = None


async def _handle_turn_request(
    ws: WebSocket, session: SessionState, state: GatewayAppState, msg: dict[str, Any]
) -> None:
    if await _reject_if_stale(ws, session, msg, ignored_type="turn.ignored"):
        return
    if not session.goal:
        await _send_ws_json(ws, session, {"type": "error", "detail": "No active goal set"})
        return
    if session.latest_frame is None:
        await _send_ws_json(ws, session, {"type": "error", "detail": "No frame received yet"})
        return
    if "frame_seq" in msg:
        req_seq = _opt_strict_int(msg, "frame_seq", session.latest_frame.frame_seq, min_value=0)
        if req_seq != session.latest_frame.frame_seq:
            await _send_ws_json(
                ws,
                session,
                {
                    "type": "error",
                    "detail": f"frame_seq mismatch ({req_seq} != {session.latest_frame.frame_seq})",
                },
            )
            return
    audio_pcm16: bytes | None = None
    raw_audio = msg.get("audio_b64")
    if isinstance(raw_audio, str) and raw_audio:
        try:
            audio_pcm16 = base64.b64decode(raw_audio, validate=True)
        except Exception as exc:
            await _send_ws_json(
                ws, session, {"type": "error", "detail": f"Invalid base64 audio: {exc}"}
            )
            return
    await _cancel_active_plan(session, state.planner)
    await _cancel_active_partial(session)
    session.barge_in_paused = False
    _record_platform_os(session, msg)
    steering_text = session.pending_steering
    session.pending_steering = ""
    _start_plan_task(
        ws,
        session,
        state,
        passive_frame=False,
        steering_text=steering_text,
        extra_instructions=str(msg.get("extra_instructions") or ""),
        utterance_id=str(msg.get("utterance_id") or ""),
        audio_pcm16=audio_pcm16,
    )


def _parse_utterance_id(raw: Any, fallback: str = "") -> str:
    if raw is None:
        return fallback
    if isinstance(raw, str):
        return raw.strip()[:64] or fallback
    if isinstance(raw, int) and not isinstance(raw, bool):
        return str(raw)
    raise ProtocolError(f"Wire field 'utterance_id' must be a string, got {raw!r}")


def _unpack_audio_turn_output(raw: Any) -> tuple[str, PlannerResult | None]:
    if isinstance(raw, tuple) and len(raw) == 2:
        raw_transcript, raw_res = raw
        transcript = str(raw_transcript or "").strip()
        res = raw_res if isinstance(raw_res, PlannerResult) else None
        return transcript, res
    if isinstance(raw, PlannerResult):
        return "", raw
    if isinstance(raw, str):
        return raw.strip(), None
    if raw is None:
        return "", None
    raw_transcript = getattr(raw, "transcript", "")
    raw_res = getattr(raw, "result", getattr(raw, "planner_result", None))
    transcript = str(raw_transcript or "").strip()
    res = raw_res if isinstance(raw_res, PlannerResult) else None
    return transcript, res


def _build_native_transcript_final(
    *,
    text: str,
    suppressed: bool,
    is_stop: bool,
    utterance_id: str,
    revision: int,
    applied_steer: bool,
    error: str = "",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "type": "transcript.final",
        "text": text,
        "suppressed": suppressed,
        "is_stop": is_stop,
        "utterance_id": utterance_id,
        "revision": revision,
        "native_audio": True,
        "applied_steer": applied_steer,
    }
    if error:
        payload["error"] = error
    return payload


def _select_valid_video_frame(session: SessionState) -> FrameRecord | None:
    active = (
        session.latest_frame
        if (session.latest_frame is not None and session.latest_frame.jpeg_bytes)
        else None
    )
    stream = (
        session.latest_stream_frame
        if (session.latest_stream_frame is not None and session.latest_stream_frame.jpeg_bytes)
        else None
    )
    if active is None:
        return stream
    if stream is None:
        return active
    if session.latest_stream_frame_rx_seq > session.latest_frame_rx_seq:
        return stream
    return active


async def _reject_audio_chunk(ws: WebSocket, session: SessionState, detail: str) -> None:
    session.audio_chunk_errors += 1
    await _send_ws_json(ws, session, {"type": "error", "detail": detail})


async def _handle_audio_chunk(
    ws: WebSocket, session: SessionState, state: GatewayAppState, msg: dict[str, Any]
) -> None:
    if await _reject_if_stale(ws, session, msg, ignored_type="audio.ignored"):
        return
    try:
        sample_rate = _opt_strict_int(
            msg,
            "sample_rate",
            session.audio_sample_rate or 16000,
            min_value=_MIN_AUDIO_SAMPLE_RATE,
        )
        if sample_rate > _MAX_AUDIO_SAMPLE_RATE:
            raise ProtocolError(
                f"Wire field 'sample_rate' must be <= {_MAX_AUDIO_SAMPLE_RATE}, got {sample_rate}"
            )
        utterance_id = _parse_utterance_id(
            msg.get("utterance_id"), fallback=session.audio_utterance_id
        )
    except ProtocolError:
        session.audio_chunk_errors += 1
        raise
    if (
        len(session.audio_buffer) == 0
        and utterance_id
        and utterance_id != session.audio_utterance_id
    ):
        session.audio_chunk_errors = 0
        session.audio_utterance_id = utterance_id
    raw_b64 = msg.get("pcm16_b64")
    if not isinstance(raw_b64, str) or not raw_b64:
        await _reject_audio_chunk(ws, session, "audio.chunk missing pcm16_b64")
        return
    if len(raw_b64) > (_MAX_NATIVE_AUDIO_BYTES * 4 // 3) + 16:
        await _reject_audio_chunk(ws, session, "audio.chunk exceeds maximum utterance buffer limit")
        return
    try:
        pcm_bytes = base64.b64decode(raw_b64, validate=True)
    except Exception as exc:
        await _reject_audio_chunk(ws, session, f"Invalid base64 audio chunk: {exc}")
        return
    if not pcm_bytes or len(pcm_bytes) % 2 != 0:
        await _reject_audio_chunk(
            ws, session, "audio.chunk pcm16 payload must be non-empty and 2-byte aligned"
        )
        return
    is_switched_utterance = (
        bool(utterance_id)
        and bool(session.audio_utterance_id)
        and utterance_id != session.audio_utterance_id
    )
    is_new_utterance = len(session.audio_buffer) == 0 or is_switched_utterance
    existing_len = 0 if is_new_utterance else len(session.audio_buffer)
    if existing_len + len(pcm_bytes) > _MAX_NATIVE_AUDIO_BYTES:
        await _reject_audio_chunk(ws, session, "audio.chunk exceeds maximum utterance buffer limit")
        return
    if is_new_utterance:
        session.audio_buffer.clear()
        if is_switched_utterance:
            session.audio_chunk_errors = 0
        if (
            session.active_plan_task is not None and not session.active_plan_task.done()
        ) or session.dirty_passive_frame:
            session.barge_in_paused = True
            await _cancel_active_plan(session, state.planner)
    session.audio_sample_rate = sample_rate
    session.audio_utterance_id = utterance_id
    session.audio_buffer.extend(pcm_bytes)


def _apply_native_transcript(
    session: SessionState,
    transcript: str,
    *,
    utterance_id: str,
    revision: int,
    auto_steer: bool,
    prompt_hints: tuple[str, ...] = (),
) -> tuple[dict[str, Any], bool]:
    """Classify a native audio transcript, update session state, and return `(wire, is_stop)`."""
    if is_stop_phrase(transcript):
        session.barge_in_paused = True
        session.dirty_passive_frame = False
        session.plan_seq += 1
        return (
            _build_native_transcript_final(
                text=transcript,
                suppressed=False,
                is_stop=True,
                utterance_id=utterance_id,
                revision=revision,
                applied_steer=False,
            ),
            True,
        )
    if is_asr_hallucination(transcript, prompt_hints=prompt_hints):
        session.barge_in_paused = False
        return (
            _build_native_transcript_final(
                text="",
                utterance_id=utterance_id,
                is_stop=False,
                suppressed=True,
                applied_steer=False,
                revision=revision,
            ),
            False,
        )
    if should_suppress_transcript(transcript, active=bool(session.goal), prompt_hints=prompt_hints):
        session.barge_in_paused = False
        return (
            _build_native_transcript_final(
                text="",
                suppressed=True,
                is_stop=False,
                utterance_id=utterance_id,
                revision=revision,
                applied_steer=False,
            ),
            False,
        )
    if not auto_steer:
        return (
            _build_native_transcript_final(
                text=transcript,
                suppressed=False,
                is_stop=False,
                utterance_id=utterance_id,
                revision=revision,
                applied_steer=False,
            ),
            False,
        )
    had_goal = bool(session.goal)
    session.goal = _merge_steered_goal(session.goal, transcript)
    session.pending_steering = (
        f"{session.pending_steering}\n{transcript}" if session.pending_steering else transcript
    )
    session.barge_in_paused = False
    session.steer_history_floor = len(session.history)
    session.pending_effect_check = None
    session.last_unchanged_effect = None
    _LOGGER.info(
        "native_audio_steer session=%s revision=%d steer_len=%d had_goal=%s",
        session.session_id,
        revision,
        len(transcript),
        had_goal,
    )
    return (
        _build_native_transcript_final(
            text=transcript,
            suppressed=False,
            is_stop=False,
            utterance_id=utterance_id,
            revision=revision,
            applied_steer=True,
        ),
        False,
    )


async def _wait_for_first_video_frame(
    session: SessionState, *, plan_seq: int, revision: int
) -> FrameRecord | None:
    """Wait briefly (off the WS reader loop) for the first valid video frame to arrive."""
    deadline = asyncio.get_running_loop().time() + max(0.0, _AUDIO_FIRST_FRAME_WAIT_S)
    while True:
        if session.plan_seq != plan_seq or session.revision != revision:
            return None
        frame = _select_valid_video_frame(session)
        if frame is not None:
            return frame
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0.0:
            return None
        if session.first_frame_event.is_set():
            session.first_frame_event.clear()
        try:
            await asyncio.wait_for(session.first_frame_event.wait(), timeout=remaining)
        except asyncio.TimeoutError:
            return (
                _select_valid_video_frame(session)
                if session.plan_seq == plan_seq and session.revision == revision
                else None
            )


async def _run_audio_commit_task(
    ws: WebSocket,
    session: SessionState,
    state: GatewayAppState,
    *,
    stream_fn: Any,
    plan_seq: int,
    revision: int,
    frame: FrameRecord | None,
    pcm16: bytes,
    sample_rate_hz: int,
    utterance_id: str,
    auto_steer: bool,
    auto_plan: bool,
) -> None:
    current_task = asyncio.current_task()
    req_rev = revision
    try:
        if frame is None:
            frame = await _wait_for_first_video_frame(session, plan_seq=plan_seq, revision=req_rev)
            if session.plan_seq != plan_seq or session.revision != req_rev:
                return
            if frame is None:
                async with session.ws_send_lock:
                    if session.plan_seq != plan_seq or session.revision != req_rev:
                        return
                    with contextlib.suppress(WebSocketDisconnect, RuntimeError):
                        await ws.send_json(
                            _build_native_transcript_final(
                                text="",
                                suppressed=False,
                                is_stop=False,
                                utterance_id=utterance_id,
                                revision=req_rev,
                                applied_steer=False,
                                error="no_valid_video_frame",
                            )
                        )
                return

        ctx = TurnContext(
            session_id=session.session_id,
            revision=req_rev,
            step=session.step,
            goal=session.goal,
            frame=frame,
            history=tuple(session.history[-8:]),
            utterance_id=utterance_id,
            audio_pcm16=pcm16,
            platform_os=session.platform_os,
            steering_text=session.pending_steering,
            passive_frame=False,
            last_pointer_coord=session.last_pointer_coord,
            suppress_unchanged_warning=_should_suppress_unchanged_warning(session),
        )
        try:
            raw_out = await stream_fn(ctx, pcm16=pcm16, sample_rate_hz=sample_rate_hz)
        except Exception as exc:
            async with session.ws_send_lock:
                if session.plan_seq != plan_seq or session.revision != req_rev:
                    return
                with contextlib.suppress(WebSocketDisconnect, RuntimeError):
                    await ws.send_json(
                        _build_native_transcript_final(
                            text="",
                            suppressed=False,
                            is_stop=False,
                            utterance_id=utterance_id,
                            revision=req_rev,
                            applied_steer=False,
                            error=f"native_audio_error:{type(exc).__name__}",
                        )
                    )
            return

        transcript, result = _unpack_audio_turn_output(raw_out)
        is_stop = False
        async with session.ws_send_lock:
            if session.plan_seq != plan_seq or session.revision != req_rev:
                return
            payload, is_stop = _apply_native_transcript(
                session,
                transcript,
                utterance_id=utterance_id,
                revision=req_rev,
                auto_steer=auto_steer,
                prompt_hints=state.settings.audio.asr_suppress_prompts,
            )
            will_auto_plan = bool(
                payload["applied_steer"]
                and auto_plan
                and result is not None
                and result.action.kind is not ActionKind.NOOP
            )
            if payload["applied_steer"] and not will_auto_plan:
                close_fn = getattr(state.planner, "on_session_close", None)
                if callable(close_fn):
                    with contextlib.suppress(Exception):
                        close_fn(session.session_id)
            sent_ok = True
            try:
                await ws.send_json(payload)
            except (WebSocketDisconnect, RuntimeError):
                sent_ok = False
            if sent_ok and will_auto_plan and result is not None:
                session.pending_steering = ""
                session.step += 1
                proposal = ActionProposal(
                    session_id=session.session_id,
                    revision=req_rev,
                    frame_seq=ctx.frame.frame_seq,
                    action_id=f"act-{secrets.token_hex(6)}",
                    action=result.action,
                    latency_ms=result.latency_ms,
                    model=result.model,
                    raw_text=result.raw_text,
                )
                _remember_proposal_frame(session, proposal.action_id, ctx.frame)
                with contextlib.suppress(WebSocketDisconnect, RuntimeError):
                    await ws.send_json(proposal.to_wire())
        if is_stop:
            with contextlib.suppress(Exception):
                await state.planner.cancel_inflight(session.session_id)
    finally:
        if session.active_plan_task is current_task:
            session.active_plan_task = None
            session.active_plan_is_passive = False


async def _handle_audio_commit(
    ws: WebSocket, session: SessionState, state: GatewayAppState, msg: dict[str, Any]
) -> None:
    if await _reject_if_stale(ws, session, msg, ignored_type="audio.ignored"):
        return
    _record_platform_os(session, msg)
    utterance_id = _parse_utterance_id(msg.get("utterance_id"), fallback=session.audio_utterance_id)
    auto_steer = True if msg.get("auto_steer") is None else bool(msg.get("auto_steer"))
    auto_plan = bool(msg.get("auto_plan", False))
    raw_pcm = bytes(session.audio_buffer)
    sample_rate = session.audio_sample_rate or 16000
    chunk_errors = session.audio_chunk_errors
    session.audio_buffer.clear()
    session.audio_utterance_id = ""
    session.audio_chunk_errors = 0
    if chunk_errors > 0:
        await _send_ws_json(
            ws,
            session,
            _build_native_transcript_final(
                text="",
                suppressed=False,
                is_stop=False,
                utterance_id=utterance_id,
                revision=session.revision,
                applied_steer=False,
                error="audio_chunk_rejected",
            ),
        )
        return
    stream_fn = getattr(state.planner, "stream_audio_turn", None)
    if not raw_pcm or not _supports_native_audio_stream(state.planner) or not callable(stream_fn):
        session.barge_in_paused = False
        await _send_ws_json(
            ws,
            session,
            _build_native_transcript_final(
                text="",
                suppressed=True,
                is_stop=False,
                utterance_id=utterance_id,
                revision=session.revision,
                applied_steer=False,
            ),
        )
        return
    await _cancel_active_plan(session, state.planner)
    await _cancel_active_partial(session)
    frame = _select_valid_video_frame(session)
    session.plan_seq += 1
    plan_seq = session.plan_seq
    session.active_plan_is_passive = False
    session.active_plan_task = asyncio.create_task(
        _run_audio_commit_task(
            ws,
            session,
            state,
            stream_fn=stream_fn,
            plan_seq=plan_seq,
            revision=session.revision,
            frame=frame,
            pcm16=raw_pcm,
            sample_rate_hz=sample_rate,
            utterance_id=utterance_id,
            auto_steer=auto_steer,
            auto_plan=auto_plan,
        )
    )


async def _handle_session_message(
    ws: WebSocket, session: SessionState, state: GatewayAppState, msg: dict[str, Any]
) -> None:
    mtype = msg.get("type")
    if not isinstance(mtype, str) or not mtype:
        await _send_ws_json(
            ws, session, {"type": "error", "detail": "Missing or non-string message type"}
        )
        return
    if mtype == "ping":
        await _send_ws_json(ws, session, {"type": "pong", "ts_ms": now_ms()})
    elif mtype == "frame.push":
        await _handle_frame_push(ws, session, state, msg)
    elif mtype == "goal.set":
        await _handle_goal_set(ws, session, state, msg)
    elif mtype == "goal.cancel":
        await _handle_goal_cancel(ws, session, state, msg)
    elif mtype == "goal.barge_in":
        await _handle_goal_barge_in(ws, session, state, msg)
    elif mtype == "goal.resume":
        await _handle_goal_resume(ws, session, msg)
    elif mtype == "goal.partial_steer":
        await _handle_goal_partial_steer(ws, session, state, msg)
    elif mtype == "goal.steer":
        await _handle_goal_steer(ws, session, state, msg)
    elif mtype == "action.receipt":
        _record_action_receipt(session, msg)
    elif mtype == "turn.request":
        await _handle_turn_request(ws, session, state, msg)
    elif mtype == "audio.chunk":
        await _handle_audio_chunk(ws, session, state, msg)
    elif mtype == "audio.commit":
        await _handle_audio_commit(ws, session, state, msg)
    else:
        await _send_ws_json(
            ws, session, {"type": "error", "detail": f"Unknown message type: {mtype!r}"}
        )


def _build_welcome_payload(session: SessionState, state: GatewayAppState) -> dict[str, Any]:
    cfg = state.settings
    native_audio = _supports_native_audio_stream(state.planner)
    external_asr = state.asr is not None
    payload: dict[str, Any] = {
        "type": "welcome",
        "v": PROTOCOL_VERSION,
        "session_id": session.session_id,
        "model": state.planner.model_name,
        "limits": {
            "max_fps": cfg.gateway.max_fps,
            "max_frame_width": cfg.gateway.max_frame_width,
        },
        "live_steering": True,
        "act_while_speaking": True,
        "duplex_streaming": bool(state.planner.supports_persistent_stream()),
        "asr_configured": bool(external_asr or native_audio),
        "external_asr_configured": external_asr,
        "action_format": _action_format(cfg),
        "native_audio_stream": native_audio,
        "video_stream_fps": _video_stream_fps(state),
    }
    return payload


async def _run_ws_session(ws: WebSocket, state: GatewayAppState) -> None:
    """Non-blocking session WebSocket state machine (`mysky.v1`)."""
    if not _check_bearer(state.settings.gateway.auth_token, ws.headers.get("authorization")):
        await ws.close(code=4401)
        return

    await ws.accept()
    session = SessionState(session_id=f"sess-{secrets.token_hex(6)}")
    await _send_ws_json(ws, session, _build_welcome_payload(session, state))

    try:
        while True:
            pkt = await ws.receive()
            if pkt.get("type") == "websocket.disconnect":
                break
            raw_text = pkt.get("text")
            if raw_text is None:
                await _send_ws_json(
                    ws,
                    session,
                    {"type": "error", "detail": "Binary frames are not supported on /ws/session"},
                )
                continue
            try:
                msg = json.loads(raw_text)
            except ValueError as exc:
                await _send_ws_json(
                    ws, session, {"type": "error", "detail": f"Invalid JSON payload: {exc}"}
                )
                continue
            if not isinstance(msg, dict):
                await _send_ws_json(
                    ws, session, {"type": "error", "detail": "Wire message must be a JSON object"}
                )
                continue
            try:
                await _handle_session_message(ws, session, state, msg)
            except ProtocolError as exc:
                await _send_ws_json(ws, session, {"type": "error", "detail": str(exc)})
    except WebSocketDisconnect:
        return
    finally:
        try:
            await _cancel_active_partial(session)
            await _cancel_active_plan(session, state.planner)
        finally:
            state.planner.on_session_close(session.session_id)


async def _handle_audio_control(
    gate: AudioGatePipeline,
    runner: AudioStreamSession,
    ctrl: dict[str, Any],
) -> None:
    ctype = ctrl.get("type")
    if ctype == "state":
        gate.active = bool(ctrl.get("active", False))
        if "tts_active" in ctrl:
            gate.tts_active = bool(ctrl.get("tts_active"))
        elif not gate.active:
            gate.tts_active = False
        raw_partial = ctrl.get("partial_interval_ms")
        if isinstance(raw_partial, int) and not isinstance(raw_partial, bool):
            gate.partial_interval_ms = (
                0 if raw_partial <= 0 else max(MIN_PARTIAL_INTERVAL_MS, raw_partial)
            )
    elif ctype == "flush":
        for ev in gate.flush():
            await runner.emit(ev, active=gate.active)
        if ctrl.get("ack") is True:
            await runner.emit_flushed()
    elif ctype == "reset":
        runner.on_reset()
        gate.reset(
            mark_tail_damaged=True,
            force_damaged=bool(ctrl.get("speech_dropped", False)),
        )


async def _run_ws_audio(ws: WebSocket, state: GatewayAppState) -> None:
    cfg = state.settings
    if not _check_bearer(cfg.gateway.auth_token, ws.headers.get("authorization")):
        await ws.close(code=4401)
        return

    await ws.accept()
    gate = AudioGatePipeline(settings=cfg.audio)
    send_lock = asyncio.Lock()

    async def _send_locked(payload: dict[str, Any]) -> None:
        async with send_lock:
            await ws.send_json(payload)

    runner = AudioStreamSession(
        send_json=_send_locked,
        asr=state.asr,
        sample_rate=cfg.audio.sample_rate,
        prompt_hints=cfg.audio.asr_suppress_prompts,
    )
    try:
        while True:
            pkt = await ws.receive()
            if pkt.get("type") == "websocket.disconnect":
                break
            if pkt.get("text") is not None:
                await _handle_audio_control(gate, runner, _parse_json_safe(pkt["text"]))
            elif pkt.get("bytes") is not None:
                for ev in gate.push_pcm16(pkt["bytes"]):
                    await runner.emit(ev, active=gate.active)
    except WebSocketDisconnect:
        return
    finally:
        await runner.close()


def create_gateway_app(
    settings: AppSettings | None = None,
    *,
    planner: VisionPlanner | None = None,
    asr: ASRBackend | None = None,
) -> FastAPI:
    cfg = settings or AppSettings.from_env()
    active_planner = planner or _build_default_planner(cfg)
    active_asr = asr if asr is not None else _build_default_asr(cfg)
    state = GatewayAppState(settings=cfg, planner=active_planner, asr=active_asr)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await state.planner.close()
            if state.asr is not None:
                await state.asr.close()

    app = FastAPI(title="MySky Gateway", version=__version__, lifespan=_lifespan)
    app.state.mysky = state

    @app.exception_handler(RequestValidationError)
    async def _validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": _sanitize_json_utf8(exc.errors())},
        )

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return _CONSOLE_HTML

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return _build_healthz_payload(state)

    @app.post("/v1/plan")
    async def plan_once(
        req: StatelessPlanRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        return await _handle_stateless_plan(state, req, authorization)

    @app.websocket("/ws/session")
    async def ws_session(ws: WebSocket) -> None:
        await _run_ws_session(ws, state)

    @app.websocket("/ws/audio")
    async def ws_audio(ws: WebSocket) -> None:
        await _run_ws_audio(ws, state)

    return app


def _parse_json_safe(raw: str) -> dict[str, Any]:
    try:
        val = json.loads(raw)
        return val if isinstance(val, dict) else {}
    except Exception:
        return {}


def _sanitize_action_summary(raw: dict[str, Any]) -> dict[str, Any]:
    """Retain only safe, bounded structural action fields in session history."""
    allowed_scalar = (
        "kind",
        "x",
        "y",
        "end_x",
        "end_y",
        "delta_x",
        "delta_y",
        "text_len",
        "replace",
    )
    out: dict[str, Any] = {}
    for key in allowed_scalar:
        val = raw.get(key)
        if val is not None and isinstance(val, str | int | bool):
            out[key] = val[:40] if isinstance(val, str) else val
    risk_val = raw.get("risk")
    if isinstance(risk_val, str) and risk_val in {"safe", "destructive"}:
        out["risk"] = risk_val
    keys = raw.get("keys")
    if isinstance(keys, list):
        out["keys"] = [str(k)[:24] for k in keys[:6]]
    kind = out.get("kind")
    if kind != "type_text":
        sval = raw.get("label")
        if isinstance(sval, str) and sval.strip():
            out["label"] = sval.strip()[:80]
    if kind == "open_app":
        aval = raw.get("app")
        if isinstance(aval, str) and aval.strip():
            out["app"] = aval.strip()[:80]
    return out
