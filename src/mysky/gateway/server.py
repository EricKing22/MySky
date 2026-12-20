"""FastAPI + WebSocket gateway (`mysky.v1`) decoupled from desktop execution."""

from __future__ import annotations

import base64
import hmac
import json
import re
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .. import __version__
from ..audio import (
    ASRBackend,
    AudioGatePipeline,
    HttpASRBackend,
    is_stop_phrase,
    should_suppress_transcript,
)
from ..audio.pipeline import MIN_PARTIAL_INTERVAL_MS
from ..config import AppSettings, ModelSettings
from ..duplex import RealtimeDuplexPlanner
from ..protocol import (
    PROTOCOL_VERSION,
    WIRE_REJECTION_CODES,
    ActionKind,
    ActionProposal,
    FrameRecord,
    ProtocolError,
    now_ms,
    parse_strict_int,
)
from ..providers import (
    OpenAICompatPlanner,
    PlannerError,
    ScriptedPlanner,
    TurnContext,
    VisionPlanner,
)


class StatelessPlanRequest(BaseModel):
    goal: str = Field(min_length=1, max_length=2000)
    image_b64: str = Field(min_length=8)
    width: int = Field(default=1280, ge=1)
    height: int = Field(default=720, ge=1)
    window_title: str = ""
    platform_os: str = ""
    step: int = Field(default=1, ge=1)
    history: list[dict[str, Any]] = Field(default_factory=list)
    duplex_mode: str | None = None


@dataclass
class SessionState:
    session_id: str
    goal: str = ""
    revision: int = 0
    step: int = 0
    duplex_mode: str = ""
    latest_frame: FrameRecord | None = None
    history: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class GatewayAppState:
    settings: AppSettings
    planner: VisionPlanner
    asr: ASRBackend | None = None


def _has_configured_grounding_model(model_cfg: ModelSettings) -> bool:
    """Return True when a non-placeholder grounding vision backend is configured for dual mode."""
    model_name = model_cfg.model.strip()
    return bool(model_cfg.base_url.strip() and model_name and model_name != "your-vision-model")


def _build_default_planner(settings: AppSettings) -> VisionPlanner:
    if settings.model.provider == "mock":
        return ScriptedPlanner()
    if settings.model.provider == "duplex":
        grounder = (
            OpenAICompatPlanner(settings.model)
            if settings.duplex.mode == "dual" or _has_configured_grounding_model(settings.model)
            else None
        )
        return RealtimeDuplexPlanner(settings.duplex, grounding_planner=grounder)
    return OpenAICompatPlanner(settings.model)


def _parse_optional_duplex_mode(raw: Any, planner: VisionPlanner) -> str:
    """Validate optional per-goal/per-turn `duplex_mode` against gateway planner capabilities."""
    if raw is None or raw == "":
        return ""
    if not isinstance(raw, str):
        raise ProtocolError(f"Wire field 'duplex_mode' must be a string, got {raw!r}")
    mode = raw.strip().lower()
    if not mode:
        return ""
    if mode not in {"single", "dual"}:
        raise ProtocolError(f"Wire field 'duplex_mode' must be 'single' or 'dual', got {raw!r}")
    supported = planner.supported_duplex_modes()
    if supported:
        if mode not in supported:
            raise ProtocolError(
                f"Duplex mode {mode!r} is not available on this gateway "
                f"(supported: {', '.join(supported)})"
            )
        return mode
    if mode == "dual":
        raise ProtocolError("Duplex mode 'dual' is not supported by this gateway")
    return ""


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
    duplex_mode: str = "",
) -> None:
    session.revision = revision
    session.goal = goal
    session.step = 0
    session.duplex_mode = duplex_mode
    session.latest_frame = None
    session.history.clear()
    planner.on_revision_reset(session.session_id, session.revision)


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
            await active_planner.close()
            if active_asr is not None:
                await active_asr.close()

    app = FastAPI(title="MySky Gateway", version=__version__, lifespan=_lifespan)
    app.state.mysky = state

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return _CONSOLE_HTML

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        info: dict[str, Any] = {
            "ok": True,
            "version": __version__,
            "protocol": PROTOCOL_VERSION,
            "provider": cfg.model.provider,
            "model": active_planner.model_name,
            "asr_configured": active_asr is not None,
            "max_fps": cfg.gateway.max_fps,
            "max_frame_width": cfg.gateway.max_frame_width,
        }
        supported_modes = list(active_planner.supported_duplex_modes())
        if cfg.model.provider == "duplex" or supported_modes:
            info["duplex_profile"] = cfg.duplex.profile
            info["duplex_mode"] = active_planner.default_duplex_mode() or cfg.duplex.mode
            info["duplex_modes"] = supported_modes or [cfg.duplex.mode]
            grounder = getattr(active_planner, "grounding_planner", None)
            if grounder is not None:
                info["grounding_model"] = grounder.model_name
        return info

    @app.post("/v1/plan")
    async def plan_once(
        req: StatelessPlanRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        if not _check_bearer(cfg.gateway.auth_token, authorization):
            raise HTTPException(status_code=401, detail="Unauthorized")
        try:
            req_duplex_mode = _parse_optional_duplex_mode(req.duplex_mode, active_planner)
        except ProtocolError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            jpeg_bytes = base64.b64decode(req.image_b64, validate=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}") from exc

        frame = FrameRecord(
            frame_seq=req.step,
            captured_ms=now_ms(),
            width=req.width,
            height=req.height,
            jpeg_bytes=jpeg_bytes,
            digest=f"http-{req.step}",
            window_title=req.window_title,
        )
        ctx = TurnContext(
            session_id="stateless",
            revision=1,
            step=req.step,
            goal=req.goal,
            frame=frame,
            history=tuple(req.history[-8:]),
            platform_os=req.platform_os[:32],
            duplex_mode=req_duplex_mode,
        )
        try:
            result = await active_planner.plan(ctx)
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

    async def _handle_session_message(
        ws: WebSocket, session: SessionState, msg: dict[str, Any]
    ) -> None:
        mtype = msg.get("type")
        if not isinstance(mtype, str) or not mtype:
            await ws.send_json({"type": "error", "detail": "Missing or non-string message type"})
            return

        if mtype == "ping":
            await ws.send_json({"type": "pong", "ts_ms": now_ms()})
            return

        if mtype == "frame.push":
            raw_b64 = msg.get("image_b64", "")
            if not isinstance(raw_b64, str) or not raw_b64:
                await ws.send_json({"type": "error", "detail": "frame.push missing image_b64"})
                return
            frame_seq = _opt_strict_int(msg, "frame_seq", 0, min_value=0)
            captured_ms = _opt_strict_int(msg, "captured_ms", now_ms(), min_value=0)
            width = _opt_strict_int(msg, "width", 1280, min_value=1)
            height = _opt_strict_int(msg, "height", 720, min_value=1)
            try:
                jpeg_bytes = base64.b64decode(raw_b64, validate=True)
            except Exception as exc:
                await ws.send_json({"type": "error", "detail": f"Invalid base64 frame: {exc}"})
                return
            session.latest_frame = FrameRecord(
                frame_seq=frame_seq,
                captured_ms=captured_ms,
                width=width,
                height=height,
                jpeg_bytes=jpeg_bytes,
                digest=str(msg.get("digest") or ""),
                window_title=str(msg.get("window_title") or ""),
            )
            await ws.send_json(
                {
                    "type": "frame.ack",
                    "frame_seq": session.latest_frame.frame_seq,
                    "digest": session.latest_frame.digest,
                }
            )
            return

        if mtype == "goal.set":
            req_rev = _opt_strict_int(msg, "revision", session.revision + 1)
            if req_rev <= session.revision:
                await ws.send_json(
                    {
                        "type": "error",
                        "detail": "revision must strictly increase",
                        "current_revision": session.revision,
                    }
                )
                return
            req_mode = _parse_optional_duplex_mode(msg.get("duplex_mode"), active_planner)
            goal_text = str(msg.get("goal") or "").strip()
            _reset_session(
                session,
                revision=req_rev,
                goal=goal_text,
                planner=active_planner,
                duplex_mode=req_mode,
            )
            ack_payload: dict[str, Any] = {
                "type": "goal.ack",
                "session_id": session.session_id,
                "revision": session.revision,
                "goal": session.goal,
            }
            if active_planner.supported_duplex_modes():
                ack_payload["duplex_mode"] = (
                    session.duplex_mode or active_planner.default_duplex_mode()
                )
            await ws.send_json(ack_payload)
            return

        if mtype == "goal.cancel":
            req_rev = _opt_strict_int(msg, "revision", session.revision + 1)
            if req_rev < session.revision:
                await ws.send_json(
                    {
                        "type": "error",
                        "detail": "cancel revision cannot move backward",
                        "current_revision": session.revision,
                    }
                )
                return
            next_rev = max(req_rev, session.revision + 1)
            _reset_session(session, revision=next_rev, goal="", planner=active_planner)
            await ws.send_json(
                {
                    "type": "goal.cancelled",
                    "session_id": session.session_id,
                    "revision": session.revision,
                }
            )
            return

        if mtype == "action.receipt":
            ok_val = bool(msg.get("ok"))
            blocked_val = bool(msg.get("blocked", False))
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
            return

        if mtype == "turn.request":
            req_rev = _opt_strict_int(msg, "revision", session.revision)
            if req_rev != session.revision:
                await ws.send_json(
                    {
                        "type": "turn.ignored",
                        "reason": "stale_revision",
                        "revision": req_rev,
                        "current_revision": session.revision,
                    }
                )
                return
            if not session.goal:
                await ws.send_json({"type": "error", "detail": "No active goal set"})
                return
            if session.latest_frame is None:
                await ws.send_json({"type": "error", "detail": "No frame received yet"})
                return
            turn_mode = (
                _parse_optional_duplex_mode(msg.get("duplex_mode"), active_planner)
                or session.duplex_mode
            )
            audio_pcm16: bytes | None = None
            raw_audio = msg.get("audio_b64")
            if isinstance(raw_audio, str) and raw_audio:
                try:
                    audio_pcm16 = base64.b64decode(raw_audio, validate=True)
                except Exception as exc:
                    await ws.send_json({"type": "error", "detail": f"Invalid base64 audio: {exc}"})
                    return
            session.step += 1
            ctx = TurnContext(
                session_id=session.session_id,
                revision=session.revision,
                step=session.step,
                goal=session.goal,
                frame=session.latest_frame,
                history=tuple(session.history[-8:]),
                extra_instructions=str(msg.get("extra_instructions") or ""),
                utterance_id=str(msg.get("utterance_id") or ""),
                audio_pcm16=audio_pcm16,
                platform_os=str(msg.get("platform_os") or "")[:32],
                duplex_mode=turn_mode,
            )
            try:
                res = await active_planner.plan(ctx)
            except PlannerError as exc:
                await ws.send_json({"type": "error", "detail": str(exc)})
                return
            proposal = ActionProposal(
                session_id=session.session_id,
                revision=session.revision,
                frame_seq=session.latest_frame.frame_seq,
                action_id=f"act-{secrets.token_hex(6)}",
                action=res.action,
                latency_ms=res.latency_ms,
                model=res.model,
                raw_text=res.raw_text,
            )
            await ws.send_json(proposal.to_wire())
            return

        await ws.send_json({"type": "error", "detail": f"Unknown message type: {mtype!r}"})

    @app.websocket("/ws/session")
    async def ws_session(ws: WebSocket) -> None:
        """Session WebSocket state machine (`mysky.v1`).

        Message flow (all malformed JSON or non-strict integer fields return `error` without closing):
          - Connect -> `welcome(session_id, v, model, limits)`
          - `ping` -> `pong(ts_ms)`
          - `goal.set(goal, revision?)` -> requires strictly increasing revision; clears frame & history -> `goal.ack`
          - `goal.cancel(revision?)` -> requires revision >= current; advances revision & clears state -> `goal.cancelled`
          - `frame.push(frame_seq, image_b64, ...)` -> stores latest frame -> `frame.ack`
          - `turn.request(revision?)` -> ignores stale revision (`turn.ignored`); plans on latest frame -> `action.proposal`
          - `action.receipt(...)` -> appends receipt summary to session history
        """
        auth = ws.headers.get("authorization")
        if not _check_bearer(cfg.gateway.auth_token, auth):
            await ws.close(code=4401)
            return

        await ws.accept()
        session = SessionState(session_id=f"sess-{secrets.token_hex(6)}")
        welcome_payload: dict[str, Any] = {
            "type": "welcome",
            "v": PROTOCOL_VERSION,
            "session_id": session.session_id,
            "model": active_planner.model_name,
            "limits": {
                "max_fps": cfg.gateway.max_fps,
                "max_frame_width": cfg.gateway.max_frame_width,
            },
        }
        supported_modes = list(active_planner.supported_duplex_modes())
        if cfg.model.provider == "duplex" or supported_modes:
            welcome_payload["duplex_mode"] = active_planner.default_duplex_mode() or cfg.duplex.mode
            welcome_payload["duplex_modes"] = supported_modes or [cfg.duplex.mode]
            grounder = getattr(active_planner, "grounding_planner", None)
            if grounder is not None:
                welcome_payload["grounding_model"] = grounder.model_name
        await ws.send_json(welcome_payload)

        try:
            while True:
                pkt = await ws.receive()
                if pkt.get("type") == "websocket.disconnect":
                    break
                raw_text = pkt.get("text")
                if raw_text is None:
                    await ws.send_json(
                        {
                            "type": "error",
                            "detail": "Binary frames are not supported on /ws/session",
                        }
                    )
                    continue
                try:
                    msg = json.loads(raw_text)
                except ValueError as exc:
                    await ws.send_json({"type": "error", "detail": f"Invalid JSON payload: {exc}"})
                    continue
                if not isinstance(msg, dict):
                    await ws.send_json(
                        {"type": "error", "detail": "Wire message must be a JSON object"}
                    )
                    continue
                try:
                    await _handle_session_message(ws, session, msg)
                except ProtocolError as exc:
                    await ws.send_json({"type": "error", "detail": str(exc)})
        except WebSocketDisconnect:
            return
        finally:
            active_planner.on_session_close(session.session_id)

    @app.websocket("/ws/audio")
    async def ws_audio(ws: WebSocket) -> None:
        auth = ws.headers.get("authorization")
        if not _check_bearer(cfg.gateway.auth_token, auth):
            await ws.close(code=4401)
            return

        await ws.accept()
        gate = AudioGatePipeline(settings=cfg.audio)
        try:
            while True:
                pkt = await ws.receive()
                if pkt.get("type") == "websocket.disconnect":
                    break
                if pkt.get("text") is not None:
                    ctrl = _parse_json_safe(pkt["text"])
                    if ctrl.get("type") == "state":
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
                    elif ctrl.get("type") == "flush":
                        for ev in gate.flush():
                            await _emit_audio_event(
                                ws, ev, active_asr, gate.active, cfg.audio.sample_rate
                            )
                    elif ctrl.get("type") == "reset":
                        gate.reset(
                            mark_tail_damaged=True,
                            force_damaged=bool(ctrl.get("speech_dropped", False)),
                        )
                elif pkt.get("bytes") is not None:
                    for ev in gate.push_pcm16(pkt["bytes"]):
                        await _emit_audio_event(
                            ws, ev, active_asr, gate.active, cfg.audio.sample_rate
                        )
        except WebSocketDisconnect:
            return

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


async def _emit_audio_event(
    ws: WebSocket,
    ev: Any,
    asr: ASRBackend | None,
    active: bool,
    sample_rate: int,
) -> None:
    if ev.kind in {"speech_start", "barge_in"}:
        await ws.send_json(
            {
                "type": ev.kind,
                "rms": round(ev.rms, 5),
                "vad_prob": round(ev.vad_prob, 3),
                "snr_ratio": round(ev.snr_ratio, 2),
                "utterance_id": ev.utterance_id,
            }
        )
        return
    if ev.kind == "utterance_partial":
        if asr is None or not ev.pcm16:
            return
        try:
            partial_text = await asr.transcribe(ev.pcm16, sample_rate=sample_rate)
        except WebSocketDisconnect:
            raise
        except Exception:
            # Interim partial errors degrade silently without disrupting final transcription.
            return
        if partial_text:
            await ws.send_json(
                {
                    "type": "transcript.partial",
                    "text": partial_text,
                    "bytes": len(ev.pcm16),
                    "chunk_index": ev.chunk_index,
                    "utterance_id": ev.utterance_id,
                    "audio_incomplete": bool(getattr(ev, "damaged", False)),
                }
            )
        return
    if ev.kind == "utterance_end":
        transcript = ""
        if asr is not None and ev.pcm16:
            try:
                transcript = await asr.transcribe(ev.pcm16, sample_rate=sample_rate)
            except WebSocketDisconnect:
                raise
            except Exception as exc:
                await ws.send_json(
                    {
                        "type": "transcript.error",
                        "detail": f"ASR backend failed ({type(exc).__name__})",
                        "bytes": len(ev.pcm16),
                        "utterance_id": ev.utterance_id,
                    }
                )
                return
        if (
            transcript
            and ev.chunk_index == 0
            and not ev.truncated
            and should_suppress_transcript(transcript, active=active)
        ):
            return
        await ws.send_json(
            {
                "type": "transcript.final",
                "text": transcript,
                "is_stop": is_stop_phrase(transcript),
                "bytes": len(ev.pcm16),
                "reason": ev.reason or "silence",
                "chunk_index": ev.chunk_index,
                "chunk_truncated": bool(ev.truncated),
                "utterance_id": ev.utterance_id,
                "audio_incomplete": bool(getattr(ev, "damaged", False)),
            }
        )
