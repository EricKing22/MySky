"""Realtime WebSocket full-duplex Omni planner (`aura_silent` and `minicpm_tdm` profiles)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import math
import struct
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field, replace
from typing import Any, cast

import websockets

from ..audio import is_stop_phrase, should_suppress_transcript
from ..config import DuplexMode, DuplexSettings
from ..protocol import (
    DEFAULT_AX_TREE_HEADER,
    ActionKind,
    DesktopAction,
    FrameRecord,
    NormCoord,
    ProtocolError,
    format_platform_os_label,
    parse_action_payload,
    sanitize_ax_tree_for_prompt,
)
from ..providers.base import PlannerError, PlannerResult, TurnContext, VisionPlanner
from ..providers.openai_compat import SYSTEM_PROMPT
from ..skydive_dsl import (
    SKYDIVE_17_SYSTEM_PROMPT,
    SKYDIVE_AX_TREE_HEADER,
    UNCHANGED_ACTION_WARNING,
    build_skydive_user_prompt,
    format_history_entry_skydive,
    last_mutating_action_unchanged,
    parse_skydive_to_desktop_action,
)
from .gating import UtteranceCache, is_silent_output, strip_duplex_control_tags

_SILENT_MODALITIES: tuple[str, ...] = ("text",)
_AURA_ALLOWED_MODALITIES: frozenset[str] = frozenset({"text", "audio"})
_AURA_SAMPLE_RATE_HZ = 16000
_AURA_AUDIO_CHUNK_SECONDS = 0.4
_AURA_SILENT_PAD_BYTES = int(_AURA_SAMPLE_RATE_HZ * 0.12) * 2  # 120ms PCM16 silence (3840 bytes)
_AURA_SILENT_PAD_B64 = base64.b64encode(b"\x00" * _AURA_SILENT_PAD_BYTES).decode("ascii")
_AURA_MIN_SPEECH_BYTES = 320
_AURA_MIN_SPEECH_RMS = 0.002
_CANCEL_DRAIN_TIMEOUT_S = 0.5
_MAX_RETIRED_RESPONSE_IDS = 256
_MAX_PENDING_VIDEO_SESSIONS = 16
_MAX_PERSISTENT_AX_TURNS = 4

_TEXT_DELTA_EVENTS: frozenset[str] = frozenset(
    {
        "response.text.delta",
        "response.output_text.delta",
        "response.audio_transcript.delta",
        "response.output_audio_transcript.delta",
    }
)
_TRANSCRIPT_DONE_EVENTS: frozenset[str] = frozenset(
    {"response.audio_transcript.done", "response.output_audio_transcript.done"}
)
_TEXT_DONE_EVENTS: frozenset[str] = _TRANSCRIPT_DONE_EVENTS | frozenset(
    {"response.text.done", "response.output_text.done"}
)
_AUDIO_DELTA_EVENTS: frozenset[str] = frozenset(
    {"response.output_audio.delta", "response.audio.delta"}
)
_LISTEN_EVENTS: frozenset[str] = frozenset({"response.listen", "response.model_listen"})
_DONE_EVENTS: frozenset[str] = frozenset({"response.done", "response.completed"})
_FAILED_EVENTS: frozenset[str] = frozenset(
    {"response.cancelled", "response.failed", "response.incomplete"}
)
_STALE_TERMINAL_EVENTS: frozenset[str] = _DONE_EVENTS | _LISTEN_EVENTS | _FAILED_EVENTS
_MAX_STALE_TERMINAL_DRAINS = 8
_ASR_EVENTS: frozenset[str] = frozenset(
    {"conversation.item.input_audio_transcription.completed", "asr.text"}
)
_PREMATURE_RESPONSE_EVENTS: frozenset[str] = (
    _AUDIO_DELTA_EVENTS
    | _TEXT_DELTA_EVENTS
    | _TEXT_DONE_EVENTS
    | _LISTEN_EVENTS
    | _DONE_EVENTS
    | _FAILED_EVENTS
)
_RESPONSE_BOUND_EVENTS: frozenset[str] = (
    frozenset({"response.created"})
    | _TEXT_DELTA_EVENTS
    | _TEXT_DONE_EVENTS
    | _LISTEN_EVENTS
    | _DONE_EVENTS
    | _FAILED_EVENTS
)

_SILENT_RETRY_NOTE = (
    "Previous turn returned silence while this explicit user goal still has "
    "zero completed actions. Do NOT output <|silent|>. Output exactly one "
    "valid mysky.v1 JSON action now (use open_app with a canonical app name "
    "or https://... URL if the target is not visible, or ask if impossible)."
)

_SKYDIVE_SILENT_RETRY_NOTE = (
    "Previous turn returned silence while this explicit user goal still has "
    "zero completed actions. Do NOT output <|silent|>. Output valid Skydive-17 "
    "command line(s) only (e.g. `move 420,310\\nclick`, `hold cmd\\npress t\\nrelease` "
    "or address bar for a website in a foreground browser, or "
    "`hotkey spotlight\\nsleep 300\\ntext <app>\\npress enter` ONLY for a native "
    "desktop app), with no JSON."
)

_STEER_SILENT_RETRY_NOTE = (
    "Previous turn returned silence while a new [Live user steering] instruction "
    "has NOT been executed yet. Do NOT output <|silent|>. Output exactly one "
    "valid mysky.v1 JSON action now to execute the latest steering instruction."
)

_SKYDIVE_STEER_SILENT_RETRY_NOTE = (
    "Previous turn returned silence while a new [Live user steering] instruction "
    "has NOT been executed yet. Do NOT output <|silent|>. Execute the latest "
    "steering instruction now using valid Skydive-17 command line(s) only, with no JSON."
)

DUPLEX_DUAL_PROMPT = (
    "You are MySky's full-duplex visual/audio watcher. "
    "Only output <|silent|> during passive monitoring (step 0 / no active goal) or when "
    "recent receipts confirm every part of the user's goal is already complete. "
    "Whenever an explicit user goal still requires action, do NOT output <|silent|>: "
    "output a concise one-line actionable desktop instruction describing the next step "
    "(verify Foreground window before shortcuts — visible != focused; use open_app with a "
    "canonical app name or https://... URL, or click the visible target window, to launch or "
    "bring an unfocused app to the foreground first)."
)

_NON_MUTATING_RECEIPT_KINDS: frozenset[str] = frozenset({"wait", "annotate", "noop", "done", "ask"})


class _TurnCancelledByClient(Exception):
    """Internal signal that a turn terminated cleanly after `cancel_inflight()`."""


@dataclass
class _TurnReceiveState:
    saw_response_event: bool = False
    turn_response_ids: set[str] = field(default_factory=set)
    sent_ax_tree: bool = False
    next_ax_key: str = ""
    next_window_title: str = ""


@dataclass
class _PersistentDuplexSession:
    ws: Any
    revision: int
    mode: DuplexMode
    turns_used: int = 0
    ax_tree_turns: int = 0
    last_goal: str = ""
    last_ax_key: str = ""
    last_window_title: str = ""
    closed: bool = False
    in_flight: bool = False
    cancel_requested: bool = False
    retired_response_ids: set[str] = field(default_factory=set)
    video_ring: deque[str] = field(default_factory=lambda: deque(maxlen=2))
    last_video_digest: str = ""
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def _ax_tree_state_key(window_title: str, cleaned_ax: str) -> str:
    if not cleaned_ax:
        return ""
    payload = f"{window_title}\x00{cleaned_ax}".encode("utf-8", errors="replace")
    return hashlib.sha256(payload).hexdigest()


def _format_duplex_ax_tree(ax_tree: str, *, skydive_17: bool) -> str:
    cleaned = sanitize_ax_tree_for_prompt(ax_tree)
    if not cleaned:
        return ""
    header = SKYDIVE_AX_TREE_HEADER if skydive_17 else DEFAULT_AX_TREE_HEADER
    return f"{header}\n{cleaned}"


def _format_target_os_line(platform_os: str) -> str:
    label = format_platform_os_label(platform_os)
    if not label:
        return ""
    if label == "macOS":
        return "Target OS: macOS (use `cmd`, never `ctrl`, for shortcuts)"
    return f"Target OS: {label}"


def _has_succeeded_mutating_history(history: tuple[dict[str, Any], ...]) -> bool:
    """Return True when `history` already records at least one effective mutating action."""
    for item in history:
        if not isinstance(item, dict) or item.get("ok") is not True:
            continue
        if item.get("screen_changed") is False:
            continue
        action = item.get("action")
        if isinstance(action, dict):
            kind = str(action.get("kind") or "").strip().lower()
        elif isinstance(action, str):
            kind = action.strip().split(" ", 1)[0].lower()
        else:
            continue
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


def _has_speech_audio(audio: bytes | None) -> bool:
    return bool(
        audio and len(audio) >= _AURA_MIN_SPEECH_BYTES and _pcm16_rms(audio) > _AURA_MIN_SPEECH_RMS
    )


async def _close_ws(ws: Any, *, timeout: float = 2.0) -> None:
    with contextlib.suppress(Exception):
        await asyncio.wait_for(ws.close(code=1000), timeout=timeout)


class RealtimeDuplexPlanner(VisionPlanner):
    """Persistent Realtime WebSocket adapter targeting an external `/v1/realtime?duplex=1` server.

    Supports two protocol profiles:
      - `aura_silent`: Text-only CUA compatible with AURA / vLLM-Omni Realtime servers. Sends a
        full `session.update` on Turn 1 and lightweight incremental `session.update` payloads on
        reused turns so backend `SessionHistory` and prefix KV caching stay warm.
      - `minicpm_tdm`: Standard Realtime `conversation.item.create` + audio/video slices reusing
        the established session without repeating `session.update`.

    Supports dynamic per-turn switching between `single` (direct JSON actions) and `dual`
    (delegating `0..1000` coordinate grounding to `grounding_planner`), native passive
    `<|silent|>` gating, live user steering, and in-flight `response.cancel` interruption.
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
        self._sessions: dict[str, _PersistentDuplexSession] = {}
        self._pending_video_rings: OrderedDict[str, tuple[deque[str], str]] = OrderedDict()
        self._bg_close_tasks: set[asyncio.Task[None]] = set()

    def supported_duplex_modes(self) -> tuple[str, ...]:
        if self.grounding_planner is not None:
            return ("single", "dual")
        return ("single",)

    def default_duplex_mode(self) -> str:
        return self.settings.mode

    def supports_persistent_stream(self) -> bool:
        return bool(self.settings.persistent_session)

    def supports_native_audio_stream(self) -> bool:
        return (
            self.settings.profile == "aura_silent"
            and bool(self.settings.persistent_session)
            and bool(self.settings.native_audio_input)
        )

    def _uses_skydive_17(self, mode: DuplexMode) -> bool:
        return mode == "single" and self.settings.action_format == "skydive_17"

    async def push_video_frame(self, session_id: str, frame: FrameRecord) -> bool:
        sid = (session_id or "").strip()
        if not sid or sid == "stateless" or not frame.jpeg_bytes:
            return False
        digest, frame_b64 = _frame_digest_and_b64(frame)
        sess = self._sessions.get(sid)
        if sess is not None and not sess.closed:
            if digest == sess.last_video_digest:
                return False
            sess.video_ring.append(frame_b64)
            sess.last_video_digest = digest
            return True

        existing = self._pending_video_rings.get(sid)
        if existing is not None:
            ring, last_digest = existing
            if digest == last_digest:
                self._pending_video_rings.move_to_end(sid)
                return False
            ring.append(frame_b64)
            self._pending_video_rings[sid] = (ring, digest)
            self._pending_video_rings.move_to_end(sid)
            return True

        ring = deque([frame_b64], maxlen=2)
        self._pending_video_rings[sid] = (ring, digest)
        while len(self._pending_video_rings) > _MAX_PENDING_VIDEO_SESSIONS:
            self._pending_video_rings.popitem(last=False)
        return True

    def _collect_video_frames(
        self, sess: _PersistentDuplexSession | None, frame: FrameRecord
    ) -> list[str]:
        if frame.jpeg_bytes:
            digest, frame_b64 = _frame_digest_and_b64(frame)
            if sess is None:
                return [frame_b64]
            if not sess.video_ring or digest != sess.last_video_digest:
                sess.video_ring.append(frame_b64)
                sess.last_video_digest = digest
            return [item for item in sess.video_ring if item]
        if sess is None:
            return []
        return [item for item in sess.video_ring if item]

    def _schedule_close(self, ws: Any) -> None:
        if ws is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(_close_ws(ws))
        self._bg_close_tasks.add(task)
        task.add_done_callback(self._bg_close_tasks.discard)

    def _evict_session_sync(self, session_id: str) -> None:
        sess = self._sessions.pop(session_id, None)
        if sess is None:
            return
        sess.closed = True
        sess.in_flight = False
        ws = sess.ws
        sess.ws = None
        self._schedule_close(ws)

    def on_revision_reset(self, session_id: str, revision: int) -> None:
        self.utterance_cache.invalidate_session(session_id)
        self._pending_video_rings.pop(session_id, None)
        self._evict_session_sync(session_id)

    def on_session_close(self, session_id: str) -> None:
        self.utterance_cache.invalidate_session(session_id)
        self._pending_video_rings.pop(session_id, None)
        self._evict_session_sync(session_id)

    async def cancel_inflight(self, session_id: str) -> None:
        sess = self._sessions.get(session_id)
        if sess is None or sess.closed or not sess.in_flight or sess.ws is None:
            return
        if sess.cancel_requested:
            return
        sess.cancel_requested = True
        with contextlib.suppress(Exception):
            await asyncio.wait_for(_send_json(sess.ws, {"type": "response.cancel"}), timeout=0.5)

    async def close(self) -> None:
        sessions = list(self._sessions.values())
        self._sessions.clear()
        self._pending_video_rings.clear()
        close_coros = []
        for sess in sessions:
            sess.closed = True
            sess.in_flight = False
            ws = sess.ws
            sess.ws = None
            if ws is not None:
                close_coros.append(_close_ws(ws))
        if close_coros:
            await asyncio.gather(*close_coros, return_exceptions=True)
        pending = list(self._bg_close_tasks)
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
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

    def _is_persistent_eligible(self, ctx: TurnContext) -> bool:
        sid = (ctx.session_id or "").strip()
        return bool(self.settings.persistent_session and sid and sid != "stateless")

    def _system_prompt_for_mode(self, mode: DuplexMode) -> str:
        if mode == "dual":
            return DUPLEX_DUAL_PROMPT
        if self._uses_skydive_17(mode):
            return SKYDIVE_17_SYSTEM_PROMPT
        return SYSTEM_PROMPT

    def _build_session_update(
        self,
        *,
        mode: DuplexMode | None = None,
        user_text: str = "",
        force_respond: bool | None = None,
        incremental: bool = False,
    ) -> dict[str, Any]:
        effective_mode = mode or self.settings.mode
        effective_force_respond = (
            self.settings.force_respond if force_respond is None else bool(force_respond)
        )
        if self.settings.profile == "aura_silent":
            if incremental:
                return {
                    "type": "session.update",
                    "session": {
                        "modalities": list(_SILENT_MODALITIES),
                        "extra_body": {
                            "aura_user_text": user_text,
                            "aura_force_respond": bool(effective_force_respond),
                            "disable_tts": True,
                        },
                    },
                }
            instructions = self._system_prompt_for_mode(effective_mode)
            session: dict[str, Any] = {
                "modalities": list(_SILENT_MODALITIES),
                "instructions": instructions,
                "extra_body": {
                    "auto_response": True,
                    "aura_system_prompt": instructions,
                    "disable_tts": True,
                    "aura_force_respond": bool(effective_force_respond),
                    "aura_user_text": user_text,
                    "aura_temperature": float(self.settings.temperature),
                },
            }
            return {"type": "session.update", "session": session}

        instructions = self._system_prompt_for_mode(effective_mode)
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

    def _format_user_turn(
        self, ctx: TurnContext, effective_goal: str, *, mode: DuplexMode | None = None
    ) -> str:
        effective_mode = mode or self.settings.mode
        if self._uses_skydive_17(effective_mode):
            return build_skydive_user_prompt(
                goal=effective_goal,
                step=ctx.step,
                window_title=ctx.frame.window_title or "unknown",
                platform_os=ctx.platform_os,
                steering_text=ctx.steering_text,
                extra_instructions=ctx.extra_instructions,
                ax_tree=ctx.frame.ax_tree,
                history=ctx.history,
                passive_frame=ctx.passive_frame,
                has_progress=_has_succeeded_mutating_history(ctx.history),
                suppress_unchanged_warning=ctx.suppress_unchanged_warning,
            )
        steering = ctx.steering_text.strip()
        is_passive_only = ctx.passive_frame and not steering
        lines = [
            f"Goal: {effective_goal}",
            f"Step: {ctx.step}",
            f"Foreground window: {ctx.frame.window_title or 'unknown'}",
        ]
        os_line = _format_target_os_line(ctx.platform_os)
        if os_line:
            lines.append(os_line)
        if steering:
            lines.append(f"[Live user steering]: {steering}")
            lines.append(
                "Action required: follow the [Live user steering] instruction immediately. "
                "Do NOT output <|silent|>."
            )
        if ctx.extra_instructions:
            lines.append(f"Constraints: {ctx.extra_instructions}")
        if not is_passive_only:
            ax_block = _format_duplex_ax_tree(ctx.frame.ax_tree, skydive_17=False)
            if ax_block:
                lines.append(ax_block)
        if ctx.history:
            lines.append(
                f"Recent receipts: {json.dumps(list(ctx.history[-4:]), ensure_ascii=False)}"
            )
        unchanged_last = not ctx.suppress_unchanged_warning and last_mutating_action_unchanged(
            ctx.history
        )
        if not is_passive_only and (steering or (ctx.step >= 1 and effective_goal.strip())):
            if steering:
                lines.append(
                    "Action required: follow the [Live user steering] instruction immediately. "
                    "Do NOT output <|silent|>."
                )
            elif unchanged_last:
                lines.append(
                    "Warning: the last action produced NO screen or foreground window change. "
                    "Check Foreground window and focus/activate the target app (click its visible "
                    "window or use open_app) instead of repeating wait."
                )
            elif not _has_succeeded_mutating_history(ctx.history):
                lines.append(
                    "Action required: no mutating action has succeeded yet for this explicit user "
                    "goal. Do NOT output <|silent|>. Verify Foreground window before sending "
                    "shortcuts (visible != focused); use open_app (canonical macOS app name or "
                    "https://... URL) or click the visible target window to launch/focus it first."
                )
            elif effective_mode == "single":
                lines.append(
                    "Verify Recent receipts against the full Goal: if the goal is already visibly "
                    'complete on screen, emit {"action":"done"} immediately instead of repeating '
                    "wait; otherwise execute the next step now."
                )
            else:
                lines.append(
                    "Verify Recent receipts against the full Goal: if any requested step (such "
                    "as typing text, pressing Enter, scrolling, or clicking a result) is still "
                    "pending, output the next concise action instruction; if the goal is already "
                    "visibly complete on screen, output <|silent|>."
                )
        return "\n".join(lines)

    def _format_delta_turn(
        self,
        ctx: TurnContext,
        effective_goal: str,
        *,
        last_goal: str,
        has_speech: bool,
        mode: DuplexMode | None = None,
        omit_ax_tree: bool = False,
    ) -> str:
        steering = ctx.steering_text.strip()
        if ctx.passive_frame and not steering and not has_speech:
            return ""
        effective_mode = mode or self.settings.mode
        lines: list[str] = []
        cleaned_goal = effective_goal.strip()
        if cleaned_goal and cleaned_goal != last_goal.strip():
            lines.append(f"Goal: {effective_goal}")
        lines.append(f"Step: {ctx.step}")
        lines.append(f"Foreground window: {ctx.frame.window_title or 'unknown'}")
        os_line = _format_target_os_line(ctx.platform_os)
        if os_line:
            lines.append(os_line)
        if steering:
            lines.append(f"[Live user steering]: {steering}")
            lines.append(
                "Action required: follow the [Live user steering] instruction immediately. "
                "Do NOT output <|silent|>."
            )
        if ctx.extra_instructions:
            lines.append(f"Constraints: {ctx.extra_instructions}")
        if not omit_ax_tree:
            ax_block = _format_duplex_ax_tree(
                ctx.frame.ax_tree, skydive_17=self._uses_skydive_17(effective_mode)
            )
            if ax_block:
                lines.append(ax_block)
        if ctx.history:
            if self._uses_skydive_17(effective_mode):
                lines.append(
                    "Recent command: "
                    f"{format_history_entry_skydive(ctx.history[-1], platform_os=ctx.platform_os)}"
                )
            else:
                lines.append(f"Recent receipt: {json.dumps(ctx.history[-1], ensure_ascii=False)}")
        unchanged_last = not ctx.suppress_unchanged_warning and last_mutating_action_unchanged(
            ctx.history
        )
        if not steering and unchanged_last:
            if self._uses_skydive_17(effective_mode):
                lines.append(UNCHANGED_ACTION_WARNING)
            else:
                lines.append(
                    "Warning: the last action produced NO screen or foreground window change. "
                    "Check Foreground window and focus/activate the target app (click its visible "
                    "window or use open_app) instead of repeating wait."
                )
        elif not steering and (ctx.history or ctx.step >= 2):
            if self._uses_skydive_17(effective_mode):
                lines.append(
                    "If the goal is already visibly complete on screen, emit `stop` immediately "
                    "(do NOT repeat `sleep`/`wait`)."
                )
            elif effective_mode == "single":
                lines.append(
                    "If the goal is already visibly complete on screen, emit "
                    '{"action":"done"} immediately instead of repeating wait.'
                )
        return "\n".join(lines)

    async def _send_aura_inputs(
        self, ws: Any, ctx: TurnContext, *, video_frames: list[str], upload_audio: bool
    ) -> None:
        audio = ctx.audio_pcm16 if upload_audio else None
        has_speech = _has_speech_audio(audio)
        audio_b64 = (
            base64.b64encode(audio).decode("ascii")
            if has_speech and audio
            else _AURA_SILENT_PAD_B64
        )
        await _send_json(
            ws,
            {
                "type": "input_audio_buffer.append",
                "audio": audio_b64,
                "format": "pcm16",
                "sample_rate_hz": _AURA_SAMPLE_RATE_HZ,
                "is_speech": has_speech,
                "video_frames": video_frames,
            },
        )
        await _send_json(ws, {"type": "input_audio_buffer.commit", "create_response": True})

    async def _send_tdm_inputs(
        self, ws: Any, ctx: TurnContext, *, user_text: str, frame_b64: str, upload_audio: bool
    ) -> None:
        # Single latest visual frame (1f) for minimal prefill latency.
        await _send_json(
            ws,
            {
                "type": "input_video_frame.append",
                "mime_type": "image/jpeg",
                "image": frame_b64,
                "width": ctx.frame.width,
                "height": ctx.frame.height,
            },
        )
        if upload_audio and ctx.audio_pcm16:
            await _send_json(
                ws,
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(ctx.audio_pcm16).decode("ascii"),
                },
            )
            await _send_json(ws, {"type": "input_audio_buffer.commit"})
        await _send_json(
            ws,
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": user_text}],
                },
            },
        )
        await _send_json(
            ws,
            {
                "type": "response.create",
                "response": {
                    "modalities": list(_SILENT_MODALITIES),
                    "temperature": self.settings.temperature,
                    "max_output_tokens": self.settings.max_tokens,
                },
            },
        )

    async def _open_ws(self) -> Any:
        headers: dict[str, str] = {}
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        ws_conn = websockets.connect(
            self.settings.ws_url,
            additional_headers=headers,
            open_timeout=self.settings.connect_timeout_s,
        )
        if hasattr(ws_conn, "process_redirect"):
            ws_conn.process_redirect = lambda exc: exc  # type: ignore[method-assign]
        return await ws_conn

    async def _evict_and_close(self, session_id: str, sess: _PersistentDuplexSession) -> None:
        sess.closed = True
        sess.in_flight = False
        sess.cancel_requested = False
        if session_id and self._sessions.get(session_id) is sess:
            self._sessions.pop(session_id, None)
        ws = sess.ws
        sess.ws = None
        if ws is not None:
            await _close_ws(ws)

    @staticmethod
    def _can_reuse_session(
        sess: _PersistentDuplexSession,
        *,
        revision: int,
        mode: DuplexMode,
        max_turns: int,
    ) -> bool:
        return (
            not sess.closed
            and sess.revision == revision
            and sess.mode == mode
            and sess.turns_used < max_turns
            and sess.ax_tree_turns < _MAX_PERSISTENT_AX_TURNS
        )

    async def _get_or_create_session(
        self, session_id: str, revision: int, mode: DuplexMode
    ) -> _PersistentDuplexSession:
        existing = self._sessions.get(session_id)
        max_turns = max(1, self.settings.max_session_turns)
        if existing is not None and self._can_reuse_session(
            existing, revision=revision, mode=mode, max_turns=max_turns
        ):
            return existing
        sess = _PersistentDuplexSession(ws=None, revision=revision, mode=mode)
        pending = self._pending_video_rings.pop(session_id, None)
        if existing is None and pending is not None:
            pending_ring, pending_digest = pending
            sess.video_ring = deque(pending_ring, maxlen=2)
            sess.last_video_digest = pending_digest
        self._sessions[session_id] = sess
        if existing is not None:
            existing.closed = True
            existing.in_flight = False
            old_ws = existing.ws
            existing.ws = None
            if old_ws is not None:
                await _close_ws(old_ws)
        return sess

    async def _ensure_session_ws(self, session_id: str, sess: _PersistentDuplexSession) -> Any:
        if sess.ws is not None:
            return sess.ws
        try:
            ws = await self._open_ws()
        except asyncio.CancelledError:
            await self._evict_and_close(session_id, sess)
            raise
        except asyncio.TimeoutError as exc:
            await self._evict_and_close(session_id, sess)
            raise PlannerError("Duplex realtime turn timed out") from exc
        except Exception as exc:
            await self._evict_and_close(session_id, sess)
            raise PlannerError(f"Duplex realtime connection failed: {exc}") from exc
        if sess.closed or self._sessions.get(session_id) is not sess:
            await _close_ws(ws)
            raise PlannerError("Duplex session closed while connecting")
        sess.ws = ws
        return ws

    async def _cancel_and_drain(
        self, sess: _PersistentDuplexSession, state: _TurnReceiveState
    ) -> bool:
        """Best-effort `response.cancel` + short drain until a clean terminal event."""
        if sess.closed or sess.ws is None:
            return False
        if not sess.cancel_requested:
            sess.cancel_requested = True
            try:
                await asyncio.wait_for(
                    _send_json(sess.ws, {"type": "response.cancel"}), timeout=0.2
                )
            except Exception:
                return False
        deadline = time.monotonic() + _CANCEL_DRAIN_TIMEOUT_S
        while time.monotonic() < deadline:
            if sess.closed:
                return False
            remaining = max(0.02, deadline - time.monotonic())
            try:
                raw = await asyncio.wait_for(sess.ws.recv(), timeout=remaining)
                msg = _decode_ws_json(raw)
                mtype = _extract_event_type(msg)
                rid = _extract_response_id(msg)
            except Exception:
                return False
            if rid is not None:
                if rid in sess.retired_response_ids:
                    return False
                state.turn_response_ids.add(rid)
            if mtype in _AUDIO_DELTA_EVENTS or mtype == "error":
                return False
            if mtype in _TEXT_DELTA_EVENTS:
                if not isinstance(msg.get("delta"), str):
                    return False
                continue
            if mtype in _TEXT_DONE_EVENTS:
                try:
                    _extract_text_done_payload(msg, mtype)
                except PlannerError:
                    return False
                continue
            if mtype in _ASR_EVENTS:
                try:
                    _extract_asr_transcript(msg)
                except PlannerError:
                    return False
                continue
            if mtype in _LISTEN_EVENTS or mtype == "response.cancelled":
                return not sess.closed
            if mtype in _DONE_EVENTS:
                resp = msg.get("response")
                raw_status = resp.get("status") if isinstance(resp, dict) else None
                status = raw_status.strip().lower() if isinstance(raw_status, str) else ""
                return status in {"cancelled", "completed"} and not sess.closed
            if mtype in _FAILED_EVENTS:
                return False
        return False

    async def _finish_session_turn(
        self,
        session_id: str,
        sess: _PersistentDuplexSession,
        effective_goal: str,
        *,
        retired_ids: set[str] | None = None,
        sent_ax: bool = False,
        ax_key: str | None = None,
        window_title: str | None = None,
    ) -> None:
        if retired_ids:
            sess.retired_response_ids.update(retired_ids)
        sess.turns_used += 1
        if sent_ax:
            sess.ax_tree_turns += 1
        if ax_key is not None:
            sess.last_ax_key = ax_key
        if window_title is not None:
            sess.last_window_title = window_title
        if effective_goal.strip():
            sess.last_goal = effective_goal.strip()
        sess.in_flight = False
        sess.cancel_requested = False
        if (
            sess.closed
            or self._sessions.get(session_id) is not sess
            or len(sess.retired_response_ids) > _MAX_RETIRED_RESPONSE_IDS
        ):
            await self._evict_and_close(session_id, sess)

    async def _handle_turn_cancelled(
        self,
        session_id: str,
        sess: _PersistentDuplexSession,
        state: _TurnReceiveState,
    ) -> None:
        if sess.in_flight and not sess.closed and sess.ws is not None:
            drained = False
            try:
                drained = await self._cancel_and_drain(sess, state)
            except BaseException:
                drained = False
            if drained and not sess.closed and self._sessions.get(session_id) is sess:
                await self._finish_session_turn(
                    session_id,
                    sess,
                    "",
                    retired_ids=state.turn_response_ids,
                    sent_ax=state.sent_ax_tree,
                    ax_key="",
                    window_title=state.next_window_title,
                )
                return
        await self._evict_and_close(session_id, sess)

    async def _execute_ws_turn(
        self,
        ws: Any,
        ctx: TurnContext,
        *,
        mode: DuplexMode,
        effective_goal: str,
        upload_audio: bool,
        force_respond: bool | None,
        incremental: bool,
        last_goal: str,
        state: _TurnReceiveState,
        deadline: float,
        sess: _PersistentDuplexSession | None = None,
    ) -> tuple[str, str]:
        is_aura = self.settings.profile == "aura_silent"
        has_speech = (
            bool(upload_audio and _has_speech_audio(ctx.audio_pcm16))
            if is_aura
            else bool(upload_audio and ctx.audio_pcm16)
        )
        has_steering = bool(ctx.steering_text.strip())
        ax_allowed = (not ctx.passive_frame) or has_steering or (incremental and has_speech)
        cleaned_ax = sanitize_ax_tree_for_prompt(ctx.frame.ax_tree) if ax_allowed else ""
        window_title = ctx.frame.window_title or ""
        ax_key = _ax_tree_state_key(window_title, cleaned_ax)
        omit_ax = bool(incremental and sess is not None and ax_key and ax_key == sess.last_ax_key)
        sent_ax = bool(cleaned_ax and not omit_ax)
        state.next_window_title = window_title
        if ax_allowed:
            state.next_ax_key = ax_key
        else:
            state.next_ax_key = (
                sess.last_ax_key
                if (sess is not None and window_title == sess.last_window_title)
                else ""
            )
        user_text = (
            self._format_delta_turn(
                ctx,
                effective_goal,
                last_goal=last_goal,
                has_speech=has_speech,
                mode=mode,
                omit_ax_tree=omit_ax,
            )
            if incremental
            else self._format_user_turn(ctx, effective_goal, mode=mode)
        )
        if ctx.passive_frame and not has_steering and not has_speech:
            effective_force_respond: bool | None = False
        elif has_steering:
            effective_force_respond = True
        else:
            effective_force_respond = force_respond
        video_frames = [item for item in self._collect_video_frames(sess, ctx.frame) if item]
        if not video_frames:
            raise PlannerError("Cannot run duplex vision turn without a valid video frame")
        state.sent_ax_tree = sent_ax
        if is_aura or not incremental:
            await _send_json(
                ws,
                self._build_session_update(
                    mode=mode,
                    user_text=user_text,
                    force_respond=effective_force_respond,
                    incremental=incremental and is_aura,
                ),
            )
            await self._await_session_updated(ws, deadline=deadline, sess=sess)
        if is_aura:
            await self._send_aura_inputs(
                ws, ctx, video_frames=video_frames, upload_audio=upload_audio
            )
        else:
            await self._send_tdm_inputs(
                ws, ctx, user_text=user_text, frame_b64=video_frames[-1], upload_audio=upload_audio
            )
        if sess is not None:
            sess.in_flight = True
        return await self._collect_turn_response(ws, deadline=deadline, state=state, sess=sess)

    async def _run_ephemeral_turn(
        self,
        ctx: TurnContext,
        *,
        mode: DuplexMode,
        effective_goal: str,
        upload_audio: bool,
        force_respond: bool | None,
        deadline: float,
    ) -> tuple[str, str]:
        ws: Any = None
        try:
            ws = await self._open_ws()
            return await self._execute_ws_turn(
                ws,
                ctx,
                mode=mode,
                effective_goal=effective_goal,
                upload_audio=upload_audio,
                force_respond=force_respond,
                incremental=False,
                last_goal="",
                state=_TurnReceiveState(),
                deadline=deadline,
            )
        except asyncio.TimeoutError as exc:
            raise PlannerError("Duplex realtime turn timed out") from exc
        except PlannerError:
            raise
        except Exception as exc:
            raise PlannerError(f"Duplex realtime connection failed: {exc}") from exc
        finally:
            if ws is not None:
                await _close_ws(ws)

    async def _run_persistent_turn(
        self,
        ctx: TurnContext,
        *,
        mode: DuplexMode,
        effective_goal: str,
        upload_audio: bool,
        force_respond: bool | None,
        deadline: float,
    ) -> tuple[str, str]:
        rebuilt = False
        max_turns = max(1, self.settings.max_session_turns)
        while True:
            sess = await self._get_or_create_session(ctx.session_id, ctx.revision, mode)
            async with sess.lock:
                if sess.closed or self._sessions.get(ctx.session_id) is not sess:
                    continue
                if not self._can_reuse_session(
                    sess, revision=ctx.revision, mode=mode, max_turns=max_turns
                ):
                    await self._evict_and_close(ctx.session_id, sess)
                    continue
                ws = await self._ensure_session_ws(ctx.session_id, sess)
                reusing = sess.turns_used >= 1
                state = _TurnReceiveState()
                try:
                    raw_text, asr_text = await self._execute_ws_turn(
                        ws,
                        ctx,
                        mode=mode,
                        effective_goal=effective_goal,
                        upload_audio=upload_audio,
                        force_respond=force_respond,
                        incremental=reusing,
                        last_goal=sess.last_goal,
                        state=state,
                        deadline=deadline,
                        sess=sess,
                    )
                except asyncio.CancelledError:
                    await self._handle_turn_cancelled(ctx.session_id, sess, state)
                    raise
                except _TurnCancelledByClient as exc:
                    await self._finish_session_turn(
                        ctx.session_id,
                        sess,
                        "",
                        retired_ids=state.turn_response_ids,
                        sent_ax=state.sent_ax_tree,
                        ax_key="",
                        window_title=state.next_window_title,
                    )
                    raise PlannerError("Duplex turn cancelled") from exc
                except asyncio.TimeoutError as exc:
                    await self._evict_and_close(ctx.session_id, sess)
                    raise PlannerError("Duplex realtime turn timed out") from exc
                except (websockets.ConnectionClosed, OSError) as exc:
                    was_closed = sess.closed
                    await self._evict_and_close(ctx.session_id, sess)
                    if not was_closed and reusing and not rebuilt and not state.saw_response_event:
                        rebuilt = True
                        continue
                    raise PlannerError(f"Duplex realtime connection failed: {exc}") from exc
                except PlannerError:
                    await self._evict_and_close(ctx.session_id, sess)
                    raise
                except Exception as exc:
                    await self._evict_and_close(ctx.session_id, sess)
                    raise PlannerError(f"Duplex realtime connection failed: {exc}") from exc

                await self._finish_session_turn(
                    ctx.session_id,
                    sess,
                    effective_goal,
                    retired_ids=state.turn_response_ids,
                    sent_ax=state.sent_ax_tree,
                    ax_key=state.next_ax_key,
                    window_title=state.next_window_title,
                )
                return raw_text, asr_text

    async def _run_realtime_turn(
        self, ctx: TurnContext, *, mode: DuplexMode, force_respond: bool | None = None
    ) -> tuple[str, str]:
        """Execute one Realtime WS turn and return `(raw_text, asr_text)`."""
        effective_goal, upload_audio = self._resolve_turn_text(ctx)
        deadline = time.monotonic() + self.settings.turn_timeout_s
        if self._is_persistent_eligible(ctx):
            return await self._run_persistent_turn(
                ctx,
                mode=mode,
                effective_goal=effective_goal,
                upload_audio=upload_audio,
                force_respond=force_respond,
                deadline=deadline,
            )
        return await self._run_ephemeral_turn(
            ctx,
            mode=mode,
            effective_goal=effective_goal,
            upload_audio=upload_audio,
            force_respond=force_respond,
            deadline=deadline,
        )

    async def _await_session_updated(
        self,
        ws: Any,
        *,
        deadline: float,
        sess: _PersistentDuplexSession | None = None,
    ) -> None:
        """Wait for `session.updated` while skipping benign notices (`session.created`, `rate_limits.updated`).

        On reused persistent sessions (`sess is not None and sess.turns_used > 0`), safely drains
        bounded stale terminal events (`_DONE_EVENTS | _LISTEN_EVENTS | _FAILED_EVENTS`) left over
        from an interleaved prior turn as long as no new `response.created` has appeared. On cold
        connections (`sess is None or sess.turns_used == 0`), or for any audio/text output or new
        response event, fails fast before uploading frame/audio.
        """
        update_deadline = min(deadline, time.monotonic() + min(5.0, self.settings.turn_timeout_s))
        is_reused = sess is not None and sess.turns_used > 0
        saw_new_response_created = False
        stale_drains = 0
        while time.monotonic() < update_deadline:
            remaining = max(0.05, update_deadline - time.monotonic())
            msg = _decode_ws_json(await _recv_ws_frame(ws, timeout=remaining))
            mtype = _extract_event_type(msg)
            if mtype == "session.updated":
                if self.settings.profile == "aura_silent":
                    _validate_aura_session_updated(msg.get("session"))
                return
            if mtype == "response.created":
                if not is_reused:
                    raise PlannerError(
                        "Duplex server emitted premature output (response.created) "
                        "before session confirmation"
                    )
                rid = _extract_response_id(msg)
                if rid is None or sess is None or rid not in sess.retired_response_ids:
                    saw_new_response_created = True
                continue
            if mtype in _PREMATURE_RESPONSE_EVENTS:
                if (
                    is_reused
                    and sess is not None
                    and not saw_new_response_created
                    and mtype in _STALE_TERMINAL_EVENTS
                    and stale_drains < _MAX_STALE_TERMINAL_DRAINS
                ):
                    rid = _extract_response_id(msg)
                    if rid is not None:
                        sess.retired_response_ids.add(rid)
                    stale_drains += 1
                    continue
                raise PlannerError(
                    f"Duplex server emitted premature output ({mtype}) before session confirmation"
                )
            if mtype == "error":
                raise PlannerError(f"Duplex session.update failed: {msg}")
        raise PlannerError("Timed out waiting for duplex session.updated acknowledgement")

    async def _collect_turn_response(
        self,
        ws: Any,
        *,
        deadline: float,
        state: _TurnReceiveState | None = None,
        sess: _PersistentDuplexSession | None = None,
    ) -> tuple[str, str]:
        chunks_by_id: dict[str | None, list[str]] = {}
        seen_text_ids: set[str] = set()
        retired_ids = sess.retired_response_ids if sess is not None else set()
        active_response_id: str | None = None
        asr_text = ""

        while time.monotonic() < deadline:
            remaining = max(0.05, deadline - time.monotonic())
            raw = await _recv_ws_frame(ws, timeout=remaining, state=state)
            if state is not None:
                state.saw_response_event = True
            msg = _decode_ws_json(raw)
            mtype = _extract_event_type(msg)

            rid: str | None = None
            if mtype in _RESPONSE_BOUND_EVENTS:
                rid = _record_event_response_id(
                    msg,
                    mtype=mtype,
                    active_response_id=active_response_id,
                    retired_ids=retired_ids,
                    state=state,
                )

            if mtype == "response.created":
                if rid is not None:
                    active_response_id = rid
            elif mtype in _ASR_EVENTS:
                asr_text = _extract_asr_transcript(msg) or asr_text
            elif mtype in _AUDIO_DELTA_EVENTS:
                raise PlannerError(
                    f"Duplex server emitted unexpected audio ({mtype}) on text-only session"
                )
            elif mtype in _LISTEN_EVENTS:
                if any(chunks_by_id.values()):
                    raise PlannerError("Duplex server returned to listen after partial text")
                return "", asr_text
            elif mtype in _TEXT_DELTA_EVENTS:
                delta = msg.get("delta")
                if not isinstance(delta, str):
                    raise PlannerError(f"Duplex text event {mtype!r} missing string 'delta'")
                if delta:
                    if rid is not None:
                        seen_text_ids.add(rid)
                    chunks_by_id.setdefault(rid, []).append(delta)
            elif mtype in _TEXT_DONE_EVENTS:
                _apply_text_done_event(msg, mtype, chunks_by_id, seen_text_ids)
            elif mtype in _DONE_EVENTS:
                if sess is not None and sess.cancel_requested:
                    resp_obj = msg.get("response")
                    raw_status = resp_obj.get("status") if isinstance(resp_obj, dict) else None
                    if isinstance(raw_status, str) and raw_status.strip().lower() == "cancelled":
                        raise _TurnCancelledByClient()
                return _finalize_done_event(msg, chunks_by_id, seen_text_ids), asr_text
            elif mtype in _FAILED_EVENTS:
                if mtype == "response.cancelled" and sess is not None and sess.cancel_requested:
                    raise _TurnCancelledByClient()
                raise PlannerError(f"Duplex response interrupted ({mtype}): {msg}")
            elif mtype == "error":
                raise PlannerError(f"Duplex server error: {msg}")

        raise PlannerError("Duplex realtime turn timed out waiting for response.done")

    def _record_asr_and_goal(
        self, ctx: TurnContext, asr_text: str, latest_asr: str
    ) -> tuple[str, str | None, str]:
        if asr_text:
            latest_asr = asr_text
            if ctx.utterance_id:
                self.utterance_cache.put(ctx.session_id, ctx.revision, ctx.utterance_id, asr_text)
        cached_asr = self.utterance_cache.get(ctx.session_id, ctx.revision, ctx.utterance_id)
        return latest_asr, cached_asr, (latest_asr or cached_asr or ctx.goal).strip()

    def _make_result(
        self,
        action: DesktopAction,
        *,
        t0: float,
        raw_text: str,
        model: str | None = None,
    ) -> PlannerResult:
        return PlannerResult(
            action=action,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            model=model or self.settings.model,
            raw_text=raw_text,
        )

    async def _plan_dual_grounding(
        self,
        ctx: TurnContext,
        *,
        cleaned_text: str,
        effective_goal: str,
        t0: float,
    ) -> PlannerResult:
        if self.grounding_planner is None:
            raise PlannerError("Duplex mode='dual' requires a configured grounding_planner")
        steering = ctx.steering_text.strip()
        enriched_goal = cleaned_text or steering or effective_goal
        extra = ctx.extra_instructions
        if effective_goal and effective_goal != enriched_goal:
            note = f"Original user goal: {effective_goal}"
            extra = f"{extra}\n{note}".strip() if extra else note
        if steering and steering not in enriched_goal:
            steer_note = f"[Live user steering]: {steering}"
            extra = f"{extra}\n{steer_note}".strip() if extra else steer_note
        grounded_frame = (
            replace(ctx.frame, ax_tree="")
            if (ctx.passive_frame and not steering and ctx.frame.ax_tree)
            else ctx.frame
        )
        grounded_ctx = replace(
            ctx,
            goal=enriched_goal,
            frame=grounded_frame,
            extra_instructions=extra,
            duplex_mode="",
            steering_text=ctx.steering_text,
        )
        grounded = await self.grounding_planner.plan(grounded_ctx)
        return self._make_result(
            grounded.action,
            t0=t0,
            raw_text=grounded.raw_text,
            model=f"{self.settings.model}+{grounded.model}",
        )

    def _parse_single_action(
        self,
        cleaned_text: str,
        *,
        mode: DuplexMode,
        platform_os: str,
        initial_pos: NormCoord | None = None,
    ) -> DesktopAction:
        if self._uses_skydive_17(mode):
            return parse_skydive_to_desktop_action(
                cleaned_text,
                platform_os=platform_os,
                initial_pos=initial_pos,
            )
        return parse_action_payload(cleaned_text)

    def _parse_retry_note(self, exc: ProtocolError, *, mode: DuplexMode) -> str:
        if self._uses_skydive_17(mode):
            return (
                f"Previous output failed Skydive-17 validation ({exc}). "
                "Output ONLY valid Skydive-17 command line(s) with integer coordinates in "
                "[0, 1000] (always `move X,Y` before `click`/`drag`), zero JSON and zero prose. "
                "If the goal is already completed on the current screen, output ONLY `stop`."
            )
        return (
            f"Previous output failed schema validation ({exc}). "
            "Respond with ONLY one valid mysky.v1 JSON action object using integer "
            "coordinates in [0, 1000]. "
            'If the goal is already completed on the current screen, output {"action": "done"}.'
        )

    async def _execute_audio_stream_ws_turn(
        self,
        ws: Any,
        ctx: TurnContext,
        *,
        mode: DuplexMode,
        audio_bytes: bytes,
        sample_rate_hz: int,
        incremental: bool,
        state: _TurnReceiveState,
        deadline: float,
        sess: _PersistentDuplexSession,
    ) -> tuple[str, str]:
        ring_frames = [item for item in self._collect_video_frames(sess, ctx.frame) if item]
        if not ring_frames:
            raise PlannerError("Cannot stream native audio without a valid video frame")
        await _send_json(
            ws,
            self._build_session_update(
                mode=mode,
                user_text="",
                force_respond=True,
                incremental=incremental,
            ),
        )
        await self._await_session_updated(ws, deadline=deadline, sess=sess)
        latest_frame_b64 = ring_frames[-1]
        chunk_bytes = max(2, int(sample_rate_hz * _AURA_AUDIO_CHUNK_SECONDS) * 2)
        for idx, offset in enumerate(range(0, len(audio_bytes), chunk_bytes)):
            chunk = audio_bytes[offset : offset + chunk_bytes]
            chunk_frames = ring_frames if idx == 0 else [latest_frame_b64]
            await _send_json(
                ws,
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(chunk).decode("ascii"),
                    "format": "pcm16",
                    "sample_rate_hz": sample_rate_hz,
                    "is_speech": True,
                    "video_frames": chunk_frames,
                },
            )
        await _send_json(ws, {"type": "input_audio_buffer.commit", "is_speech": True})
        sess.in_flight = True
        return await self._collect_turn_response(ws, deadline=deadline, state=state, sess=sess)

    async def _run_persistent_audio_turn(
        self,
        ctx: TurnContext,
        *,
        mode: DuplexMode,
        audio_bytes: bytes,
        sample_rate_hz: int,
        deadline: float,
    ) -> tuple[str, str]:
        rebuilt = False
        max_turns = max(1, self.settings.max_session_turns)
        while True:
            sess = await self._get_or_create_session(ctx.session_id, ctx.revision, mode)
            async with sess.lock:
                if sess.closed or self._sessions.get(ctx.session_id) is not sess:
                    continue
                if not self._can_reuse_session(
                    sess, revision=ctx.revision, mode=mode, max_turns=max_turns
                ):
                    await self._evict_and_close(ctx.session_id, sess)
                    continue
                ws = await self._ensure_session_ws(ctx.session_id, sess)
                reusing = sess.turns_used >= 1
                state = _TurnReceiveState(next_window_title=ctx.frame.window_title or "")
                try:
                    raw_text, asr_text = await self._execute_audio_stream_ws_turn(
                        ws,
                        ctx,
                        mode=mode,
                        audio_bytes=audio_bytes,
                        sample_rate_hz=sample_rate_hz,
                        incremental=reusing,
                        state=state,
                        deadline=deadline,
                        sess=sess,
                    )
                except asyncio.CancelledError:
                    await self._handle_turn_cancelled(ctx.session_id, sess, state)
                    raise
                except _TurnCancelledByClient as exc:
                    await self._finish_session_turn(
                        ctx.session_id,
                        sess,
                        "",
                        retired_ids=state.turn_response_ids,
                        sent_ax=False,
                        ax_key="",
                        window_title=state.next_window_title,
                    )
                    raise PlannerError("Duplex turn cancelled") from exc
                except asyncio.TimeoutError as exc:
                    await self._evict_and_close(ctx.session_id, sess)
                    raise PlannerError("Duplex realtime turn timed out") from exc
                except (websockets.ConnectionClosed, OSError) as exc:
                    was_closed = sess.closed
                    await self._evict_and_close(ctx.session_id, sess)
                    if not was_closed and reusing and not rebuilt and not state.saw_response_event:
                        rebuilt = True
                        continue
                    raise PlannerError(f"Duplex realtime connection failed: {exc}") from exc
                except PlannerError:
                    await self._evict_and_close(ctx.session_id, sess)
                    raise
                except Exception as exc:
                    await self._evict_and_close(ctx.session_id, sess)
                    raise PlannerError(f"Duplex realtime connection failed: {exc}") from exc

                await self._finish_session_turn(
                    ctx.session_id,
                    sess,
                    "",
                    retired_ids=state.turn_response_ids,
                    sent_ax=False,
                    ax_key="",
                    window_title=state.next_window_title,
                )
                return raw_text, asr_text

    async def stream_audio_turn(
        self,
        ctx: TurnContext,
        *,
        pcm16: bytes,
        sample_rate_hz: int = 16000,
    ) -> tuple[str, PlannerResult | None]:
        """Stream PCM16 speech natively over the persistent Realtime WS and decode Stage-0/1."""
        if not self.supports_native_audio_stream():
            raise PlannerError(
                "Native audio streaming requires aura_silent profile with "
                "persistent_session and native_audio_input enabled"
            )
        if sample_rate_hz <= 0:
            raise PlannerError(f"Invalid sample_rate_hz for native audio stream: {sample_rate_hz}")
        sid = (ctx.session_id or "").strip()
        if not sid or sid == "stateless":
            raise PlannerError("Native audio streaming requires a stateful session_id")
        if not pcm16 or len(pcm16) < 2:
            return "", None

        t0 = time.perf_counter()
        effective_mode = self._resolve_turn_mode(ctx)
        aligned_len = len(pcm16) - (len(pcm16) % 2)
        audio_bytes = pcm16[:aligned_len]
        deadline = time.monotonic() + self.settings.turn_timeout_s

        await self.cancel_inflight(sid)
        raw_text, asr_text = await self._run_persistent_audio_turn(
            ctx,
            mode=effective_mode,
            audio_bytes=audio_bytes,
            sample_rate_hz=sample_rate_hz,
            deadline=deadline,
        )
        transcript = asr_text.strip()
        if not transcript:
            return "", None
        if is_stop_phrase(transcript):
            return transcript, None
        if should_suppress_transcript(transcript, active=bool(ctx.goal)):
            return transcript, None
        if ctx.utterance_id:
            self.utterance_cache.put(ctx.session_id, ctx.revision, ctx.utterance_id, transcript)

        def _mark_goal_sent() -> None:
            cur_sess = self._sessions.get(sid)
            if cur_sess is not None and not cur_sess.closed:
                cur_sess.last_goal = transcript

        cleaned_text = strip_duplex_control_tags(raw_text)
        if is_silent_output(cleaned_text):
            return (
                transcript,
                self._make_result(
                    DesktopAction(kind=ActionKind.NOOP, reason="duplex_silent_gate"),
                    t0=t0,
                    raw_text=raw_text,
                ),
            )

        if effective_mode == "dual":
            _mark_goal_sent()
            grounded = await self._plan_dual_grounding(
                ctx, cleaned_text=cleaned_text, effective_goal=transcript, t0=t0
            )
            return transcript, grounded

        try:
            action = self._parse_single_action(
                cleaned_text,
                mode=effective_mode,
                platform_os=ctx.platform_os,
                initial_pos=ctx.last_pointer_coord,
            )
            _mark_goal_sent()
            return transcript, self._make_result(action, t0=t0, raw_text=raw_text)
        except ProtocolError as exc:
            retry_note = self._parse_retry_note(exc, mode=effective_mode)
            retry_ctx = _build_retry_ctx(
                ctx,
                retry_note=retry_note,
                effective_goal=transcript,
                drop_audio=True,
            )
            retry_raw, _ = await self._run_realtime_turn(
                retry_ctx, mode=effective_mode, force_respond=True
            )
            retry_cleaned = strip_duplex_control_tags(retry_raw)
            if is_silent_output(retry_cleaned):
                return (
                    transcript,
                    self._make_result(
                        DesktopAction(kind=ActionKind.NOOP, reason="duplex_silent_gate"),
                        t0=t0,
                        raw_text=retry_raw,
                    ),
                )
            try:
                retry_action = self._parse_single_action(
                    retry_cleaned,
                    mode=effective_mode,
                    platform_os=ctx.platform_os,
                    initial_pos=ctx.last_pointer_coord,
                )
            except ProtocolError:
                return transcript, None
            return transcript, self._make_result(retry_action, t0=t0, raw_text=retry_raw)

    def _resolve_silent_turn(
        self,
        ctx: TurnContext,
        *,
        effective_mode: DuplexMode,
        effective_goal: str,
        steering: str,
        is_passive_only: bool,
        has_progress: bool,
        has_asr: bool,
        silent_retried: bool,
    ) -> tuple[str | None, TurnContext | None]:
        """Return `(dual_fallback_text, retry_ctx)` for a silent turn; `(None, None)` means NOOP."""
        if is_passive_only:
            return None, None
        explicit_active_goal = bool(steering) or (ctx.step >= 1 and bool(effective_goal))
        if not explicit_active_goal:
            return None, None
        if effective_mode == "dual":
            return steering or effective_goal, None
        if (not has_progress or bool(steering)) and not silent_retried:
            if steering:
                retry_note = (
                    _SKYDIVE_STEER_SILENT_RETRY_NOTE
                    if self._uses_skydive_17(effective_mode)
                    else _STEER_SILENT_RETRY_NOTE
                )
            else:
                retry_note = (
                    _SKYDIVE_SILENT_RETRY_NOTE
                    if self._uses_skydive_17(effective_mode)
                    else _SILENT_RETRY_NOTE
                )
            return None, _build_retry_ctx(
                ctx,
                retry_note=retry_note,
                effective_goal=effective_goal,
                drop_audio=has_asr,
            )
        return None, None

    async def plan(self, ctx: TurnContext) -> PlannerResult:
        t0 = time.perf_counter()
        effective_mode = self._resolve_turn_mode(ctx)
        max_parse_retries = (
            0 if effective_mode == "dual" else max(0, self.settings.max_parse_retries)
        )
        steering = ctx.steering_text.strip()
        is_passive_only = bool(ctx.passive_frame and not steering)
        has_progress = _has_succeeded_mutating_history(ctx.history)
        turn_ctx = ctx
        latest_asr = ""
        last_exc: ProtocolError | None = None
        parse_attempts = 0
        silent_retried = False
        force_respond_override: bool | None = (
            False if is_passive_only else (True if steering else None)
        )

        while True:
            raw_text, asr_text = await self._run_realtime_turn(
                turn_ctx, mode=effective_mode, force_respond=force_respond_override
            )
            latest_asr, cached_asr, effective_goal = self._record_asr_and_goal(
                ctx, asr_text, latest_asr
            )
            has_asr = bool(latest_asr) or cached_asr is not None

            cleaned_text = strip_duplex_control_tags(raw_text)
            if is_silent_output(cleaned_text):
                dual_text, retry_ctx = self._resolve_silent_turn(
                    ctx,
                    effective_mode=effective_mode,
                    effective_goal=effective_goal,
                    steering=steering,
                    is_passive_only=is_passive_only,
                    has_progress=has_progress,
                    has_asr=has_asr,
                    silent_retried=silent_retried,
                )
                if retry_ctx is not None:
                    self._evict_session_sync(ctx.session_id)
                    silent_retried = True
                    force_respond_override = True
                    turn_ctx = retry_ctx
                    continue
                if dual_text is None:
                    return self._make_result(
                        DesktopAction(kind=ActionKind.NOOP, reason="duplex_silent_gate"),
                        t0=t0,
                        raw_text=raw_text,
                    )
                cleaned_text = dual_text

            if effective_mode == "dual":
                return await self._plan_dual_grounding(
                    ctx, cleaned_text=cleaned_text, effective_goal=effective_goal, t0=t0
                )

            try:
                action = self._parse_single_action(
                    cleaned_text,
                    mode=effective_mode,
                    platform_os=ctx.platform_os,
                    initial_pos=ctx.last_pointer_coord,
                )
                return self._make_result(action, t0=t0, raw_text=raw_text)
            except ProtocolError as exc:
                last_exc = exc
                if parse_attempts >= max_parse_retries:
                    break
                parse_attempts += 1
                retry_note = self._parse_retry_note(exc, mode=effective_mode)
                turn_ctx = _build_retry_ctx(
                    ctx,
                    retry_note=retry_note,
                    effective_goal=effective_goal,
                    drop_audio=has_asr,
                )

        if self._uses_skydive_17(effective_mode):
            raise PlannerError(
                f"Duplex model emitted invalid Skydive-17 action: {last_exc}"
            ) from last_exc
        raise PlannerError(f"Duplex model emitted invalid action JSON: {last_exc}") from last_exc


def _frame_digest_and_b64(frame: FrameRecord) -> tuple[str, str]:
    digest = frame.digest.strip() or hashlib.sha256(frame.jpeg_bytes).hexdigest()[:16]
    return digest, base64.b64encode(frame.jpeg_bytes).decode("ascii")


async def _send_json(ws: Any, payload: dict[str, Any]) -> None:
    await ws.send(json.dumps(payload))


async def _recv_ws_frame(ws: Any, *, timeout: float, state: _TurnReceiveState | None = None) -> Any:
    """Receive one WS frame with timeout; never swallows outer `CancelledError` (Py3.11 safe)."""
    loop = asyncio.get_running_loop()
    task = asyncio.ensure_future(ws.recv())
    timed_out = False

    def _on_timeout() -> None:
        nonlocal timed_out
        if not task.done():
            timed_out = True
            task.cancel()

    timer = loop.call_later(timeout, _on_timeout)
    try:
        return await task
    except asyncio.CancelledError:
        cur = asyncio.current_task()
        outer_cancelled = cur is not None and getattr(cur, "cancelling", lambda: 0)() > 0
        if timed_out and not outer_cancelled:
            raise asyncio.TimeoutError() from None
        if task.done():
            if not task.cancelled() and task.exception() is None and state is not None:
                with contextlib.suppress(Exception):
                    rid = _extract_response_id(_decode_ws_json(task.result()))
                    if rid is not None:
                        state.turn_response_ids.add(rid)
        else:
            task.cancel()
            with contextlib.suppress(BaseException):
                await task
        raise
    finally:
        timer.cancel()


def _validate_aura_session_updated(sess_obj: Any) -> None:
    """Validate `session.updated.session` for `aura_silent` without rejecting static capability echoes."""
    if not isinstance(sess_obj, dict):
        raise PlannerError(
            f"Duplex session.updated missing 'session' object for aura_silent: {sess_obj!r}"
        )
    mods = sess_obj.get("modalities")
    if (
        not isinstance(mods, list)
        or not (1 <= len(mods) <= 2)
        or not all(isinstance(m, str) for m in mods)
        or len(set(mods)) != len(mods)
        or "text" not in mods
        or not set(mods).issubset(_AURA_ALLOWED_MODALITIES)
    ):
        raise PlannerError(
            "Duplex session.updated returned invalid modalities "
            f"{mods!r} for aura_silent (must include 'text' within ['text', 'audio'])"
        )
    extra_body = sess_obj.get("extra_body")
    if isinstance(extra_body, dict) and extra_body.get("disable_tts") is False:
        raise PlannerError("Duplex session.updated reported disable_tts=False for aura_silent")


def _build_retry_ctx(
    ctx: TurnContext, *, retry_note: str, effective_goal: str, drop_audio: bool
) -> TurnContext:
    extra = f"{ctx.extra_instructions}\n{retry_note}".strip()
    audio = None if drop_audio else ctx.audio_pcm16
    return replace(ctx, goal=effective_goal, extra_instructions=extra, audio_pcm16=audio)


def _extract_asr_transcript(msg: dict[str, Any]) -> str:
    raw = msg.get("transcript") if "transcript" in msg else msg.get("text")
    if raw is not None and not isinstance(raw, str):
        raise PlannerError(f"Duplex ASR event emitted non-string transcript: {type(raw).__name__}")
    return (raw or "").strip()


def _apply_text_done_event(
    msg: dict[str, Any],
    mtype: str,
    chunks_by_id: dict[str | None, list[str]],
    seen_text_ids: set[str],
) -> None:
    rid = _extract_response_id(msg)
    if rid is not None:
        seen_text_ids.add(rid)
    raw_done = _extract_text_done_payload(msg, mtype)
    if raw_done is None:
        return
    existing = chunks_by_id.get(rid)
    if not existing and rid is None and len(seen_text_ids) == 1:
        existing = chunks_by_id.get(next(iter(seen_text_ids)))
    elif not existing and rid is not None and not (seen_text_ids - {rid}):
        existing = chunks_by_id.get(None)
    if existing:
        streamed_norm = strip_duplex_control_tags("".join(existing)).strip()
        final_norm = strip_duplex_control_tags(raw_done).strip()
        if streamed_norm != final_norm:
            raise PlannerError(f"Duplex text-done event {mtype!r} contradicted streamed deltas")
    if not chunks_by_id.get(rid) and raw_done:
        chunks_by_id.setdefault(rid, []).append(raw_done)


def _finalize_done_event(
    msg: dict[str, Any],
    chunks_by_id: dict[str | None, list[str]],
    seen_text_ids: set[str],
) -> str:
    resp_obj = msg.get("response")
    raw_status = resp_obj.get("status") if isinstance(resp_obj, dict) else None
    if not isinstance(raw_status, str) or raw_status.strip().lower() != "completed":
        raise PlannerError(
            f"Duplex response ended without explicit completed status: {raw_status!r}"
        )
    done_id = _extract_response_id(msg)
    if done_id is None:
        if seen_text_ids:
            raise PlannerError(
                f"Duplex response.done missing id for text IDs {sorted(seen_text_ids)}"
            )
        return "".join(chunks_by_id.get(None, [])).strip()
    if seen_text_ids and seen_text_ids != {done_id}:
        raise PlannerError(
            f"Duplex response ID mismatch: text IDs {sorted(seen_text_ids)} "
            f"do not match completed response {done_id!r}"
        )
    chosen = chunks_by_id.get(done_id) or (chunks_by_id.get(None, []) if not seen_text_ids else [])
    return "".join(chosen).strip()


def _extract_event_type(msg: dict[str, Any]) -> str:
    raw = msg.get("type")
    if not isinstance(raw, str) or not raw.strip():
        raise PlannerError(f"Duplex event missing valid string 'type': {raw!r}")
    return raw.strip()


def _extract_response_id(msg: dict[str, Any]) -> str | None:
    raw_top = msg.get("response_id")
    top = raw_top.strip() if isinstance(raw_top, str) and raw_top.strip() else None
    resp = msg.get("response")
    raw_nested = resp.get("id") if isinstance(resp, dict) else None
    nested = raw_nested.strip() if isinstance(raw_nested, str) and raw_nested.strip() else None
    if top is not None and nested is not None and top != nested:
        raise PlannerError(
            f"Conflicting response IDs in duplex event: response_id={top!r} vs response.id={nested!r}"
        )
    return top or nested


def _record_event_response_id(
    msg: dict[str, Any],
    *,
    mtype: str,
    active_response_id: str | None,
    retired_ids: set[str],
    state: _TurnReceiveState | None,
) -> str | None:
    rid = _extract_response_id(msg)
    if rid is None:
        return None
    if rid in retired_ids:
        raise PlannerError(
            f"Duplex event {mtype!r} referenced retired response ID {rid!r} on reused session"
        )
    if active_response_id is not None and rid != active_response_id:
        raise PlannerError(
            f"Duplex event {mtype!r} response ID {rid!r} conflicts with active response "
            f"{active_response_id!r}"
        )
    if state is not None:
        state.turn_response_ids.add(rid)
    return rid


def _extract_text_done_payload(msg: dict[str, Any], mtype: str) -> str | None:
    """Validate and extract the final text payload from a `*.done` text/transcript event."""
    fields = ("transcript", "text") if mtype in _TRANSCRIPT_DONE_EVENTS else ("text", "transcript")
    extracted: str | None = None
    for field_name in fields:
        if field_name not in msg:
            continue
        val = msg[field_name]
        if not isinstance(val, str):
            raise PlannerError(
                f"Duplex text-done event {mtype!r} emitted non-string {field_name!r} payload"
            )
        if extracted is None:
            extracted = val
    return extracted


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
