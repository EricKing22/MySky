"""Client-side screen change monitor and safe vision-action execution loop."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import contextvars
import inspect
import json
import math
import platform
import re
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum
from subprocess import (
    CalledProcessError as _SubprocessCalledProcessError,
)
from subprocess import (
    TimeoutExpired as _SubprocessTimeoutError,
)
from typing import Any, Literal

import websockets

from ..config import AppSettings, same_gateway_origin
from ..protocol import (
    READ_ONLY_ACTIONS,
    SPECULATIVE_PARTIAL_ALLOWED_KINDS,
    TERMINAL_ACTIONS,
    ActionKind,
    DesktopAction,
    ExecutionReceipt,
    FrameRecord,
    ProtocolError,
    parse_non_empty_str,
    parse_strict_int,
    summarize_action,
    truncate_ax_tree,
)
from ..runtime import DesktopRuntime, register_macos_main_loop
from ..runtime.base import DispatchAborted, WindowInfo
from ..safety import SafetyGuard
from ..skydive_dsl import desktop_action_to_skydive_program, parse_skydive_program

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CONTROL_TAG_RE = re.compile(r"<\|[^|>]+\|>")
_CODE_FENCE_EDGE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*|\s*```$")


def _format_proposal_atomic_action(reply: dict[str, Any], action: DesktopAction) -> str:
    """Return canonical Skydive-17 atomic-action DSL (never JSON/prose) for trace display."""
    raw = reply.get("raw_text")
    if isinstance(raw, str) and raw.strip():
        cleaned = _THINK_BLOCK_RE.sub("", raw)
        cleaned = _CODE_FENCE_EDGE_RE.sub("", cleaned.strip()).strip()
        if cleaned.lower() in {"<|silent|>", "silent"}:
            return "silent"
        cleaned = _CONTROL_TAG_RE.sub("", cleaned).strip()
        if cleaned:
            with contextlib.suppress(ProtocolError):
                program = parse_skydive_program(
                    cleaned,
                    allow_markdown_fence=True,
                    require_balanced_release=False,
                )
                if program.silent:
                    return "silent"
                rendered = program.to_text().strip()
                if rendered:
                    return rendered[:2000]
    with contextlib.suppress(Exception):
        program = desktop_action_to_skydive_program(action)
        if program.silent:
            return "silent"
        rendered = program.to_text().strip()
        if rendered:
            return rendered[:2000]
    return ""


class _DispatchOutcome(str, Enum):
    DISPATCHED = "dispatched"
    CANCELLED = "cancelled"
    BLOCKED = "blocked"
    PREEMPTED = "preempted"


class _DispatchPreempted(DispatchAborted):
    """Raised mid-dispatch when live barge-in or steering preempts before input lands."""

    def __init__(self, reason: str = "preempted") -> None:
        super().__init__("cancelled", reason)


class _RunToken:
    """Per-run isolated cancellation, safety, and live-steering state."""

    def __init__(
        self,
        revision: int,
        loop: asyncio.AbstractEventLoop,
        *,
        guard: SafetyGuard | None = None,
        monitor: ScreenMonitor | None = None,
        act_while_speaking_enabled: bool = True,
    ) -> None:
        self.revision = revision
        self.loop = loop
        self.guard = guard
        self.monitor = monitor
        self.flag = threading.Event()
        self.event = asyncio.Event()
        self._state_lock = threading.Lock()
        self.barge_in_active: bool = False
        self.barge_in_hold: bool = False
        self.awaiting_confirmation: bool = False
        self.native_steer_text: str | None = None
        self.steering_queue: list[str] = []
        self.partial_seq: int = 0
        self.partial_epoch: int = 0
        self.act_while_speaking_enabled: bool = bool(act_while_speaking_enabled)
        self.pending_partial: tuple[int, str, str] | None = None
        self.active_partial_utterance_id: str = ""
        self.steer_wakeup = asyncio.Event()

    def _invalidate_partials_locked(self) -> None:
        self.partial_seq += 1
        self.partial_epoch += 1
        self.pending_partial = None
        self.active_partial_utterance_id = ""

    def invalidate_partials(self) -> None:
        with self._state_lock:
            self._invalidate_partials_locked()

    def _signal_steer_wakeup(self) -> None:
        if not self.loop.is_closed():
            try:
                if asyncio.get_running_loop() is self.loop:
                    self.steer_wakeup.set()
                    return
            except RuntimeError:
                pass
            with contextlib.suppress(RuntimeError):
                self.loop.call_soon_threadsafe(self.steer_wakeup.set)
        else:
            self.steer_wakeup.set()

    def cancel(self) -> None:
        with self._state_lock:
            self._invalidate_partials_locked()
        if not self.flag.is_set():
            self.flag.set()
        if not self.loop.is_closed():
            with contextlib.suppress(RuntimeError):
                self.loop.call_soon_threadsafe(self.event.set)
        else:
            self.event.set()

    def is_cancelled(self) -> bool:
        return self.flag.is_set()

    def request_barge_in(self) -> bool:
        with self._state_lock:
            if self.flag.is_set():
                return False
            if not self.barge_in_active:
                self.barge_in_hold = False
                self._invalidate_partials_locked()
            self.barge_in_active = True
        self._signal_steer_wakeup()
        return True

    def hold_barge_in(self, *, invalidate_partials: bool = False) -> bool:
        with self._state_lock:
            if self.flag.is_set() or not self.barge_in_active:
                return False
            self.barge_in_hold = True
            if invalidate_partials:
                self._invalidate_partials_locked()
        self._signal_steer_wakeup()
        return True

    def is_barge_in_held(self) -> bool:
        with self._state_lock:
            return bool(self.barge_in_active and self.barge_in_hold)

    def resume_after_barge_in(self) -> bool:
        with self._state_lock:
            if self.flag.is_set() or not self.barge_in_active:
                return False
            self.barge_in_active = False
            self.barge_in_hold = False
            self._invalidate_partials_locked()
        self._signal_steer_wakeup()
        return True

    def clear_barge_in(self) -> bool:
        with self._state_lock:
            was_active = self.barge_in_active
            self.barge_in_active = False
            self.barge_in_hold = False
            self._invalidate_partials_locked()
            return was_active

    def enqueue_steer(self, text: str) -> bool:
        clean = (text or "").strip()
        if not clean:
            return False
        with self._state_lock:
            if self.flag.is_set():
                return False
            self.steering_queue.append(clean)
            self.barge_in_active = False
            self.barge_in_hold = False
            self._invalidate_partials_locked()
        self._signal_steer_wakeup()
        return True

    def set_act_while_speaking_enabled(self, enabled: bool) -> None:
        val = bool(enabled)
        should_wake = False
        with self._state_lock:
            self.act_while_speaking_enabled = val
            if not val:
                self._invalidate_partials_locked()
                should_wake = True
        if should_wake:
            self._signal_steer_wakeup()

    def is_act_while_speaking_enabled(self) -> bool:
        with self._state_lock:
            return self.act_while_speaking_enabled

    def get_active_partial_utterance_id(self) -> str:
        with self._state_lock:
            return self.active_partial_utterance_id

    def enqueue_partial_steer(self, text: str, utterance_id: str) -> int:
        clean = (text or "").strip()
        uid = (utterance_id or "").strip()[:130]
        if not clean or not uid:
            return 0
        with self._state_lock:
            if (
                self.flag.is_set()
                or not self.barge_in_active
                or not self.act_while_speaking_enabled
                or bool(self.steering_queue)
                or self.native_steer_text is not None
            ):
                return 0
            self.partial_seq += 1
            seq = self.partial_seq
            self.active_partial_utterance_id = uid
            self.pending_partial = (seq, uid, clean)
        self._signal_steer_wakeup()
        return seq

    def has_pending_partial(self) -> bool:
        with self._state_lock:
            return (
                self.pending_partial is not None
                and self.barge_in_active
                and self.act_while_speaking_enabled
                and not self.flag.is_set()
                and not self.steering_queue
                and self.native_steer_text is None
            )

    def pop_pending_partial(self) -> tuple[int, int, str, str] | None:
        with self._state_lock:
            item = self.pending_partial
            self.pending_partial = None
            if (
                item is None
                or self.flag.is_set()
                or not self.barge_in_active
                or not self.act_while_speaking_enabled
                or bool(self.steering_queue)
                or self.native_steer_text is not None
            ):
                return None
            seq, uid, clean = item
            return seq, self.partial_epoch, uid, clean

    def is_partial_aborted(self, expected_epoch: int) -> bool:
        with self._state_lock:
            return (
                self.flag.is_set()
                or not self.barge_in_active
                or self.partial_epoch != expected_epoch
                or not self.act_while_speaking_enabled
                or bool(self.steering_queue)
                or self.native_steer_text is not None
            )

    def has_final_interrupt(self) -> bool:
        with self._state_lock:
            return (
                self.flag.is_set()
                or bool(self.steering_queue)
                or self.native_steer_text is not None
            )

    def is_barge_in_active(self) -> bool:
        with self._state_lock:
            return self.barge_in_active

    def has_pending_steer(self) -> bool:
        with self._state_lock:
            return bool(self.steering_queue)

    def has_barge_in_or_steer(self) -> bool:
        with self._state_lock:
            return (
                self.barge_in_active
                or bool(self.steering_queue)
                or self.native_steer_text is not None
            )

    def notify_transcript_update(self) -> None:
        self._signal_steer_wakeup()

    def pop_all_steers(self) -> list[str]:
        with self._state_lock:
            items = list(self.steering_queue)
            self.steering_queue.clear()
            return items

    def set_awaiting_confirmation(self, active: bool) -> None:
        with self._state_lock:
            self.awaiting_confirmation = active

    def is_awaiting_confirmation(self) -> bool:
        with self._state_lock:
            return self.awaiting_confirmation

    def mark_native_steer_applied(self, text: str) -> None:
        with self._state_lock:
            if self.flag.is_set():
                return
            self.barge_in_active = False
            self.barge_in_hold = False
            self._invalidate_partials_locked()
            self.native_steer_text = (text or "").strip()
        self._signal_steer_wakeup()

    def consume_native_steer_applied(self) -> str | None:
        with self._state_lock:
            val = self.native_steer_text
            self.native_steer_text = None
            return val


_CURRENT_RUN_TOKEN: contextvars.ContextVar[_RunToken | None] = contextvars.ContextVar(
    "_mysky_run_token", default=None
)


@dataclass
class ControllerRunSummary:
    goal: str
    completed: bool
    steps: int
    revision: int
    reason: str
    receipts: list[ExecutionReceipt] = field(default_factory=list)


@dataclass
class _GoalLoopState:
    """Mutable per-run state threaded cleanly across the stages of `run_goal()`."""

    goal: str
    token: _RunToken
    guard: SafetyGuard
    platform_os: str
    session_id: str = ""
    supports_live_steering: bool = False
    supports_act_while_speaking: bool = False
    supports_duplex_streaming: bool = False
    supports_native_audio_stream: bool = False
    streaming_init: bool = False
    speculative_acted_digests: dict[str, set[str]] = field(default_factory=dict)
    steps_done: int = 0
    action_format: str = "json"
    video_stream_fps: float = 0.0
    receipts: list[ExecutionReceipt] = field(default_factory=list)
    consecutive_noops: int = 0
    consecutive_static_waits: int = 0
    last_static_wait_digest: str = ""
    wait_screen_changed: bool = False
    title_reobserve_count: int = 0
    force_reobserve: bool = False
    post_open_app_settle: bool = False
    last_frame_digest: str = ""
    last_pushed_digest: str = ""
    barge_in_sent_to_gateway: bool = False
    reobserve_identity: tuple[str, str, str] | None = None
    prefetched_proposal: tuple[FrameRecord, str, DesktopAction] | None = None
    drain_stale_wire: bool = False
    dropped_passive_frame_seqs: set[int] = field(default_factory=set)
    ws_send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    ws_inbox: asyncio.Queue[tuple[int, str | bytes | None, Exception | None]] = field(
        default_factory=asyncio.Queue
    )
    ws_wire_seq: int = 0
    last_transcript_wire_seq: int = 0
    ws_reader_closed: bool = False
    ws_reader_exc: Exception | None = None
    native_draft_pending: bool = False
    native_audio_error: str | None = None

    @property
    def revision(self) -> int:
        return self.token.revision

    def fail(self, steps: int, reason: str) -> ControllerRunSummary:
        return ControllerRunSummary(
            goal=self.goal,
            completed=False,
            steps=steps,
            revision=self.revision,
            reason=reason,
            receipts=self.receipts,
        )


@dataclass(frozen=True)
class _StepDispatchResult:
    """Outcome of evaluating and dispatching one proposed action."""

    receipt: ExecutionReceipt | None = None
    post_takeover: str = ""
    summary: ControllerRunSummary | None = None
    reobserve: bool = False
    preempted: bool = False


class ScreenMonitor:
    """Change-gated desktop frame capture helper respecting `max_fps` capture limits."""

    def __init__(
        self,
        runtime: DesktopRuntime,
        *,
        max_fps: float = 4.0,
        max_width: int = 1280,
        jpeg_quality: int = 80,
        heartbeat_s: float = 1.0,
    ) -> None:
        self.runtime = runtime
        self.interval_s = 1.0 / max(0.5, max_fps)
        self.max_width = max_width
        self.jpeg_quality = jpeg_quality
        self.heartbeat_s = max(self.interval_s, heartbeat_s)
        self._seq_lock = threading.Lock()
        self._frame_seq = 0
        self._last_digest = ""
        self._last_capture_mono = 0.0
        self._last_emit_mono = 0.0

    def allocate_frame_seq(self) -> int:
        """Atomically allocate the next strictly increasing `frame_seq` across capture tasks."""
        with self._seq_lock:
            self._frame_seq += 1
            return self._frame_seq

    def reset(self) -> None:
        self._last_digest = ""
        self._last_capture_mono = 0.0
        self._last_emit_mono = 0.0

    def capture_now(self) -> FrameRecord:
        seq = self.allocate_frame_seq()
        frame = self.runtime.capture_frame(
            seq,
            max_width=self.max_width,
            quality=self.jpeg_quality,
        )
        now = time.monotonic()
        self._last_digest = frame.digest
        self._last_capture_mono = now
        self._last_emit_mono = now
        return frame

    def poll_changed(self) -> FrameRecord | None:
        """Capture at most once per `interval_s`; encode JPEG only on digest change or heartbeat."""
        now = time.monotonic()
        if self._last_capture_mono > 0.0 and (now - self._last_capture_mono) < self.interval_s:
            return None
        force_emit = (now - self._last_emit_mono) >= self.heartbeat_s
        seq = self.allocate_frame_seq()
        frame = self.runtime.capture_if_changed(
            seq,
            last_digest=self._last_digest,
            force=force_emit,
            max_width=self.max_width,
            quality=self.jpeg_quality,
        )
        done_mono = time.monotonic()
        self._last_capture_mono = done_mono
        if frame is not None:
            self._last_digest = frame.digest
            self._last_emit_mono = done_mono
        return frame

    def time_until_next_poll(self) -> float:
        if self._last_capture_mono <= 0.0:
            return 0.0
        elapsed = time.monotonic() - self._last_capture_mono
        return max(0.0, self.interval_s - elapsed)


class MySkyController:
    """Connects a local `DesktopRuntime` to a MySky WebSocket gateway under `SafetyGuard`."""

    def __init__(
        self,
        runtime: DesktopRuntime,
        settings: AppSettings,
        *,
        confirm_callback: Callable[[DesktopAction, str], bool] | None = None,
        on_step: Callable[[int, DesktopAction, ExecutionReceipt], None] | None = None,
        on_barge_in_change: Callable[[bool], None] | None = None,
        on_transcript: Callable[[dict[str, Any]], Awaitable[None] | None] | None = None,
        on_capabilities_change: Callable[[dict[str, Any]], None] | None = None,
        on_trace: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.runtime = runtime
        self.settings = settings
        self._confirm_callback = confirm_callback
        self._on_step = on_step
        self._on_barge_in_change = on_barge_in_change
        self.on_transcript = on_transcript
        self._on_capabilities_change = on_capabilities_change
        self._on_trace = on_trace
        self.guard = self._new_guard()
        self.monitor = self._new_monitor()
        self.revision = 0
        self._lock = threading.Lock()
        self._ax_tree_enabled: bool = bool(settings.ax_tree.enabled)
        self._act_while_speaking_enabled: bool = bool(settings.audio.act_while_speaking)
        self._active_token: _RunToken | None = None
        self._active_ws: Any = None
        self._active_state: _GoalLoopState | None = None
        self._prestart_armed: bool = False
        self._prestart_partial: tuple[str, str] | None = None
        self._prestart_steers: list[str] = []
        self._prestart_resume: bool = False
        self._pending_dispatch_reconcile: (
            tuple[asyncio.Task[Any], Any, _GoalLoopState, int, DesktopAction, str] | None
        ) = None

    def _emit_trace(self, event: dict[str, Any]) -> None:
        if self._on_trace is not None:
            with contextlib.suppress(Exception):
                self._on_trace(event)

    def _emit_proposal_trace(
        self,
        *,
        step: int,
        reply: dict[str, Any],
        frame: FrameRecord,
        proposal: tuple[str, DesktopAction] | None,
        prop_err: str | None,
        speculative: bool = False,
        utterance_id: str = "",
    ) -> None:
        if prop_err is not None:
            self._emit_trace(
                {
                    "kind": "step.error",
                    "step": step,
                    "detail": f"gateway_error: {prop_err}",
                    "raw": {
                        k: reply.get(k)
                        for k in ("type", "detail", "error", "model", "action")
                        if k in reply
                    },
                }
            )
            return
        if proposal is None:
            return
        raw_lat = reply.get("latency_ms")
        model_latency_ms = (
            round(float(raw_lat), 1)
            if isinstance(raw_lat, int | float) and not isinstance(raw_lat, bool)
            else None
        )
        atomic_action = _format_proposal_atomic_action(reply, proposal[1])
        trace_ev: dict[str, Any] = {
            "kind": "step.proposal",
            "step": step,
            "action_id": proposal[0],
            "model": str(reply.get("model") or ""),
            "model_latency_ms": model_latency_ms,
            "action": proposal[1].to_dict(),
            "window_app": frame.window_app or frame.window_owner,
            "window_title": frame.window_title,
        }
        if atomic_action:
            trace_ev["atomic_action"] = atomic_action
        if speculative:
            trace_ev["speculative"] = True
            if utterance_id:
                trace_ev["utterance_id"] = utterance_id
        self._emit_trace(trace_ev)

    @property
    def has_active_session(self) -> bool:
        with self._lock:
            return self._active_state is not None and self._active_ws is not None

    @property
    def supports_native_audio_stream(self) -> bool:
        """True when the active gateway session advertised native audio streaming."""
        with self._lock:
            st = self._active_state
            return bool(st is not None and st.supports_native_audio_stream)

    @property
    def supports_act_while_speaking(self) -> bool:
        """True when the active gateway session advertised streaming partial execution."""
        with self._lock:
            st = self._active_state
            return bool(st is not None and st.supports_act_while_speaking)

    def arm_streaming_start(self) -> None:
        """Allow pre-handshake partial/steer/resume buffering for an imminent streaming start."""
        with self._lock:
            if self._active_token is None and self.revision == 0:
                self._prestart_armed = True

    @property
    def action_format(self) -> str:
        with self._lock:
            st = self._active_state
            return st.action_format if st is not None else "json"

    @property
    def video_stream_fps(self) -> float:
        with self._lock:
            st = self._active_state
            return st.video_stream_fps if st is not None else 0.0

    @property
    def ax_tree_enabled(self) -> bool:
        with self._lock:
            return self._ax_tree_enabled

    def set_ax_tree_enabled(self, enabled: bool) -> None:
        """Toggle foreground AX tree capture live for the next captured step."""
        with self._lock:
            self._ax_tree_enabled = bool(enabled)

    def set_act_while_speaking_enabled(self, enabled: bool) -> None:
        """Enable or revoke streaming partial execution live, cancelling queued/in-flight work."""
        val = bool(enabled)
        with self._lock:
            self._act_while_speaking_enabled = val
            if not val:
                self._prestart_partial = None
            token = self._active_token
        if token is not None:
            token.set_act_while_speaking_enabled(val)

    def active_partial_utterance_id(self) -> str:
        """Return the utterance ID most recently queued for speculative partial execution."""
        with self._lock:
            token = self._active_token
            pre_partial = self._prestart_partial
        if token is not None:
            return token.get_active_partial_utterance_id()
        return pre_partial[1] if pre_partial is not None else ""

    def _new_guard(
        self, confirm_callback: Callable[[DesktopAction, str], bool] | None = None
    ) -> SafetyGuard:
        cb = confirm_callback if confirm_callback is not None else self._confirm_callback
        return SafetyGuard(self.settings.safety, confirm_callback=cb)

    def _new_monitor(self) -> ScreenMonitor:
        return ScreenMonitor(
            self.runtime,
            max_fps=self.settings.gateway.max_fps,
            max_width=self.settings.gateway.max_frame_width,
            jpeg_quality=self.settings.gateway.jpeg_quality,
        )

    def cancel(self) -> None:
        """Cancel the active goal safely from either the event-loop thread or another thread.

        Each `run_goal()` owns an isolated cancellation token so cancelling a prior run
        never leaks onto an immediately restarted goal on the same controller.
        Note: cannot forcibly abort an already-running synchronous `confirm_callback`,
        but cancellation takes effect immediately upon return before any OS dispatch.
        """
        with self._lock:
            self.revision += 1
            self._prestart_armed = False
            self._prestart_partial = None
            self._prestart_steers.clear()
            self._prestart_resume = False
            token = self._active_token
            self._active_token = None
        if token is not None:
            token.cancel()

    def barge_in(self) -> bool:
        """Pause the active run for live voice interruption without cancelling or bumping revision."""
        with self._lock:
            token = self._active_token
        if token is None:
            return False
        return token.request_barge_in()

    @staticmethod
    def _reset_barge_in_ephemeral_state(state: _GoalLoopState) -> None:
        """Clear per-barge-in transient flags so resumed/steered runs never inherit stale state."""
        state.barge_in_sent_to_gateway = False
        state.native_draft_pending = False
        state.native_audio_error = None

    def _schedule_barge_in_resume_reset(
        self, token: _RunToken, state: _GoalLoopState | None
    ) -> None:
        if state is None or state.token is not token:
            return

        def _do_reset() -> None:
            if state.token is token and not token.is_barge_in_active():
                self._reset_barge_in_ephemeral_state(state)
                state.drain_stale_wire = True

        if not token.loop.is_closed():
            try:
                if asyncio.get_running_loop() is token.loop:
                    _do_reset()
                    return
            except RuntimeError:
                pass
            with contextlib.suppress(RuntimeError):
                token.loop.call_soon_threadsafe(_do_reset)
                return
        _do_reset()

    def hold_barge_in(self, *, invalidate_partials: bool = False) -> bool:
        """Hold an active barge-in pause so auto-resume waits for explicit user action."""
        with self._lock:
            if invalidate_partials:
                self._prestart_partial = None
            token = self._active_token
        if token is None:
            return False
        return token.hold_barge_in(invalidate_partials=invalidate_partials)

    def resume_after_barge_in(self) -> bool:
        """Resume an active run that was paused via `barge_in()`."""
        with self._lock:
            token = self._active_token
            state = self._active_state
            if token is None and self._prestart_armed:
                self._prestart_resume = True
                self._prestart_partial = None
                return True
        if token is None:
            return False
        resumed = token.resume_after_barge_in()
        if resumed:
            self._schedule_barge_in_resume_reset(token, state)
        return resumed

    def steer_goal(self, text: str) -> bool:
        """Queue a live steering instruction for the active run without resetting the session."""
        clean = (text or "").strip()
        if not clean:
            return False
        with self._lock:
            token = self._active_token
            if token is None and self._prestart_armed:
                self._prestart_steers.append(clean)
                self._prestart_partial = None
                self._prestart_resume = False
                return True
        if token is None:
            return False
        return token.enqueue_steer(clean)

    def partial_steer(self, text: str, *, utterance_id: str) -> bool:
        """Queue a latest-only streaming partial utterance for speculative execution."""
        clean = (text or "").strip()
        uid = (utterance_id or "").strip()[:130]
        if not clean or not uid:
            return False
        with self._lock:
            if not self._act_while_speaking_enabled:
                return False
            token = self._active_token
            if token is None and self._prestart_armed:
                if self._prestart_steers or self._prestart_resume:
                    return False
                self._prestart_partial = (clean, uid)
                return True
        if token is None:
            return False
        return token.enqueue_partial_steer(clean, uid) > 0

    async def _dispatch_transcript(self, msg: dict[str, Any]) -> None:
        """Invoke `on_transcript` callback (sync or async) without disrupting the session loop."""
        cb = self.on_transcript
        if cb is None:
            return
        try:
            res = cb(msg)
            if inspect.isawaitable(res):
                await res
        except Exception:
            return

    @staticmethod
    def _has_transcript_error(msg: dict[str, Any]) -> bool:
        err = msg.get("error")
        return isinstance(err, str) and bool(err.strip())

    async def submit_native_audio(
        self,
        pcm16: bytes,
        *,
        sample_rate: int = 16000,
        utterance_id: str = "",
        auto_steer: bool = True,
    ) -> bool:
        """Stream PCM16 audio chunks directly onto `/ws/session` when native audio is supported."""
        if not pcm16:
            return False
        with self._lock:
            ws = self._active_ws
            state = self._active_state
            token = self._active_token
        if (
            ws is None
            or state is None
            or token is None
            or state.token is not token
            or token.is_cancelled()
            or not state.supports_native_audio_stream
        ):
            return False

        token.request_barge_in()
        if self._on_barge_in_change is not None:
            with contextlib.suppress(Exception):
                self._on_barge_in_change(True)

        sr = max(8000, int(sample_rate))
        raw_chunk_bytes = int(sr * 0.4) * 2
        chunk_bytes = max(2, raw_chunk_bytes - (raw_chunk_bytes % 2))
        utt_str = str(utterance_id or "")

        try:
            async with state.ws_send_lock:
                if token.is_cancelled():
                    return False
                if state.supports_live_steering and not state.barge_in_sent_to_gateway:
                    await ws.send(json.dumps({"type": "goal.barge_in", "revision": state.revision}))
                    state.barge_in_sent_to_gateway = True
                for off in range(0, len(pcm16), chunk_bytes):
                    chunk = pcm16[off : off + chunk_bytes]
                    await ws.send(
                        json.dumps(
                            {
                                "type": "audio.chunk",
                                "revision": state.revision,
                                "sample_rate": sr,
                                "utterance_id": utt_str,
                                "pcm16_b64": base64.b64encode(chunk).decode("ascii"),
                            }
                        )
                    )
                await ws.send(
                    json.dumps(
                        {
                            "type": "audio.commit",
                            "revision": state.revision,
                            "utterance_id": utt_str,
                            "platform_os": state.platform_os,
                            "sample_rate": sr,
                            "auto_steer": bool(auto_steer),
                            "auto_plan": False,
                        }
                    )
                )
        except Exception:
            return False
        return True

    def _bump_token_revision(self, token: _RunToken) -> int:
        with self._lock:
            self.revision += 1
            token.revision = self.revision
            return token.revision

    def _is_cancelled(self, active_rev: int, token: _RunToken | None = None) -> bool:
        tok = token if token is not None else _CURRENT_RUN_TOKEN.get()
        if tok is not None:
            return tok.is_cancelled() or active_rev != tok.revision
        return active_rev != self.revision

    @staticmethod
    async def _await_token_events(token: _RunToken, timeout: float | None) -> bool:
        """Wait for cancel or steer wakeup up to `timeout`; return True if an event fired."""
        cancel_task = asyncio.create_task(token.event.wait())
        steer_task = asyncio.create_task(token.steer_wakeup.wait())
        try:
            done, pending = await asyncio.wait(
                {cancel_task, steer_task},
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            return bool(done)
        finally:
            for task in (cancel_task, steer_task):
                if not task.done():
                    task.cancel()

    async def _sleep_or_cancel(self, seconds: float) -> bool:
        """Sleep up to `seconds`, returning True immediately on cancel or live barge-in/steer."""
        tok = _CURRENT_RUN_TOKEN.get()
        if seconds <= 0.0:
            return tok is not None and (tok.is_cancelled() or tok.has_barge_in_or_steer())
        if tok is None:
            await asyncio.sleep(seconds)
            return False

        deadline = asyncio.get_running_loop().time() + seconds
        while True:
            if tok.is_cancelled() or tok.has_barge_in_or_steer():
                return True
            tok.steer_wakeup.clear()
            if tok.is_cancelled() or tok.has_barge_in_or_steer():
                return True
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0.0:
                return tok.is_cancelled() or tok.has_barge_in_or_steer()
            fired = await self._await_token_events(tok, remaining)
            if tok.is_cancelled() or tok.has_barge_in_or_steer():
                return True
            if not fired:
                return False

    async def _handle_ws_transcript(
        self, state: _GoalLoopState, msg: dict[str, Any], wire_seq: int
    ) -> None:
        """Dispatch `transcript.*` immediately in the WS reader and sync barge-in/stop state."""
        is_final = msg.get("type") == "transcript.final"
        if is_final:
            state.last_transcript_wire_seq = wire_seq
            self._drain_audio_errors_before(state, wire_seq)
        await self._dispatch_transcript(msg)
        if not is_final:
            return
        if msg.get("is_stop") is True:
            self._reset_barge_in_ephemeral_state(state)
            state.token.cancel()
            return
        if self._has_transcript_error(msg):
            if state.token.is_barge_in_active():
                state.native_audio_error = str(msg.get("error") or "").strip()
                state.native_draft_pending = False
                state.token.notify_transcript_update()
            return
        if msg.get("suppressed") is True:
            if state.native_draft_pending or state.native_audio_error is not None:
                state.barge_in_sent_to_gateway = False
                return
            self._reset_barge_in_ephemeral_state(state)
            if state.token.clear_barge_in():
                state.drain_stale_wire = True
                if self._on_barge_in_change is not None:
                    with contextlib.suppress(Exception):
                        self._on_barge_in_change(False)
                state.token.notify_transcript_update()
            return
        if msg.get("applied_steer") is True:
            state.native_draft_pending = False
            state.native_audio_error = None
            state.token.mark_native_steer_applied(str(msg.get("text") or ""))
            return
        if state.token.is_barge_in_active() and str(msg.get("text") or "").strip():
            state.native_draft_pending = True
            state.native_audio_error = None
            state.token.notify_transcript_update()

    async def _ws_reader_loop(self, ws: Any, state: _GoalLoopState) -> None:
        """Sole WebSocket reader for a run: routes transcripts immediately and queues wire frames."""
        try:
            while True:
                raw_msg = await ws.recv()
                state.ws_wire_seq += 1
                wire_seq = state.ws_wire_seq
                if raw_msg is None:
                    eof_exc: Exception = ConnectionError("gateway websocket closed")
                    state.ws_reader_exc = eof_exc
                    state.ws_reader_closed = True
                    state.ws_inbox.put_nowait((wire_seq, None, eof_exc))
                    return
                try:
                    parsed = json.loads(raw_msg)
                except (ValueError, TypeError):
                    parsed = None
                if isinstance(parsed, dict) and parsed.get("type") in {
                    "transcript.final",
                    "transcript.partial",
                }:
                    await self._handle_ws_transcript(state, parsed, wire_seq)
                    continue
                state.ws_inbox.put_nowait((wire_seq, raw_msg, None))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            state.ws_wire_seq += 1
            state.ws_reader_exc = exc
            state.ws_reader_closed = True
            state.ws_inbox.put_nowait((state.ws_wire_seq, None, exc))

    @staticmethod
    def _is_audio_error_wire_msg(raw_msg: str | bytes) -> bool:
        try:
            parsed = json.loads(raw_msg)
        except (ValueError, TypeError):
            return False
        if not isinstance(parsed, dict) or parsed.get("type") != "error":
            return False
        detail = str(parsed.get("detail") or "")
        return "audio" in detail.lower()

    @classmethod
    def _drain_audio_errors_before(cls, state: _GoalLoopState, cutoff_seq: int) -> None:
        """Drop superseded audio `error` frames older than `cutoff_seq` while keeping sentinels."""
        if cutoff_seq <= 0:
            return
        retained: list[tuple[int, str | bytes | None, Exception | None]] = []
        while True:
            try:
                item = state.ws_inbox.get_nowait()
            except asyncio.QueueEmpty:
                break
            seq, raw_msg, exc = item
            if (
                exc is None
                and raw_msg is not None
                and seq < cutoff_seq
                and cls._is_audio_error_wire_msg(raw_msg)
            ):
                continue
            retained.append(item)
        for item in retained:
            state.ws_inbox.put_nowait(item)

    @staticmethod
    def _drain_inbox_before(state: _GoalLoopState, cutoff_seq: int) -> None:
        """Drop queued frames strictly older than `cutoff_seq` while preserving disconnect sentinels."""
        if cutoff_seq <= 0:
            return
        retained: list[tuple[int, str | bytes | None, Exception | None]] = []
        while True:
            try:
                item = state.ws_inbox.get_nowait()
            except asyncio.QueueEmpty:
                break
            seq, raw_msg, exc = item
            if exc is not None or raw_msg is None or seq >= cutoff_seq:
                retained.append(item)
        for item in retained:
            state.ws_inbox.put_nowait(item)

    async def _dequeue_ws_msg(
        self,
        state: _GoalLoopState,
        *,
        wait_on_steer: bool,
        timeout: float | None,
    ) -> tuple[Literal["msg", "cancelled", "steer", "timeout"], int, str | bytes | None]:
        """Dequeue one non-transcript wire frame from `state.ws_inbox` or wake on cancel/steer/timeout."""
        token = state.token
        if token.is_cancelled():
            return "cancelled", 0, None
        if not state.ws_inbox.empty():
            wire_seq, raw_msg, exc = state.ws_inbox.get_nowait()
            if exc is not None:
                raise exc
            if raw_msg is None:
                raise ConnectionError("gateway websocket closed")
            return "msg", wire_seq, raw_msg
        if state.ws_reader_closed:
            if state.ws_reader_exc is not None:
                raise state.ws_reader_exc
            raise ConnectionError("gateway websocket closed")

        inbox_task = asyncio.create_task(state.ws_inbox.get())
        cancel_task = asyncio.create_task(token.event.wait())
        wait_set: set[asyncio.Task[Any]] = {inbox_task, cancel_task}
        steer_task: asyncio.Task[Any] | None = None
        if wait_on_steer:
            steer_task = asyncio.create_task(token.steer_wakeup.wait())
            wait_set.add(steer_task)
        try:
            done, pending = await asyncio.wait(
                wait_set,
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        except BaseException:
            for task in wait_set:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*wait_set, return_exceptions=True)
            raise

        if token.is_cancelled():
            return "cancelled", 0, None
        if inbox_task in done:
            wire_seq, raw_msg, exc = inbox_task.result()
            if exc is not None:
                raise exc
            if raw_msg is None:
                raise ConnectionError("gateway websocket closed")
            return "msg", wire_seq, raw_msg
        if steer_task is not None and steer_task in done:
            return "steer", 0, None
        return "timeout", 0, None

    async def _recv_or_cancel(
        self,
        state: _GoalLoopState,
        *,
        preempt_on_steer: bool = False,
        timeout: float | None = None,
    ) -> dict[str, Any] | None:
        """Await the next gateway JSON frame from `state.ws_inbox` unless cancelled, preempted, or timed out."""
        token = state.token
        deadline = (asyncio.get_running_loop().time() + timeout) if timeout is not None else None
        while True:
            if token.is_cancelled():
                return None
            if preempt_on_steer:
                token.steer_wakeup.clear()
                if token.has_barge_in_or_steer():
                    return None
            remaining: float | None = None
            if deadline is not None:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0.0:
                    return None

            kind, _wire_seq, raw_msg = await self._dequeue_ws_msg(
                state,
                wait_on_steer=preempt_on_steer,
                timeout=remaining,
            )
            if kind == "cancelled" or token.is_cancelled():
                return None
            if kind == "msg":
                assert raw_msg is not None
                try:
                    parsed = json.loads(raw_msg)
                except (ValueError, TypeError):
                    if preempt_on_steer and token.has_barge_in_or_steer():
                        return None
                    return {"type": "error", "detail": "malformed gateway JSON"}
                parsed_dict = parsed if isinstance(parsed, dict) else {}
                if preempt_on_steer and token.has_barge_in_or_steer():
                    return None
                return parsed_dict
            if kind == "steer":
                if token.has_barge_in_or_steer():
                    return None
                continue
            return None

    async def _acquire_step_frame(
        self, step: int, active_rev: int, *, force: bool = False
    ) -> FrameRecord | None:
        """Step 1 initial capture runs immediately; retries and Step 2+ strictly respect `max_fps`."""
        tok = _CURRENT_RUN_TOKEN.get()
        monitor = (tok.monitor if tok is not None else None) or self.monitor
        if step == 1 and not force:
            if tok is not None and tok.has_barge_in_or_steer():
                return None
            return await asyncio.to_thread(monitor.capture_now)
        while not self._is_cancelled(active_rev):
            if tok is not None and tok.has_barge_in_or_steer():
                return None
            wait_s = monitor.time_until_next_poll()
            if wait_s > 0.0:
                if await self._sleep_or_cancel(wait_s):
                    return None
                continue
            if self._is_cancelled(active_rev) or (tok is not None and tok.has_barge_in_or_steer()):
                return None
            if force:
                return await asyncio.to_thread(monitor.capture_now)
            frame = await asyncio.to_thread(monitor.poll_changed)
            if frame is not None:
                return frame
        return None

    async def _ws_send_json(self, ws: Any, state: _GoalLoopState, payload: dict[str, Any]) -> None:
        async with state.ws_send_lock:
            await ws.send(json.dumps(payload))

    async def _send_cancel_best_effort(
        self,
        ws: Any,
        revision: int,
        send_lock: asyncio.Lock | None = None,
    ) -> None:
        try:
            raw = json.dumps({"type": "goal.cancel", "revision": revision})
            if send_lock is not None:
                async with send_lock:
                    await ws.send(raw)
            else:
                await ws.send(raw)
        except Exception:
            return

    async def _cancel_run(self, ws: Any, state: _GoalLoopState, steps: int) -> ControllerRunSummary:
        await self._send_cancel_best_effort(ws, state.revision, send_lock=state.ws_send_lock)
        return state.fail(steps, "cancelled")

    @staticmethod
    def _wire_rejection_code(reason: str, *, blocked: bool, denied: bool) -> str:
        """Map local rejection text to a fixed wire-safe enum code (never leaks window titles)."""
        low = reason.lower()
        if denied:
            return "confirmation_required" if "confirmation required" in low else "user_denied"
        if "protected" in low:
            return "blocked:protected_foreground"
        if "unable to verify foreground window" in low:
            return "blocked:unverified_foreground"
        if "foreground window identity unavailable" in low:
            return "blocked:window_id_unavailable"
        if "foreground title changed" in low:
            return "blocked:foreground_title_changed"
        if "foreground window changed" in low:
            return "blocked:foreground_changed"
        if "takeover" in low or "pointer moved" in low:
            return "blocked:human_takeover"
        if "stale pre-dispatch" in low:
            return "blocked:stale_sample"
        if "clipboard" in low:
            return "blocked:clipboard_changed"
        if "display bounds" in low or "outside target display" in low:
            return "blocked:bounds_failed"
        if "action preparation" in low:
            return "blocked:prep_failed"
        if "guide mode" in low:
            return "blocked:guide_mode"
        if "loop guard" in low:
            return "blocked:loop_guard"
        if "invalid hotkey" in low:
            return "blocked:invalid_hotkey"
        return "blocked:safety_policy" if blocked else "denied"

    async def _emit_rejected_receipt(
        self,
        ws: Any,
        state: _GoalLoopState,
        *,
        step: int | None = None,
        action_id: str,
        reason: str,
        wire_detail: str,
        blocked: bool,
        denied: bool,
    ) -> None:
        local_receipt = ExecutionReceipt(
            action_id=action_id, ok=False, detail=reason, blocked=blocked, denied=denied
        )
        wire_receipt = ExecutionReceipt(
            action_id=action_id, ok=False, detail=wire_detail, blocked=blocked, denied=denied
        )
        state.receipts.append(local_receipt)
        self._emit_trace(
            {
                "kind": "step.result",
                **({"step": step} if step is not None else {}),
                "action_id": action_id,
                "ok": False,
                "blocked": blocked,
                "denied": denied,
                "detail": reason,
            }
        )
        await self._ws_send_json(ws, state, {"type": "action.receipt", **wire_receipt.to_dict()})

    async def _reject_action(
        self,
        ws: Any,
        state: _GoalLoopState,
        step: int,
        action_id: str,
        reason: str,
        *,
        blocked: bool = True,
        denied: bool = False,
    ) -> ControllerRunSummary:
        await self._emit_rejected_receipt(
            ws,
            state,
            step=step,
            action_id=action_id,
            reason=reason,
            wire_detail=self._wire_rejection_code(reason, blocked=blocked, denied=denied),
            blocked=blocked,
            denied=denied,
        )
        return state.fail(step, reason)

    @staticmethod
    def _expect_wire(
        msg: dict[str, Any],
        expected_type: str,
        *,
        session_id: str | None = None,
        revision: int | None = None,
        frame_seq: int | None = None,
    ) -> str | None:
        if msg.get("type") != expected_type:
            return f"unexpected type {msg.get('type')!r} ({msg.get('detail') or 'no detail'})"
        try:
            if session_id is not None:
                got_sid = parse_non_empty_str(msg.get("session_id"), "session_id")
                if got_sid != session_id:
                    return f"session_id mismatch ({got_sid!r})"
            if revision is not None:
                got_rev = parse_strict_int(msg.get("revision"), "revision")
                if got_rev != revision:
                    return f"revision mismatch ({got_rev} != {revision})"
            if frame_seq is not None:
                got_seq = parse_strict_int(msg.get("frame_seq"), "frame_seq")
                if got_seq != frame_seq:
                    return f"frame_seq mismatch ({got_seq} != {frame_seq})"
        except ProtocolError as exc:
            return str(exc)
        return None

    _DISPATCH_SAMPLE_MAX_AGE_S = 0.25
    _DISPATCH_STALE_RETRIES = 2
    _UNSTABLE_FRAME_RETRIES = 3
    _TITLE_CHANGE_RETRIES = 2
    _POST_DISPATCH_SETTLE_S = 0.08
    _POST_DISPATCH_POLL_S = 0.005
    _FOCUS_HANDOFF_SETTLE_S = 0.65
    _FOCUS_HANDOFF_POLL_S = 0.025
    _POST_OPEN_APP_SETTLE_S = 1.5
    _POST_ACTION_FOCUS_SETTLE_S = 0.8
    _POST_OPEN_APP_POLL_S = 0.05
    _POST_OPEN_APP_RECAPTURE_RETRIES = 4
    _STALE_PTR_TOLERANCE_PX = 4.0
    _PROTECTED_FOREGROUND = "blocked: protected foreground window"
    _UNVERIFIED_FOREGROUND = "blocked: unable to verify foreground window"
    _FOREGROUND_CHANGED_PRE_DISPATCH = (
        "blocked: foreground window changed during pre-dispatch check"
    )
    _TITLE_CHANGED_PRE_DISPATCH = "blocked: foreground title changed during pre-dispatch check"
    _ZERO_PROGRESS_GENERIC_NOOP_REASONS = frozenset(
        {"", "noop", "noop_settled", "done", "completed"}
    )
    _BARGE_IN_AUTO_RESUME_S = 20.0
    _STREAMING_INIT_IDLE_TIMEOUT_S = 20.0
    _STEER_ACK_TIMEOUT_S = 5.0
    _PARTIAL_TURN_TIMEOUT_S = 10.0
    _MAX_SPECULATIVE_UTTERANCES = 16
    _MAX_SPECULATIVE_DIGESTS_PER_UTT = 32
    _MIN_PASSIVE_WAIT_BUDGET_S: float = 0.8
    _STALE_PREEMPT_WIRE_TYPES = frozenset(
        {
            "frame.ack",
            "audio.ack",
            "audio.chunk.ack",
            "turn.silent",
            "action.proposal",
            "turn.ignored",
            "goal.barge_in.ack",
            "goal.resumed",
            "goal.steered",
            "partial.hold",
            "partial.ignored",
        }
    )

    @staticmethod
    def _is_dispatch_preempted(token: _RunToken, *, partial_epoch: int | None = None) -> bool:
        if partial_epoch is not None:
            return token.is_partial_aborted(partial_epoch)
        return token.has_barge_in_or_steer()

    @staticmethod
    def _parse_video_stream_fps(raw: Any) -> float:
        if isinstance(raw, bool) or raw is None:
            return 0.0
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(val) or val <= 0.0:
            return 0.0
        return min(4.0, val)

    def _wait_for_readable_foreground_sync(
        self,
        guard: SafetyGuard,
        token: _RunToken,
        deadline: float,
    ) -> tuple[_DispatchOutcome, str]:
        """Wait up to `deadline` for a transitioning app's Layer-0 window to become readable.

        Always fails closed immediately on protected windows, cancellation, or live preemption.
        """
        while True:
            if token.is_cancelled():
                return _DispatchOutcome.CANCELLED, "cancelled"
            if token.has_barge_in_or_steer():
                return _DispatchOutcome.PREEMPTED, "preempted"
            fg = self.runtime.foreground_window()
            if token.is_cancelled():
                return _DispatchOutcome.CANCELLED, "cancelled"
            if token.has_barge_in_or_steer():
                return _DispatchOutcome.PREEMPTED, "preempted"
            if self._window_is_protected(guard, fg) is not None:
                return _DispatchOutcome.BLOCKED, self._PROTECTED_FOREGROUND
            if fg.readable and bool(fg.window_id or fg.title or fg.app_name or fg.owner_name):
                return _DispatchOutcome.DISPATCHED, ""
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return _DispatchOutcome.BLOCKED, self._UNVERIFIED_FOREGROUND
            time.sleep(min(self._POST_OPEN_APP_POLL_S, remaining))

    @staticmethod
    def _is_transient_focus_handoff(fg: WindowInfo) -> bool:
        """True when an auxiliary overlay app is handing OS focus back to a Layer-0 window.

        On macOS, right after the floating HUD yields focus via `app.hide()`,
        `NSWorkspace.frontmostApplication()` can briefly still report the HUD process
        (`app_name`) while the topmost visible Layer-0 window has a verified distinct
        `handoff_target_id` (`cgwin:<owner_pid>:<win_num>`) and `owner_name != app_name`.
        Mid-read process switches, missing window IDs, empty window lists, and unreadable
        environments leave `handoff_target_id == ""` and fail closed immediately.
        """
        return (
            not fg.readable
            and bool(fg.handoff_target_id)
            and bool(fg.app_name)
            and bool(fg.owner_name)
            and fg.owner_name != fg.app_name
        )

    @staticmethod
    def _resolve_target_pair(
        handoff_id: str, window_id: str, owner: str, app: str
    ) -> tuple[str, str] | None:
        if handoff_id and owner:
            return (handoff_id, owner)
        if window_id and (owner or app):
            return (window_id, owner or app)
        return None

    @classmethod
    def _step1_handoff_target(cls, frame: FrameRecord) -> tuple[str, str, str] | None:
        """Return `(target_window_id, target_owner, source_app)` if Step 1 saw one consistent
        overlay-to-Layer-0 handoff, or `None` to fail closed immediately.
        """
        if frame.window_readable or not (frame.pre_handoff_target_id or frame.handoff_target_id):
            return None
        pre_target = cls._resolve_target_pair(
            frame.pre_handoff_target_id,
            frame.pre_window_id,
            frame.pre_window_owner,
            frame.pre_window_app,
        )
        post_target = cls._resolve_target_pair(
            frame.handoff_target_id,
            frame.window_id,
            frame.window_owner,
            frame.window_app,
        )
        if pre_target is None or pre_target != post_target:
            return None
        if (
            frame.pre_handoff_target_id
            and frame.handoff_target_id
            and frame.pre_window_app != frame.window_app
        ):
            return None
        source_app = frame.pre_window_app if frame.pre_handoff_target_id else frame.window_app
        return (pre_target[0], pre_target[1], source_app)

    _STATIC_WAIT_SETTLE_LIMIT = 3

    def _check_pointer_takeover(
        self,
        guard: SafetyGuard,
        *,
        anchor_ptr: tuple[int, int] | None = None,
        ptr_before: tuple[int, int] | None = None,
        ptr_after: tuple[int, int] | None = None,
    ) -> str | None:
        threshold_px = self.settings.safety.takeover_mouse_threshold_px
        if threshold_px <= 0:
            return None
        for sample_ptr in (ptr_before, ptr_after):
            if guard.detect_human_takeover(sample_ptr):
                return "Human pointer takeover detected; yielding control"
        ptr_samples = [p for p in (anchor_ptr, ptr_before, ptr_after) if p is not None]
        for i in range(len(ptr_samples)):
            for j in range(i + 1, len(ptr_samples)):
                drift_px = math.hypot(
                    ptr_samples[j][0] - ptr_samples[i][0],
                    ptr_samples[j][1] - ptr_samples[i][1],
                )
                if drift_px >= threshold_px:
                    return f"blocked: pointer moved {drift_px:.0f}px during pre-dispatch check"
        return None

    def _wait_for_foreground_settle_sync(
        self,
        guard: SafetyGuard,
        token: _RunToken,
        *,
        expected_target: tuple[str, str],
        source_app: str = "",
        check_pointer: bool = False,
        prev_ptr: tuple[int, int] | None = None,
        last_ptr_out: list[tuple[int, int] | None] | None = None,
        partial_epoch: int | None = None,
    ) -> tuple[_DispatchOutcome, str]:
        """Wait briefly only while an auxiliary HUD yields OS focus to `expected_target`."""
        target_id, target_owner = expected_target
        last_poll_ptr: tuple[int, int] | None = prev_ptr

        def _evaluate(fg: WindowInfo) -> tuple[_DispatchOutcome, str] | None:
            if token.is_cancelled():
                return _DispatchOutcome.CANCELLED, "cancelled"
            if self._is_dispatch_preempted(token, partial_epoch=partial_epoch):
                return _DispatchOutcome.PREEMPTED, "preempted"
            if self._window_is_protected(guard, fg) is not None:
                return _DispatchOutcome.BLOCKED, self._PROTECTED_FOREGROUND
            if fg.readable:
                fg_owner = fg.owner_name or fg.app_name
                if fg.window_id == target_id and fg_owner == target_owner:
                    return _DispatchOutcome.DISPATCHED, ""
                return _DispatchOutcome.BLOCKED, self._FOREGROUND_CHANGED_PRE_DISPATCH
            if (
                self._is_transient_focus_handoff(fg)
                and fg.handoff_target_id == target_id
                and fg.owner_name == target_owner
                and (not source_app or fg.app_name == source_app)
            ):
                return None
            if fg.handoff_target_id:
                return _DispatchOutcome.BLOCKED, self._FOREGROUND_CHANGED_PRE_DISPATCH
            return _DispatchOutcome.BLOCKED, self._UNVERIFIED_FOREGROUND

        def _poll_once() -> tuple[_DispatchOutcome, str] | None:
            nonlocal last_poll_ptr
            if check_pointer:
                cur_ptr = self.runtime.pointer_position()
                if token.is_cancelled():
                    return _DispatchOutcome.CANCELLED, "cancelled"
                ptr_err = self._check_pointer_takeover(
                    guard,
                    anchor_ptr=prev_ptr,
                    ptr_before=last_poll_ptr,
                    ptr_after=cur_ptr,
                )
                if ptr_err is not None:
                    return _DispatchOutcome.BLOCKED, ptr_err
                if cur_ptr is not None:
                    last_poll_ptr = cur_ptr
            res = _evaluate(self.runtime.foreground_window())
            if (
                res is not None
                and res[0] is _DispatchOutcome.DISPATCHED
                and last_ptr_out is not None
            ):
                last_ptr_out.append(last_poll_ptr)
            return res

        first = _poll_once()
        if first is not None:
            return first

        deadline = time.monotonic() + self._FOCUS_HANDOFF_SETTLE_S
        while time.monotonic() < deadline and not token.is_cancelled():
            if self._is_dispatch_preempted(token, partial_epoch=partial_epoch):
                return _DispatchOutcome.PREEMPTED, "preempted"
            time.sleep(min(self._FOCUS_HANDOFF_POLL_S, max(0.0, deadline - time.monotonic())))
            if token.is_cancelled():
                return _DispatchOutcome.CANCELLED, "cancelled"
            if self._is_dispatch_preempted(token, partial_epoch=partial_epoch):
                return _DispatchOutcome.PREEMPTED, "preempted"
            res = _poll_once()
            if res is not None:
                return res
        if token.is_cancelled():
            return _DispatchOutcome.CANCELLED, "cancelled"
        if self._is_dispatch_preempted(token, partial_epoch=partial_epoch):
            return _DispatchOutcome.PREEMPTED, "preempted"
        return _DispatchOutcome.BLOCKED, self._UNVERIFIED_FOREGROUND

    @staticmethod
    def _window_is_protected(guard: SafetyGuard, fg: WindowInfo) -> str | None:
        if fg.bundle_id and guard.is_protected_bundle_id(fg.bundle_id):
            return fg.title or fg.app_name or fg.owner_name or fg.bundle_id
        for candidate in (fg.app_name, fg.owner_name, fg.title):
            if candidate and guard.is_protected_window(candidate):
                return fg.title or fg.app_name or fg.owner_name
        return None

    @classmethod
    def _frame_window_violation(cls, guard: SafetyGuard, frame: FrameRecord) -> str | None:
        for bundle_id in (frame.pre_window_bundle_id, frame.window_bundle_id):
            if bundle_id and guard.is_protected_bundle_id(bundle_id):
                return cls._PROTECTED_FOREGROUND
        for candidate in (
            frame.pre_window_app,
            frame.pre_window_owner,
            frame.pre_window_title,
            frame.window_app,
            frame.window_owner,
            frame.window_title,
        ):
            if candidate and guard.is_protected_window(candidate):
                return cls._PROTECTED_FOREGROUND
        if not frame.window_readable or not (
            frame.window_id or frame.window_title or frame.window_app or frame.window_owner
        ):
            return cls._UNVERIFIED_FOREGROUND
        return None

    @staticmethod
    def _window_identity(fg: WindowInfo) -> tuple[str, str, str]:
        return (fg.window_id, fg.app_name, fg.owner_name)

    @staticmethod
    def _frame_window_identity(frame: FrameRecord) -> tuple[str, str, str]:
        return (frame.window_id, frame.window_app, frame.window_owner)

    @classmethod
    def _matches_captured_window(cls, live_fg: WindowInfo, frame: FrameRecord) -> bool:
        return (
            cls._window_identity(live_fg) == cls._frame_window_identity(frame)
            and live_fg.bundle_id == frame.window_bundle_id
            and live_fg.title == frame.window_title
        )

    @classmethod
    def _is_same_window_title_update(cls, live_fg: WindowInfo, frame: FrameRecord) -> bool:
        return bool(
            frame.window_id
            and cls._window_identity(live_fg) == cls._frame_window_identity(frame)
            and live_fg.bundle_id == frame.window_bundle_id
            and live_fg.title != frame.window_title
        )

    @classmethod
    def _validate_live_window(
        cls,
        guard: SafetyGuard,
        fg: WindowInfo,
        *,
        expected_window: WindowInfo | None = None,
        require_window_id: bool = False,
    ) -> str | None:
        if cls._window_is_protected(guard, fg) is not None:
            return cls._PROTECTED_FOREGROUND
        if not fg.readable or not (fg.window_id or fg.title or fg.app_name or fg.owner_name):
            return cls._UNVERIFIED_FOREGROUND
        if require_window_id and not fg.window_id:
            return "blocked: foreground window identity unavailable"
        if expected_window is not None and fg != expected_window:
            if (
                expected_window.window_id
                and cls._window_identity(fg) == cls._window_identity(expected_window)
                and fg.bundle_id == expected_window.bundle_id
            ):
                return cls._TITLE_CHANGED_PRE_DISPATCH
            return cls._FOREGROUND_CHANGED_PRE_DISPATCH
        return None

    @staticmethod
    def _safe_error_code(exc: Exception) -> str:
        if isinstance(exc, _SubprocessTimeoutError):
            return "timeout"
        if isinstance(exc, _SubprocessCalledProcessError):
            return f"exit_{exc.returncode}"
        return type(exc).__name__

    def _handle_focus_handoff_settle_sync(
        self,
        guard: SafetyGuard,
        token: _RunToken,
        *,
        fg: WindowInfo,
        expected_window: WindowInfo,
        anchor_ptr: tuple[int, int] | None,
        ptr_before: tuple[int, int] | None,
        ptr_after: tuple[int, int] | None,
        partial_epoch: int | None = None,
    ) -> tuple[_DispatchOutcome, str, tuple[int, int] | None]:
        """Wait for a verified transient HUD focus handoff back to `expected_window`."""
        expected_owner = expected_window.owner_name or expected_window.app_name
        if fg.handoff_target_id != expected_window.window_id or fg.owner_name != expected_owner:
            return _DispatchOutcome.BLOCKED, self._FOREGROUND_CHANGED_PRE_DISPATCH, anchor_ptr
        pre_wait_ptr_err = self._check_pointer_takeover(
            guard,
            anchor_ptr=anchor_ptr,
            ptr_before=ptr_before,
            ptr_after=ptr_after,
        )
        if pre_wait_ptr_err is not None:
            return _DispatchOutcome.BLOCKED, pre_wait_ptr_err, anchor_ptr
        settle_last_ptr: list[tuple[int, int] | None] = []
        settle_outcome, settle_err = self._wait_for_foreground_settle_sync(
            guard,
            token,
            expected_target=(expected_window.window_id, expected_owner),
            source_app=fg.app_name,
            check_pointer=True,
            prev_ptr=ptr_after,
            last_ptr_out=settle_last_ptr,
            partial_epoch=partial_epoch,
        )
        if settle_outcome is not _DispatchOutcome.DISPATCHED:
            return settle_outcome, settle_err, anchor_ptr
        next_anchor = anchor_ptr
        if next_anchor is None and settle_last_ptr and settle_last_ptr[-1] is not None:
            next_anchor = settle_last_ptr[-1]
        return _DispatchOutcome.DISPATCHED, "", next_anchor

    def _sample_live_invariants_sync(
        self,
        fallback_title: str,
        token: _RunToken,
        *,
        expected_window: WindowInfo | None = None,
        require_window_id: bool = False,
        sampled_ptr_out: list[tuple[int, int] | None] | None = None,
        anchor_ptr: tuple[int, int] | None = None,
        allow_focus_handoff_settle: bool = False,
        partial_epoch: int | None = None,
    ) -> tuple[_DispatchOutcome, str]:
        """Verify live pointer and foreground window identity within the staleness cap.

        Samples `pointer_before -> foreground_window -> pointer_after` so neither a slow
        pointer/window query, mid-check focus switch into a protected or distinct window,
        nor human pointer takeover can slip past pre-dispatch safety.
        """
        guard = token.guard or self.guard
        last_span_ms = 0.0
        settled_handoff = False
        attempt = 0
        while attempt < 1 + self._DISPATCH_STALE_RETRIES:
            if token.is_cancelled():
                return _DispatchOutcome.CANCELLED, "cancelled"
            if self._is_dispatch_preempted(token, partial_epoch=partial_epoch):
                return _DispatchOutcome.PREEMPTED, "preempted"

            ptr_before = self.runtime.pointer_position()
            t_after_ptr1 = time.monotonic()
            if token.is_cancelled():
                return _DispatchOutcome.CANCELLED, "cancelled"
            if self._is_dispatch_preempted(token, partial_epoch=partial_epoch):
                return _DispatchOutcome.PREEMPTED, "preempted"

            fg = self.runtime.foreground_window()
            if token.is_cancelled():
                return _DispatchOutcome.CANCELLED, "cancelled"
            if self._is_dispatch_preempted(token, partial_epoch=partial_epoch):
                return _DispatchOutcome.PREEMPTED, "preempted"

            ptr_after = self.runtime.pointer_position()
            if token.is_cancelled():
                return _DispatchOutcome.CANCELLED, "cancelled"
            if self._is_dispatch_preempted(token, partial_epoch=partial_epoch):
                return _DispatchOutcome.PREEMPTED, "preempted"

            win_err = self._validate_live_window(
                guard,
                fg,
                expected_window=expected_window,
                require_window_id=require_window_id,
            )
            title_changed_err: str | None = None
            if win_err == self._TITLE_CHANGED_PRE_DISPATCH:
                title_changed_err = win_err
                win_err = None
            if (
                win_err == self._UNVERIFIED_FOREGROUND
                and allow_focus_handoff_settle
                and not settled_handoff
                and expected_window is not None
                and bool(expected_window.window_id)
                and self._is_transient_focus_handoff(fg)
            ):
                settled_handoff = True
                settle_outcome, settle_err, anchor_ptr = self._handle_focus_handoff_settle_sync(
                    guard,
                    token,
                    fg=fg,
                    expected_window=expected_window,
                    anchor_ptr=anchor_ptr,
                    ptr_before=ptr_before,
                    ptr_after=ptr_after,
                    partial_epoch=partial_epoch,
                )
                if settle_outcome is not _DispatchOutcome.DISPATCHED:
                    return settle_outcome, settle_err
                continue
            if win_err is not None:
                return _DispatchOutcome.BLOCKED, win_err

            if not (fg.title or fg.app_name) and guard.is_protected_window(fallback_title):
                return (
                    _DispatchOutcome.BLOCKED,
                    f"Foreground window '{fallback_title}' is protected",
                )

            ptr_err = self._check_pointer_takeover(
                guard,
                anchor_ptr=anchor_ptr,
                ptr_before=ptr_before,
                ptr_after=ptr_after,
            )
            if ptr_err is not None:
                return _DispatchOutcome.BLOCKED, ptr_err

            if title_changed_err is not None:
                return _DispatchOutcome.BLOCKED, title_changed_err

            sample_span = time.monotonic() - t_after_ptr1
            last_span_ms = sample_span * 1000.0
            if sample_span <= self._DISPATCH_SAMPLE_MAX_AGE_S:
                if sampled_ptr_out is not None:
                    sampled_ptr_out.append(ptr_after)
                return _DispatchOutcome.DISPATCHED, ""
            attempt += 1

        return (
            _DispatchOutcome.BLOCKED,
            f"blocked: stale pre-dispatch desktop sample ({last_span_ms:.0f}ms)",
        )

    def _wait_for_dispatched_pointer_sync(
        self,
        guard: SafetyGuard,
        *,
        pre_ptr: tuple[int, int] | None,
        token: _RunToken,
        partial_epoch: int | None = None,
    ) -> tuple[int, int] | None:
        """Read post-dispatch pointer, briefly waiting only while async OS events report `pre_ptr`."""

        def _is_settled_or_moved(ptr: tuple[int, int]) -> bool:
            assert pre_ptr is not None
            return (
                not guard.detect_human_takeover(ptr)
                or math.hypot(ptr[0] - pre_ptr[0], ptr[1] - pre_ptr[1])
                > self._STALE_PTR_TOLERANCE_PX
            )

        post_ptr = self.runtime.pointer_position()
        if (
            token.is_cancelled()
            or self._is_dispatch_preempted(token, partial_epoch=partial_epoch)
            or post_ptr is None
            or pre_ptr is None
            or _is_settled_or_moved(post_ptr)
        ):
            return post_ptr
        last_seen: tuple[int, int] = post_ptr
        deadline = time.monotonic() + self._POST_DISPATCH_SETTLE_S
        while (
            time.monotonic() < deadline
            and not token.is_cancelled()
            and not self._is_dispatch_preempted(token, partial_epoch=partial_epoch)
        ):
            time.sleep(min(self._POST_DISPATCH_POLL_S, max(0.0, deadline - time.monotonic())))
            if token.is_cancelled() or self._is_dispatch_preempted(
                token, partial_epoch=partial_epoch
            ):
                break
            next_ptr = self.runtime.pointer_position()
            if next_ptr is None:
                continue
            last_seen = next_ptr
            if _is_settled_or_moved(next_ptr):
                return next_ptr
        return last_seen

    @classmethod
    def _classify_dispatch_abort(
        cls,
        exc: DispatchAborted,
        token: _RunToken,
        *,
        partial_epoch: int | None = None,
    ) -> tuple[_DispatchOutcome, str]:
        if token.is_cancelled():
            return _DispatchOutcome.CANCELLED, "cancelled"
        if (
            isinstance(exc, _DispatchPreempted)
            or exc.reason == "preempted"
            or cls._is_dispatch_preempted(token, partial_epoch=partial_epoch)
        ):
            return _DispatchOutcome.PREEMPTED, "preempted"
        if exc.kind == "cancelled":
            return _DispatchOutcome.CANCELLED, exc.reason
        return _DispatchOutcome.BLOCKED, exc.reason

    def _prepare_action_sync(
        self,
        action: DesktopAction,
        token: _RunToken,
        bound_window: WindowInfo | None,
        *,
        partial_epoch: int | None = None,
    ) -> tuple[_DispatchOutcome, tuple[int, int, int, int] | None, dict[str, Any], str]:
        """Resolve display bounds and run non-input action preparation before live checks."""
        try:
            bounds = self.runtime.resolve_action_bounds(action)
        except Exception as exc:
            return (
                _DispatchOutcome.BLOCKED,
                None,
                {},
                f"blocked: display bounds query failed ({self._safe_error_code(exc)})",
            )
        cancel_prep: dict[str, Any] = {
            "_is_cancelled": lambda: (
                token.is_cancelled()
                or self._is_dispatch_preempted(token, partial_epoch=partial_epoch)
            ),
            "_expected_window": bound_window,
        }
        try:
            with self.runtime.pin_screen_bounds(bounds), self.runtime.pin_action_prep(cancel_prep):
                prep = self.runtime.prepare_action(action)
        except DispatchAborted as exc:
            outcome, reason = self._classify_dispatch_abort(exc, token, partial_epoch=partial_epoch)
            return outcome, None, {}, reason
        except Exception as exc:
            return (
                _DispatchOutcome.BLOCKED,
                None,
                {},
                f"blocked: action preparation failed ({self._safe_error_code(exc)})",
            )
        return _DispatchOutcome.DISPATCHED, bounds, dict(prep) if prep is not None else {}, ""

    def _safe_dispatch_sync(
        self,
        action: DesktopAction,
        action_id: str,
        fallback_title: str,
        token: _RunToken,
        *,
        expected_window: WindowInfo | None = None,
        allow_focus_handoff_settle: bool = False,
        partial_epoch: int | None = None,
    ) -> tuple[_DispatchOutcome, ExecutionReceipt | None, str]:
        """Resolve display geometry first, verify fresh live invariants & cancel, then dispatch."""
        guard = token.guard or self.guard
        if token.is_cancelled():
            return _DispatchOutcome.CANCELLED, None, "cancelled"
        if self._is_dispatch_preempted(token, partial_epoch=partial_epoch):
            return _DispatchOutcome.PREEMPTED, None, "preempted"

        is_mutating = action.kind not in READ_ONLY_ACTIONS
        require_wid = is_mutating and self.runtime.requires_stable_window_id()
        bound_window = expected_window if is_mutating else None

        # Resolve display bounds & non-input preparation BEFORE final live safety checks so no
        # blocking query/subprocess executes between verification and the first OS input event.
        prep_outcome, bounds, pinned_prep, prep_err = self._prepare_action_sync(
            action, token, bound_window, partial_epoch=partial_epoch
        )
        if prep_outcome is not _DispatchOutcome.DISPATCHED:
            return prep_outcome, None, prep_err

        last_pre_ptr: list[tuple[int, int] | None] = [None]

        def _recheck_mid_dispatch(expected_moved_ptr: tuple[int, int] | None) -> None:
            if token.is_cancelled():
                raise DispatchAborted("cancelled", "cancelled")
            if expected_moved_ptr is not None:
                guard.record_dispatched_pointer(expected_moved_ptr)
            if self._is_dispatch_preempted(token, partial_epoch=partial_epoch):
                raise _DispatchPreempted("preempted")
            settled_anchor: tuple[int, int] | None = None
            if expected_moved_ptr is not None:
                settled_ptr = self._wait_for_dispatched_pointer_sync(
                    guard,
                    pre_ptr=last_pre_ptr[0],
                    token=token,
                    partial_epoch=partial_epoch,
                )
                if token.is_cancelled():
                    raise DispatchAborted("cancelled", "cancelled")
                if self._is_dispatch_preempted(token, partial_epoch=partial_epoch):
                    raise _DispatchPreempted("preempted")
                if guard.detect_human_takeover(settled_ptr):
                    raise DispatchAborted(
                        "blocked", "Human pointer takeover detected; yielding control"
                    )
                settled_anchor = settled_ptr
                last_pre_ptr[0] = expected_moved_ptr
            status, detail = self._sample_live_invariants_sync(
                fallback_title,
                token,
                expected_window=bound_window,
                require_window_id=require_wid,
                anchor_ptr=settled_anchor,
                partial_epoch=partial_epoch,
            )
            if status is _DispatchOutcome.CANCELLED or token.is_cancelled():
                raise DispatchAborted("cancelled", "cancelled" if token.is_cancelled() else detail)
            if status is _DispatchOutcome.PREEMPTED or self._is_dispatch_preempted(
                token, partial_epoch=partial_epoch
            ):
                raise _DispatchPreempted("preempted")
            if status is _DispatchOutcome.DISPATCHED:
                return
            if detail == self._TITLE_CHANGED_PRE_DISPATCH:
                detail = self._FOREGROUND_CHANGED_PRE_DISPATCH
            raise DispatchAborted("blocked", detail)

        pinned_prep["_recheck"] = _recheck_mid_dispatch
        pinned_prep["_is_cancelled"] = lambda: (
            token.is_cancelled() or self._is_dispatch_preempted(token, partial_epoch=partial_epoch)
        )

        with self.runtime.pin_screen_bounds(bounds), self.runtime.pin_action_prep(pinned_prep):
            try:
                expected_ptr = self.runtime.expected_pointer_after(action)
            except Exception:
                expected_ptr = None

            sampled_ptr: list[tuple[int, int] | None] = []
            status, detail = self._sample_live_invariants_sync(
                fallback_title,
                token,
                expected_window=bound_window,
                require_window_id=require_wid,
                sampled_ptr_out=sampled_ptr,
                allow_focus_handoff_settle=allow_focus_handoff_settle,
                partial_epoch=partial_epoch,
            )
            if status is not _DispatchOutcome.DISPATCHED:
                return status, None, detail
            if token.is_cancelled():
                return _DispatchOutcome.CANCELLED, None, "cancelled"
            if self._is_dispatch_preempted(token, partial_epoch=partial_epoch):
                return _DispatchOutcome.PREEMPTED, None, "preempted"
            last_pre_ptr[0] = sampled_ptr[-1] if sampled_ptr else None

            try:
                receipt = self.runtime.dispatch(action, action_id)
            except DispatchAborted as exc:
                outcome, reason = self._classify_dispatch_abort(
                    exc, token, partial_epoch=partial_epoch
                )
                return outcome, None, reason

        if not receipt.ok:
            if token.is_cancelled():
                return _DispatchOutcome.CANCELLED, None, "cancelled"
            if self._is_dispatch_preempted(token, partial_epoch=partial_epoch):
                return _DispatchOutcome.PREEMPTED, None, "preempted"

        # Update only this run's isolated baseline using the deterministic dispatched target —
        # never blindly trust a post-dispatch readback that may already reflect human takeover.
        if receipt.ok and expected_ptr is not None and not token.is_cancelled():
            guard.record_dispatched_pointer(expected_ptr)
            post_ptr = self._wait_for_dispatched_pointer_sync(
                guard,
                pre_ptr=last_pre_ptr[0],
                token=token,
                partial_epoch=partial_epoch,
            )
            if (
                not token.is_cancelled()
                and not self._is_dispatch_preempted(token, partial_epoch=partial_epoch)
                and guard.detect_human_takeover(post_ptr)
            ):
                return (
                    _DispatchOutcome.DISPATCHED,
                    receipt,
                    "Human pointer takeover detected; yielding control",
                )
        return _DispatchOutcome.DISPATCHED, receipt, ""

    def _start_run_token(self, loop: asyncio.AbstractEventLoop) -> _RunToken:
        run_monitor = self._new_monitor()
        with self._lock:
            prev_token = self._active_token
            self.revision += 1
            token = _RunToken(
                self.revision,
                loop,
                guard=None,
                monitor=run_monitor,
                act_while_speaking_enabled=self._act_while_speaking_enabled,
            )
            base_confirm = self._confirm_callback
            if base_confirm is not None:

                def _tracked_confirm(
                    action: DesktopAction,
                    reason: str,
                    *,
                    _cb: Callable[[DesktopAction, str], bool] = base_confirm,
                    _tok: _RunToken = token,
                ) -> bool:
                    _tok.set_awaiting_confirmation(True)
                    try:
                        return bool(_cb(action, reason))
                    finally:
                        _tok.set_awaiting_confirmation(False)

                run_guard = self._new_guard(confirm_callback=_tracked_confirm)
            else:
                run_guard = self._new_guard()
            token.guard = run_guard
            self._active_token = token
            self.guard = run_guard
            self.monitor = run_monitor
        if prev_token is not None:
            prev_token.cancel()
        return token

    def _gateway_headers(self, url: str) -> dict[str, str]:
        if self.settings.gateway.auth_token and same_gateway_origin(url, self.settings.gateway_url):
            return {"Authorization": f"Bearer {self.settings.gateway.auth_token}"}
        return {}

    @staticmethod
    def _is_older_frame_seq(msg: dict[str, Any], current_seq: int) -> bool:
        raw = msg.get("frame_seq")
        return isinstance(raw, int) and not isinstance(raw, bool) and raw < current_seq

    @staticmethod
    def _build_goal_set_payload(state: _GoalLoopState) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": "goal.set",
            "goal": state.goal,
            "revision": state.revision,
        }
        if state.platform_os:
            payload["platform_os"] = state.platform_os
        if state.supports_duplex_streaming:
            payload["stream_frames"] = True
        if state.streaming_init and not state.goal:
            payload["streaming_start"] = True
        return payload

    def _build_frame_push_payload(
        self, frame: FrameRecord, *, trigger: str | None = None, revision: int | None = None
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": "frame.push",
            "frame_seq": frame.frame_seq,
            "captured_ms": frame.captured_ms,
            "width": frame.width,
            "height": frame.height,
            "digest": frame.digest,
            "window_title": frame.window_title,
            "image_b64": base64.b64encode(frame.jpeg_bytes).decode("ascii"),
        }
        if trigger is not None:
            payload["trigger"] = trigger
        if revision is not None:
            payload["revision"] = revision
        if frame.ax_tree and trigger != "stream" and self.ax_tree_enabled:
            payload["ax_tree"] = frame.ax_tree
        return payload

    async def _push_initial_context_frame_if_safe(
        self, ws: Any, state: _GoalLoopState, frame: FrameRecord | None
    ) -> bool:
        """Push one verified passive context frame (`trigger='stream'`) before initial barge-in wait.

        Satisfies an early native-audio `audio.commit` without issuing `turn.request` or uploading
        protected/unverified/unstable windows.
        """
        if (
            state.last_pushed_digest
            or not state.supports_native_audio_stream
            or state.token.is_cancelled()
        ):
            return False
        cand = frame
        if cand is None:
            monitor = state.token.monitor or self.monitor

            def _pre_capture_allow(fg: WindowInfo) -> bool:
                if self._window_is_protected(state.guard, fg) is not None:
                    return False
                return bool(
                    fg.readable and (fg.window_id or fg.title or fg.app_name or fg.owner_name)
                )

            seq = monitor.allocate_frame_seq()
            try:
                cand = await asyncio.to_thread(
                    self.runtime.capture_if_changed,
                    seq,
                    last_digest="",
                    force=True,
                    max_width=monitor.max_width,
                    quality=monitor.jpeg_quality,
                    pre_capture_allow=_pre_capture_allow,
                )
            except Exception:
                return False
        if (
            cand is None
            or state.token.is_cancelled()
            or state.last_pushed_digest
            or not cand.window_stable
            or not cand.jpeg_bytes
            or self._frame_window_violation(state.guard, cand) is not None
        ):
            return False
        state.last_pushed_digest = cand.digest
        await self._ws_send_json(
            ws,
            state,
            self._build_frame_push_payload(cand, trigger="stream", revision=state.revision),
        )
        return True

    def _parse_proposal_msg(
        self,
        msg: dict[str, Any],
        state: _GoalLoopState,
        *,
        frame_seq: int,
        fallback_action_id: str,
    ) -> tuple[tuple[str, DesktopAction] | None, str | None]:
        prop_err = self._expect_wire(
            msg,
            "action.proposal",
            session_id=state.session_id,
            revision=state.revision,
            frame_seq=frame_seq,
        )
        if prop_err is not None:
            return None, prop_err
        try:
            action_raw = msg.get("action")
            if not isinstance(action_raw, dict):
                raise ProtocolError("Proposal missing 'action' object")
            action = DesktopAction.from_dict(action_raw)
        except ProtocolError as exc:
            return None, str(exc)
        action_id = str(msg.get("action_id") or fallback_action_id)
        return (action_id, action), None

    @staticmethod
    def _discard_dropped_passive_seq(state: _GoalLoopState, msg: dict[str, Any]) -> None:
        raw_seq = msg.get("frame_seq")
        if isinstance(raw_seq, int) and not isinstance(raw_seq, bool):
            state.dropped_passive_frame_seqs.discard(raw_seq)

    async def _ack_dropped_passive_proposal(
        self, ws: Any, state: _GoalLoopState, msg: dict[str, Any]
    ) -> None:
        """Report `dropped:wait_timeout` when a timed-out passive proposal arrives late."""
        raw_seq = msg.get("frame_seq")
        if (
            not isinstance(raw_seq, int)
            or isinstance(raw_seq, bool)
            or raw_seq not in state.dropped_passive_frame_seqs
        ):
            return
        state.dropped_passive_frame_seqs.discard(raw_seq)
        if state.token.is_cancelled():
            return
        if msg.get("session_id") is not None and msg.get("session_id") != state.session_id:
            return
        if msg.get("revision") is not None and msg.get("revision") != state.revision:
            return
        raw_aid = msg.get("action_id")
        action_id = (
            raw_aid.strip()
            if isinstance(raw_aid, str) and raw_aid.strip()
            else f"dropped-passive-{raw_seq}"
        )
        wire_receipt = ExecutionReceipt(
            action_id=action_id,
            ok=False,
            detail="dropped:wait_timeout",
            blocked=False,
            denied=False,
        )
        payload: dict[str, Any] = {"type": "action.receipt", **wire_receipt.to_dict()}
        action_raw = msg.get("action")
        if isinstance(action_raw, dict):
            with contextlib.suppress(ProtocolError):
                payload["action"] = summarize_action(DesktopAction.from_dict(action_raw))
        await self._ws_send_json(ws, state, payload)

    async def _recv_expected_ack(
        self,
        state: _GoalLoopState,
        expected_type: str,
        *,
        revision: int,
        require_session_id: bool = False,
        ws: Any = None,
    ) -> str | None:
        """Consume gateway control ack while draining stale async frames/proposals."""
        deadline = asyncio.get_running_loop().time() + self._STEER_ACK_TIMEOUT_S
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0.0:
                return f"timeout waiting for {expected_type}"
            msg = await self._recv_or_cancel(state, preempt_on_steer=False, timeout=remaining)
            if state.token.is_cancelled():
                return "cancelled"
            if msg is None:
                return f"timeout waiting for {expected_type}"
            mtype = msg.get("type")
            if mtype == expected_type:
                check_sid = (
                    state.session_id
                    if require_session_id or msg.get("session_id") is not None
                    else None
                )
                check_rev = (
                    revision if require_session_id or msg.get("revision") is not None else None
                )
                return self._expect_wire(
                    msg, expected_type, session_id=check_sid, revision=check_rev
                )
            if mtype in self._STALE_PREEMPT_WIRE_TYPES:
                if mtype == "action.proposal" and ws is not None:
                    await self._ack_dropped_passive_proposal(ws, state, msg)
                elif mtype == "turn.silent":
                    self._discard_dropped_passive_seq(state, msg)
                continue
            return f"unexpected type {mtype!r} ({msg.get('detail') or 'no detail'})"

    @staticmethod
    def _barge_in_exit_reason(
        token: _RunToken,
    ) -> Literal["cancelled", "steered", "resumed"] | None:
        if token.is_cancelled():
            return "cancelled"
        if token.has_pending_steer():
            return "steered"
        if not token.is_barge_in_active():
            return "resumed"
        return None

    def _apply_native_steer_state(self, state: _GoalLoopState, text: str) -> None:
        clean = (text or "").strip()
        if clean:
            merged_goal = f"{state.goal} | {clean}"
            state.goal = merged_goal[-2000:] if len(merged_goal) > 2000 else merged_goal
        state.consecutive_noops = 0
        state.consecutive_static_waits = 0
        state.last_static_wait_digest = ""
        state.title_reobserve_count = 0
        state.reobserve_identity = None
        state.force_reobserve = True
        state.guard.reset_loop_state()
        state.token.clear_barge_in()
        if self._on_barge_in_change is not None:
            with contextlib.suppress(Exception):
                self._on_barge_in_change(False)

    async def _wait_during_barge_in(
        self, state: _GoalLoopState, timeout_s: float, *, ws: Any = None
    ) -> tuple[
        Literal[
            "cancelled",
            "steered",
            "native_steered",
            "resumed",
            "timeout",
            "audio_error",
            "partial_steer",
        ],
        str,
    ]:
        """Suspend while `barge_in_active`, reacting to concurrent WS reader transcript/error updates."""
        token = state.token
        deadline = asyncio.get_running_loop().time() + timeout_s
        while True:
            if token.is_cancelled():
                return "cancelled", ""
            native_steer = token.consume_native_steer_applied()
            if native_steer is not None:
                self._apply_native_steer_state(state, native_steer)
                return "native_steered", ""
            reason = self._barge_in_exit_reason(token)
            if reason is not None:
                return reason, ""
            if token.has_pending_partial():
                if state.supports_act_while_speaking:
                    return "partial_steer", ""
                token.pop_pending_partial()

            token.steer_wakeup.clear()
            if token.is_cancelled():
                return "cancelled", ""
            native_steer = token.consume_native_steer_applied()
            if native_steer is not None:
                self._apply_native_steer_state(state, native_steer)
                return "native_steered", ""
            reason = self._barge_in_exit_reason(token)
            if reason is not None:
                return reason, ""
            if token.has_pending_partial():
                if state.supports_act_while_speaking:
                    return "partial_steer", ""
                token.pop_pending_partial()

            wait_timeout: float | None
            if (
                state.native_draft_pending or token.is_barge_in_held()
            ) and state.native_audio_error is None:
                wait_timeout = None
            else:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0.0:
                    if state.native_audio_error is not None:
                        return "audio_error", state.native_audio_error
                    return "timeout", ""
                wait_timeout = remaining

            kind, wire_seq, raw_msg = await self._dequeue_ws_msg(
                state, wait_on_steer=True, timeout=wait_timeout
            )
            if kind == "cancelled" or token.is_cancelled():
                return "cancelled", ""
            if kind == "msg":
                assert raw_msg is not None
                try:
                    parsed = json.loads(raw_msg)
                except (ValueError, TypeError):
                    parsed = None
                if isinstance(parsed, dict) and parsed.get("type") in {
                    "partial.hold",
                    "partial.ignored",
                }:
                    continue
                if (
                    isinstance(parsed, dict)
                    and parsed.get("type") == "action.proposal"
                    and ws is not None
                ):
                    await self._ack_dropped_passive_proposal(ws, state, parsed)
                    continue
                if isinstance(parsed, dict) and parsed.get("type") == "turn.silent":
                    self._discard_dropped_passive_seq(state, parsed)
                    continue
                if isinstance(parsed, dict) and parsed.get("type") == "error":
                    detail = str(parsed.get("detail") or "gateway_error").strip()
                    if "audio" in detail.lower():
                        if wire_seq > state.last_transcript_wire_seq:
                            state.native_audio_error = detail
                            state.native_draft_pending = False
                            await self._dispatch_transcript(
                                {
                                    "type": "transcript.final",
                                    "text": "",
                                    "is_stop": False,
                                    "suppressed": False,
                                    "native_audio": True,
                                    "applied_steer": False,
                                    "error": detail,
                                }
                            )
                    else:
                        return "audio_error", detail
                continue
            if kind == "timeout":
                if token.is_cancelled():
                    return "cancelled", ""
                native_after = token.consume_native_steer_applied()
                if native_after is not None:
                    self._apply_native_steer_state(state, native_after)
                    return "native_steered", ""
                exit_reason = self._barge_in_exit_reason(token)
                if exit_reason is not None:
                    return exit_reason, ""
                if state.native_audio_error is not None:
                    return "audio_error", state.native_audio_error
                if state.native_draft_pending or token.is_barge_in_held():
                    continue
                return "timeout", ""

    async def _recv_partial_wire_msg(
        self,
        state: _GoalLoopState,
        *,
        expected_types: frozenset[str],
        frame_seq: int,
        partial_epoch: int,
        partial_seq: int | None = None,
        ws: Any = None,
    ) -> tuple[dict[str, Any] | None, str]:
        """Receive one partial-steer wire frame, aborting on cancel, resume, steer, or epoch bump."""
        token = state.token
        deadline = asyncio.get_running_loop().time() + self._PARTIAL_TURN_TIMEOUT_S
        while True:
            if token.is_cancelled():
                return None, "cancelled"
            if token.is_partial_aborted(partial_epoch):
                state.drain_stale_wire = True
                return None, "preempted"
            token.steer_wakeup.clear()
            if token.is_cancelled():
                return None, "cancelled"
            if token.is_partial_aborted(partial_epoch):
                state.drain_stale_wire = True
                return None, "preempted"
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0.0:
                state.drain_stale_wire = True
                return None, "timeout"

            kind, _wire_seq, raw_msg = await self._dequeue_ws_msg(
                state, wait_on_steer=True, timeout=remaining
            )
            if kind == "cancelled" or token.is_cancelled():
                return None, "cancelled"
            if token.is_partial_aborted(partial_epoch):
                state.drain_stale_wire = True
                return None, "preempted"
            if kind == "timeout":
                state.drain_stale_wire = True
                return None, "timeout"
            if kind == "steer":
                # Newer partial arrived within the same valid epoch; let this ~200ms turn finish.
                continue
            assert raw_msg is not None
            try:
                parsed = json.loads(raw_msg)
            except (ValueError, TypeError):
                return {"type": "error", "detail": "malformed gateway JSON"}, "error"
            msg = parsed if isinstance(parsed, dict) else {}
            mtype = str(msg.get("type") or "")
            if mtype == "frame.ack" and msg.get("trigger") == "stream":
                continue
            if mtype in {
                "audio.ack",
                "audio.chunk.ack",
                "goal.barge_in.ack",
                "turn.silent",
                "turn.ignored",
            }:
                if mtype == "turn.silent":
                    self._discard_dropped_passive_seq(state, msg)
                continue
            if mtype == "error":
                return msg, "error"
            if mtype in expected_types:
                if mtype == "frame.ack":
                    if self._is_older_frame_seq(msg, frame_seq):
                        continue
                    if self._expect_wire(msg, "frame.ack", frame_seq=frame_seq) is not None:
                        continue
                    return msg, "ok"
                if mtype in {"partial.hold", "partial.ignored"}:
                    got_seq = msg.get("seq")
                    if (
                        partial_seq is not None
                        and isinstance(got_seq, int)
                        and not isinstance(got_seq, bool)
                        and got_seq != partial_seq
                    ):
                        continue
                    return msg, "ok"
                if mtype == "action.proposal":
                    if msg.get("speculative") is not True:
                        if self._is_older_frame_seq(msg, frame_seq) and ws is not None:
                            await self._ack_dropped_passive_proposal(ws, state, msg)
                        continue
                    got_pseq = msg.get("partial_seq")
                    if (
                        partial_seq is not None
                        and isinstance(got_pseq, int)
                        and not isinstance(got_pseq, bool)
                        and got_pseq != partial_seq
                    ):
                        continue
                    if self._is_older_frame_seq(msg, frame_seq):
                        continue
                    return msg, "ok"
            if mtype == "action.proposal" and ws is not None:
                await self._ack_dropped_passive_proposal(ws, state, msg)
                continue
            if mtype in self._STALE_PREEMPT_WIRE_TYPES:
                continue
            return msg, "error"

    async def _handle_partial_steer_once(
        self, ws: Any, state: _GoalLoopState
    ) -> ControllerRunSummary | None:
        """Evaluate one streaming partial utterance and safely execute reversible actions only."""
        item = state.token.pop_pending_partial()
        if item is None:
            return None
        p_seq, expected_epoch, uid, p_text = item
        sent_partial_to_gw = False

        async def _abort_in_flight_partial() -> None:
            state.drain_stale_wire = True
            if (
                sent_partial_to_gw
                and state.supports_live_steering
                and not state.token.is_cancelled()
                and state.token.is_barge_in_active()
            ):
                with contextlib.suppress(Exception):
                    await self._ws_send_json(
                        ws, state, {"type": "goal.barge_in", "revision": state.revision}
                    )

        if state.token.is_cancelled():
            return await self._cancel_run(ws, state, state.steps_done)
        if state.token.is_partial_aborted(expected_epoch):
            return None
        if state.steps_done >= self.settings.safety.max_steps:
            return None

        monitor = state.token.monitor or self.monitor
        try:
            frame = await asyncio.to_thread(monitor.capture_now)
        except Exception:
            return None
        if state.token.is_cancelled():
            return await self._cancel_run(ws, state, state.steps_done)
        if state.token.is_partial_aborted(expected_epoch):
            return None
        if not frame.window_stable or self._frame_window_violation(state.guard, frame) is not None:
            self._emit_trace(
                {
                    "kind": "step.partial_hold",
                    "utterance_id": uid,
                    "reason": "window_unverified",
                }
            )
            return None
        if frame.digest and frame.digest in state.speculative_acted_digests.get(uid, ()):
            self._emit_trace(
                {
                    "kind": "step.partial_hold",
                    "utterance_id": uid,
                    "reason": "duplicate_frame_digest",
                }
            )
            return None
        if self.ax_tree_enabled:
            ax_tree = await asyncio.to_thread(self._capture_ax_tree_safe, state.guard, frame)
            if state.token.is_cancelled():
                return await self._cancel_run(ws, state, state.steps_done)
            if state.token.is_partial_aborted(expected_epoch):
                return None
            frame.ax_tree = ax_tree if self.ax_tree_enabled else ""

        if state.token.is_partial_aborted(expected_epoch):
            return None
        state.last_pushed_digest = frame.digest
        await self._ws_send_json(ws, state, self._build_frame_push_payload(frame, trigger="active"))
        _fack, ack_status = await self._recv_partial_wire_msg(
            state,
            expected_types=frozenset({"frame.ack"}),
            frame_seq=frame.frame_seq,
            partial_epoch=expected_epoch,
            ws=ws,
        )
        if ack_status == "cancelled":
            return await self._cancel_run(ws, state, state.steps_done)
        if ack_status != "ok" or state.token.is_partial_aborted(expected_epoch):
            return None

        sent_partial_to_gw = True
        await self._ws_send_json(
            ws,
            state,
            {
                "type": "goal.partial_steer",
                "revision": state.revision,
                "seq": p_seq,
                "utterance_id": uid,
                "text": p_text,
                "frame_seq": frame.frame_seq,
                "platform_os": state.platform_os,
            },
        )
        reply, reply_status = await self._recv_partial_wire_msg(
            state,
            expected_types=frozenset({"partial.hold", "partial.ignored", "action.proposal"}),
            frame_seq=frame.frame_seq,
            partial_epoch=expected_epoch,
            partial_seq=p_seq,
            ws=ws,
        )
        if reply_status == "cancelled":
            return await self._cancel_run(ws, state, state.steps_done)
        if reply_status != "ok" or reply is None or state.token.is_partial_aborted(expected_epoch):
            await _abort_in_flight_partial()
            return None

        mtype = str(reply.get("type") or "")
        if mtype in {"partial.hold", "partial.ignored"}:
            raw_lat = reply.get("latency_ms")
            lat_ms = (
                round(float(raw_lat), 1)
                if isinstance(raw_lat, int | float) and not isinstance(raw_lat, bool)
                else None
            )
            self._emit_trace(
                {
                    "kind": "step.partial_hold",
                    "utterance_id": uid,
                    "reason": str(reply.get("reason") or "incomplete_speech"),
                    "model": str(reply.get("model") or ""),
                    "model_latency_ms": lat_ms,
                }
            )
            return None

        if state.token.is_cancelled():
            return await self._cancel_run(ws, state, state.steps_done)
        if state.token.is_partial_aborted(expected_epoch):
            await _abort_in_flight_partial()
            return None

        spec_step = state.steps_done + 1
        proposal, prop_err = self._parse_proposal_msg(
            reply, state, frame_seq=frame.frame_seq, fallback_action_id=f"spec-{p_seq}"
        )
        if prop_err is not None or proposal is None:
            return None
        action_id, action = proposal

        # Defense-in-depth client safety check: NEVER dispatch unsafe/destructive actions
        # or pop up confirmation modals during speculative partial execution.
        if action.kind not in SPECULATIVE_PARTIAL_ALLOWED_KINDS or action.risk == "destructive":
            self._emit_trace(
                {
                    "kind": "step.partial_hold",
                    "utterance_id": uid,
                    "reason": "safety_held",
                }
            )
            return None

        live_ptr = await asyncio.to_thread(self.runtime.pointer_position)
        live_fg = await asyncio.to_thread(self.runtime.foreground_window)
        if state.token.is_cancelled():
            return await self._cancel_run(ws, state, state.steps_done)
        if state.token.is_partial_aborted(expected_epoch):
            await _abort_in_flight_partial()
            return None
        require_wid = self.runtime.requires_stable_window_id()
        live_err = self._validate_live_window(state.guard, live_fg, require_window_id=require_wid)
        if live_err is None and state.guard.detect_human_takeover(live_ptr):
            return state.fail(state.steps_done, "Human pointer takeover detected; yielding control")
        if live_err is None and not self._matches_captured_window(live_fg, frame):
            live_err = "blocked: foreground window changed since screenshot capture"
        if live_err is not None:
            self._emit_trace(
                {
                    "kind": "step.partial_hold",
                    "utterance_id": uid,
                    "reason": "safety_held",
                }
            )
            return None

        live_title = live_fg.title or live_fg.app_name or frame.window_title
        loop_snapshot = state.guard.snapshot_loop_state()
        screen_changed = (
            (frame.digest != state.last_frame_digest) if state.last_frame_digest else None
        )
        verdict = await asyncio.to_thread(
            state.guard.check_action,
            action,
            window_title=live_title,
            frame_digest=frame.digest,
            current_pointer_px=live_ptr,
            screen_changed=screen_changed,
            allow_confirm_prompt=False,
        )
        if state.token.is_cancelled():
            return await self._cancel_run(ws, state, state.steps_done)
        if state.token.is_partial_aborted(expected_epoch):
            state.guard.restore_loop_state(loop_snapshot)
            await _abort_in_flight_partial()
            return None
        if not verdict.allowed or verdict.requires_confirmation:
            state.guard.restore_loop_state(loop_snapshot)
            self._emit_trace(
                {
                    "kind": "step.partial_hold",
                    "utterance_id": uid,
                    "reason": "safety_held",
                }
            )
            return None

        self._emit_proposal_trace(
            step=spec_step,
            reply=reply,
            frame=frame,
            proposal=proposal,
            prop_err=None,
            speculative=True,
            utterance_id=uid,
        )

        dispatch_task = asyncio.create_task(
            asyncio.to_thread(
                self._safe_dispatch_sync,
                action,
                action_id,
                live_title,
                state.token,
                expected_window=live_fg,
                partial_epoch=expected_epoch,
            )
        )
        try:
            outcome, maybe_receipt, detail = await asyncio.shield(dispatch_task)
        except asyncio.CancelledError:
            state.token.cancel()
            dispatch_task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
            try:
                outcome, maybe_receipt, detail = await asyncio.wait_for(
                    asyncio.shield(dispatch_task), timeout=0.15
                )
            except (TimeoutError, asyncio.TimeoutError):
                self._pending_dispatch_reconcile = (
                    dispatch_task,
                    ws,
                    state,
                    spec_step,
                    action,
                    frame.digest,
                )
            except BaseException:
                pass
            else:
                if outcome is _DispatchOutcome.DISPATCHED and maybe_receipt is not None:
                    with contextlib.suppress(BaseException):
                        await self._record_step_receipt(
                            ws,
                            state,
                            spec_step,
                            action,
                            maybe_receipt,
                            frame_digest=frame.digest,
                            send_ws=False,
                            speculative=True,
                            utterance_id=uid,
                        )
            raise

        if outcome is _DispatchOutcome.CANCELLED:
            return await self._cancel_run(ws, state, state.steps_done)
        if outcome is _DispatchOutcome.PREEMPTED:
            state.guard.restore_loop_state(loop_snapshot)
            return None
        if outcome is _DispatchOutcome.BLOCKED:
            state.guard.restore_loop_state(loop_snapshot)
            self._emit_trace(
                {
                    "kind": "step.partial_hold",
                    "utterance_id": uid,
                    "reason": "safety_held",
                }
            )
            return None

        assert maybe_receipt is not None
        if not maybe_receipt.ok:
            state.guard.rollback_failed_dispatch(action, loop_snapshot)
        state.steps_done = spec_step
        if frame.digest:
            seen_digests = state.speculative_acted_digests.pop(uid, None)
            if seen_digests is None:
                seen_digests = set()
            if len(seen_digests) < self._MAX_SPECULATIVE_DIGESTS_PER_UTT:
                seen_digests.add(frame.digest)
            state.speculative_acted_digests[uid] = seen_digests
            while len(state.speculative_acted_digests) > self._MAX_SPECULATIVE_UTTERANCES:
                state.speculative_acted_digests.pop(next(iter(state.speculative_acted_digests)))
        await self._record_step_receipt(
            ws,
            state,
            spec_step,
            action,
            maybe_receipt,
            frame_digest=frame.digest,
            send_ws=not state.token.is_cancelled(),
            speculative=True,
            utterance_id=uid,
        )
        if state.token.is_cancelled():
            return await self._cancel_run(ws, state, state.steps_done)
        if detail:
            return state.fail(state.steps_done, detail)
        return None

    async def _send_control_and_ack(
        self,
        ws: Any,
        state: _GoalLoopState,
        payload: dict[str, Any],
        expected_type: str,
        steps_done: int,
        *,
        revision: int | None = None,
        require_session_id: bool = False,
    ) -> ControllerRunSummary | None:
        await self._ws_send_json(ws, state, payload)
        ack_err = await self._recv_expected_ack(
            state,
            expected_type,
            revision=state.revision if revision is None else revision,
            require_session_id=require_session_id,
            ws=ws,
        )
        if ack_err == "cancelled":
            return await self._cancel_run(ws, state, steps_done)
        if ack_err is not None:
            return state.fail(steps_done, f"gateway_error: invalid {expected_type}: {ack_err}")
        state.drain_stale_wire = False
        return None

    async def _handle_barge_in_pause(
        self, ws: Any, state: _GoalLoopState, steps_done: int
    ) -> ControllerRunSummary | None:
        """Notify gateway of barge-in pause, await steer/resume/cancel, and resume cleanly."""
        try:
            if state.supports_live_steering:
                async with state.ws_send_lock:
                    need_send = not state.barge_in_sent_to_gateway
                    if need_send:
                        await ws.send(
                            json.dumps({"type": "goal.barge_in", "revision": state.revision})
                        )
                        state.barge_in_sent_to_gateway = True
                if need_send:
                    ack_err = await self._recv_expected_ack(
                        state,
                        "goal.barge_in.ack",
                        revision=state.revision,
                        ws=ws,
                    )
                    if ack_err == "cancelled":
                        return await self._cancel_run(ws, state, steps_done)
                    if ack_err is not None:
                        return state.fail(
                            steps_done, f"gateway_error: invalid goal.barge_in.ack: {ack_err}"
                        )
                    state.drain_stale_wire = False

            if (
                not state.last_pushed_digest
                and state.supports_native_audio_stream
                and not state.token.is_cancelled()
            ):
                await self._push_initial_context_frame_if_safe(ws, state, None)

            while True:
                wait_s = (
                    self._STREAMING_INIT_IDLE_TIMEOUT_S
                    if (state.streaming_init and not state.goal.strip())
                    else self._BARGE_IN_AUTO_RESUME_S
                )
                outcome, err_detail = await self._wait_during_barge_in(state, wait_s, ws=ws)
                if outcome == "partial_steer":
                    partial_summary = await self._handle_partial_steer_once(ws, state)
                    if partial_summary is not None:
                        return partial_summary
                    continue
                break
            cur_steps = max(steps_done, state.steps_done)
            if outcome == "cancelled":
                return await self._cancel_run(ws, state, cur_steps)
            if outcome == "audio_error":
                state.token.clear_barge_in()
                if self._on_barge_in_change is not None:
                    with contextlib.suppress(Exception):
                        self._on_barge_in_change(False)
                return state.fail(cur_steps, f"gateway_error: {err_detail or 'audio_error'}")
            if outcome == "native_steered":
                self._drain_inbox_before(state, state.last_transcript_wire_seq)
                return None
            if outcome == "steered":
                return None
            if outcome == "timeout":
                state.token.clear_barge_in()
                if self._on_barge_in_change is not None:
                    with contextlib.suppress(Exception):
                        self._on_barge_in_change(False)
                if state.token.has_pending_steer():
                    return None

            if (
                state.streaming_init
                and not state.goal.strip()
                and not state.token.has_pending_steer()
            ):
                await self._send_cancel_best_effort(
                    ws, state.revision, send_lock=state.ws_send_lock
                )
                return ControllerRunSummary(
                    goal="",
                    completed=False,
                    steps=cur_steps,
                    revision=state.revision,
                    reason="streaming_utterance_discarded",
                    receipts=state.receipts,
                )

            if state.supports_live_steering:
                self._drain_audio_errors_before(state, state.last_transcript_wire_seq)
                err = await self._send_control_and_ack(
                    ws,
                    state,
                    {"type": "goal.resume", "revision": state.revision},
                    "goal.resumed",
                    cur_steps,
                )
                if err is not None:
                    return err
            state.force_reobserve = True
            return None
        finally:
            self._reset_barge_in_ephemeral_state(state)
            state.consecutive_static_waits = 0
            state.last_static_wait_digest = ""
            state.wait_screen_changed = False
            state.drain_stale_wire = True
            self._drain_audio_errors_before(state, state.last_transcript_wire_seq)

    async def _apply_pending_steering(
        self, ws: Any, state: _GoalLoopState, steps_done: int
    ) -> ControllerRunSummary | None:
        """Apply queued steering text in-place (or degrade cleanly to `goal.set` on legacy gateways)."""
        steers = state.token.pop_all_steers()
        if not steers:
            return None
        self._reset_barge_in_ephemeral_state(state)
        self._drain_audio_errors_before(state, state.last_transcript_wire_seq)
        steering_text = "; ".join(steers)
        was_streaming_init = state.streaming_init and not state.goal.strip()
        if was_streaming_init:
            state.goal = steering_text[-2000:]
            state.streaming_init = False
        else:
            merged_goal = f"{state.goal} | {steering_text}"
            state.goal = merged_goal[-2000:] if len(merged_goal) > 2000 else merged_goal
        state.consecutive_noops = 0
        state.consecutive_static_waits = 0
        state.last_static_wait_digest = ""
        state.title_reobserve_count = 0
        state.reobserve_identity = None
        state.force_reobserve = True
        state.guard.reset_loop_state()

        if state.supports_live_steering and (
            not was_streaming_init or state.supports_act_while_speaking
        ):
            return await self._send_control_and_ack(
                ws,
                state,
                {"type": "goal.steer", "revision": state.revision, "text": steering_text},
                "goal.steered",
                max(steps_done, state.steps_done),
            )

        state.dropped_passive_frame_seqs.clear()
        next_rev = self._bump_token_revision(state.token)
        return await self._send_control_and_ack(
            ws,
            state,
            self._build_goal_set_payload(state),
            "goal.ack",
            max(steps_done, state.steps_done),
            revision=next_rev,
            require_session_id=True,
        )

    async def _handle_live_interrupt(
        self, ws: Any, state: _GoalLoopState, steps_done: int
    ) -> ControllerRunSummary | None:
        """Process any pending barge-in pause and/or live steering updates before continuing."""
        state.prefetched_proposal = None
        state.consecutive_static_waits = 0
        state.last_static_wait_digest = ""
        state.wait_screen_changed = False
        while not state.token.is_cancelled():
            native_steer = state.token.consume_native_steer_applied()
            if native_steer is not None:
                self._apply_native_steer_state(state, native_steer)
                self._reset_barge_in_ephemeral_state(state)
                state.drain_stale_wire = True
                self._drain_inbox_before(state, state.last_transcript_wire_seq)
                continue
            if state.token.is_barge_in_active():
                err_summary = await self._handle_barge_in_pause(ws, state, steps_done)
                if err_summary is not None:
                    return err_summary
                continue
            if state.token.has_pending_steer():
                err_summary = await self._apply_pending_steering(ws, state, steps_done)
                if err_summary is not None:
                    return err_summary
                continue
            return None
        return await self._cancel_run(ws, state, max(steps_done, state.steps_done))

    async def _handshake_gateway(
        self, ws: Any, state: _GoalLoopState
    ) -> ControllerRunSummary | None:
        welcome = await self._recv_or_cancel(state)
        if welcome is None:
            return await self._cancel_run(ws, state, 0)
        if welcome.get("type") != "welcome":
            await ws.close(code=1000)
            raise RuntimeError(f"Unexpected gateway handshake: {welcome}")
        try:
            state.session_id = parse_non_empty_str(welcome.get("session_id"), "session_id")
        except ProtocolError as exc:
            await ws.close(code=1000)
            raise RuntimeError(f"Gateway welcome handshake invalid 'session_id': {exc}") from exc

        state.supports_live_steering = welcome.get("live_steering") is True
        state.supports_act_while_speaking = welcome.get("act_while_speaking") is True
        state.supports_duplex_streaming = welcome.get("duplex_streaming") is True
        raw_action_fmt = welcome.get("action_format")
        state.action_format = (
            raw_action_fmt.strip()
            if isinstance(raw_action_fmt, str) and raw_action_fmt.strip()
            else "json"
        )
        state.supports_native_audio_stream = welcome.get("native_audio_stream") is True
        state.video_stream_fps = self._parse_video_stream_fps(welcome.get("video_stream_fps"))

        await self._ws_send_json(ws, state, self._build_goal_set_payload(state))
        goal_ack = await self._recv_or_cancel(state)
        if goal_ack is None:
            return await self._cancel_run(ws, state, 0)
        ack_err = self._expect_wire(
            goal_ack, "goal.ack", session_id=state.session_id, revision=state.revision
        )
        if ack_err is not None:
            return state.fail(0, f"gateway_error: invalid goal.ack: {ack_err}")
        if state.streaming_init and state.supports_act_while_speaking:
            state.barge_in_sent_to_gateway = True
        with self._lock:
            if self._active_token is state.token:
                self._active_ws = ws
                self._active_state = state
        if self._on_capabilities_change is not None:
            with contextlib.suppress(Exception):
                self._on_capabilities_change(
                    {
                        "action_format": state.action_format,
                        "native_audio_stream": state.supports_native_audio_stream,
                        "video_stream_fps": state.video_stream_fps,
                        "act_while_speaking": state.supports_act_while_speaking,
                    }
                )
        return None

    async def _prepare_step_observation(
        self, ws: Any, state: _GoalLoopState, step: int
    ) -> tuple[FrameRecord | None, ControllerRunSummary | None, bool]:
        """Acquire a stable, verified frame for `step`, handling HUD handoff & step>=2 focus settle."""
        frame: FrameRecord | None = None
        settled_step1_focus = False
        step1_bound_target: tuple[str, str] | None = None
        step_settle_deadline: float | None = None
        settle_retries = 0
        if state.post_open_app_settle:
            step_settle_deadline = time.monotonic() + self._POST_OPEN_APP_SETTLE_S
            settle_outcome, settle_err = await asyncio.to_thread(
                self._wait_for_readable_foreground_sync,
                state.guard,
                state.token,
                step_settle_deadline,
            )
            if settle_outcome is _DispatchOutcome.CANCELLED:
                state.post_open_app_settle = False
                return None, await self._cancel_run(ws, state, step - 1), False
            if settle_outcome is _DispatchOutcome.PREEMPTED:
                return None, None, True
            if settle_outcome is _DispatchOutcome.BLOCKED:
                state.post_open_app_settle = False
                return None, state.fail(step - 1, settle_err), False
            state.force_reobserve = True

        attempt = 0
        while attempt < self._UNSTABLE_FRAME_RETRIES:
            cand = await self._acquire_step_frame(
                step, state.revision, force=(attempt > 0 or state.force_reobserve)
            )
            if state.token.is_cancelled():
                state.post_open_app_settle = False
                return None, await self._cancel_run(ws, state, step - 1), False
            if state.token.has_barge_in_or_steer():
                if (
                    cand is not None
                    and not state.last_pushed_digest
                    and state.token.is_barge_in_active()
                ):
                    await self._push_initial_context_frame_if_safe(ws, state, cand)
                return None, None, True
            if cand is None:
                state.post_open_app_settle = False
                return None, await self._cancel_run(ws, state, step - 1), False
            frame_err = self._frame_window_violation(state.guard, cand)
            if (
                frame_err == self._UNVERIFIED_FOREGROUND
                and step >= 2
                and state.reobserve_identity is None
                and settle_retries < self._POST_OPEN_APP_RECAPTURE_RETRIES
            ):
                if step_settle_deadline is None:
                    step_settle_deadline = time.monotonic() + self._POST_ACTION_FOCUS_SETTLE_S
                if time.monotonic() < step_settle_deadline:
                    settle_retries += 1
                    settle_outcome, settle_err = await asyncio.to_thread(
                        self._wait_for_readable_foreground_sync,
                        state.guard,
                        state.token,
                        step_settle_deadline,
                    )
                    if settle_outcome is _DispatchOutcome.CANCELLED:
                        state.post_open_app_settle = False
                        return None, await self._cancel_run(ws, state, step - 1), False
                    if settle_outcome is _DispatchOutcome.PREEMPTED:
                        return None, None, True
                    if settle_outcome is _DispatchOutcome.BLOCKED:
                        state.post_open_app_settle = False
                        return None, state.fail(step - 1, settle_err), False
                    state.force_reobserve = True
                    continue
            if frame_err == self._UNVERIFIED_FOREGROUND and step == 1 and not settled_step1_focus:
                handoff = self._step1_handoff_target(cand)
                if handoff is not None:
                    target_id, target_owner, source_app = handoff
                    settled_step1_focus = True
                    settle_outcome, settle_err = await asyncio.to_thread(
                        self._wait_for_foreground_settle_sync,
                        state.guard,
                        state.token,
                        expected_target=(target_id, target_owner),
                        source_app=source_app,
                    )
                    if settle_outcome is _DispatchOutcome.CANCELLED:
                        return None, await self._cancel_run(ws, state, step - 1), False
                    if settle_outcome is _DispatchOutcome.PREEMPTED:
                        return None, None, True
                    if settle_outcome is _DispatchOutcome.BLOCKED:
                        return None, state.fail(step - 1, settle_err), False
                    step1_bound_target = (target_id, target_owner)
                    state.force_reobserve = True
                    continue
            if frame_err is not None:
                state.post_open_app_settle = False
                return None, state.fail(step - 1, frame_err), False
            if step1_bound_target is not None:
                bound_id, bound_owner = step1_bound_target
                pre_owner = cand.pre_window_owner or cand.pre_window_app
                post_owner = cand.window_owner or cand.window_app
                if (
                    cand.pre_window_id != bound_id
                    or pre_owner != bound_owner
                    or cand.window_id != bound_id
                    or post_owner != bound_owner
                ):
                    state.post_open_app_settle = False
                    return (
                        None,
                        state.fail(
                            step - 1, "blocked: foreground window changed during screenshot capture"
                        ),
                        False,
                    )
            if state.reobserve_identity is not None:
                pre_id = (cand.pre_window_id, cand.pre_window_app, cand.pre_window_owner)
                post_id = self._frame_window_identity(cand)
                if pre_id != state.reobserve_identity or post_id != state.reobserve_identity:
                    state.post_open_app_settle = False
                    return (
                        None,
                        state.fail(
                            step - 1, "blocked: foreground window changed during re-observation"
                        ),
                        False,
                    )
            if cand.window_stable:
                frame = cand
                break
            attempt += 1

        state.force_reobserve = False
        state.post_open_app_settle = False
        state.reobserve_identity = None
        if frame is None:
            return (
                None,
                state.fail(
                    step - 1, "blocked: foreground window changed during screenshot capture"
                ),
                False,
            )
        if self.ax_tree_enabled:
            ax_tree = await asyncio.to_thread(self._capture_ax_tree_safe, state.guard, frame)
            if state.token.is_cancelled():
                return None, await self._cancel_run(ws, state, step - 1), False
            if state.token.has_barge_in_or_steer():
                if not state.last_pushed_digest and state.token.is_barge_in_active():
                    await self._push_initial_context_frame_if_safe(ws, state, frame)
                return None, None, True
            frame.ax_tree = ax_tree if self.ax_tree_enabled else ""
        return frame, None, False

    async def _continuous_video_pump(self, ws: Any, state: _GoalLoopState) -> None:
        """Stream changed non-protected desktop frames to the gateway at `video_stream_fps`."""
        interval_s = 1.0 / max(0.1, state.video_stream_fps)
        monitor = state.token.monitor or self.monitor

        def _pre_capture_allow(fg: WindowInfo) -> bool:
            # Short-circuit BEFORE local pixel capture when foreground is protected or unverified.
            if self._window_is_protected(state.guard, fg) is not None:
                return False
            return bool(fg.readable and (fg.window_id or fg.title or fg.app_name or fg.owner_name))

        try:
            while not state.token.is_cancelled():
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(state.token.event.wait(), timeout=interval_s)
                if state.token.is_cancelled():
                    return
                if (
                    not state.last_pushed_digest
                    or state.token.is_barge_in_active()
                    or state.token.is_awaiting_confirmation()
                ):
                    continue
                last_digest = state.last_pushed_digest
                seq = monitor.allocate_frame_seq()
                try:
                    frame = await asyncio.to_thread(
                        self.runtime.capture_if_changed,
                        seq,
                        last_digest=last_digest,
                        force=False,
                        max_width=monitor.max_width,
                        quality=monitor.jpeg_quality,
                        pre_capture_allow=_pre_capture_allow,
                    )
                except Exception:
                    continue
                if frame is None:
                    continue
                if (
                    state.token.is_cancelled()
                    or state.token.is_barge_in_active()
                    or state.token.is_awaiting_confirmation()
                ):
                    continue
                # Post-capture double-check: never upload pixels from protected or unverified windows.
                if (
                    self._frame_window_violation(state.guard, frame) is not None
                    or not frame.window_stable
                ):
                    continue
                if frame.digest == state.last_pushed_digest:
                    continue
                state.last_pushed_digest = frame.digest
                state.wait_screen_changed = True
                await self._ws_send_json(
                    ws,
                    state,
                    self._build_frame_push_payload(
                        frame, trigger="stream", revision=state.revision
                    ),
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            return

    async def _recv_step_wire_msg(
        self,
        state: _GoalLoopState,
        *,
        expected_type: str,
        frame_seq: int,
        ws: Any = None,
    ) -> tuple[dict[str, Any] | None, str]:
        """Receive `expected_type` for `frame_seq`, draining stale async frames when needed."""
        while True:
            msg = await self._recv_or_cancel(state, preempt_on_steer=True)
            if state.token.is_cancelled():
                return None, "cancelled"
            if msg is None or state.token.has_barge_in_or_steer():
                state.drain_stale_wire = True
                return None, "preempted"
            mtype = msg.get("type")
            if mtype == "frame.ack" and msg.get("trigger") == "stream":
                continue
            if mtype in {
                "audio.ack",
                "audio.chunk.ack",
                "goal.barge_in.ack",
                "partial.hold",
                "partial.ignored",
            }:
                continue
            if mtype == "action.proposal" and msg.get("speculative") is True:
                continue
            if (
                state.supports_duplex_streaming
                and mtype in {"frame.ack", "action.proposal", "turn.silent"}
                and self._is_older_frame_seq(msg, frame_seq)
            ):
                if mtype == "action.proposal" and ws is not None:
                    await self._ack_dropped_passive_proposal(ws, state, msg)
                elif mtype == "turn.silent":
                    self._discard_dropped_passive_seq(state, msg)
                continue
            if state.drain_stale_wire:
                if mtype == expected_type and self._is_older_frame_seq(msg, frame_seq):
                    if mtype == "action.proposal" and ws is not None:
                        await self._ack_dropped_passive_proposal(ws, state, msg)
                    continue
                if (
                    mtype != expected_type
                    and mtype in self._STALE_PREEMPT_WIRE_TYPES
                    and (
                        mtype not in {"frame.ack", "action.proposal"}
                        or self._is_older_frame_seq(msg, frame_seq)
                    )
                ):
                    if mtype == "action.proposal" and ws is not None:
                        await self._ack_dropped_passive_proposal(ws, state, msg)
                    elif mtype == "turn.silent":
                        self._discard_dropped_passive_seq(state, msg)
                    continue
            state.drain_stale_wire = False
            return msg, "ok"

    def _capture_ax_tree_safe(self, guard: SafetyGuard, frame: FrameRecord) -> str:
        """Collect a bounded accessibility tree ONLY after protected-window & stability checks pass."""
        if not self.ax_tree_enabled:
            return ""
        ax_cfg = self.settings.ax_tree
        if not frame.window_stable or self._frame_window_violation(guard, frame) is not None:
            return ""
        try:
            raw = self.runtime.capture_ax_tree(
                frame,
                max_nodes=ax_cfg.max_nodes,
                max_depth=ax_cfg.max_depth,
                timeout_ms=ax_cfg.timeout_ms,
                max_chars=ax_cfg.max_chars,
                is_protected_title=guard.is_protected_window,
                is_protected_bundle_id=guard.is_protected_bundle_id,
            )
        except Exception:
            return ""
        return truncate_ax_tree(raw, max_chars=ax_cfg.max_chars)

    async def _request_step_proposal(
        self, ws: Any, state: _GoalLoopState, step: int, frame: FrameRecord
    ) -> tuple[tuple[str, DesktopAction] | None, ControllerRunSummary | None, bool]:
        """Push the captured frame and validate the gateway's proposed action."""
        trigger = "active" if state.supports_duplex_streaming else None
        state.last_pushed_digest = frame.digest
        await self._ws_send_json(ws, state, self._build_frame_push_payload(frame, trigger=trigger))
        frame_ack, status = await self._recv_step_wire_msg(
            state, expected_type="frame.ack", frame_seq=frame.frame_seq, ws=ws
        )
        if status == "cancelled":
            return None, await self._cancel_run(ws, state, step - 1), False
        if status == "preempted":
            return None, None, True
        assert frame_ack is not None
        fack_err = self._expect_wire(frame_ack, "frame.ack", frame_seq=frame.frame_seq)
        if fack_err is not None:
            return (
                None,
                state.fail(step - 1, f"gateway_error: invalid frame.ack: {fack_err}"),
                False,
            )

        await self._ws_send_json(
            ws,
            state,
            {
                "type": "turn.request",
                "revision": state.revision,
                "frame_seq": frame.frame_seq,
                "platform_os": state.platform_os,
            },
        )
        reply, status = await self._recv_step_wire_msg(
            state, expected_type="action.proposal", frame_seq=frame.frame_seq, ws=ws
        )
        if status == "cancelled":
            return None, await self._cancel_run(ws, state, step - 1), False
        if status == "preempted":
            return None, None, True
        assert reply is not None

        proposal, prop_err = self._parse_proposal_msg(
            reply, state, frame_seq=frame.frame_seq, fallback_action_id=f"step-{step}"
        )
        self._emit_proposal_trace(
            step=step, reply=reply, frame=frame, proposal=proposal, prop_err=prop_err
        )
        if prop_err is not None:
            return None, state.fail(step, f"gateway_error: {prop_err}"), False
        assert proposal is not None
        return proposal, None, False

    async def _handle_reobserve_on_title_change(
        self,
        ws: Any,
        state: _GoalLoopState,
        frame: FrameRecord,
        action_id: str,
        *,
        reason: str,
    ) -> None:
        state.title_reobserve_count += 1
        state.force_reobserve = True
        state.reobserve_identity = self._frame_window_identity(frame)
        await self._emit_rejected_receipt(
            ws,
            state,
            action_id=action_id,
            reason=reason,
            wire_detail="blocked:foreground_title_changed",
            blocked=True,
            denied=False,
        )

    async def _send_passive_frame_and_wait(
        self,
        ws: Any,
        state: _GoalLoopState,
        step: int,
        frame: FrameRecord,
        deadline: float,
    ) -> str | ControllerRunSummary:
        """Push one passive frame during WAIT; buffer proactive proposal or continue on silent."""
        state.last_pushed_digest = frame.digest
        await self._ws_send_json(
            ws, state, self._build_frame_push_payload(frame, trigger="passive")
        )
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0.0:
                state.dropped_passive_frame_seqs.add(frame.frame_seq)
                state.drain_stale_wire = True
                return "timeout"
            msg = await self._recv_or_cancel(state, preempt_on_steer=True, timeout=remaining)
            if state.token.is_cancelled():
                return "cancelled"
            if state.token.has_barge_in_or_steer():
                state.drain_stale_wire = True
                return "preempted"
            if msg is None:
                state.dropped_passive_frame_seqs.add(frame.frame_seq)
                state.drain_stale_wire = True
                return "timeout"
            mtype = msg.get("type")
            if mtype == "frame.ack":
                if msg.get("trigger") == "stream":
                    continue
                err = self._expect_wire(msg, "frame.ack", frame_seq=frame.frame_seq)
                if err is not None:
                    if self._is_older_frame_seq(msg, frame.frame_seq):
                        continue
                    return state.fail(step, f"gateway_error: invalid frame.ack: {err}")
                continue
            if mtype in {
                "audio.ack",
                "audio.chunk.ack",
                "goal.barge_in.ack",
                "partial.hold",
                "partial.ignored",
            }:
                continue
            if mtype == "action.proposal" and msg.get("speculative") is True:
                continue
            if mtype == "turn.silent":
                if self._is_older_frame_seq(msg, frame.frame_seq):
                    self._discard_dropped_passive_seq(state, msg)
                    continue
                return "silent"
            if mtype == "action.proposal":
                if self._is_older_frame_seq(msg, frame.frame_seq):
                    await self._ack_dropped_passive_proposal(ws, state, msg)
                    continue
                proposal, prop_err = self._parse_proposal_msg(
                    msg, state, frame_seq=frame.frame_seq, fallback_action_id=f"step-{step + 1}"
                )
                self._emit_proposal_trace(
                    step=step + 1, reply=msg, frame=frame, proposal=proposal, prop_err=prop_err
                )
                if prop_err is not None:
                    return state.fail(step, f"gateway_error: {prop_err}")
                assert proposal is not None
                state.prefetched_proposal = (frame, proposal[0], proposal[1])
                return "proposal"
            if mtype == "turn.ignored":
                continue
            return state.fail(
                step,
                f"gateway_error: unexpected type {mtype!r} ({msg.get('detail') or 'no detail'})",
            )

    async def _sleep_wait_remaining(
        self, ws: Any, state: _GoalLoopState, step: int, seconds: float
    ) -> _StepDispatchResult | None:
        """Sleep out a WAIT slice without passive frames; return early on cancel or preemption."""
        if not await self._sleep_or_cancel(seconds):
            return None
        if state.token.is_cancelled():
            return _StepDispatchResult(summary=await self._cancel_run(ws, state, step - 1))
        if state.token.has_barge_in_or_steer():
            return _StepDispatchResult(preempted=True)
        return _StepDispatchResult(summary=await self._cancel_run(ws, state, step - 1))

    async def _wait_with_passive_frames(
        self,
        ws: Any,
        state: _GoalLoopState,
        step: int,
        action_id: str,
        duration_s: float,
        wait_start_digest: str = "",
    ) -> _StepDispatchResult | None:
        """Observe screen changes at `max_fps` during WAIT and push passive duplex frames."""
        monitor = state.token.monitor or self.monitor
        deadline = asyncio.get_running_loop().time() + duration_s
        while True:
            if state.token.is_cancelled():
                return _StepDispatchResult(summary=await self._cancel_run(ws, state, step - 1))
            if state.token.has_barge_in_or_steer():
                return _StepDispatchResult(preempted=True)
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0.0:
                return None
            if remaining < self._MIN_PASSIVE_WAIT_BUDGET_S:
                return await self._sleep_wait_remaining(ws, state, step, remaining)

            wait_s = monitor.time_until_next_poll()
            if wait_s > 0.0:
                if (remaining - wait_s) < self._MIN_PASSIVE_WAIT_BUDGET_S:
                    return await self._sleep_wait_remaining(ws, state, step, remaining)
                if await self._sleep_or_cancel(min(remaining, wait_s)):
                    if state.token.is_cancelled():
                        return _StepDispatchResult(
                            summary=await self._cancel_run(ws, state, step - 1)
                        )
                    if state.token.has_barge_in_or_steer():
                        return _StepDispatchResult(preempted=True)
                continue

            frame = await asyncio.to_thread(monitor.poll_changed)
            if state.token.is_cancelled():
                return _StepDispatchResult(summary=await self._cancel_run(ws, state, step - 1))
            if state.token.has_barge_in_or_steer():
                return _StepDispatchResult(preempted=True)
            if frame is None:
                continue

            frame_err = self._frame_window_violation(state.guard, frame)
            if frame_err == self._PROTECTED_FOREGROUND:
                return _StepDispatchResult(
                    summary=await self._reject_action(ws, state, step, action_id, frame_err)
                )
            if frame_err is not None or not frame.window_stable:
                continue

            if wait_start_digest and frame.digest != wait_start_digest:
                state.wait_screen_changed = True

            if (deadline - asyncio.get_running_loop().time()) < self._MIN_PASSIVE_WAIT_BUDGET_S:
                continue

            outcome = await self._send_passive_frame_and_wait(ws, state, step, frame, deadline)
            if isinstance(outcome, ControllerRunSummary):
                return _StepDispatchResult(summary=outcome)
            if outcome in {"proposal", "timeout"}:
                return None
            if outcome == "cancelled":
                return _StepDispatchResult(summary=await self._cancel_run(ws, state, step - 1))
            if outcome == "preempted":
                return _StepDispatchResult(preempted=True)

    async def _dispatch_wait_action(
        self,
        ws: Any,
        state: _GoalLoopState,
        step: int,
        action_id: str,
        action: DesktopAction,
        live_title: str,
        wait_start_digest: str = "",
    ) -> _StepDispatchResult:
        t_wait = time.perf_counter()
        duration_s = action.duration_ms / 1000.0
        if state.supports_duplex_streaming and duration_s >= self._MIN_PASSIVE_WAIT_BUDGET_S:
            early = await self._wait_with_passive_frames(
                ws, state, step, action_id, duration_s, wait_start_digest
            )
        else:
            early = await self._sleep_wait_remaining(ws, state, step, duration_s)
        if early is not None:
            return early

        post_status, post_detail = await asyncio.to_thread(
            self._sample_live_invariants_sync, live_title, state.token
        )
        if post_status is _DispatchOutcome.CANCELLED:
            state.prefetched_proposal = None
            return _StepDispatchResult(summary=await self._cancel_run(ws, state, step - 1))
        if post_status is _DispatchOutcome.PREEMPTED or state.token.has_barge_in_or_steer():
            state.prefetched_proposal = None
            return _StepDispatchResult(preempted=True)
        if post_status is _DispatchOutcome.BLOCKED:
            state.prefetched_proposal = None
            return _StepDispatchResult(
                summary=await self._reject_action(ws, state, step, action_id, post_detail)
            )
        elapsed_ms = (time.perf_counter() - t_wait) * 1000.0
        detail_ms = (
            round(elapsed_ms) if state.prefetched_proposal is not None else action.duration_ms
        )
        receipt = ExecutionReceipt(
            action_id=action_id,
            ok=True,
            detail=f"waited {detail_ms}ms",
            latency_ms=elapsed_ms,
        )
        return _StepDispatchResult(receipt=receipt)

    async def _evaluate_and_dispatch_action(
        self,
        ws: Any,
        state: _GoalLoopState,
        step: int,
        frame: FrameRecord,
        action_id: str,
        action: DesktopAction,
    ) -> _StepDispatchResult:
        """Check live window/pointer/safety policy, confirm if needed, and execute one action."""
        if state.token.is_cancelled():
            return _StepDispatchResult(summary=await self._cancel_run(ws, state, step - 1))
        if state.token.has_barge_in_or_steer():
            return _StepDispatchResult(preempted=True)

        live_ptr = await asyncio.to_thread(self.runtime.pointer_position)
        live_fg = await asyncio.to_thread(self.runtime.foreground_window)
        if state.token.is_cancelled():
            return _StepDispatchResult(summary=await self._cancel_run(ws, state, step - 1))
        if state.token.has_barge_in_or_steer():
            return _StepDispatchResult(preempted=True)

        is_mutating = action.kind not in READ_ONLY_ACTIONS
        require_wid = is_mutating and self.runtime.requires_stable_window_id()
        live_err = self._validate_live_window(state.guard, live_fg, require_window_id=require_wid)
        if live_err is None and state.guard.detect_human_takeover(live_ptr):
            live_err = "Human pointer takeover detected; yielding control"
        if live_err is None and is_mutating and not self._matches_captured_window(live_fg, frame):
            if (
                self.settings.safety.mode != "guide"
                and self._is_same_window_title_update(live_fg, frame)
                and state.title_reobserve_count < self._TITLE_CHANGE_RETRIES
            ):
                await self._handle_reobserve_on_title_change(
                    ws,
                    state,
                    frame,
                    action_id,
                    reason=(
                        "blocked: foreground title changed since screenshot capture; re-observing"
                    ),
                )
                return _StepDispatchResult(reobserve=True)
            live_err = "blocked: foreground window changed since screenshot capture"
        if live_err is not None:
            return _StepDispatchResult(
                summary=await self._reject_action(ws, state, step, action_id, live_err)
            )

        live_title = live_fg.title or live_fg.app_name or frame.window_title
        loop_snapshot = state.guard.snapshot_loop_state()
        screen_changed = (
            (frame.digest != state.last_frame_digest) if state.last_frame_digest else None
        )
        verdict = await asyncio.to_thread(
            state.guard.check_action,
            action,
            window_title=live_title,
            frame_digest=frame.digest,
            current_pointer_px=live_ptr,
            screen_changed=screen_changed,
        )
        if state.token.is_cancelled():
            return _StepDispatchResult(summary=await self._cancel_run(ws, state, step - 1))
        if state.token.has_barge_in_or_steer():
            state.guard.restore_loop_state(loop_snapshot)
            return _StepDispatchResult(preempted=True)
        if not verdict.allowed:
            return _StepDispatchResult(
                summary=await self._reject_action(
                    ws,
                    state,
                    step,
                    action_id,
                    verdict.reason,
                    blocked=verdict.blocked,
                    denied=verdict.requires_confirmation,
                )
            )

        if action.kind is ActionKind.WAIT:
            return await self._dispatch_wait_action(
                ws, state, step, action_id, action, live_title, frame.digest
            )

        dispatch_task = asyncio.create_task(
            asyncio.to_thread(
                self._safe_dispatch_sync,
                action,
                action_id,
                live_title,
                state.token,
                expected_window=live_fg if is_mutating else None,
                allow_focus_handoff_settle=(verdict.reason == "user_confirmed"),
            )
        )
        try:
            outcome, maybe_receipt, detail = await asyncio.shield(dispatch_task)
        except asyncio.CancelledError:
            state.token.cancel()
            dispatch_task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
            try:
                outcome, maybe_receipt, detail = await asyncio.wait_for(
                    asyncio.shield(dispatch_task), timeout=0.15
                )
            except (TimeoutError, asyncio.TimeoutError):
                self._pending_dispatch_reconcile = (
                    dispatch_task,
                    ws,
                    state,
                    step,
                    action,
                    frame.digest,
                )
            except BaseException:
                pass
            else:
                if outcome is _DispatchOutcome.DISPATCHED and maybe_receipt is not None:
                    with contextlib.suppress(BaseException):
                        await self._record_step_receipt(
                            ws,
                            state,
                            step,
                            action,
                            maybe_receipt,
                            frame_digest=frame.digest,
                            send_ws=False,
                        )
            raise
        if outcome is _DispatchOutcome.CANCELLED:
            return _StepDispatchResult(summary=await self._cancel_run(ws, state, step - 1))
        if outcome is _DispatchOutcome.PREEMPTED:
            state.guard.restore_loop_state(loop_snapshot)
            return _StepDispatchResult(preempted=True)
        if outcome is _DispatchOutcome.BLOCKED:
            if (
                detail == self._TITLE_CHANGED_PRE_DISPATCH
                and state.title_reobserve_count < self._TITLE_CHANGE_RETRIES
            ):
                state.guard.restore_loop_state(loop_snapshot)
                await self._handle_reobserve_on_title_change(
                    ws,
                    state,
                    frame,
                    action_id,
                    reason=(
                        "blocked: foreground title changed during pre-dispatch check; re-observing"
                    ),
                )
                return _StepDispatchResult(reobserve=True)
            return _StepDispatchResult(
                summary=await self._reject_action(ws, state, step, action_id, detail)
            )
        assert maybe_receipt is not None
        if not maybe_receipt.ok:
            state.guard.rollback_failed_dispatch(action, loop_snapshot)
        return _StepDispatchResult(receipt=maybe_receipt, post_takeover=detail)

    async def await_pending_dispatch_reconcile(self, timeout: float = 5.0) -> None:
        """Wait for an in-flight OS dispatch after cancel so executed steps are recorded."""
        pending = self._pending_dispatch_reconcile
        self._pending_dispatch_reconcile = None
        if pending is None:
            return
        dispatch_task, ws, state, step, action, frame_digest = pending
        with contextlib.suppress(BaseException):
            outcome, maybe_receipt, _ = await asyncio.wait_for(
                asyncio.shield(dispatch_task), timeout=timeout
            )
            if outcome is _DispatchOutcome.DISPATCHED and maybe_receipt is not None:
                await self._record_step_receipt(
                    ws,
                    state,
                    step,
                    action,
                    maybe_receipt,
                    frame_digest=frame_digest,
                    send_ws=False,
                )

    async def _record_step_receipt(
        self,
        ws: Any,
        state: _GoalLoopState,
        step: int,
        action: DesktopAction,
        receipt: ExecutionReceipt,
        *,
        frame_digest: str = "",
        send_ws: bool = True,
        speculative: bool = False,
        utterance_id: str = "",
    ) -> None:
        state.title_reobserve_count = 0
        if frame_digest:
            state.last_frame_digest = frame_digest
        if action.kind is ActionKind.OPEN_APP and receipt.ok:
            state.post_open_app_settle = True
        state.receipts.append(receipt)
        trace_ev: dict[str, Any] = {
            "kind": "step.result",
            "step": step,
            "action_id": receipt.action_id,
            "action": action.to_dict(),
            "ok": receipt.ok,
            "blocked": receipt.blocked,
            "denied": receipt.denied,
            "detail": receipt.detail,
            "exec_latency_ms": round(receipt.latency_ms, 1),
        }
        if speculative:
            trace_ev["speculative"] = True
            if utterance_id:
                trace_ev["utterance_id"] = utterance_id
        self._emit_trace(trace_ev)
        if self._on_step is not None:
            with contextlib.suppress(Exception):
                self._on_step(step, action, receipt)
        if send_ws:
            wire_payload: dict[str, Any] = {
                "type": "action.receipt",
                **receipt.to_dict(),
                "action": summarize_action(action),
            }
            if speculative:
                wire_payload["speculative"] = True
                if utterance_id:
                    wire_payload["utterance_id"] = utterance_id
            await self._ws_send_json(ws, state, wire_payload)

    def _handle_noop_outcome(
        self,
        state: _GoalLoopState,
        step: int,
        action: DesktopAction,
        receipt: ExecutionReceipt,
        *,
        frame_digest: str = "",
    ) -> ControllerRunSummary | None:
        """Update consecutive-NOOP / static-WAIT safety caps and stop honestly on stall."""
        if action.kind is ActionKind.WAIT:
            state.consecutive_noops = 0
            prefetched = state.prefetched_proposal
            screen_changed = (
                state.wait_screen_changed
                or bool(
                    frame_digest
                    and state.last_pushed_digest
                    and state.last_pushed_digest != frame_digest
                )
                or (
                    prefetched is not None
                    and (
                        prefetched[0].digest != frame_digest
                        or prefetched[2].kind is not ActionKind.WAIT
                    )
                )
            )
            state.wait_screen_changed = False
            if receipt.ok and frame_digest and not screen_changed:
                if frame_digest == state.last_static_wait_digest:
                    state.consecutive_static_waits += 1
                else:
                    state.last_static_wait_digest = frame_digest
                    state.consecutive_static_waits = 1
                if state.consecutive_static_waits >= self._STATIC_WAIT_SETTLE_LIMIT:
                    return ControllerRunSummary(
                        goal=state.goal,
                        completed=False,
                        steps=step,
                        revision=state.revision,
                        reason="wait_without_progress",
                        receipts=state.receipts,
                    )
            else:
                state.consecutive_static_waits = 0
                state.last_static_wait_digest = ""
            return None

        if action.kind is not ActionKind.NOOP:
            state.consecutive_noops = 0
            state.consecutive_static_waits = 0
            state.last_static_wait_digest = ""
            return None

        state.consecutive_static_waits = 0
        state.last_static_wait_digest = ""
        state.consecutive_noops += 1
        if state.consecutive_noops < self.settings.safety.noop_settle_limit:
            return None

        raw_reason = (action.reason or "").strip()
        norm_reason = raw_reason.lower()
        if norm_reason == "duplex_silent_gate":
            final_reason = "duplex_silent_no_progress"
        elif norm_reason in self._ZERO_PROGRESS_GENERIC_NOOP_REASONS:
            final_reason = "noop_without_progress"
        else:
            final_reason = raw_reason
        return ControllerRunSummary(
            goal=state.goal,
            completed=False,
            steps=step,
            revision=state.revision,
            reason=final_reason,
            receipts=state.receipts,
        )

    async def run_goal(
        self,
        goal: str,
        *,
        gateway_url: str | None = None,
        start_in_barge_in: bool = False,
    ) -> ControllerRunSummary:
        """Run a full desktop goal over `mysky.v1` with strict wire validation and live cancellation.

        Handshake & per-step sequence:
          1. Receive `welcome` (requires strict non-empty string `session_id`).
          2. Send `goal.set(revision)` -> verify strict `goal.ack(session_id, revision)`.
          3. Each step: capture frame -> check protected window -> `frame.push`/`frame.ack` ->
             `turn.request`/`action.proposal` -> `SafetyGuard.check_action` (off event loop) ->
             single atomic fresh-sample safety + cancellation check + OS dispatch.
        """
        loop = asyncio.get_running_loop()
        register_macos_main_loop(loop)
        token = self._start_run_token(loop)
        with self._lock:
            self._prestart_armed = False
            prestart_partial = self._prestart_partial
            prestart_steers = list(self._prestart_steers)
            prestart_resume = self._prestart_resume
            self._prestart_partial = None
            self._prestart_steers.clear()
            self._prestart_resume = False
        if start_in_barge_in:
            token.request_barge_in()
        if prestart_steers:
            for steer in prestart_steers:
                token.enqueue_steer(steer)
        elif prestart_resume:
            token.resume_after_barge_in()
        elif prestart_partial is not None:
            token.enqueue_partial_steer(prestart_partial[0], prestart_partial[1])
        assert token.guard is not None
        url = gateway_url or self.settings.gateway_url
        headers = self._gateway_headers(url)
        platform_os = str(getattr(self.runtime, "system", "") or platform.system()).lower()
        state = _GoalLoopState(
            goal=goal,
            token=token,
            guard=token.guard,
            platform_os=platform_os,
            streaming_init=bool(start_in_barge_in and not (goal or "").strip()),
        )

        cv_tok = _CURRENT_RUN_TOKEN.set(token)
        try:
            # Seed this run's isolated pointer baseline before Step 1 so first-turn takeover is caught.
            initial_ptr = await asyncio.to_thread(self.runtime.pointer_position)
            if token.is_cancelled():
                return state.fail(0, "cancelled")
            state.guard.record_dispatched_pointer(initial_ptr)

            ws_conn = websockets.connect(url, additional_headers=headers)
            if hasattr(ws_conn, "process_redirect"):
                ws_conn.process_redirect = lambda exc: exc  # type: ignore[method-assign]
            async with ws_conn as ws:
                ws_reader_task: asyncio.Task[None] | None = None
                video_pump_task: asyncio.Task[None] | None = None
                try:
                    ws_reader_task = asyncio.create_task(
                        self._ws_reader_loop(ws, state),
                        name=f"mysky-ws-reader-{state.revision}",
                    )
                    handshake_err = await self._handshake_gateway(ws, state)
                    if handshake_err is not None:
                        return handshake_err
                    if state.supports_duplex_streaming and state.video_stream_fps > 0.0:
                        video_pump_task = asyncio.create_task(
                            self._continuous_video_pump(ws, state),
                            name=f"mysky-video-pump-{state.revision}",
                        )

                    step = 1
                    while step <= self.settings.safety.max_steps:
                        state.steps_done = max(state.steps_done, step - 1)
                        if token.is_cancelled():
                            return await self._cancel_run(ws, state, step - 1)
                        if token.has_barge_in_or_steer():
                            int_summary = await self._handle_live_interrupt(ws, state, step - 1)
                            if int_summary is not None:
                                return int_summary
                            step = max(step, state.steps_done + 1)
                            continue
                        if state.streaming_init and not state.goal.strip():
                            await self._send_cancel_best_effort(
                                ws, state.revision, send_lock=state.ws_send_lock
                            )
                            return ControllerRunSummary(
                                goal="",
                                completed=False,
                                steps=state.steps_done,
                                revision=state.revision,
                                reason="streaming_utterance_discarded",
                                receipts=state.receipts,
                            )

                        if state.prefetched_proposal is not None:
                            frame, action_id, action = state.prefetched_proposal
                            state.prefetched_proposal = None
                            state.wait_screen_changed = False
                        else:
                            (
                                obs_frame,
                                obs_summary,
                                obs_preempted,
                            ) = await self._prepare_step_observation(ws, state, step)
                            if obs_summary is not None:
                                return obs_summary
                            if obs_preempted:
                                continue
                            assert obs_frame is not None
                            frame = obs_frame
                            state.wait_screen_changed = False

                            (
                                proposal,
                                prop_summary,
                                prop_preempted,
                            ) = await self._request_step_proposal(ws, state, step, frame)
                            if prop_summary is not None:
                                return prop_summary
                            if prop_preempted:
                                continue
                            assert proposal is not None
                            action_id, action = proposal

                        dispatched = await self._evaluate_and_dispatch_action(
                            ws, state, step, frame, action_id, action
                        )
                        if dispatched.summary is not None:
                            return dispatched.summary
                        if dispatched.preempted:
                            continue
                        if dispatched.reobserve:
                            step += 1
                            continue
                        assert dispatched.receipt is not None

                        await self._record_step_receipt(
                            ws,
                            state,
                            step,
                            action,
                            dispatched.receipt,
                            frame_digest=frame.digest,
                            send_ws=not token.is_cancelled(),
                        )
                        if token.is_cancelled():
                            return await self._cancel_run(ws, state, step)
                        if dispatched.post_takeover:
                            return state.fail(step, dispatched.post_takeover)
                        if action.kind in TERMINAL_ACTIONS:
                            if (
                                token.has_barge_in_or_steer()
                                and step < self.settings.safety.max_steps
                            ):
                                step += 1
                                continue
                            return ControllerRunSummary(
                                goal=state.goal,
                                completed=action.kind.value == "done",
                                steps=step,
                                revision=state.revision,
                                reason=action.reason or action.kind.value,
                                receipts=state.receipts,
                            )
                        noop_summary = self._handle_noop_outcome(
                            state,
                            step,
                            action,
                            dispatched.receipt,
                            frame_digest=frame.digest,
                        )
                        if noop_summary is not None:
                            if (
                                token.has_barge_in_or_steer()
                                and step < self.settings.safety.max_steps
                            ):
                                step += 1
                                continue
                            if state.prefetched_proposal is not None:
                                _, pf_aid, pf_action = state.prefetched_proposal
                                state.prefetched_proposal = None
                                drop_receipt = ExecutionReceipt(
                                    action_id=pf_aid,
                                    ok=False,
                                    detail="dropped:static_wait_settled",
                                    blocked=False,
                                    denied=False,
                                )
                                await self._ws_send_json(
                                    ws,
                                    state,
                                    {
                                        "type": "action.receipt",
                                        **drop_receipt.to_dict(),
                                        "action": summarize_action(pf_action),
                                    },
                                )
                            return noop_summary
                        step += 1
                except BaseException:
                    # Cancel synchronously before `ws.__aexit__` awaits close so worker threads abort immediately.
                    token.cancel()
                    raise
                finally:
                    with self._lock:
                        if self._active_state is state:
                            self._active_ws = None
                            self._active_state = None
                    if video_pump_task is not None:
                        video_pump_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await video_pump_task
                    if ws_reader_task is not None:
                        ws_reader_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await ws_reader_task

            return state.fail(self.settings.safety.max_steps, "max_steps_reached")
        finally:
            token.cancel()
            _CURRENT_RUN_TOKEN.reset(cv_tok)
            with self._lock:
                if self._active_state is state:
                    self._active_ws = None
                    self._active_state = None
                if self._active_token is token:
                    self._active_token = None
