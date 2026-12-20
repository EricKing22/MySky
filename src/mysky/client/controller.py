"""Client-side screen change monitor and safe vision-action execution loop."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import contextvars
import json
import math
import platform
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from subprocess import (
    CalledProcessError as _SubprocessCalledProcessError,
)
from subprocess import (
    TimeoutExpired as _SubprocessTimeoutError,
)
from typing import Any

import websockets

from ..config import AppSettings, same_gateway_origin
from ..protocol import (
    READ_ONLY_ACTIONS,
    TERMINAL_ACTIONS,
    ActionKind,
    DesktopAction,
    ExecutionReceipt,
    FrameRecord,
    ProtocolError,
    parse_non_empty_str,
    parse_strict_int,
    summarize_action,
)
from ..runtime import DesktopRuntime, register_macos_main_loop
from ..runtime.base import DispatchAborted, WindowInfo
from ..safety import SafetyGuard


class _DispatchOutcome(str, Enum):
    DISPATCHED = "dispatched"
    CANCELLED = "cancelled"
    BLOCKED = "blocked"


class _RunToken:
    """Per-run isolated cancellation & safety state bridging asyncio tasks and worker threads."""

    def __init__(
        self,
        revision: int,
        loop: asyncio.AbstractEventLoop,
        *,
        guard: SafetyGuard | None = None,
        monitor: ScreenMonitor | None = None,
    ) -> None:
        self.revision = revision
        self.loop = loop
        self.guard = guard
        self.monitor = monitor
        self.flag = threading.Event()
        self.event = asyncio.Event()

    def cancel(self) -> None:
        if not self.flag.is_set():
            self.flag.set()
        if not self.loop.is_closed():
            with contextlib.suppress(RuntimeError):
                self.loop.call_soon_threadsafe(self.event.set)
        else:
            self.event.set()

    def is_cancelled(self) -> bool:
        return self.flag.is_set()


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
        self._frame_seq = 0
        self._last_digest = ""
        self._last_capture_mono = 0.0
        self._last_emit_mono = 0.0

    def reset(self) -> None:
        self._last_digest = ""
        self._last_capture_mono = 0.0
        self._last_emit_mono = 0.0

    def capture_now(self) -> FrameRecord:
        self._frame_seq += 1
        frame = self.runtime.capture_frame(
            self._frame_seq,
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
        frame = self.runtime.capture_if_changed(
            self._frame_seq + 1,
            last_digest=self._last_digest,
            force=force_emit,
            max_width=self.max_width,
            quality=self.jpeg_quality,
        )
        done_mono = time.monotonic()
        self._last_capture_mono = done_mono
        if frame is not None:
            self._frame_seq = frame.frame_seq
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
    ) -> None:
        self.runtime = runtime
        self.settings = settings
        self._confirm_callback = confirm_callback
        self._on_step = on_step
        self.guard = self._new_guard()
        self.monitor = self._new_monitor()
        self.revision = 0
        self._lock = threading.Lock()
        self._active_token: _RunToken | None = None

    def _new_guard(self) -> SafetyGuard:
        return SafetyGuard(self.settings.safety, confirm_callback=self._confirm_callback)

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
            token = self._active_token
            self._active_token = None
        if token is not None:
            token.cancel()

    def _is_cancelled(self, active_rev: int, token: _RunToken | None = None) -> bool:
        tok = token if token is not None else _CURRENT_RUN_TOKEN.get()
        if tok is not None:
            return tok.is_cancelled() or active_rev != tok.revision
        return active_rev != self.revision

    async def _sleep_or_cancel(self, seconds: float) -> bool:
        """Sleep up to `seconds`, returning True immediately if the current run is cancelled."""
        tok = _CURRENT_RUN_TOKEN.get()
        if seconds <= 0.0:
            return tok.is_cancelled() if tok is not None else False
        if tok is None:
            await asyncio.sleep(seconds)
            return False
        if tok.is_cancelled():
            return True
        try:
            await asyncio.wait_for(tok.event.wait(), timeout=seconds)
            return True
        except asyncio.TimeoutError:
            return tok.is_cancelled()

    async def _recv_or_cancel(self, ws: Any, token: _RunToken) -> dict[str, Any] | None:
        """Await the next gateway JSON frame unless this run is cancelled first."""
        if token.is_cancelled():
            return None
        recv_task = asyncio.create_task(ws.recv())
        cancel_task = asyncio.create_task(token.event.wait())
        try:
            done, pending = await asyncio.wait(
                {recv_task, cancel_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            if token.is_cancelled() or recv_task not in done:
                return None
            try:
                parsed = json.loads(recv_task.result())
            except (ValueError, TypeError):
                return {"type": "error", "detail": "malformed gateway JSON"}
            return parsed if isinstance(parsed, dict) else {}
        finally:
            for task in (recv_task, cancel_task):
                if not task.done():
                    task.cancel()

    async def _acquire_step_frame(
        self, step: int, active_rev: int, *, force: bool = False
    ) -> FrameRecord | None:
        """Step 1 initial capture runs immediately; retries and Step 2+ strictly respect `max_fps`."""
        tok = _CURRENT_RUN_TOKEN.get()
        monitor = (tok.monitor if tok is not None else None) or self.monitor
        if step == 1 and not force:
            return await asyncio.to_thread(monitor.capture_now)
        while not self._is_cancelled(active_rev):
            wait_s = monitor.time_until_next_poll()
            if wait_s > 0.0:
                if await self._sleep_or_cancel(wait_s):
                    return None
                continue
            if self._is_cancelled(active_rev):
                return None
            if force:
                return await asyncio.to_thread(monitor.capture_now)
            frame = await asyncio.to_thread(monitor.poll_changed)
            if frame is not None:
                return frame
        return None

    async def _send_cancel_best_effort(self, ws: Any, revision: int) -> None:
        try:
            await ws.send(json.dumps({"type": "goal.cancel", "revision": revision}))
        except Exception:
            return

    @staticmethod
    def _fail(
        goal: str,
        steps: int,
        revision: int,
        reason: str,
        receipts: list[ExecutionReceipt],
    ) -> ControllerRunSummary:
        return ControllerRunSummary(
            goal=goal,
            completed=False,
            steps=steps,
            revision=revision,
            reason=reason,
            receipts=receipts,
        )

    async def _cancel_summary(
        self, ws: Any, goal: str, steps: int, token: _RunToken, receipts: list[ExecutionReceipt]
    ) -> ControllerRunSummary:
        await self._send_cancel_best_effort(ws, token.revision)
        return self._fail(goal, steps, token.revision, "cancelled", receipts)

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

    async def _reject_action(
        self,
        ws: Any,
        *,
        goal: str,
        step: int,
        active_rev: int,
        action_id: str,
        reason: str,
        blocked: bool,
        denied: bool,
        receipts: list[ExecutionReceipt],
    ) -> ControllerRunSummary:
        local_receipt = ExecutionReceipt(
            action_id=action_id,
            ok=False,
            detail=reason,
            blocked=blocked,
            denied=denied,
        )
        wire_receipt = ExecutionReceipt(
            action_id=action_id,
            ok=False,
            detail=self._wire_rejection_code(reason, blocked=blocked, denied=denied),
            blocked=blocked,
            denied=denied,
        )
        receipts.append(local_receipt)
        await ws.send(json.dumps({"type": "action.receipt", **wire_receipt.to_dict()}))
        return self._fail(goal, step, active_rev, reason, receipts)

    async def _record_title_reobserve(
        self,
        ws: Any,
        *,
        action_id: str,
        reason: str,
        receipts: list[ExecutionReceipt],
    ) -> None:
        local_receipt = ExecutionReceipt(
            action_id=action_id,
            ok=False,
            detail=reason,
            blocked=True,
            denied=False,
        )
        wire_receipt = ExecutionReceipt(
            action_id=action_id,
            ok=False,
            detail="blocked:foreground_title_changed",
            blocked=True,
            denied=False,
        )
        receipts.append(local_receipt)
        await ws.send(json.dumps({"type": "action.receipt", **wire_receipt.to_dict()}))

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
    _STALE_PTR_TOLERANCE_PX = 4.0
    _TITLE_CHANGED_PRE_DISPATCH = "blocked: foreground title changed during pre-dispatch check"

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
            (not fg.readable)
            and bool(fg.handoff_target_id)
            and bool(fg.app_name)
            and bool(fg.owner_name)
            and fg.owner_name != fg.app_name
        )

    @staticmethod
    def _step1_handoff_target(frame: FrameRecord) -> tuple[str, str, str] | None:
        """Return `(target_window_id, target_owner, source_app)` if Step 1 saw one consistent
        overlay-to-Layer-0 handoff, or `None` to fail closed immediately.
        """
        if frame.window_readable:
            return None
        has_handoff = bool(frame.pre_handoff_target_id or frame.handoff_target_id)
        if not has_handoff:
            return None

        pre_target: tuple[str, str] | None = None
        if frame.pre_handoff_target_id and frame.pre_window_owner:
            pre_target = (frame.pre_handoff_target_id, frame.pre_window_owner)
        elif frame.pre_window_id and (frame.pre_window_owner or frame.pre_window_app):
            pre_target = (frame.pre_window_id, frame.pre_window_owner or frame.pre_window_app)

        post_target: tuple[str, str] | None = None
        if frame.handoff_target_id and frame.window_owner:
            post_target = (frame.handoff_target_id, frame.window_owner)
        elif frame.window_id and (frame.window_owner or frame.window_app):
            post_target = (frame.window_id, frame.window_owner or frame.window_app)

        if pre_target is None or post_target is None or pre_target != post_target:
            return None
        if (
            frame.pre_handoff_target_id
            and frame.handoff_target_id
            and frame.pre_window_app != frame.window_app
        ):
            return None
        source_app = frame.pre_window_app if frame.pre_handoff_target_id else frame.window_app
        return (pre_target[0], pre_target[1], source_app)

    def _check_pointer_takeover(
        self,
        guard: SafetyGuard,
        *,
        anchor_ptr: tuple[int, int] | None = None,
        ptr_before: tuple[int, int] | None = None,
        ptr_after: tuple[int, int] | None = None,
    ) -> str | None:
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
                if drift_px >= self.settings.safety.takeover_mouse_threshold_px:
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
    ) -> tuple[_DispatchOutcome, str]:
        """Wait briefly only while an auxiliary HUD yields OS focus to `expected_target`."""
        target_id, target_owner = expected_target
        last_poll_ptr: tuple[int, int] | None = prev_ptr

        def _evaluate(fg: WindowInfo) -> tuple[_DispatchOutcome, str] | None:
            if token.is_cancelled():
                return _DispatchOutcome.CANCELLED, "cancelled"
            if self._window_is_protected(guard, fg) is not None:
                return _DispatchOutcome.BLOCKED, "blocked: protected foreground window"
            if fg.readable:
                fg_owner = fg.owner_name or fg.app_name
                if fg.window_id == target_id and fg_owner == target_owner:
                    return _DispatchOutcome.DISPATCHED, ""
                return (
                    _DispatchOutcome.BLOCKED,
                    "blocked: foreground window changed during pre-dispatch check",
                )
            if (
                self._is_transient_focus_handoff(fg)
                and fg.handoff_target_id == target_id
                and fg.owner_name == target_owner
                and (not source_app or fg.app_name == source_app)
            ):
                return None
            if fg.handoff_target_id:
                return (
                    _DispatchOutcome.BLOCKED,
                    "blocked: foreground window changed during pre-dispatch check",
                )
            return _DispatchOutcome.BLOCKED, "blocked: unable to verify foreground window"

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
            time.sleep(min(self._FOCUS_HANDOFF_POLL_S, max(0.0, deadline - time.monotonic())))
            if token.is_cancelled():
                return _DispatchOutcome.CANCELLED, "cancelled"
            res = _poll_once()
            if res is not None:
                return res
        if token.is_cancelled():
            return _DispatchOutcome.CANCELLED, "cancelled"
        return _DispatchOutcome.BLOCKED, "blocked: unable to verify foreground window"

    @staticmethod
    def _window_is_protected(guard: SafetyGuard, fg: WindowInfo) -> str | None:
        for candidate in (fg.app_name, fg.owner_name, fg.title):
            if candidate and guard.is_protected_window(candidate):
                return fg.title or fg.app_name or fg.owner_name
        return None

    @staticmethod
    def _frame_window_violation(guard: SafetyGuard, frame: FrameRecord) -> str | None:
        for candidate in (
            frame.pre_window_app,
            frame.pre_window_owner,
            frame.pre_window_title,
            frame.window_app,
            frame.window_owner,
            frame.window_title,
        ):
            if candidate and guard.is_protected_window(candidate):
                return "blocked: protected foreground window"
        if not frame.window_readable or not (
            frame.window_id or frame.window_title or frame.window_app or frame.window_owner
        ):
            return "blocked: unable to verify foreground window"
        return None

    @staticmethod
    def _matches_captured_window(live_fg: WindowInfo, frame: FrameRecord) -> bool:
        return (
            live_fg.window_id == frame.window_id
            and live_fg.app_name == frame.window_app
            and live_fg.owner_name == frame.window_owner
            and live_fg.title == frame.window_title
        )

    @staticmethod
    def _is_same_window_title_update(live_fg: WindowInfo, frame: FrameRecord) -> bool:
        return bool(
            frame.window_id
            and live_fg.window_id == frame.window_id
            and live_fg.app_name == frame.window_app
            and live_fg.owner_name == frame.window_owner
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
            return "blocked: protected foreground window"
        if not fg.readable or not (fg.window_id or fg.title or fg.app_name or fg.owner_name):
            return "blocked: unable to verify foreground window"
        if require_window_id and not fg.window_id:
            return "blocked: foreground window identity unavailable"
        if expected_window is not None and fg != expected_window:
            if (
                expected_window.window_id
                and fg.window_id == expected_window.window_id
                and fg.app_name == expected_window.app_name
                and fg.owner_name == expected_window.owner_name
            ):
                return cls._TITLE_CHANGED_PRE_DISPATCH
            return "blocked: foreground window changed during pre-dispatch check"
        return None

    @staticmethod
    def _safe_error_code(exc: Exception) -> str:
        if isinstance(exc, _SubprocessTimeoutError):
            return "timeout"
        if isinstance(exc, _SubprocessCalledProcessError):
            return f"exit_{exc.returncode}"
        return type(exc).__name__

    def _sample_live_invariants_sync(
        self,
        fallback_title: str,
        token: _RunToken,
        *,
        verify_prep: Callable[[], None] | None = None,
        verify_prep_fast: Callable[[], None] | None = None,
        expected_window: WindowInfo | None = None,
        require_window_id: bool = False,
        sampled_ptr_out: list[tuple[int, int] | None] | None = None,
        anchor_ptr: tuple[int, int] | None = None,
        allow_focus_handoff_settle: bool = False,
    ) -> tuple[_DispatchOutcome, str]:
        """Verify live pointer, foreground window identity, and optional staged prep under a cap.

        Samples `[verify_prep ->] pointer_before -> foreground_window -> pointer_after [->
        verify_prep -> foreground_window_final -> pointer_final -> verify_prep_fast]` so neither a
        slow pointer query, slow/unreadable window query, mid-check focus switch into a protected
        or distinct window, nor clipboard tamper/human takeover can slip past pre-dispatch safety.
        """
        guard = token.guard or self.guard
        last_span_ms = 0.0
        settled_handoff = False
        attempt = 0
        while attempt < 1 + self._DISPATCH_STALE_RETRIES:
            if token.is_cancelled():
                return _DispatchOutcome.CANCELLED, "cancelled"

            if verify_prep is not None:
                try:
                    verify_prep()
                except DispatchAborted as exc:
                    outcome = (
                        _DispatchOutcome.CANCELLED
                        if exc.kind == "cancelled"
                        else _DispatchOutcome.BLOCKED
                    )
                    return outcome, exc.reason
                if token.is_cancelled():
                    return _DispatchOutcome.CANCELLED, "cancelled"

            ptr_before = self.runtime.pointer_position()
            t_after_ptr1 = time.monotonic()
            if token.is_cancelled():
                return _DispatchOutcome.CANCELLED, "cancelled"

            fg = self.runtime.foreground_window()
            if token.is_cancelled():
                return _DispatchOutcome.CANCELLED, "cancelled"

            ptr_after = self.runtime.pointer_position()
            if token.is_cancelled():
                return _DispatchOutcome.CANCELLED, "cancelled"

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
                win_err == "blocked: unable to verify foreground window"
                and allow_focus_handoff_settle
                and not settled_handoff
                and expected_window is not None
                and bool(expected_window.window_id)
                and self._is_transient_focus_handoff(fg)
            ):
                expected_owner = expected_window.owner_name or expected_window.app_name
                if (
                    fg.handoff_target_id != expected_window.window_id
                    or fg.owner_name != expected_owner
                ):
                    return (
                        _DispatchOutcome.BLOCKED,
                        "blocked: foreground window changed during pre-dispatch check",
                    )
                pre_wait_ptr_err = self._check_pointer_takeover(
                    guard,
                    anchor_ptr=anchor_ptr,
                    ptr_before=ptr_before,
                    ptr_after=ptr_after,
                )
                if pre_wait_ptr_err is not None:
                    return _DispatchOutcome.BLOCKED, pre_wait_ptr_err
                settled_handoff = True
                settle_last_ptr: list[tuple[int, int] | None] = []
                settle_outcome, settle_err = self._wait_for_foreground_settle_sync(
                    guard,
                    token,
                    expected_target=(expected_window.window_id, expected_owner),
                    source_app=fg.app_name,
                    check_pointer=True,
                    prev_ptr=ptr_after,
                    last_ptr_out=settle_last_ptr,
                )
                if settle_outcome is not _DispatchOutcome.DISPATCHED:
                    return settle_outcome, settle_err
                if anchor_ptr is None and settle_last_ptr and settle_last_ptr[-1] is not None:
                    anchor_ptr = settle_last_ptr[-1]
                continue
            if win_err is not None:
                return _DispatchOutcome.BLOCKED, win_err

            win_title = fg.title or fg.app_name or fallback_title
            for sample_ptr in (ptr_before, ptr_after):
                verdict = guard.check_live_dispatch_invariants(
                    window_title=win_title,
                    current_pointer_px=sample_ptr,
                )
                if not verdict.allowed:
                    return _DispatchOutcome.BLOCKED, verdict.reason

            ptr_err = self._check_pointer_takeover(
                guard,
                anchor_ptr=anchor_ptr,
                ptr_before=ptr_before,
                ptr_after=ptr_after,
            )
            if ptr_err is not None:
                return _DispatchOutcome.BLOCKED, ptr_err

            last_ptr: tuple[int, int] | None = ptr_after
            if verify_prep is not None:
                try:
                    verify_prep()
                except DispatchAborted as exc:
                    outcome = (
                        _DispatchOutcome.CANCELLED
                        if exc.kind == "cancelled"
                        else _DispatchOutcome.BLOCKED
                    )
                    return outcome, exc.reason
                if token.is_cancelled():
                    return _DispatchOutcome.CANCELLED, "cancelled"

                fg_final = self.runtime.foreground_window()
                if token.is_cancelled():
                    return _DispatchOutcome.CANCELLED, "cancelled"
                win_err_final = self._validate_live_window(
                    guard,
                    fg_final,
                    expected_window=expected_window if expected_window is not None else fg,
                    require_window_id=require_window_id,
                )
                if win_err_final == self._TITLE_CHANGED_PRE_DISPATCH:
                    title_changed_err = win_err_final
                    win_err_final = None
                if win_err_final is not None:
                    return _DispatchOutcome.BLOCKED, win_err_final
                if fg_final != fg:
                    if (
                        fg.window_id
                        and fg_final.window_id == fg.window_id
                        and fg_final.app_name == fg.app_name
                        and fg_final.owner_name == fg.owner_name
                    ):
                        title_changed_err = self._TITLE_CHANGED_PRE_DISPATCH
                    else:
                        return (
                            _DispatchOutcome.BLOCKED,
                            "blocked: foreground window changed during pre-dispatch check",
                        )

                ptr_final = self.runtime.pointer_position()
                last_ptr = ptr_final
                if token.is_cancelled():
                    return _DispatchOutcome.CANCELLED, "cancelled"
                if guard.detect_human_takeover(ptr_final):
                    return (
                        _DispatchOutcome.BLOCKED,
                        "Human pointer takeover detected; yielding control",
                    )
                for ref_ptr in (anchor_ptr, ptr_before, ptr_after):
                    if ref_ptr is not None and ptr_final is not None:
                        drift_px = math.hypot(ptr_final[0] - ref_ptr[0], ptr_final[1] - ref_ptr[1])
                        if drift_px >= self.settings.safety.takeover_mouse_threshold_px:
                            return (
                                _DispatchOutcome.BLOCKED,
                                f"blocked: pointer moved {drift_px:.0f}px during pre-dispatch check",
                            )

                if verify_prep_fast is not None:
                    try:
                        verify_prep_fast()
                    except DispatchAborted as exc:
                        outcome = (
                            _DispatchOutcome.CANCELLED
                            if exc.kind == "cancelled"
                            else _DispatchOutcome.BLOCKED
                        )
                        return outcome, exc.reason
                    if token.is_cancelled():
                        return _DispatchOutcome.CANCELLED, "cancelled"

            if title_changed_err is not None:
                return _DispatchOutcome.BLOCKED, title_changed_err

            sample_span = time.monotonic() - t_after_ptr1
            last_span_ms = sample_span * 1000.0
            if sample_span <= self._DISPATCH_SAMPLE_MAX_AGE_S:
                if sampled_ptr_out is not None:
                    sampled_ptr_out.append(last_ptr)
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
            or post_ptr is None
            or pre_ptr is None
            or _is_settled_or_moved(post_ptr)
        ):
            return post_ptr
        last_seen: tuple[int, int] = post_ptr
        deadline = time.monotonic() + self._POST_DISPATCH_SETTLE_S
        while time.monotonic() < deadline and not token.is_cancelled():
            time.sleep(min(self._POST_DISPATCH_POLL_S, max(0.0, deadline - time.monotonic())))
            if token.is_cancelled():
                break
            next_ptr = self.runtime.pointer_position()
            if next_ptr is None:
                continue
            last_seen = next_ptr
            if _is_settled_or_moved(next_ptr):
                return next_ptr
        return last_seen

    def _safe_dispatch_sync(
        self,
        action: DesktopAction,
        action_id: str,
        fallback_title: str,
        token: _RunToken,
        *,
        expected_window: WindowInfo | None = None,
        allow_focus_handoff_settle: bool = False,
    ) -> tuple[_DispatchOutcome, ExecutionReceipt | None, str]:
        """Resolve display geometry first, verify fresh live invariants & cancel, then dispatch."""
        guard = token.guard or self.guard
        if token.is_cancelled():
            return _DispatchOutcome.CANCELLED, None, "cancelled"

        is_mutating = action.kind not in READ_ONLY_ACTIONS
        require_wid = is_mutating and self.runtime.requires_stable_window_id()
        bound_window = expected_window if is_mutating else None

        # Resolve display bounds & pre-stage blocking OS preparation (clipboard staging)
        # BEFORE final live safety checks so no blocking query/subprocess executes between
        # verification and the first OS input event.
        try:
            bounds = self.runtime.resolve_action_bounds(action)
        except Exception as exc:
            return (
                _DispatchOutcome.BLOCKED,
                None,
                f"blocked: display bounds query failed ({self._safe_error_code(exc)})",
            )
        cancel_prep: dict[str, Any] = {
            "_is_cancelled": token.is_cancelled,
            "_expected_window": bound_window,
        }
        try:
            with self.runtime.pin_screen_bounds(bounds), self.runtime.pin_action_prep(cancel_prep):
                prep = self.runtime.prepare_action(action)
        except DispatchAborted as exc:
            outcome = (
                _DispatchOutcome.CANCELLED if exc.kind == "cancelled" else _DispatchOutcome.BLOCKED
            )
            return outcome, None, exc.reason
        except Exception as exc:
            return (
                _DispatchOutcome.BLOCKED,
                None,
                f"blocked: action preparation failed ({self._safe_error_code(exc)})",
            )

        last_pre_ptr: list[tuple[int, int] | None] = [None]
        pinned_prep: dict[str, Any] = dict(prep) if prep is not None else {}
        has_verify = self.runtime.has_action_prep_verification(pinned_prep)
        verify_prep = (lambda: self.runtime.verify_action_prep(pinned_prep)) if has_verify else None
        verify_prep_fast = (
            (lambda: self.runtime.verify_action_prep_fast(pinned_prep)) if has_verify else None
        )

        def _recheck_mid_dispatch(expected_moved_ptr: tuple[int, int] | None) -> None:
            if token.is_cancelled():
                raise DispatchAborted("cancelled", "cancelled")
            settled_anchor: tuple[int, int] | None = None
            if expected_moved_ptr is not None:
                guard.record_dispatched_pointer(expected_moved_ptr)
                settled_ptr = self._wait_for_dispatched_pointer_sync(
                    guard,
                    pre_ptr=last_pre_ptr[0],
                    token=token,
                )
                if token.is_cancelled():
                    raise DispatchAborted("cancelled", "cancelled")
                if guard.detect_human_takeover(settled_ptr):
                    raise DispatchAborted(
                        "blocked", "Human pointer takeover detected; yielding control"
                    )
                settled_anchor = settled_ptr
                last_pre_ptr[0] = expected_moved_ptr
            status, detail = self._sample_live_invariants_sync(
                fallback_title,
                token,
                verify_prep=verify_prep,
                verify_prep_fast=verify_prep_fast,
                expected_window=bound_window,
                require_window_id=require_wid,
                anchor_ptr=settled_anchor,
            )
            if status is _DispatchOutcome.CANCELLED:
                raise DispatchAborted("cancelled", detail)
            if status is _DispatchOutcome.DISPATCHED:
                return
            if detail == self._TITLE_CHANGED_PRE_DISPATCH:
                detail = "blocked: foreground window changed during pre-dispatch check"
            raise DispatchAborted("blocked", detail)

        pinned_prep["_recheck"] = _recheck_mid_dispatch
        pinned_prep["_is_cancelled"] = token.is_cancelled

        with self.runtime.pin_screen_bounds(bounds), self.runtime.pin_action_prep(pinned_prep):
            try:
                expected_ptr = self.runtime.expected_pointer_after(action)
            except Exception:
                expected_ptr = None

            sampled_ptr: list[tuple[int, int] | None] = []
            status, detail = self._sample_live_invariants_sync(
                fallback_title,
                token,
                verify_prep=verify_prep,
                verify_prep_fast=verify_prep_fast,
                expected_window=bound_window,
                require_window_id=require_wid,
                sampled_ptr_out=sampled_ptr,
                allow_focus_handoff_settle=allow_focus_handoff_settle,
            )
            if status is not _DispatchOutcome.DISPATCHED:
                return status, None, detail
            if token.is_cancelled():
                return _DispatchOutcome.CANCELLED, None, "cancelled"
            pre_dispatch_ptr = sampled_ptr[-1] if sampled_ptr else None
            last_pre_ptr[0] = pre_dispatch_ptr

            try:
                receipt = self.runtime.dispatch(action, action_id)
            except DispatchAborted as exc:
                outcome = (
                    _DispatchOutcome.CANCELLED
                    if exc.kind == "cancelled"
                    else _DispatchOutcome.BLOCKED
                )
                return outcome, None, exc.reason

        # Update only this run's isolated baseline using the deterministic dispatched target —
        # never blindly trust a post-dispatch readback that may already reflect human takeover.
        if receipt.ok and expected_ptr is not None:
            if not token.is_cancelled():
                guard.record_dispatched_pointer(expected_ptr)
            post_ptr = self._wait_for_dispatched_pointer_sync(
                guard,
                pre_ptr=last_pre_ptr[0],
                token=token,
            )
            if not token.is_cancelled() and guard.detect_human_takeover(post_ptr):
                return (
                    _DispatchOutcome.DISPATCHED,
                    receipt,
                    "Human pointer takeover detected; yielding control",
                )
        return _DispatchOutcome.DISPATCHED, receipt, ""

    async def run_goal(self, goal: str, *, gateway_url: str | None = None) -> ControllerRunSummary:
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
        run_guard = self._new_guard()
        run_monitor = self._new_monitor()
        with self._lock:
            prev_token = self._active_token
            self.revision += 1
            token = _RunToken(self.revision, loop, guard=run_guard, monitor=run_monitor)
            self._active_token = token
            self.guard = run_guard
            self.monitor = run_monitor
        if prev_token is not None:
            prev_token.cancel()

        active_rev = token.revision
        url = gateway_url or self.settings.gateway_url
        headers: dict[str, str] = {}
        if self.settings.gateway.auth_token and same_gateway_origin(url, self.settings.gateway_url):
            headers["Authorization"] = f"Bearer {self.settings.gateway.auth_token}"

        receipts: list[ExecutionReceipt] = []
        cv_tok = _CURRENT_RUN_TOKEN.set(token)
        try:
            # Seed this run's isolated pointer baseline before Step 1 so first-turn takeover is caught.
            initial_ptr = await asyncio.to_thread(self.runtime.pointer_position)
            if token.is_cancelled():
                return self._fail(goal, 0, active_rev, "cancelled", receipts)
            run_guard.record_dispatched_pointer(initial_ptr)

            ws_conn = websockets.connect(url, additional_headers=headers)
            if hasattr(ws_conn, "process_redirect"):
                ws_conn.process_redirect = lambda exc: exc  # type: ignore[method-assign]
            async with ws_conn as ws:
                try:
                    welcome = await self._recv_or_cancel(ws, token)
                    if welcome is None:
                        return await self._cancel_summary(ws, goal, 0, token, receipts)
                    if welcome.get("type") != "welcome":
                        await ws.close(code=1000)
                        raise RuntimeError(f"Unexpected gateway handshake: {welcome}")
                    try:
                        session_id = parse_non_empty_str(welcome.get("session_id"), "session_id")
                    except ProtocolError as exc:
                        await ws.close(code=1000)
                        raise RuntimeError(
                            f"Gateway welcome handshake invalid 'session_id': {exc}"
                        ) from exc

                    raw_modes = welcome.get("duplex_modes")
                    advertised_modes = (
                        [str(m) for m in raw_modes if isinstance(m, str)]
                        if isinstance(raw_modes, list)
                        else []
                    )
                    desired_mode = self.settings.duplex.mode
                    goal_payload: dict[str, Any] = {
                        "type": "goal.set",
                        "goal": goal,
                        "revision": active_rev,
                    }
                    if advertised_modes:
                        goal_payload["duplex_mode"] = desired_mode
                    elif desired_mode == "dual":
                        return self._fail(
                            goal,
                            0,
                            active_rev,
                            "gateway_error: dual_mode_unsupported",
                            receipts,
                        )

                    await ws.send(json.dumps(goal_payload))
                    goal_ack = await self._recv_or_cancel(ws, token)
                    if goal_ack is None:
                        return await self._cancel_summary(ws, goal, 0, token, receipts)
                    ack_err = self._expect_wire(
                        goal_ack, "goal.ack", session_id=session_id, revision=active_rev
                    )
                    if ack_err is not None:
                        return self._fail(
                            goal,
                            0,
                            active_rev,
                            f"gateway_error: invalid goal.ack: {ack_err}",
                            receipts,
                        )

                    consecutive_noops = 0
                    succeeded_mutating_steps = 0
                    title_reobserve_count = 0
                    force_reobserve = False
                    reobserve_identity: tuple[str, str, str] | None = None
                    platform_os = str(
                        getattr(self.runtime, "system", "") or platform.system()
                    ).lower()
                    for step in range(1, self.settings.safety.max_steps + 1):
                        if token.is_cancelled():
                            return await self._cancel_summary(ws, goal, step - 1, token, receipts)

                        frame: FrameRecord | None = None
                        settled_step1_focus = False
                        step1_bound_target: tuple[str, str] | None = None
                        attempt = 0
                        while attempt < self._UNSTABLE_FRAME_RETRIES:
                            cand = await self._acquire_step_frame(
                                step, active_rev, force=(attempt > 0 or force_reobserve)
                            )
                            if cand is None or token.is_cancelled():
                                return await self._cancel_summary(
                                    ws, goal, step - 1, token, receipts
                                )
                            frame_err = self._frame_window_violation(run_guard, cand)
                            if (
                                frame_err == "blocked: unable to verify foreground window"
                                and step == 1
                                and not settled_step1_focus
                            ):
                                handoff = self._step1_handoff_target(cand)
                                if handoff is not None:
                                    target_id, target_owner, source_app = handoff
                                    settled_step1_focus = True
                                    settle_outcome, settle_err = await asyncio.to_thread(
                                        self._wait_for_foreground_settle_sync,
                                        run_guard,
                                        token,
                                        expected_target=(target_id, target_owner),
                                        source_app=source_app,
                                    )
                                    if settle_outcome is _DispatchOutcome.CANCELLED:
                                        return await self._cancel_summary(
                                            ws, goal, step - 1, token, receipts
                                        )
                                    if settle_outcome is _DispatchOutcome.BLOCKED:
                                        return self._fail(
                                            goal, step - 1, active_rev, settle_err, receipts
                                        )
                                    step1_bound_target = (target_id, target_owner)
                                    force_reobserve = True
                                    continue
                            if frame_err is not None:
                                return self._fail(goal, step - 1, active_rev, frame_err, receipts)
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
                                    return self._fail(
                                        goal,
                                        step - 1,
                                        active_rev,
                                        "blocked: foreground window changed during screenshot capture",
                                        receipts,
                                    )
                            if reobserve_identity is not None:
                                pre_id = (
                                    cand.pre_window_id,
                                    cand.pre_window_app,
                                    cand.pre_window_owner,
                                )
                                post_id = (cand.window_id, cand.window_app, cand.window_owner)
                                if pre_id != reobserve_identity or post_id != reobserve_identity:
                                    return self._fail(
                                        goal,
                                        step - 1,
                                        active_rev,
                                        "blocked: foreground window changed during re-observation",
                                        receipts,
                                    )
                            if cand.window_stable:
                                frame = cand
                                break
                            attempt += 1
                        force_reobserve = False
                        reobserve_identity = None
                        if frame is None:
                            return self._fail(
                                goal,
                                step - 1,
                                active_rev,
                                "blocked: foreground window changed during screenshot capture",
                                receipts,
                            )

                        await ws.send(
                            json.dumps(
                                {
                                    "type": "frame.push",
                                    "frame_seq": frame.frame_seq,
                                    "captured_ms": frame.captured_ms,
                                    "width": frame.width,
                                    "height": frame.height,
                                    "digest": frame.digest,
                                    "window_title": frame.window_title,
                                    "image_b64": base64.b64encode(frame.jpeg_bytes).decode("ascii"),
                                }
                            )
                        )
                        frame_ack = await self._recv_or_cancel(ws, token)
                        if frame_ack is None:
                            return await self._cancel_summary(ws, goal, step - 1, token, receipts)
                        fack_err = self._expect_wire(
                            frame_ack, "frame.ack", frame_seq=frame.frame_seq
                        )
                        if fack_err is not None:
                            return self._fail(
                                goal,
                                step - 1,
                                active_rev,
                                f"gateway_error: invalid frame.ack: {fack_err}",
                                receipts,
                            )

                        await ws.send(
                            json.dumps(
                                {
                                    "type": "turn.request",
                                    "revision": active_rev,
                                    "platform_os": platform_os,
                                }
                            )
                        )
                        reply = await self._recv_or_cancel(ws, token)
                        if reply is None or token.is_cancelled():
                            return await self._cancel_summary(ws, goal, step - 1, token, receipts)

                        prop_err = self._expect_wire(
                            reply,
                            "action.proposal",
                            session_id=session_id,
                            revision=active_rev,
                            frame_seq=frame.frame_seq,
                        )
                        if prop_err is not None:
                            return self._fail(
                                goal, step, active_rev, f"gateway_error: {prop_err}", receipts
                            )
                        try:
                            action_raw = reply.get("action")
                            if not isinstance(action_raw, dict):
                                raise ProtocolError("Proposal missing 'action' object")
                            action = DesktopAction.from_dict(action_raw)
                        except ProtocolError as exc:
                            return self._fail(
                                goal, step, active_rev, f"gateway_error: {exc}", receipts
                            )
                        action_id = str(reply.get("action_id") or f"step-{step}")

                        # Evaluate safety invariants & optional confirmation callback off the event loop.
                        live_ptr = await asyncio.to_thread(self.runtime.pointer_position)
                        live_fg = await asyncio.to_thread(self.runtime.foreground_window)
                        if token.is_cancelled():
                            return await self._cancel_summary(ws, goal, step - 1, token, receipts)

                        is_mutating = action.kind not in READ_ONLY_ACTIONS
                        require_wid = is_mutating and self.runtime.requires_stable_window_id()
                        live_err = self._validate_live_window(
                            run_guard, live_fg, require_window_id=require_wid
                        )
                        if live_err is None and run_guard.detect_human_takeover(live_ptr):
                            live_err = "Human pointer takeover detected; yielding control"
                        if (
                            live_err is None
                            and is_mutating
                            and not self._matches_captured_window(live_fg, frame)
                        ):
                            if (
                                self.settings.safety.mode != "guide"
                                and self._is_same_window_title_update(live_fg, frame)
                                and title_reobserve_count < self._TITLE_CHANGE_RETRIES
                            ):
                                title_reobserve_count += 1
                                force_reobserve = True
                                reobserve_identity = (
                                    frame.window_id,
                                    frame.window_app,
                                    frame.window_owner,
                                )
                                await self._record_title_reobserve(
                                    ws,
                                    action_id=action_id,
                                    reason=(
                                        "blocked: foreground title changed since screenshot "
                                        "capture; re-observing"
                                    ),
                                    receipts=receipts,
                                )
                                continue
                            live_err = "blocked: foreground window changed since screenshot capture"
                        if live_err is not None:
                            return await self._reject_action(
                                ws,
                                goal=goal,
                                step=step,
                                active_rev=active_rev,
                                action_id=action_id,
                                reason=live_err,
                                blocked=True,
                                denied=False,
                                receipts=receipts,
                            )

                        live_title = live_fg.title or live_fg.app_name or frame.window_title
                        loop_snapshot = run_guard.snapshot_loop_state()
                        verdict = await asyncio.to_thread(
                            run_guard.check_action,
                            action,
                            window_title=live_title,
                            frame_digest=frame.digest,
                            current_pointer_px=live_ptr,
                        )
                        if token.is_cancelled():
                            return await self._cancel_summary(ws, goal, step - 1, token, receipts)

                        if not verdict.allowed:
                            return await self._reject_action(
                                ws,
                                goal=goal,
                                step=step,
                                active_rev=active_rev,
                                action_id=action_id,
                                reason=verdict.reason,
                                blocked=verdict.blocked,
                                denied=verdict.requires_confirmation,
                                receipts=receipts,
                            )

                        post_takeover = ""
                        if action.kind is ActionKind.WAIT:
                            t_wait = time.perf_counter()
                            if await self._sleep_or_cancel(action.duration_ms / 1000.0):
                                return await self._cancel_summary(
                                    ws, goal, step - 1, token, receipts
                                )
                            post_status, post_detail = await asyncio.to_thread(
                                self._sample_live_invariants_sync, live_title, token
                            )
                            if post_status is _DispatchOutcome.CANCELLED:
                                return await self._cancel_summary(
                                    ws, goal, step - 1, token, receipts
                                )
                            if post_status is _DispatchOutcome.BLOCKED:
                                return await self._reject_action(
                                    ws,
                                    goal=goal,
                                    step=step,
                                    active_rev=active_rev,
                                    action_id=action_id,
                                    reason=post_detail,
                                    blocked=True,
                                    denied=False,
                                    receipts=receipts,
                                )
                            receipt = ExecutionReceipt(
                                action_id=action_id,
                                ok=True,
                                detail=f"waited {action.duration_ms}ms",
                                latency_ms=(time.perf_counter() - t_wait) * 1000.0,
                            )
                        else:
                            outcome, maybe_receipt, detail = await asyncio.to_thread(
                                self._safe_dispatch_sync,
                                action,
                                action_id,
                                live_title,
                                token,
                                expected_window=live_fg if is_mutating else None,
                                allow_focus_handoff_settle=(verdict.reason == "user_confirmed"),
                            )
                            if outcome is _DispatchOutcome.CANCELLED:
                                return await self._cancel_summary(
                                    ws, goal, step - 1, token, receipts
                                )
                            if outcome is _DispatchOutcome.BLOCKED:
                                if (
                                    detail == self._TITLE_CHANGED_PRE_DISPATCH
                                    and title_reobserve_count < self._TITLE_CHANGE_RETRIES
                                ):
                                    run_guard.restore_loop_state(loop_snapshot)
                                    title_reobserve_count += 1
                                    force_reobserve = True
                                    reobserve_identity = (
                                        frame.window_id,
                                        frame.window_app,
                                        frame.window_owner,
                                    )
                                    await self._record_title_reobserve(
                                        ws,
                                        action_id=action_id,
                                        reason=(
                                            "blocked: foreground title changed during pre-dispatch "
                                            "check; re-observing"
                                        ),
                                        receipts=receipts,
                                    )
                                    continue
                                return await self._reject_action(
                                    ws,
                                    goal=goal,
                                    step=step,
                                    active_rev=active_rev,
                                    action_id=action_id,
                                    reason=detail,
                                    blocked=True,
                                    denied=False,
                                    receipts=receipts,
                                )
                            assert maybe_receipt is not None
                            receipt = maybe_receipt
                            post_takeover = detail

                        title_reobserve_count = 0
                        receipts.append(receipt)
                        if self._on_step is not None:
                            with contextlib.suppress(Exception):
                                self._on_step(step, action, receipt)
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "action.receipt",
                                    **receipt.to_dict(),
                                    "action": summarize_action(action),
                                }
                            )
                        )
                        if post_takeover:
                            return self._fail(goal, step, active_rev, post_takeover, receipts)

                        if action.kind in TERMINAL_ACTIONS:
                            return ControllerRunSummary(
                                goal=goal,
                                completed=action.kind.value == "done",
                                steps=step,
                                revision=active_rev,
                                reason=action.reason or action.kind.value,
                                receipts=receipts,
                            )

                        if action.kind is ActionKind.NOOP:
                            consecutive_noops += 1
                            if consecutive_noops >= self.settings.safety.noop_settle_limit:
                                made_progress = succeeded_mutating_steps > 0
                                raw_noop_reason = (action.reason or "").strip()
                                if made_progress:
                                    final_reason = raw_noop_reason or "noop_settled"
                                elif raw_noop_reason.lower() == "duplex_silent_gate":
                                    final_reason = "duplex_silent_no_progress"
                                elif not raw_noop_reason or raw_noop_reason.lower() in {
                                    "noop",
                                    "noop_settled",
                                }:
                                    final_reason = "noop_without_progress"
                                else:
                                    final_reason = raw_noop_reason
                                return ControllerRunSummary(
                                    goal=goal,
                                    completed=made_progress,
                                    steps=step,
                                    revision=active_rev,
                                    reason=final_reason,
                                    receipts=receipts,
                                )
                        else:
                            consecutive_noops = 0
                            if receipt.ok and action.kind not in {
                                ActionKind.WAIT,
                                ActionKind.ANNOTATE,
                            }:
                                succeeded_mutating_steps += 1
                except BaseException:
                    # Cancel synchronously before `ws.__aexit__` awaits close so worker threads abort immediately.
                    token.cancel()
                    raise

            return self._fail(
                goal, self.settings.safety.max_steps, active_rev, "max_steps_reached", receipts
            )
        finally:
            token.cancel()
            _CURRENT_RUN_TOKEN.reset(cv_tok)
            with self._lock:
                if self._active_token is token:
                    self._active_token = None
