"""Client-side screen change monitor and safe vision-action execution loop."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import contextvars
import json
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import websockets

from ..config import AppSettings
from ..protocol import (
    TERMINAL_ACTIONS,
    ActionKind,
    DesktopAction,
    ExecutionReceipt,
    FrameRecord,
    ProtocolError,
    parse_non_empty_str,
    parse_strict_int,
)
from ..runtime import DesktopRuntime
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
        now = time.monotonic()
        self._frame_seq += 1
        frame = self.runtime.capture_frame(
            self._frame_seq,
            max_width=self.max_width,
            quality=self.jpeg_quality,
        )
        self._last_digest = frame.digest
        self._last_capture_mono = now
        self._last_emit_mono = now
        return frame

    def poll_changed(self) -> FrameRecord | None:
        """Capture at most once per `interval_s`; encode JPEG only on digest change or heartbeat."""
        now = time.monotonic()
        if self._last_capture_mono > 0.0 and (now - self._last_capture_mono) < self.interval_s:
            return None
        self._last_capture_mono = now
        force_emit = (now - self._last_emit_mono) >= self.heartbeat_s
        frame = self.runtime.capture_if_changed(
            self._frame_seq + 1,
            last_digest=self._last_digest,
            force=force_emit,
            max_width=self.max_width,
            quality=self.jpeg_quality,
        )
        if frame is not None:
            self._frame_seq = frame.frame_seq
            self._last_digest = frame.digest
            self._last_emit_mono = now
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
    ) -> None:
        self.runtime = runtime
        self.settings = settings
        self._confirm_callback = confirm_callback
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

    async def _acquire_step_frame(self, step: int, active_rev: int) -> FrameRecord | None:
        """Step 1 captures immediately; Step 2+ strictly respects `max_fps` and `poll_changed()`."""
        tok = _CURRENT_RUN_TOKEN.get()
        monitor = (tok.monitor if tok is not None else None) or self.monitor
        if step == 1:
            return await asyncio.to_thread(monitor.capture_now)
        while not self._is_cancelled(active_rev):
            wait_s = monitor.time_until_next_poll()
            if wait_s > 0.0 and await self._sleep_or_cancel(wait_s):
                return None
            if self._is_cancelled(active_rev):
                return None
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
        receipt = ExecutionReceipt(
            action_id=action_id,
            ok=False,
            detail=reason,
            blocked=blocked,
            denied=denied,
        )
        receipts.append(receipt)
        await ws.send(json.dumps({"type": "action.receipt", **receipt.to_dict()}))
        return self._fail(goal, step, active_rev, reason, receipts)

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

    def _sample_live_invariants_sync(
        self,
        fallback_title: str,
        token: _RunToken,
    ) -> tuple[_DispatchOutcome, str]:
        """Verify live pointer and foreground window under a bounded freshness budget.

        Samples `pointer_before -> foreground_window -> pointer_after` so neither a slow
        pointer query (stale window) nor a slow window query (stale pointer / human takeover
        mid-query) can slip past pre-dispatch safety checks. If a clean sample exceeds the
        freshness budget (e.g. cold macOS `osascript` startup), retries up to
        `_DISPATCH_STALE_RETRIES` times before failing closed.
        """
        guard = token.guard or self.guard
        last_span_ms = 0.0
        for _ in range(1 + self._DISPATCH_STALE_RETRIES):
            if token.is_cancelled():
                return _DispatchOutcome.CANCELLED, "cancelled"

            ptr_before = self.runtime.pointer_position()
            t_after_ptr1 = time.monotonic()
            if token.is_cancelled():
                return _DispatchOutcome.CANCELLED, "cancelled"

            win_title = self.runtime.foreground_window().title or fallback_title
            if token.is_cancelled():
                return _DispatchOutcome.CANCELLED, "cancelled"

            ptr_after = self.runtime.pointer_position()
            sample_span = time.monotonic() - t_after_ptr1
            if token.is_cancelled():
                return _DispatchOutcome.CANCELLED, "cancelled"

            for sample_ptr in (ptr_before, ptr_after):
                verdict = guard.check_live_dispatch_invariants(
                    window_title=win_title,
                    current_pointer_px=sample_ptr,
                )
                if not verdict.allowed:
                    return _DispatchOutcome.BLOCKED, verdict.reason

            if ptr_before is not None and ptr_after is not None:
                drift_px = math.hypot(ptr_after[0] - ptr_before[0], ptr_after[1] - ptr_before[1])
                if drift_px >= self.settings.safety.takeover_mouse_threshold_px:
                    return (
                        _DispatchOutcome.BLOCKED,
                        f"blocked: pointer moved {drift_px:.0f}px during pre-dispatch check",
                    )

            last_span_ms = sample_span * 1000.0
            if sample_span <= self._DISPATCH_SAMPLE_MAX_AGE_S:
                return _DispatchOutcome.DISPATCHED, ""

        return (
            _DispatchOutcome.BLOCKED,
            f"blocked: stale pre-dispatch desktop sample ({last_span_ms:.0f}ms)",
        )

    def _safe_dispatch_sync(
        self,
        action: DesktopAction,
        action_id: str,
        fallback_title: str,
        token: _RunToken,
    ) -> tuple[_DispatchOutcome, ExecutionReceipt | None, str]:
        """Resolve display geometry first, verify fresh live invariants & cancel, then dispatch."""
        guard = token.guard or self.guard
        if token.is_cancelled():
            return _DispatchOutcome.CANCELLED, None, "cancelled"

        # Resolve display bounds & target coordinates BEFORE final live safety checks so no
        # blocking geometry query can execute between verification and the first OS input.
        # Fail closed if coordinate-bearing actions cannot resolve valid display bounds.
        try:
            bounds = self.runtime.resolve_action_bounds(action)
        except Exception as exc:
            return _DispatchOutcome.BLOCKED, None, f"blocked: display bounds query failed ({exc})"

        with self.runtime.pin_screen_bounds(bounds):
            try:
                expected_ptr = self.runtime.expected_pointer_after(action)
            except Exception:
                expected_ptr = None

            status, detail = self._sample_live_invariants_sync(fallback_title, token)
            if status is not _DispatchOutcome.DISPATCHED:
                return status, None, detail
            if token.is_cancelled():
                return _DispatchOutcome.CANCELLED, None, "cancelled"

            receipt = self.runtime.dispatch(action, action_id)

        # Update only this run's isolated baseline using the deterministic dispatched target —
        # never blindly trust a post-dispatch readback that may already reflect human takeover.
        if receipt.ok and expected_ptr is not None:
            if not token.is_cancelled():
                guard.record_dispatched_pointer(expected_ptr)
            post_ptr = self.runtime.pointer_position()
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
        if self.settings.gateway.auth_token:
            headers["Authorization"] = f"Bearer {self.settings.gateway.auth_token}"

        receipts: list[ExecutionReceipt] = []
        cv_tok = _CURRENT_RUN_TOKEN.set(token)
        try:
            # Seed this run's isolated pointer baseline before Step 1 so first-turn takeover is caught.
            initial_ptr = await asyncio.to_thread(self.runtime.pointer_position)
            if token.is_cancelled():
                return self._fail(goal, 0, active_rev, "cancelled", receipts)
            run_guard.record_dispatched_pointer(initial_ptr)

            async with websockets.connect(url, additional_headers=headers) as ws:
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

                    await ws.send(
                        json.dumps({"type": "goal.set", "goal": goal, "revision": active_rev})
                    )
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

                    for step in range(1, self.settings.safety.max_steps + 1):
                        if token.is_cancelled():
                            return await self._cancel_summary(ws, goal, step - 1, token, receipts)

                        frame = await self._acquire_step_frame(step, active_rev)
                        if frame is None or token.is_cancelled():
                            return await self._cancel_summary(ws, goal, step - 1, token, receipts)

                        if run_guard.is_protected_window(frame.window_title):
                            return self._fail(
                                goal,
                                step - 1,
                                active_rev,
                                f"blocked: protected foreground window '{frame.window_title}'",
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

                        await ws.send(json.dumps({"type": "turn.request", "revision": active_rev}))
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
                        live_title = (
                            await asyncio.to_thread(self.runtime.foreground_window)
                        ).title or frame.window_title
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
                                self._sample_live_invariants_sync, frame.window_title, token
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
                                frame.window_title,
                                token,
                            )
                            if outcome is _DispatchOutcome.CANCELLED:
                                return await self._cancel_summary(
                                    ws, goal, step - 1, token, receipts
                                )
                            if outcome is _DispatchOutcome.BLOCKED:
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

                        receipts.append(receipt)
                        await ws.send(json.dumps({"type": "action.receipt", **receipt.to_dict()}))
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
