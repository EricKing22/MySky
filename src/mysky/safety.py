"""Local client-side safety guard, loop protection, and human takeover detection."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .config import SafetySettings
from .protocol import (
    READ_ONLY_ACTIONS,
    ActionKind,
    DesktopAction,
    ProtocolError,
    parse_canonical_hotkey,
)

RISKY_HOTKEY_COMBOS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"cmd", "q"}),
        frozenset({"ctrl", "q"}),
        frozenset({"cmd", "w"}),
        frozenset({"ctrl", "w"}),
        frozenset({"alt", "f4"}),
        frozenset({"cmd", "shift", "w"}),
        frozenset({"ctrl", "shift", "w"}),
        frozenset({"ctrl", "alt", "delete"}),
        frozenset({"cmd", "backspace"}),
        frozenset({"cmd", "shift", "backspace"}),
        frozenset({"shift", "delete"}),
    }
)

# Defense-in-depth substring heuristics to prompt confirmation for obvious shell footguns;
# this is NOT a complete security sandbox (e.g. flag permutations like `rm -fr` can bypass it).
RISKY_TEXT_TOKENS: tuple[str, ...] = (
    "rm -rf",
    "sudo ",
    "mkfs",
    "shutdown",
    "reboot",
)


LoopStateSnapshot = tuple[tuple[Any, ...] | None, int, tuple[str, ...]]


@dataclass(frozen=True)
class SafetyVerdict:
    allowed: bool
    requires_confirmation: bool = False
    blocked: bool = False
    reason: str = "ok"


class SafetyGuard:
    """Enforces client-side invariants independently of any remote model or gateway."""

    _SCROLL_DIGEST_WINDOW = 4

    def __init__(
        self,
        settings: SafetySettings,
        confirm_callback: Callable[[DesktopAction, str], bool] | None = None,
    ) -> None:
        self.settings = settings
        self.confirm_callback = confirm_callback
        self._last_pointer_px: tuple[int, int] | None = None
        self._last_loop_signature: tuple[Any, ...] | None = None
        self._repeat_action_count: int = 0
        self._recent_scroll_digests: deque[str] = deque(maxlen=self._SCROLL_DIGEST_WINDOW)

    def is_protected_window(self, title: str) -> bool:
        low = (title or "").strip().lower()
        if not low:
            return False
        return any(pattern in low for pattern in self.settings.protected_titles)

    def is_protected_bundle_id(self, bundle_id: str) -> bool:
        bid = (bundle_id or "").strip().lower()
        if not bid:
            return False
        for raw_pat in self.settings.protected_bundle_ids:
            pat = (raw_pat or "").strip().lower()
            if not pat:
                continue
            if pat.endswith("."):
                if bid.startswith(pat):
                    return True
            elif bid == pat or bid.startswith(f"{pat}."):
                return True
        return False

    def detect_human_takeover(self, current_pointer_px: tuple[int, int] | None) -> bool:
        if self.settings.takeover_mouse_threshold_px <= 0:
            return False
        if self._last_pointer_px is None or current_pointer_px is None:
            return False
        dx = current_pointer_px[0] - self._last_pointer_px[0]
        dy = current_pointer_px[1] - self._last_pointer_px[1]
        return math.hypot(dx, dy) >= self.settings.takeover_mouse_threshold_px

    def record_dispatched_pointer(self, pointer_px: tuple[int, int] | None) -> None:
        self._last_pointer_px = pointer_px

    def reset_loop_state(self) -> None:
        """Reset repeated-action loop counters while preserving pointer baseline and policy."""
        self._last_loop_signature = None
        self._repeat_action_count = 0
        self._recent_scroll_digests.clear()

    def reset_task_state(self) -> None:
        self._last_pointer_px = None
        self.reset_loop_state()

    def snapshot_loop_state(self) -> LoopStateSnapshot:
        return (
            self._last_loop_signature,
            self._repeat_action_count,
            tuple(self._recent_scroll_digests),
        )

    def restore_loop_state(self, state: LoopStateSnapshot) -> None:
        self._last_loop_signature, self._repeat_action_count, recent_scrolls = state
        self._recent_scroll_digests = deque(recent_scrolls, maxlen=self._SCROLL_DIGEST_WINDOW)

    def rollback_failed_dispatch(self, action: DesktopAction, snapshot: LoopStateSnapshot) -> None:
        """Undo loop-guard accounting for a failed `type_text` dispatch so a retry is not blocked.

        Clicks, scrolls, and hotkeys are keyed on `frame_digest`, so repeated failures on a static
        screen still converge to `loop_repeat_limit`. `type_text` is keyed independently of
        `frame_digest` (limit 2), so a failed first dispatch must not trip the loop guard on retry.
        """
        if action.kind is ActionKind.TYPE_TEXT:
            self.restore_loop_state(snapshot)

    def check_live_dispatch_invariants(
        self,
        *,
        window_title: str,
        current_pointer_px: tuple[int, int] | None = None,
    ) -> SafetyVerdict:
        """Pure, side-effect-free pre-dispatch check for protected windows and pointer takeover."""
        if self.is_protected_window(window_title):
            return SafetyVerdict(
                allowed=False,
                blocked=True,
                reason=f"Foreground window '{window_title}' is protected",
            )
        if self.detect_human_takeover(current_pointer_px):
            return SafetyVerdict(
                allowed=False,
                blocked=True,
                reason="Human pointer takeover detected; yielding control",
            )
        return SafetyVerdict(allowed=True, reason="ok")

    def _loop_guard_spec(
        self, action: DesktopAction, frame_digest: str
    ) -> tuple[tuple[Any, ...], int, str] | None:
        if (
            action.kind in {ActionKind.CLICK, ActionKind.DOUBLE_CLICK, ActionKind.RIGHT_CLICK}
            and action.target
        ):
            return (
                ("click", action.kind.value, action.target.x, action.target.y, frame_digest),
                self.settings.loop_repeat_limit,
                (
                    f"Loop guard triggered: repeated {action.kind.value} at "
                    f"({action.target.x}, {action.target.y}) on unchanged screen"
                ),
            )
        if action.kind is ActionKind.TYPE_TEXT:
            return (
                ("type_text", action.text, bool(action.replace)),
                min(2, self.settings.loop_repeat_limit),
                "Loop guard triggered: repeated type_text payload",
            )
        if action.kind is ActionKind.SCROLL:
            dir_x = 0 if action.delta_x == 0 else (1 if action.delta_x > 0 else -1)
            dir_y = 0 if action.delta_y == 0 else (1 if action.delta_y > 0 else -1)
            return (
                ("scroll", dir_x, dir_y, frame_digest),
                self.settings.loop_repeat_limit,
                (
                    f"Loop guard triggered: repeated scroll "
                    f"(dx={action.delta_x}, dy={action.delta_y}) on unchanged screen"
                ),
            )
        if action.kind is ActionKind.HOTKEY and action.keys:
            try:
                canonical = parse_canonical_hotkey(action.keys)
                norm_keys = (*sorted(canonical[:-1]), canonical[-1])
            except ProtocolError:
                norm_keys = tuple(k.strip().lower() for k in action.keys)
            return (
                ("hotkey", norm_keys, frame_digest),
                self.settings.loop_repeat_limit,
                (
                    f"Loop guard triggered: repeated hotkey {'+'.join(norm_keys)} "
                    "on unchanged screen"
                ),
            )
        if action.kind is ActionKind.ANNOTATE:
            return (
                ("annotate",),
                self.settings.loop_repeat_limit,
                "Loop guard triggered: repeated annotate without progress",
            )
        return None

    def _check_loop_guard(
        self,
        action: DesktopAction,
        frame_digest: str,
        *,
        screen_changed: bool | None = None,
    ) -> SafetyVerdict | None:
        """Halt repeated clicks/scrolls/hotkeys on unchanged screens and identical type_text."""
        spec = self._loop_guard_spec(action, frame_digest)
        if spec is None:
            self.reset_loop_state()
            return None
        loop_sig, loop_limit, loop_reason = spec
        if action.kind is ActionKind.SCROLL:
            same_dir = (
                self._last_loop_signature is not None
                and self._last_loop_signature[:3] == loop_sig[:3]
            )
            if not same_dir:
                self._recent_scroll_digests.clear()
                same_sig = False
            else:
                digest_revisited = frame_digest in self._recent_scroll_digests
                same_sig = (screen_changed is False) or digest_revisited
            if frame_digest in self._recent_scroll_digests:
                self._recent_scroll_digests.remove(frame_digest)
            self._recent_scroll_digests.append(frame_digest)
        else:
            self._recent_scroll_digests.clear()
            same_sig = loop_sig == self._last_loop_signature
        if same_sig:
            self._last_loop_signature = loop_sig
            self._repeat_action_count += 1
        else:
            self._last_loop_signature = loop_sig
            self._repeat_action_count = 1
        if self._repeat_action_count >= loop_limit:
            return SafetyVerdict(allowed=False, blocked=True, reason=loop_reason)
        return None

    def check_action(
        self,
        action: DesktopAction,
        *,
        window_title: str,
        frame_digest: str,
        current_pointer_px: tuple[int, int] | None = None,
        screen_changed: bool | None = None,
        allow_confirm_prompt: bool = True,
    ) -> SafetyVerdict:
        """Evaluate all local safety invariants before physical dispatch.

        Evaluation order (strictest-first):
          1. Protected foreground window blocklist (password managers, system settings).
          2. Physical pointer displacement check (immediate yield on human takeover).
          3. Read-only Guide mode filter.
          4. Hotkey canonicalization validation & repeated click/scroll/hotkey/type_text loop breaker.
          5. Destructive action confirmation gate (model-annotated `risk='destructive'` plus
             deterministic OS hotkey/shell floor; bypassed only in `autonomous` mode).
        """
        live_verdict = self.check_live_dispatch_invariants(
            window_title=window_title,
            current_pointer_px=current_pointer_px,
        )
        if not live_verdict.allowed:
            return live_verdict

        if self.settings.mode == "guide" and action.kind not in READ_ONLY_ACTIONS:
            return SafetyVerdict(
                allowed=False,
                blocked=True,
                reason=f"Guide mode blocks mutating action '{action.kind.value}'",
            )

        if action.kind is ActionKind.HOTKEY:
            try:
                canonical_keys = parse_canonical_hotkey(action.keys)
            except ProtocolError as exc:
                return SafetyVerdict(
                    allowed=False,
                    blocked=True,
                    reason=f"Invalid hotkey specification: {exc}",
                )
        else:
            canonical_keys = ()

        loop_verdict = self._check_loop_guard(action, frame_digest, screen_changed=screen_changed)
        if loop_verdict is not None:
            return loop_verdict

        risk_reason = self._destructive_reason(action, canonical_keys)
        if risk_reason:
            if self.settings.mode == "autonomous":
                return SafetyVerdict(allowed=True, reason="autonomous")
            if allow_confirm_prompt and self.confirm_callback is not None:
                if bool(self.confirm_callback(action, risk_reason)):
                    return SafetyVerdict(allowed=True, reason="user_confirmed")
                return SafetyVerdict(
                    allowed=False,
                    requires_confirmation=True,
                    reason=f"User denied risky action: {risk_reason}",
                )
            return SafetyVerdict(
                allowed=False,
                requires_confirmation=True,
                reason=f"Confirmation required: {risk_reason}",
            )

        return SafetyVerdict(allowed=True, reason="ok")

    def _destructive_reason(
        self, action: DesktopAction, canonical_keys: tuple[str, ...] = ()
    ) -> str | None:
        """Identify destructive actions via VLM semantic `risk` tags and deterministic OS floors.

        Open-ended visual UI semantics (e.g. clicking 'OK' inside a delete confirmation modal or an
        unlabeled red trash icon) are judged by the multimodal planner via `action.risk ==
        'destructive'` rather than brittle keyword regexes; deterministic OS shortcuts and shell
        footguns remain enforced locally as a defense-in-depth floor.
        """
        if action.kind not in READ_ONLY_ACTIONS and action.risk == "destructive":
            return f"model-flagged destructive {action.kind.value}"
        if action.kind is ActionKind.HOTKEY:
            keys = canonical_keys or parse_canonical_hotkey(action.keys)
            combo = frozenset(keys)
            if combo in RISKY_HOTKEY_COMBOS:
                return f"risky hotkey {'+'.join(keys)}"
        if action.kind is ActionKind.TYPE_TEXT:
            low = action.text.lower()
            for tok in RISKY_TEXT_TOKENS:
                if tok in low:
                    return f"potentially destructive text containing '{tok.strip()}'"
        return None
