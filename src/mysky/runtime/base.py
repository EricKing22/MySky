"""Abstract runtime contract for desktop screen capture and input dispatch."""

from __future__ import annotations

import contextlib
import hashlib
import io
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

from PIL import Image

from ..protocol import (
    DEFAULT_AX_MAX_DEPTH,
    ActionKind,
    DesktopAction,
    ExecutionReceipt,
    FrameRecord,
    NormCoord,
    now_ms,
)

# Module-level thread-local stores eliminate lazy per-instance TLS init races across worker threads.
_PINNED_BOUNDS_TLS = threading.local()
_PINNED_PREP_TLS = threading.local()


class DispatchAborted(RuntimeError):
    """Raised mid-dispatch when a post-step safety, cancel, or takeover check aborts."""

    def __init__(self, kind: Literal["cancelled", "blocked"], reason: str) -> None:
        super().__init__(reason)
        self.kind = kind
        self.reason = reason


_POINTER_TARGET_ACTIONS = frozenset(
    {
        ActionKind.CLICK,
        ActionKind.DOUBLE_CLICK,
        ActionKind.RIGHT_CLICK,
        ActionKind.MOVE,
        ActionKind.SCROLL,
    }
)


def _pointer_coord(action: DesktopAction) -> NormCoord | None:
    if action.kind is ActionKind.DRAG:
        return action.end_target
    if action.kind in _POINTER_TARGET_ACTIONS:
        return action.target
    return None


@dataclass(frozen=True)
class WindowInfo:
    title: str = ""
    app_name: str = ""
    window_id: str = ""
    readable: bool = True
    owner_name: str = ""
    handoff_target_id: str = ""
    bounds: tuple[int, int, int, int] | None = field(default=None, compare=False)
    bundle_id: str = ""


def compute_frame_digest(image: Image.Image) -> str:
    """Compute a fast 64-bit grayscale thumbnail digest before any JPEG encoding."""
    reduced = image.reduce(8) if image.width >= 768 and image.height >= 480 else image
    thumb = reduced.convert("L").resize((96, 60), Image.Resampling.BILINEAR).tobytes()
    return hashlib.sha256(thumb).hexdigest()[:16]


def encode_frame_jpeg(
    image: Image.Image,
    *,
    max_width: int = 1280,
    quality: int = 80,
    digest: str | None = None,
) -> tuple[bytes, str]:
    """Resize if wider than `max_width`, encode JPEG, and return `(bytes, sha256_prefix)`."""
    frame_digest = digest or compute_frame_digest(image)
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    if rgb.width > max_width:
        new_h = max(1, round(rgb.height * (max_width / rgb.width)))
        factor = rgb.width // max_width
        if factor >= 2:
            rgb = rgb.reduce(factor)
        if rgb.size != (max_width, new_h):
            rgb = rgb.resize((max_width, new_h), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    return buf.getvalue(), frame_digest


class DesktopRuntime(ABC):
    """Extension point for integrating a real OS display or custom simulator.

    Implement the five abstract methods below; `capture_frame()` and
    `capture_if_changed()` automatically handle thumbnail hashing and JPEG resizing.
    """

    @abstractmethod
    def screen_size(self) -> tuple[int, int]:
        """Return `(width, height)` of the observed display surface."""
        raise NotImplementedError

    def screen_bounds(self) -> tuple[int, int, int, int]:
        """Return `(origin_x, origin_y, width, height)` for the active display surface."""
        width, height = self.screen_size()
        return (0, 0, width, height)

    def _get_pinned_bounds(self) -> tuple[int, int, int, int] | None:
        mapping: dict[int, tuple[int, int, int, int]] | None = getattr(
            _PINNED_BOUNDS_TLS, "by_runtime", None
        )
        return mapping.get(id(self)) if mapping is not None else None

    def _effective_screen_bounds(self) -> tuple[int, int, int, int]:
        """Return thread-pinned display bounds when active, else query `screen_bounds()`."""
        pinned = self._get_pinned_bounds()
        return pinned if pinned is not None else self.screen_bounds()

    @contextlib.contextmanager
    def pin_screen_bounds(self, bounds: tuple[int, int, int, int] | None) -> Iterator[None]:
        """Pin pre-resolved display bounds on the current thread for baseline + dispatch reuse."""
        if bounds is None:
            yield
            return
        mapping: dict[int, tuple[int, int, int, int]] | None = getattr(
            _PINNED_BOUNDS_TLS, "by_runtime", None
        )
        if mapping is None:
            mapping = {}
            _PINNED_BOUNDS_TLS.by_runtime = mapping
        key = id(self)
        had_prev = key in mapping
        prev = mapping.get(key)
        mapping[key] = bounds
        try:
            yield
        finally:
            if had_prev and prev is not None:
                mapping[key] = prev
            else:
                mapping.pop(key, None)

    def resolve_action_bounds(self, action: DesktopAction) -> tuple[int, int, int, int] | None:
        """Query `screen_bounds()` once if `action` uses screen coordinates, else return None."""
        needs_bounds = _pointer_coord(action) is not None or action.kind in {
            ActionKind.DRAG,
            ActionKind.SCROLL,
        }
        if not needs_bounds:
            return None
        ox, oy, width, height = self.screen_bounds()
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid display bounds ({ox}, {oy}, {width}, {height})")
        return (ox, oy, width, height)

    def prepare_action(self, action: DesktopAction) -> dict[str, Any] | None:
        """Perform non-input preparation (e.g. scroll anchor or app lookup) BEFORE the final live
        safety & cancellation check so no blocking subprocess runs between verification
        and the first OS input event.
        """
        _ = action
        return None

    def requires_stable_window_id(self) -> bool:
        """Return True when mutating actions require a verifiable OS-level window identifier."""
        return False

    def _get_pinned_prep(self) -> dict[str, Any] | None:
        mapping: dict[int, dict[str, Any]] | None = getattr(_PINNED_PREP_TLS, "by_runtime", None)
        return mapping.get(id(self)) if mapping is not None else None

    def _is_dispatch_cancelled(self) -> bool:
        prep = self._get_pinned_prep()
        check = prep.get("_is_cancelled") if prep is not None else None
        return bool(check()) if callable(check) else False

    def _recheck_before_input(self, expected_pointer: tuple[int, int] | None = None) -> None:
        """Re-run controller cancel/focus/takeover check before a subsequent OS input phase."""
        prep = self._get_pinned_prep()
        recheck = prep.get("_recheck") if prep is not None else None
        if callable(recheck):
            recheck(expected_pointer)

    @contextlib.contextmanager
    def pin_action_prep(self, prep: dict[str, Any] | None) -> Iterator[None]:
        """Pin pre-dispatch preparation results on the current thread across `dispatch()`."""
        if prep is None:
            yield
            return
        mapping: dict[int, dict[str, Any]] | None = getattr(_PINNED_PREP_TLS, "by_runtime", None)
        if mapping is None:
            mapping = {}
            _PINNED_PREP_TLS.by_runtime = mapping
        key = id(self)
        had_prev = key in mapping
        prev = mapping.get(key)
        mapping[key] = prep
        try:
            yield
        finally:
            if had_prev and prev is not None:
                mapping[key] = prev
            else:
                mapping.pop(key, None)

    def _pinned_scroll_target(self) -> tuple[int, int] | None:
        """Return validated `(x, y)` fallback scroll target from pinned prep, if any."""
        prep = self._get_pinned_prep()
        scroll_pt = prep.get("scroll_target_px") if prep is not None else None
        if (
            isinstance(scroll_pt, tuple)
            and len(scroll_pt) == 2
            and isinstance(scroll_pt[0], int)
            and not isinstance(scroll_pt[0], bool)
            and isinstance(scroll_pt[1], int)
            and not isinstance(scroll_pt[1], bool)
        ):
            return scroll_pt
        return None

    def expected_pointer_after(self, action: DesktopAction) -> tuple[int, int] | None:
        """Return the deterministic device pixel `(x, y)` where `action` leaves the pointer, or None."""
        coord = _pointer_coord(action)
        if coord is None:
            return self._pinned_scroll_target() if action.kind is ActionKind.SCROLL else None
        ox, oy, width, height = self._effective_screen_bounds()
        rx, ry = coord.to_device_px(width, height)
        return (ox + rx, oy + ry)

    @abstractmethod
    def capture_image(self) -> Image.Image:
        """Capture the current RGB screenshot."""
        raise NotImplementedError

    @abstractmethod
    def foreground_window(self) -> WindowInfo:
        """Inspect the active foreground window title/app for safety gating."""
        raise NotImplementedError

    @abstractmethod
    def pointer_position(self) -> tuple[int, int] | None:
        """Return current cursor `(x, y)` in display coordinates, or `None` if unavailable."""
        raise NotImplementedError

    @abstractmethod
    def dispatch(self, action: DesktopAction, action_id: str) -> ExecutionReceipt:
        """Execute one safety-approved `DesktopAction` and return an `ExecutionReceipt`."""
        raise NotImplementedError

    @staticmethod
    def _is_frame_protected(
        frame: FrameRecord,
        *,
        is_protected_title: Callable[[str], bool] | None = None,
        is_protected_bundle_id: Callable[[str], bool] | None = None,
        extra_titles: tuple[str, ...] = (),
    ) -> bool:
        if is_protected_bundle_id is not None and any(
            bool(bid and is_protected_bundle_id(bid))
            for bid in (frame.pre_window_bundle_id, frame.window_bundle_id)
        ):
            return True
        if is_protected_title is not None:
            for cand in (
                frame.pre_window_app,
                frame.pre_window_owner,
                frame.pre_window_title,
                frame.window_app,
                frame.window_owner,
                frame.window_title,
                *extra_titles,
            ):
                if cand and is_protected_title(cand):
                    return True
        return False

    def capture_ax_tree(
        self,
        frame: FrameRecord,
        *,
        max_nodes: int = 120,
        max_depth: int = DEFAULT_AX_MAX_DEPTH,
        timeout_ms: int = 80,
        max_chars: int = 3200,
        is_protected_title: Callable[[str], bool] | None = None,
        is_protected_bundle_id: Callable[[str], bool] | None = None,
    ) -> str:
        """Extract a compact normalized `[0, 1000]` UI accessibility tree for a verified frame."""
        _ = (
            frame,
            max_nodes,
            max_depth,
            timeout_ms,
            max_chars,
            is_protected_title,
            is_protected_bundle_id,
        )
        return ""

    def capture_frame(
        self,
        frame_seq: int,
        *,
        max_width: int = 1280,
        quality: int = 80,
    ) -> FrameRecord:
        win_before = self.foreground_window()
        img = self.capture_image()
        win_after = self.foreground_window()
        jpeg_bytes, digest = encode_frame_jpeg(img, max_width=max_width, quality=quality)
        return FrameRecord(
            frame_seq=frame_seq,
            captured_ms=now_ms(),
            width=img.width,
            height=img.height,
            jpeg_bytes=jpeg_bytes,
            digest=digest,
            window_title=win_after.title,
            window_app=win_after.app_name,
            window_owner=win_after.owner_name,
            window_id=win_after.window_id,
            window_readable=bool(win_before.readable and win_after.readable),
            window_stable=bool(win_before == win_after),
            pre_window_title=win_before.title,
            pre_window_app=win_before.app_name,
            pre_window_owner=win_before.owner_name,
            pre_window_id=win_before.window_id,
            pre_handoff_target_id=win_before.handoff_target_id,
            handoff_target_id=win_after.handoff_target_id,
            pre_window_bundle_id=win_before.bundle_id,
            window_bundle_id=win_after.bundle_id,
        )

    def capture_if_changed(
        self,
        frame_seq: int,
        *,
        last_digest: str,
        force: bool = False,
        max_width: int = 1280,
        quality: int = 80,
        pre_capture_allow: Callable[[WindowInfo], bool] | None = None,
    ) -> FrameRecord | None:
        """Capture and hash first; skip pixel grab if disallowed or JPEG if screen is unchanged."""
        win_before = self.foreground_window()
        if pre_capture_allow is not None and not pre_capture_allow(win_before):
            return None
        img = self.capture_image()
        digest = compute_frame_digest(img)
        if not force and digest == last_digest:
            return None
        win_after = self.foreground_window()
        jpeg_bytes, _ = encode_frame_jpeg(img, max_width=max_width, quality=quality, digest=digest)
        return FrameRecord(
            frame_seq=frame_seq,
            captured_ms=now_ms(),
            width=img.width,
            height=img.height,
            jpeg_bytes=jpeg_bytes,
            digest=digest,
            window_title=win_after.title,
            window_app=win_after.app_name,
            window_owner=win_after.owner_name,
            window_id=win_after.window_id,
            window_readable=bool(win_before.readable and win_after.readable),
            window_stable=bool(win_before == win_after),
            pre_window_title=win_before.title,
            pre_window_app=win_before.app_name,
            pre_window_owner=win_before.owner_name,
            pre_window_id=win_before.window_id,
            pre_handoff_target_id=win_before.handoff_target_id,
            handoff_target_id=win_after.handoff_target_id,
            pre_window_bundle_id=win_before.bundle_id,
            window_bundle_id=win_after.bundle_id,
        )
