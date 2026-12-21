"""Zero-dependency macOS `AXUIElement` accessibility tree extraction for MySky.

Uses macOS native `ApplicationServices` and `CoreFoundation` frameworks via `ctypes`
(zero extra third-party packages) to extract a compact, normalized `[0, 1000]` UI
element tree for the verified foreground application window.

Security and stability invariants:
- Strictly read-only: never mutates target application accessibility attributes.
- Strict window binding: verifies `CGWindowID` (via optional `_AXUIElementGetWindow`) and
  `expected_window_title` before emitting any nodes (exact match when `CGWindowID` is absent;
  verified `CGWindowID` also permits browser/app title suffixes and primary transient-overlay
  segments); fails closed (`""`) on mismatch or title-query IPC errors so another window of
  the same PID is never leaked.
- Strict coordinate alignment: normalizes global Quartz logical-point rectangles
  (`AXFrame` or `AXPosition` + `AXSize`) against the active monitor's `CGDisplayBounds`,
  clipping off-screen and zero-area elements.
- Zero credential leakage:
  - Never reads `AXValue`, `AXTitle`, `AXDescription`, `AXPlaceholderValue`, or children of
    any `AXSecureTextField` (by role or subrole), or any editable text input whose `AXSubrole`
    query fails (fail-closed -> `secure_field`).
  - Editable text inputs (`AXTextField`/`AXTextArea`/`AXComboBox`/`AXSearchField`) never read
    `AXValue`, never fetch or recurse into child nodes, and never hoist child static text.
  - Window/overlay containers (`AXWindow`/`AXSheet`/`AXDialog`/`AXPopover`) independently check
    both `AXTitle` and `AXDescription` (without short-circuiting) and abort the entire tree on
    protected match or attribute-query IPC error.
- Per-handle Mach IPC timeout & traversal budgets: applies `AXUIElementSetMessagingTimeout` to
  every `AXUIElementRef` handle (app, windows, focused element, and every child), and caps wall
  time (`timeout_ms`), depth (`max_depth`), nodes (`max_nodes`), visited count, and output chars.
"""

from __future__ import annotations

import ctypes
import math
import re
import sys
import threading
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..protocol import COORD_MAX, COORD_MIN, DEFAULT_AX_MAX_DEPTH, truncate_ax_tree

_K_CF_STRING_ENCODING_UTF8 = 0x08000100
_K_CF_NUMBER_SINT64_TYPE = 4

_K_AX_ERROR_SUCCESS = 0
_K_AX_ERROR_FAILURE = -25200
_K_AX_ERROR_ATTR_UNSUPPORTED = -25205
_K_AX_ERROR_NOT_IMPLEMENTED = -25208
_K_AX_ERROR_NO_VALUE = -25212
_K_AX_ERROR_PARAM_ATTR_UNSUPPORTED = -25213
_MISSING_AX_ERRORS: frozenset[int] = frozenset(
    {
        _K_AX_ERROR_ATTR_UNSUPPORTED,
        _K_AX_ERROR_NOT_IMPLEMENTED,
        _K_AX_ERROR_NO_VALUE,
        _K_AX_ERROR_PARAM_ATTR_UNSUPPORTED,
    }
)

_K_AX_VALUE_CGPOINT = 1
_K_AX_VALUE_CGSIZE = 2
_K_AX_VALUE_CGRECT = 3

_MAX_LABEL_CHARS = 64
_MAX_CHILDREN_PER_NODE = 48
_MAX_CANDIDATE_WINDOWS = 16
_MAX_VISUAL_INDENT = 3
_MAX_CFSTRING_FAST_UNITS = 2048
_MAX_CFSTRING_SLICE_UNITS = 256
_MIN_VISIBLE_EXTENT_PX = 4.0

_MACOS_WINDOW_ID_RE = re.compile(
    r"^(?:(?:cgwin|macos):([1-9]\d*):([1-9]\d*)|cgdesktop:([1-9]\d*))$"
)
_WHITESPACE_RE = re.compile(r"\s+")
_ASCII_ALNUM_RE = re.compile(r"[0-9a-z]")
_THOUSANDS_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_TITLE_APP_SEPARATORS: tuple[str, ...] = (" - ", " \u2014 ", " \u2013 ")

# Roles whose text/value/children must NEVER be read under any circumstance.
_SECURE_ROLES: frozenset[str] = frozenset({"AXSecureTextField"})
_SECURE_SUBROLES: frozenset[str] = frozenset({"AXSecureTextField"})

# Editable text inputs: never read AXValue, never fetch/recurse children, never hoist child text.
_TEXT_INPUT_ROLES: frozenset[str] = frozenset(
    {"AXTextField", "AXTextArea", "AXComboBox", "AXSearchField"}
)

# Window/overlay container roles and subroles independently checked on BOTH title and description.
_WINDOW_CONTAINER_ROLES: frozenset[str] = frozenset(
    {"AXWindow", "AXSheet", "AXDialog", "AXPopover"}
)
_WINDOW_CONTAINER_SUBROLES: frozenset[str] = frozenset(
    {"AXDialog", "AXSystemDialog", "AXSheet", "AXPopover", "AXFloatingWindow"}
)

# Container roles that prefer `AXVisibleChildren` before falling back to `AXChildren`.
_SCROLLABLE_CONTAINER_ROLES: frozenset[str] = frozenset(
    {"AXScrollArea", "AXTable", "AXOutline", "AXList", "AXBrowser", "AXWebArea"}
)

# Landmark roles that contribute a single indentation level for child readability.
_LANDMARK_ROLES: frozenset[str] = frozenset(
    {
        "AXToolbar",
        "AXTabGroup",
        "AXSheet",
        "AXDialog",
        "AXPopover",
        "AXMenu",
        "AXList",
        "AXOutline",
        "AXTable",
        "AXWebArea",
    }
)

_INTERACTIVE_ROLE_MAP: dict[str, str] = {
    "AXButton": "button",
    "AXLink": "link",
    "AXTextField": "text_field",
    "AXSearchField": "search_field",
    "AXTextArea": "text_area",
    "AXComboBox": "combo_box",
    "AXPopUpButton": "popup_button",
    "AXMenuButton": "menu_button",
    "AXMenuItem": "menu_item",
    "AXMenuBarItem": "menu_bar_item",
    "AXCheckBox": "checkbox",
    "AXRadioButton": "radio",
    "AXTab": "tab",
    "AXSlider": "slider",
    "AXIncrementor": "stepper",
    "AXDisclosureTriangle": "disclosure",
    "AXSegmentedControl": "segmented",
    "AXColorWell": "color_well",
}

_CHECKABLE_ROLES: frozenset[str] = frozenset({"AXCheckBox", "AXRadioButton"})

_SEMANTIC_TEXT_ROLE_MAP: dict[str, str] = {
    "AXStaticText": "text",
    "AXHeading": "heading",
    "AXImage": "image",
}

# Controls whose emitted non-empty label already summarizes descendant decorative text/images.
_LABELED_CONTROL_ROLES: frozenset[str] = frozenset({"AXLink", "AXButton"})
_REDUNDANT_DECORATIVE_ROLES: frozenset[str] = frozenset({"AXStaticText", "AXImage"})


class _ProtectedWindowAbort(Exception):
    """Internal signal to abort AX extraction immediately on protected or unreadable containers."""


class _CGPoint(ctypes.Structure):
    _fields_ = (("x", ctypes.c_double), ("y", ctypes.c_double))


class _CGSize(ctypes.Structure):
    _fields_ = (("width", ctypes.c_double), ("height", ctypes.c_double))


class _CGRect(ctypes.Structure):
    _fields_ = (("origin", _CGPoint), ("size", _CGSize))


class _CFRange(ctypes.Structure):
    _fields_ = (("location", ctypes.c_ssize_t), ("length", ctypes.c_ssize_t))


@dataclass(frozen=True)
class AttrResult:
    """Status-aware AX string attribute result distinguishing missing from IPC/API errors."""

    value: str = ""
    ok: bool = True
    missing: bool = False
    error_code: int = field(default=0, compare=False)

    @property
    def failed(self) -> bool:
        return not self.ok and not self.missing


@dataclass(frozen=True)
class NormalizedBox:
    """Normalized `[0, 1000]` center and bounding box aligned with `NormCoord`."""

    cx: int
    cy: int
    x1: int
    y1: int
    x2: int
    y2: int


class AXNodeProvider(Protocol):
    """Minimal read-only accessibility provider contract (implemented natively via `ctypes`)."""

    def is_trusted(self) -> bool: ...

    def supports_window_id(self) -> bool: ...

    def window_id(self, node: Any) -> int | None: ...

    def app_element(self, pid: int, *, ipc_timeout_s: float) -> Any | None: ...

    def focused_element(self, app_node: Any) -> Any | None: ...

    def focused_window(self, app_node: Any) -> Any | None: ...

    def main_window(self, app_node: Any) -> Any | None: ...

    def windows(self, app_node: Any, *, limit: int = _MAX_CANDIDATE_WINDOWS) -> list[Any]: ...

    def role(self, node: Any) -> str: ...

    def subrole_status(self, node: Any) -> AttrResult: ...

    def title_status(self, node: Any) -> AttrResult: ...

    def description_status(self, node: Any) -> AttrResult: ...

    def placeholder_status(self, node: Any) -> AttrResult: ...

    def placeholder(self, node: Any) -> str: ...

    def static_value_text(self, node: Any) -> str: ...

    def checked_state(self, node: Any) -> bool | None: ...

    def is_enabled(self, node: Any) -> bool | None: ...

    def is_focused(self, node: Any) -> bool: ...

    def is_selected(self, node: Any) -> bool: ...

    def frame(self, node: Any) -> tuple[float, float, float, float] | None: ...

    def children(
        self, node: Any, *, prefer_visible: bool = False, limit: int = _MAX_CHILDREN_PER_NODE
    ) -> list[Any]: ...

    def is_same(self, a: Any, b: Any) -> bool: ...

    def release(self, node: Any) -> None: ...


def parse_macos_window_identity(window_id: str) -> tuple[int, int | None] | None:
    """Extract `(pid, cg_window_id_or_none)` from a MySky macOS `window_id`."""
    match = _MACOS_WINDOW_ID_RE.fullmatch((window_id or "").strip())
    if not match:
        return None
    if match.group(1) is not None and match.group(2) is not None:
        return (int(match.group(1)), int(match.group(2)))
    if match.group(3) is not None:
        return (int(match.group(3)), None)
    return None


def parse_macos_window_pid(window_id: str) -> int | None:
    """Extract positive OS PID from a MySky macOS `window_id` (`cgwin:`/`macos:`/`cgdesktop:`)."""
    ident = parse_macos_window_identity(window_id)
    return ident[0] if ident is not None else None


def normalize_ax_rect(
    rect: tuple[float, float, float, float],
    screen_bounds: tuple[int, int, int, int],
) -> NormalizedBox | None:
    """Clip a logical-point `(x, y, w, h)` rect to `screen_bounds` and normalize to `[0, 1000]`."""
    ex, ey, ew, eh = rect
    ox, oy, sw, sh = screen_bounds
    if sw <= 0 or sh <= 0:
        return None
    if not all(math.isfinite(v) for v in (ex, ey, ew, eh)):
        return None
    if ew <= 0.0 or eh <= 0.0:
        return None

    x1 = max(ex, float(ox))
    y1 = max(ey, float(oy))
    x2 = min(ex + ew, float(ox + sw))
    y2 = min(ey + eh, float(oy + sh))
    if (x2 - x1) < _MIN_VISIBLE_EXTENT_PX or (y2 - y1) < _MIN_VISIBLE_EXTENT_PX:
        return None

    def _norm(val: float, origin: int, extent: int) -> int:
        scaled = round((val - float(origin)) * COORD_MAX / float(extent))
        return max(COORD_MIN, min(COORD_MAX, int(scaled)))

    nx1 = _norm(x1, ox, sw)
    ny1 = _norm(y1, oy, sh)
    nx2 = _norm(x2, ox, sw)
    ny2 = _norm(y2, oy, sh)
    if nx2 <= nx1 or ny2 <= ny1:
        return None
    cx = _norm((x1 + x2) * 0.5, ox, sw)
    cy = _norm((y1 + y2) * 0.5, oy, sh)
    return NormalizedBox(cx=cx, cy=cy, x1=nx1, y1=ny1, x2=nx2, y2=ny2)


def _rect_intersects_screen(
    rect: tuple[float, float, float, float],
    screen_bounds: tuple[int, int, int, int],
) -> bool:
    ex, ey, ew, eh = rect
    ox, oy, sw, sh = screen_bounds
    if not all(math.isfinite(v) for v in (ex, ey, ew, eh)):
        return True
    # Containers with 0x0 bounds (common in WebKit/Electron AXGroup wrappers) still hold visible kids.
    if ew <= 0.0 or eh <= 0.0:
        return True
    return (
        (ex + ew) > float(ox)
        and ex < float(ox + sw)
        and (ey + eh) > float(oy)
        and ey < float(oy + sh)
    )


def clean_ax_label(raw: str, *, max_len: int = _MAX_LABEL_CHARS) -> str:
    """Collapse control chars/whitespace into a single compact quoted-safe label."""
    if not raw:
        return ""
    cleaned = "".join(" " if ord(ch) < 32 or ord(ch) == 127 else ch for ch in raw)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if not cleaned:
        return ""
    if len(cleaned) > max_len:
        cleaned = cleaned[: max(1, max_len - 3)].rstrip() + "..."
    return cleaned.replace("\\", "\\\\").replace('"', '\\"')


def format_ax_line(
    index: int,
    role: str,
    box: NormalizedBox,
    *,
    label: str = "",
    flags: tuple[str, ...] = (),
    indent_level: int = 0,
) -> str:
    """Format one compact accessibility element line (e.g. `[e1] button "Search" @(412,88) ...`)."""
    indent = "  " * max(0, min(_MAX_VISUAL_INDENT, indent_level))
    quoted = f' "{label}"' if label else ""
    flag_suffix = f" {' '.join(flags)}" if flags else ""
    return (
        f"{indent}[e{index}] {role}{quoted} "
        f"@({box.cx},{box.cy}) [{box.x1},{box.y1},{box.x2},{box.y2}]{flag_suffix}"
    )


def _resolve_compact_role(ax_role: str, ax_subrole: str) -> tuple[str | None, bool]:
    """Return `(compact_role, is_interactive)` for an AX role/subrole, or `(None, False)`."""
    if ax_role in _SECURE_ROLES or ax_subrole in _SECURE_SUBROLES:
        return ("secure_field", True)
    if ax_role == "AXTextField" and ax_subrole == "AXSearchField":
        return ("search_field", True)
    if ax_role == "AXCheckBox" and ax_subrole in {"AXSwitch", "AXToggle"}:
        return ("switch", True)
    if ax_role == "AXRadioButton" and ax_subrole == "AXTabButton":
        return ("tab", True)
    if ax_role in _INTERACTIVE_ROLE_MAP:
        return (_INTERACTIVE_ROLE_MAP[ax_role], True)
    if ax_role in _SEMANTIC_TEXT_ROLE_MAP:
        return (_SEMANTIC_TEXT_ROLE_MAP[ax_role], False)
    return (None, False)


def _box_contains_center(outer: NormalizedBox, inner: NormalizedBox) -> bool:
    return outer.x1 <= inner.cx <= outer.x2 and outer.y1 <= inner.cy <= outer.y2


def _normalize_dedup_key(text: str) -> str:
    """Normalize a label for dedup comparison only (NFKC + casefold, drop thousands commas)."""
    return _THOUSANDS_COMMA_RE.sub("", unicodedata.normalize("NFKC", text).casefold())


def _is_redundant_decorative_label(child_cf: str, parent_cf: str) -> bool:
    """Return True when a child text/image label is already represented by its parent control label."""
    child_key = _normalize_dedup_key(child_cf)
    parent_key = _normalize_dedup_key(parent_cf)
    if not child_key or not parent_key:
        return False
    if child_key == parent_key or child_key in parent_key.split():
        return True
    if len(child_key) < 2 or child_key not in parent_key:
        return False
    if _ASCII_ALNUM_RE.search(child_key):
        return (
            re.search(
                rf"(?<![0-9a-z])(?<!\d[.,]){re.escape(child_key)}(?![0-9a-z])(?![.,]\d)",
                parent_key,
            )
            is not None
        )
    return True


def _title_matches_expected(
    ax_title: str,
    expected_title: str,
    *,
    allow_app_suffix: bool = False,
) -> bool:
    """Match an AX window title against `expected_title`.

    Requires strict exact equality unless `allow_app_suffix=True` (only after `CGWindowID`
    is verified), in which case browser/app suffixes (`" - "`, `" \u2014 "`, `" \u2013 "`) and the
    primary segment of `desktop.py`'s same-PID transient-overlay join (`"Main | Overlay"`)
    are also accepted.
    """
    actual = ax_title.strip()
    expected = expected_title.strip()
    if not expected or not actual:
        return False
    if actual == expected:
        return True
    if not allow_app_suffix:
        return False
    if any(actual.startswith(f"{expected}{sep}") for sep in _TITLE_APP_SEPARATORS):
        return True
    if " | " in expected:
        primary = expected.split(" | ", 1)[0].strip()
        if primary and (
            actual == primary
            or any(actual.startswith(f"{primary}{sep}") for sep in _TITLE_APP_SEPARATORS)
        ):
            return True
    return False


class _AXTreeCollector:
    """Stateful single-pass accessibility tree collector enforcing safety, binding, and budgets."""

    def __init__(
        self,
        provider: AXNodeProvider,
        *,
        pid: int,
        screen_bounds: tuple[int, int, int, int],
        expected_window_id: int | None = None,
        expected_window_title: str = "",
        max_nodes: int = 120,
        max_depth: int = DEFAULT_AX_MAX_DEPTH,
        timeout_ms: int = 80,
        max_chars: int = 3200,
        is_protected_title: Callable[[str], bool] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._provider = provider
        self._pid = pid
        self._screen_bounds = screen_bounds
        self._expected_window_id = expected_window_id
        self._expected_window_title = (expected_window_title or "").strip()
        self._max_nodes = max_nodes
        self._max_depth = max_depth
        self._timeout_ms = timeout_ms
        self._max_chars = max_chars
        self._is_protected_title = is_protected_title
        self._clock = clock
        self._deadline = clock() + (max(1, timeout_ms) / 1000.0)
        self._focused_node: Any | None = None
        self._lines: list[str] = []
        self._emitted_chars = 0
        self._visited = 0
        self._suppressed_visits = 0
        self._max_visited = max(max_nodes * 6, 400)
        self._truncated = False
        self._visit_or_time_truncated = False

    def _is_timed_out(self) -> bool:
        return self._clock() >= self._deadline

    def _budget_exhausted(self) -> bool:
        return (
            len(self._lines) >= self._max_nodes
            or self._visited >= self._max_visited
            or self._emitted_chars >= self._max_chars
            or self._is_timed_out()
        )

    def _mark_truncated(self, *, suppress_active: bool = False) -> None:
        if self._visited >= self._max_visited or self._is_timed_out():
            self._visit_or_time_truncated = True
        if suppress_active:
            raise _ProtectedWindowAbort()
        self._truncated = True

    def _is_protected(self, text: str) -> bool:
        return bool(
            text and self._is_protected_title is not None and self._is_protected_title(text)
        )

    def _check_container_dual_fields(self, node: Any) -> tuple[AttrResult, AttrResult]:
        """Independently query BOTH `AXTitle` and `AXDescription` (no short-circuiting)."""
        title_res = self._provider.title_status(node)
        desc_res = self._provider.description_status(node)
        if title_res.failed or desc_res.failed:
            raise _ProtectedWindowAbort()
        if self._is_protected(title_res.value) or self._is_protected(desc_res.value):
            raise _ProtectedWindowAbort()
        return title_res, desc_res

    def _window_matches_expected(self, win: Any, title_res: AttrResult) -> bool:
        wid_matched = False
        if self._expected_window_id is not None:
            if not self._provider.supports_window_id():
                return False
            actual_wid = self._provider.window_id(win)
            if self._is_timed_out() or actual_wid != self._expected_window_id:
                return False
            wid_matched = True
        if not self._expected_window_title:
            return True
        return title_res.ok and _title_matches_expected(
            title_res.value,
            self._expected_window_title,
            allow_app_suffix=wid_matched,
        )

    def _select_root_window(self, app_node: Any) -> Any | None:
        """Select the exact window matching `expected_window_id` / `expected_window_title`, or fail closed."""
        if self._expected_window_id is not None and not self._provider.supports_window_id():
            return None
        self._check_container_dual_fields(app_node)
        if self._is_timed_out():
            return None

        owned: list[Any] = []
        selected_idx: int | None = None
        try:
            focused = self._provider.focused_window(app_node)
            if focused is not None:
                focused_idx = len(owned)
                owned.append(focused)
                if self._is_timed_out():
                    return None
                # Focused window must never be protected or unreadable (even while searching AXWindows).
                f_title, _ = self._check_container_dual_fields(focused)
                if self._is_timed_out():
                    return None
                if self._window_matches_expected(focused, f_title):
                    selected_idx = focused_idx
                    return focused

            candidates: list[tuple[int, Any]] = []
            main_win = self._provider.main_window(app_node)
            if main_win is not None:
                main_idx = len(owned)
                owned.append(main_win)
                if not any(self._provider.is_same(main_win, prev) for prev in owned[:-1]):
                    candidates.append((main_idx, main_win))

            for win in self._provider.windows(app_node, limit=_MAX_CANDIDATE_WINDOWS):
                win_idx = len(owned)
                owned.append(win)
                if not any(self._provider.is_same(win, prev) for prev in owned[:-1]):
                    candidates.append((win_idx, win))

            for cand_idx, cand in candidates:
                if self._is_timed_out():
                    return None
                c_title = self._provider.title_status(cand)
                c_desc = self._provider.description_status(cand)
                if self._is_timed_out():
                    return None
                if c_title.failed or c_desc.failed:
                    if self._expected_window_id is None and not self._expected_window_title:
                        raise _ProtectedWindowAbort()
                    continue
                if self._is_protected(c_title.value) or self._is_protected(c_desc.value):
                    continue
                if self._window_matches_expected(cand, c_title):
                    selected_idx = cand_idx
                    return cand
            return None
        finally:
            for idx, handle in enumerate(owned):
                if idx != selected_idx:
                    self._provider.release(handle)

    def _collect_flags(self, node: Any, *, ax_role: str, is_secure: bool) -> tuple[str, ...]:
        flags: list[str] = []
        if (
            self._focused_node is not None and self._provider.is_same(node, self._focused_node)
        ) or (self._provider.is_focused(node)):
            flags.append("focused")
        if not is_secure and self._provider.is_selected(node):
            flags.append("selected")
        if (
            not is_secure
            and ax_role in _CHECKABLE_ROLES
            and self._provider.checked_state(node) is True
        ):
            flags.append("checked")
        if self._provider.is_enabled(node) is False:
            flags.append("disabled")
        return tuple(flags)

    def _emit_line(self, line: str) -> bool:
        if self._is_timed_out():
            self._mark_truncated()
            return False
        extra = len(line) + (1 if self._lines else 0)
        if self._emitted_chars + extra > self._max_chars:
            self._truncated = True
            return False
        self._lines.append(line)
        self._emitted_chars += extra
        return True

    def _emit_secure_field(
        self, node: Any, *, ax_role: str, box: NormalizedBox | None, indent_level: int
    ) -> None:
        if box is None:
            return
        if self._is_timed_out():
            self._mark_truncated()
            return
        flags = self._collect_flags(node, ax_role=ax_role, is_secure=True)
        if self._is_timed_out():
            self._mark_truncated()
            return
        line = format_ax_line(
            len(self._lines) + 1,
            "secure_field",
            box,
            label="",
            flags=flags,
            indent_level=indent_level,
        )
        self._emit_line(line)

    def _placeholder_status(self, node: Any) -> AttrResult:
        """Query `AXPlaceholderValue` with status; fall back cleanly for legacy stubs without `placeholder_status`."""
        status_fn = getattr(self._provider, "placeholder_status", None)
        if callable(status_fn):
            res = status_fn(node)
            if isinstance(res, AttrResult):
                return res
        raw = self._provider.placeholder(node)
        return AttrResult(value=raw, ok=bool(raw), missing=not bool(raw))

    def _handle_text_input(
        self,
        node: Any,
        *,
        ax_role: str,
        compact_role: str,
        box: NormalizedBox | None,
        indent_level: int,
    ) -> None:
        """Emit an editable text input using metadata only — zero AXValue, zero child traversal."""
        title_res = self._provider.title_status(node)
        if self._is_timed_out():
            self._mark_truncated()
            return
        desc_res = self._provider.description_status(node)
        if self._is_timed_out():
            self._mark_truncated()
            return
        ph_res = self._placeholder_status(node)
        if self._is_timed_out():
            self._mark_truncated()
            return
        desc_failed = desc_res.failed and not (
            ax_role == "AXTextArea" and desc_res.error_code == _K_AX_ERROR_FAILURE
        )
        if (
            title_res.failed
            or desc_failed
            or ph_res.failed
            or any(
                self._is_protected(cand) for cand in (title_res.value, desc_res.value, ph_res.value)
            )
        ):
            self._emit_secure_field(node, ax_role=ax_role, box=box, indent_level=indent_level)
            return
        if box is None:
            return
        label = clean_ax_label(title_res.value or desc_res.value or ph_res.value)
        flags = self._collect_flags(node, ax_role=ax_role, is_secure=False)
        if self._is_timed_out():
            self._mark_truncated()
            return
        line = format_ax_line(
            len(self._lines) + 1,
            compact_role,
            box,
            label=label,
            flags=flags,
            indent_level=indent_level,
        )
        self._emit_line(line)

    def _hoist_child_static_text(self, child_nodes: list[Any], parent_box: NormalizedBox) -> str:
        """For unlabeled buttons/links, borrow an immediate on-screen `AXStaticText` child label."""
        for child in child_nodes[:4]:
            if self._is_timed_out():
                self._mark_truncated()
                return ""
            c_role = self._provider.role(child)
            if c_role in _SECURE_ROLES or c_role in _TEXT_INPUT_ROLES:
                return ""
            c_sub = self._provider.subrole_status(child)
            if c_sub.failed or c_sub.value in _SECURE_SUBROLES:
                return ""
            if c_role != "AXStaticText":
                continue
            c_rect = self._provider.frame(child)
            if c_rect is None:
                continue
            c_box = normalize_ax_rect(c_rect, self._screen_bounds)
            if c_box is None or not _box_contains_center(parent_box, c_box):
                continue
            raw_txt = (
                self._provider.static_value_text(child)
                or self._provider.title_status(child).value
                or self._provider.description_status(child).value
            )
            cleaned = clean_ax_label(raw_txt)
            if cleaned:
                return cleaned
        return ""

    def _read_non_input_label(self, node: Any, *, ax_role: str) -> str:
        if ax_role == "AXStaticText":
            raw_txt = (
                self._provider.static_value_text(node)
                or self._provider.title_status(node).value
                or self._provider.description_status(node).value
            )
            return clean_ax_label(raw_txt)
        return clean_ax_label(
            self._provider.title_status(node).value
            or self._provider.description_status(node).value
            or self._placeholder_status(node).value
        )

    def _visit(
        self,
        node: Any,
        *,
        depth: int,
        indent_level: int,
        parent_label_cf: str = "",
        parent_box: NormalizedBox | None = None,
        inside_labeled_control: bool = False,
        suppress_emit: bool = False,
    ) -> None:
        if depth > self._max_depth or self._budget_exhausted():
            if depth <= self._max_depth and self._budget_exhausted():
                self._mark_truncated(suppress_active=suppress_emit)
            return
        self._visited += 1
        if suppress_emit:
            self._suppressed_visits += 1

        ax_role = self._provider.role(node)
        if self._is_timed_out():
            self._mark_truncated(suppress_active=suppress_emit)
            return
        if not ax_role:
            if depth == 0:
                raise _ProtectedWindowAbort()
            return

        subrole_res = self._provider.subrole_status(node)
        if self._is_timed_out():
            self._mark_truncated(suppress_active=suppress_emit)
            return

        # 1. Hard privacy redline: secure roles/subroles or failed subrole query on text inputs.
        if (
            ax_role in _SECURE_ROLES
            or subrole_res.value in _SECURE_SUBROLES
            or (ax_role in _TEXT_INPUT_ROLES and subrole_res.failed)
        ):
            if not suppress_emit:
                raw_rect = self._provider.frame(node)
                sec_box = (
                    normalize_ax_rect(raw_rect, self._screen_bounds)
                    if raw_rect is not None
                    else None
                )
                self._emit_secure_field(
                    node, ax_role=ax_role, box=sec_box, indent_level=indent_level
                )
            return

        # 2. Full-node fail-closed on non-missing AXSubrole IPC error (abort tree on window containers).
        if subrole_res.failed:
            if ax_role in _WINDOW_CONTAINER_ROLES or depth == 0:
                raise _ProtectedWindowAbort()
            return

        # 3. Hard protected-window/overlay redline: check BOTH title & description; abort on error.
        if ax_role in _WINDOW_CONTAINER_ROLES or subrole_res.value in _WINDOW_CONTAINER_SUBROLES:
            self._check_container_dual_fields(node)
            if self._is_timed_out():
                self._mark_truncated(suppress_active=suppress_emit)
                return

        compact_role, is_interactive = _resolve_compact_role(ax_role, subrole_res.value)

        # In suppressed security-scan mode, leaf/input nodes never recurse and need no geometry/text reads.
        if suppress_emit and (
            ax_role in _TEXT_INPUT_ROLES or not (compact_role is None or is_interactive)
        ):
            return

        # 4. Coarse screen-bounds pruning for containers/controls with explicit off-screen geometry.
        raw_rect = self._provider.frame(node)
        if self._is_timed_out():
            self._mark_truncated(suppress_active=suppress_emit)
            return
        if raw_rect is not None and not _rect_intersects_screen(raw_rect, self._screen_bounds):
            return

        box: NormalizedBox | None = None
        suppress_subtree = suppress_emit
        if not suppress_emit:
            box = normalize_ax_rect(raw_rect, self._screen_bounds) if raw_rect is not None else None
            if (
                compact_role is not None
                and box is None
                and raw_rect is not None
                and raw_rect[2] > 0.0
                and raw_rect[3] > 0.0
            ):
                suppress_subtree = True

        # 5. Editable text inputs: NEVER read AXValue, NEVER fetch/recurse children, NEVER hoist text.
        if ax_role in _TEXT_INPUT_ROLES:
            if not suppress_subtree:
                self._handle_text_input(
                    node,
                    ax_role=ax_role,
                    compact_role=compact_role or "text_field",
                    box=box,
                    indent_level=indent_level,
                )
            return

        label = (
            self._read_non_input_label(node, ax_role=ax_role)
            if (compact_role and not suppress_subtree)
            else ""
        )
        if self._is_timed_out():
            self._mark_truncated(suppress_active=suppress_subtree)
            return

        should_recurse = compact_role is None or is_interactive
        if should_recurse and depth < self._max_depth and self._budget_exhausted():
            self._mark_truncated(suppress_active=suppress_subtree)

        can_recurse = depth < self._max_depth and not self._budget_exhausted()
        child_nodes: list[Any] = []
        if can_recurse and should_recurse:
            child_nodes = self._provider.children(
                node,
                prefer_visible=(ax_role in _SCROLLABLE_CONTAINER_ROLES),
                limit=_MAX_CHILDREN_PER_NODE,
            )

        try:
            if self._is_timed_out():
                self._mark_truncated(suppress_active=suppress_subtree)
                return

            emitted_here = False
            next_parent_label_cf = parent_label_cf
            next_parent_box = parent_box

            if not suppress_subtree and compact_role is not None and box is not None:
                if is_interactive and not label and child_nodes:
                    label = self._hoist_child_static_text(child_nodes, box)
                    if self._is_timed_out():
                        self._mark_truncated()
                        return

                if is_interactive or label:
                    flags = self._collect_flags(node, ax_role=ax_role, is_secure=False)
                    if self._is_timed_out():
                        self._mark_truncated()
                        return
                    label_cf = label.casefold() if label else ""
                    in_parent_box = (
                        bool(label_cf)
                        and bool(parent_label_cf)
                        and parent_box is not None
                        and _box_contains_center(parent_box, box)
                    )
                    skip_emit = (
                        inside_labeled_control
                        and ax_role in _REDUNDANT_DECORATIVE_ROLES
                        and not flags
                        and in_parent_box
                        and _is_redundant_decorative_label(label_cf, parent_label_cf)
                    ) or (
                        ax_role == "AXStaticText"
                        and not flags
                        and in_parent_box
                        and label_cf == parent_label_cf
                    )
                    if not skip_emit:
                        line = format_ax_line(
                            len(self._lines) + 1,
                            compact_role,
                            box,
                            label=label,
                            flags=flags,
                            indent_level=indent_level,
                        )
                        if not self._emit_line(line):
                            return
                        emitted_here = True
                        next_parent_label_cf = label_cf
                        next_parent_box = box

            if not child_nodes:
                return

            next_indent = indent_level + (1 if (emitted_here or ax_role in _LANDMARK_ROLES) else 0)
            if (
                suppress_subtree
                or ax_role in _WINDOW_CONTAINER_ROLES
                or subrole_res.value in _WINDOW_CONTAINER_SUBROLES
            ):
                next_parent_label_cf = ""
                next_parent_box = None
                next_inside_labeled = False
            elif emitted_here:
                next_inside_labeled = ax_role in _LABELED_CONTROL_ROLES and bool(label)
            else:
                next_inside_labeled = inside_labeled_control
            for child in child_nodes:
                if self._budget_exhausted():
                    self._mark_truncated(suppress_active=suppress_subtree)
                    break
                self._visit(
                    child,
                    depth=depth + 1,
                    indent_level=next_indent,
                    parent_label_cf=next_parent_label_cf,
                    parent_box=next_parent_box,
                    inside_labeled_control=next_inside_labeled,
                    suppress_emit=suppress_subtree,
                )
        finally:
            for child in child_nodes:
                self._provider.release(child)

    def collect(self) -> str:
        if self._pid <= 0 or self._max_nodes <= 0 or self._max_depth <= 0 or self._max_chars <= 0:
            return ""
        if self._expected_window_title and self._is_protected(self._expected_window_title):
            return ""
        if not self._provider.is_trusted():
            return ""

        ipc_timeout_s = max(0.01, min(self._timeout_ms / 1000.0, 0.2))
        app_node = self._provider.app_element(self._pid, ipc_timeout_s=ipc_timeout_s)
        if app_node is None:
            return ""

        root_win: Any | None = None
        try:
            root_win = self._select_root_window(app_node)
            if root_win is None or self._is_timed_out():
                return ""
            self._focused_node = self._provider.focused_element(app_node)
            if self._is_timed_out():
                return ""
            self._visit(root_win, depth=0, indent_level=0)
            if self._suppressed_visits > 0 and self._visit_or_time_truncated:
                return ""
        except _ProtectedWindowAbort:
            return ""
        finally:
            if self._focused_node is not None:
                self._provider.release(self._focused_node)
                self._focused_node = None
            if root_win is not None:
                self._provider.release(root_win)
            self._provider.release(app_node)

        if not self._lines:
            return ""
        out = "\n".join(self._lines)
        if self._truncated and len(out) + 16 <= self._max_chars:
            out = f"{out}\n... (truncated)"
        return truncate_ax_tree(out, max_chars=self._max_chars)


def extract_ax_tree_from_provider(
    provider: AXNodeProvider,
    *,
    pid: int,
    screen_bounds: tuple[int, int, int, int],
    expected_window_id: int | None = None,
    expected_window_title: str = "",
    max_nodes: int = 120,
    max_depth: int = DEFAULT_AX_MAX_DEPTH,
    timeout_ms: int = 80,
    max_chars: int = 3200,
    is_protected_title: Callable[[str], bool] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> str:
    """Traverse a foreground application's AX hierarchy under strict safety and latency budgets."""
    return _AXTreeCollector(
        provider,
        pid=pid,
        screen_bounds=screen_bounds,
        expected_window_id=expected_window_id,
        expected_window_title=expected_window_title,
        max_nodes=max_nodes,
        max_depth=max_depth,
        timeout_ms=timeout_ms,
        max_chars=max_chars,
        is_protected_title=is_protected_title,
        clock=clock,
    ).collect()


class _MacOSCTypesAXProvider:
    """Zero-dependency `ctypes` binding to macOS `ApplicationServices` and `CoreFoundation`."""

    _CF_PATH = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
    _AS_PATH = "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"

    def __init__(self, *, cf_lib: Any | None = None, as_lib: Any | None = None) -> None:
        self._cf = cf_lib if cf_lib is not None else ctypes.CDLL(self._CF_PATH)
        self._as = as_lib if as_lib is not None else ctypes.CDLL(self._AS_PATH)
        self._has_get_window = False
        self._bind_signatures()
        self._cf_string_type_id = int(self._cf.CFStringGetTypeID())
        self._cf_array_type_id = int(self._cf.CFArrayGetTypeID())
        self._cf_bool_type_id = int(self._cf.CFBooleanGetTypeID())
        self._cf_number_type_id = int(self._cf.CFNumberGetTypeID())
        self._cf_null_type_id: int | None = (
            int(self._cf.CFNullGetTypeID()) if hasattr(self._cf, "CFNullGetTypeID") else None
        )
        self._ax_element_type_id = int(self._as.AXUIElementGetTypeID())
        self._ax_value_type_id = int(self._as.AXValueGetTypeID())
        self._attr_lock = threading.Lock()
        self._attr_cache: dict[str, int] = {}
        self._tls = threading.local()

    def _bind_signatures(self) -> None:
        cf = self._cf
        cf.CFRetain.argtypes = [ctypes.c_void_p]
        cf.CFRetain.restype = ctypes.c_void_p
        cf.CFRelease.argtypes = [ctypes.c_void_p]
        cf.CFRelease.restype = None
        cf.CFGetTypeID.argtypes = [ctypes.c_void_p]
        cf.CFGetTypeID.restype = ctypes.c_size_t
        cf.CFEqual.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        cf.CFEqual.restype = ctypes.c_ubyte

        cf.CFStringGetTypeID.argtypes = []
        cf.CFStringGetTypeID.restype = ctypes.c_size_t
        cf.CFArrayGetTypeID.argtypes = []
        cf.CFArrayGetTypeID.restype = ctypes.c_size_t
        cf.CFBooleanGetTypeID.argtypes = []
        cf.CFBooleanGetTypeID.restype = ctypes.c_size_t
        cf.CFNumberGetTypeID.argtypes = []
        cf.CFNumberGetTypeID.restype = ctypes.c_size_t
        if hasattr(cf, "CFNullGetTypeID"):
            cf.CFNullGetTypeID.argtypes = []
            cf.CFNullGetTypeID.restype = ctypes.c_size_t

        cf.CFStringCreateWithCString.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
        ]
        cf.CFStringCreateWithCString.restype = ctypes.c_void_p
        cf.CFStringGetLength.argtypes = [ctypes.c_void_p]
        cf.CFStringGetLength.restype = ctypes.c_ssize_t
        cf.CFStringGetMaximumSizeForEncoding.argtypes = [ctypes.c_ssize_t, ctypes.c_uint32]
        cf.CFStringGetMaximumSizeForEncoding.restype = ctypes.c_ssize_t
        cf.CFStringGetCString.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_ssize_t,
            ctypes.c_uint32,
        ]
        cf.CFStringGetCString.restype = ctypes.c_ubyte
        if hasattr(cf, "CFStringGetBytes"):
            cf.CFStringGetBytes.argtypes = [
                ctypes.c_void_p,
                _CFRange,
                ctypes.c_uint32,
                ctypes.c_uint8,
                ctypes.c_ubyte,
                ctypes.c_char_p,
                ctypes.c_ssize_t,
                ctypes.POINTER(ctypes.c_ssize_t),
            ]
            cf.CFStringGetBytes.restype = ctypes.c_ssize_t

        cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
        cf.CFArrayGetCount.restype = ctypes.c_ssize_t
        cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t]
        cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p

        cf.CFBooleanGetValue.argtypes = [ctypes.c_void_p]
        cf.CFBooleanGetValue.restype = ctypes.c_ubyte
        cf.CFNumberGetValue.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_void_p]
        cf.CFNumberGetValue.restype = ctypes.c_ubyte

        ax = self._as
        ax.AXIsProcessTrusted.argtypes = []
        ax.AXIsProcessTrusted.restype = ctypes.c_ubyte
        ax.AXUIElementGetTypeID.argtypes = []
        ax.AXUIElementGetTypeID.restype = ctypes.c_size_t
        ax.AXValueGetTypeID.argtypes = []
        ax.AXValueGetTypeID.restype = ctypes.c_size_t
        ax.AXUIElementCreateApplication.argtypes = [ctypes.c_int32]
        ax.AXUIElementCreateApplication.restype = ctypes.c_void_p
        ax.AXUIElementSetMessagingTimeout.argtypes = [ctypes.c_void_p, ctypes.c_float]
        ax.AXUIElementSetMessagingTimeout.restype = ctypes.c_int32
        ax.AXUIElementCopyAttributeValue.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        ax.AXUIElementCopyAttributeValue.restype = ctypes.c_int32
        ax.AXValueGetType.argtypes = [ctypes.c_void_p]
        ax.AXValueGetType.restype = ctypes.c_uint32
        ax.AXValueGetValue.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
        ax.AXValueGetValue.restype = ctypes.c_ubyte
        if hasattr(ax, "_AXUIElementGetWindow"):
            ax._AXUIElementGetWindow.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            ax._AXUIElementGetWindow.restype = ctypes.c_int32
            self._has_get_window = True

    def _apply_timeout(self, elem_ptr: int) -> None:
        """Apply per-handle Mach IPC timeout (macOS does NOT inherit timeout to child handles)."""
        timeout_s = float(getattr(self._tls, "ipc_timeout_s", 0.08))
        self._as.AXUIElementSetMessagingTimeout(elem_ptr, ctypes.c_float(timeout_s))

    def _attr_ref(self, name: str) -> int | None:
        with self._attr_lock:
            cached = self._attr_cache.get(name)
            if cached is not None:
                return cached
            ref = self._cf.CFStringCreateWithCString(
                None, name.encode("utf-8"), _K_CF_STRING_ENCODING_UTF8
            )
            if not ref:
                return None
            ptr = int(ref)
            self._attr_cache[name] = ptr
            return ptr

    def release(self, node: Any) -> None:
        if node:
            self._cf.CFRelease(node)

    def _copy_attr_raw(self, node: Any, attr_name: str) -> tuple[int, int | None]:
        attr_ref = self._attr_ref(attr_name)
        if not attr_ref:
            return (-1, None)
        out = ctypes.c_void_p(None)
        err = int(self._as.AXUIElementCopyAttributeValue(node, attr_ref, ctypes.byref(out)))
        if err != _K_AX_ERROR_SUCCESS or not out.value:
            return (err, None)
        return (err, int(out.value))

    def _copy_attr(self, node: Any, attr_name: str) -> int | None:
        err, ref = self._copy_attr_raw(node, attr_name)
        return ref if err == _K_AX_ERROR_SUCCESS else None

    def _cf_to_str(self, ref: int) -> tuple[bool, str]:
        if int(self._cf.CFGetTypeID(ref)) != self._cf_string_type_id:
            return (False, "")
        length = int(self._cf.CFStringGetLength(ref))
        if length <= 0:
            return (True, "")
        if length <= _MAX_CFSTRING_FAST_UNITS:
            max_bytes = int(
                self._cf.CFStringGetMaximumSizeForEncoding(length, _K_CF_STRING_ENCODING_UTF8)
            )
            if max_bytes <= 0:
                return (False, "")
            buf = ctypes.create_string_buffer(max_bytes + 1)
            ok = self._cf.CFStringGetCString(ref, buf, max_bytes + 1, _K_CF_STRING_ENCODING_UTF8)
            return (bool(ok), buf.value.decode("utf-8", errors="ignore") if ok else "")
        if hasattr(self._cf, "CFStringGetBytes"):
            slice_units = min(length, _MAX_CFSTRING_SLICE_UNITS)
            buf = ctypes.create_string_buffer(slice_units * 4 + 1)
            used = ctypes.c_ssize_t(0)
            converted = int(
                self._cf.CFStringGetBytes(
                    ref,
                    _CFRange(0, slice_units),
                    _K_CF_STRING_ENCODING_UTF8,
                    0,
                    0,
                    buf,
                    len(buf),
                    ctypes.byref(used),
                )
            )
            if converted > 0 and used.value > 0:
                return (True, buf.raw[: used.value].decode("utf-8", errors="ignore"))
        return (False, "")

    def _copy_str_status(self, node: Any, attr_name: str) -> AttrResult:
        err, ref = self._copy_attr_raw(node, attr_name)
        if err in _MISSING_AX_ERRORS:
            return AttrResult(value="", ok=False, missing=True)
        if err != _K_AX_ERROR_SUCCESS:
            return AttrResult(value="", ok=False, missing=False, error_code=err)
        if ref is None:
            return AttrResult(value="", ok=False, missing=True)
        try:
            if (
                self._cf_null_type_id is not None
                and int(self._cf.CFGetTypeID(ref)) == self._cf_null_type_id
            ):
                return AttrResult(value="", ok=False, missing=True)
            ok, text = self._cf_to_str(ref)
            return AttrResult(value=text, ok=ok, missing=False)
        finally:
            self.release(ref)

    def _copy_bool_attr(self, node: Any, attr_name: str) -> bool | None:
        ref = self._copy_attr(node, attr_name)
        if ref is None:
            return None
        try:
            tid = int(self._cf.CFGetTypeID(ref))
            if tid == self._cf_bool_type_id:
                return bool(self._cf.CFBooleanGetValue(ref))
            if tid == self._cf_number_type_id:
                val = ctypes.c_int64(0)
                if self._cf.CFNumberGetValue(ref, _K_CF_NUMBER_SINT64_TYPE, ctypes.byref(val)):
                    return bool(val.value != 0)
            return None
        finally:
            self.release(ref)

    def _copy_element_attr(self, node: Any, attr_name: str) -> int | None:
        ref = self._copy_attr(node, attr_name)
        if ref is None:
            return None
        if int(self._cf.CFGetTypeID(ref)) != self._ax_element_type_id:
            self.release(ref)
            return None
        self._apply_timeout(ref)
        return ref

    def _copy_element_array(self, node: Any, attr_name: str, *, limit: int) -> list[Any]:
        arr_ref = self._copy_attr(node, attr_name)
        if arr_ref is None:
            return []
        out: list[Any] = []
        try:
            if int(self._cf.CFGetTypeID(arr_ref)) != self._cf_array_type_id:
                return []
            count = int(self._cf.CFArrayGetCount(arr_ref))
            for idx in range(min(count, max(0, limit))):
                item = self._cf.CFArrayGetValueAtIndex(arr_ref, idx)
                if item and int(self._cf.CFGetTypeID(item)) == self._ax_element_type_id:
                    retained = self._cf.CFRetain(item)
                    if retained:
                        ptr = int(retained)
                        self._apply_timeout(ptr)
                        out.append(ptr)
            return out
        finally:
            self.release(arr_ref)

    def is_trusted(self) -> bool:
        return bool(self._as.AXIsProcessTrusted())

    def supports_window_id(self) -> bool:
        return self._has_get_window

    def window_id(self, node: Any) -> int | None:
        if not self._has_get_window or not node:
            return None
        wid = ctypes.c_uint32(0)
        err = int(self._as._AXUIElementGetWindow(node, ctypes.byref(wid)))
        if err != _K_AX_ERROR_SUCCESS or wid.value == 0:
            return None
        return int(wid.value)

    def app_element(self, pid: int, *, ipc_timeout_s: float) -> Any | None:
        self._tls.ipc_timeout_s = max(0.01, min(float(ipc_timeout_s), 0.2))
        ref = self._as.AXUIElementCreateApplication(int(pid))
        if not ref:
            return None
        ptr = int(ref)
        self._apply_timeout(ptr)
        return ptr

    def focused_element(self, app_node: Any) -> Any | None:
        return self._copy_element_attr(app_node, "AXFocusedUIElement")

    def focused_window(self, app_node: Any) -> Any | None:
        return self._copy_element_attr(app_node, "AXFocusedWindow")

    def main_window(self, app_node: Any) -> Any | None:
        return self._copy_element_attr(app_node, "AXMainWindow")

    def windows(self, app_node: Any, *, limit: int = _MAX_CANDIDATE_WINDOWS) -> list[Any]:
        return self._copy_element_array(app_node, "AXWindows", limit=limit)

    def role(self, node: Any) -> str:
        return self._copy_str_status(node, "AXRole").value

    def subrole_status(self, node: Any) -> AttrResult:
        return self._copy_str_status(node, "AXSubrole")

    def title_status(self, node: Any) -> AttrResult:
        return self._copy_str_status(node, "AXTitle")

    def description_status(self, node: Any) -> AttrResult:
        return self._copy_str_status(node, "AXDescription")

    def placeholder_status(self, node: Any) -> AttrResult:
        return self._copy_str_status(node, "AXPlaceholderValue")

    def placeholder(self, node: Any) -> str:
        return self.placeholder_status(node).value

    def static_value_text(self, node: Any) -> str:
        return self._copy_str_status(node, "AXValue").value

    def checked_state(self, node: Any) -> bool | None:
        return self._copy_bool_attr(node, "AXValue")

    def is_enabled(self, node: Any) -> bool | None:
        return self._copy_bool_attr(node, "AXEnabled")

    def is_focused(self, node: Any) -> bool:
        return self._copy_bool_attr(node, "AXFocused") is True

    def is_selected(self, node: Any) -> bool:
        return self._copy_bool_attr(node, "AXSelected") is True

    def frame(self, node: Any) -> tuple[float, float, float, float] | None:
        frame_ref = self._copy_attr(node, "AXFrame")
        if frame_ref is not None:
            try:
                if (
                    int(self._cf.CFGetTypeID(frame_ref)) == self._ax_value_type_id
                    and int(self._as.AXValueGetType(frame_ref)) == _K_AX_VALUE_CGRECT
                ):
                    rect = _CGRect()
                    if self._as.AXValueGetValue(frame_ref, _K_AX_VALUE_CGRECT, ctypes.byref(rect)):
                        return (
                            float(rect.origin.x),
                            float(rect.origin.y),
                            float(rect.size.width),
                            float(rect.size.height),
                        )
            finally:
                self.release(frame_ref)

        pos_ref = self._copy_attr(node, "AXPosition")
        if pos_ref is None:
            return None
        try:
            if (
                int(self._cf.CFGetTypeID(pos_ref)) != self._ax_value_type_id
                or int(self._as.AXValueGetType(pos_ref)) != _K_AX_VALUE_CGPOINT
            ):
                return None
            pt = _CGPoint()
            if not self._as.AXValueGetValue(pos_ref, _K_AX_VALUE_CGPOINT, ctypes.byref(pt)):
                return None
        finally:
            self.release(pos_ref)

        size_ref = self._copy_attr(node, "AXSize")
        if size_ref is None:
            return None
        try:
            if (
                int(self._cf.CFGetTypeID(size_ref)) != self._ax_value_type_id
                or int(self._as.AXValueGetType(size_ref)) != _K_AX_VALUE_CGSIZE
            ):
                return None
            sz = _CGSize()
            if not self._as.AXValueGetValue(size_ref, _K_AX_VALUE_CGSIZE, ctypes.byref(sz)):
                return None
            return (float(pt.x), float(pt.y), float(sz.width), float(sz.height))
        finally:
            self.release(size_ref)

    def children(
        self, node: Any, *, prefer_visible: bool = False, limit: int = _MAX_CHILDREN_PER_NODE
    ) -> list[Any]:
        if prefer_visible:
            vis = self._copy_element_array(node, "AXVisibleChildren", limit=limit)
            if vis:
                return vis
        return self._copy_element_array(node, "AXChildren", limit=limit)

    def is_same(self, a: Any, b: Any) -> bool:
        if not a or not b:
            return False
        if a == b:
            return True
        return bool(self._cf.CFEqual(a, b))


_PROVIDER_LOCK = threading.Lock()
_CACHED_PROVIDER: _MacOSCTypesAXProvider | None = None
_PROVIDER_INIT_FAILED = False


def _get_native_provider() -> _MacOSCTypesAXProvider | None:
    global _CACHED_PROVIDER, _PROVIDER_INIT_FAILED
    if sys.platform != "darwin":
        return None
    with _PROVIDER_LOCK:
        if _CACHED_PROVIDER is not None:
            return _CACHED_PROVIDER
        if _PROVIDER_INIT_FAILED:
            return None
        try:
            _CACHED_PROVIDER = _MacOSCTypesAXProvider()
            return _CACHED_PROVIDER
        except Exception:
            _PROVIDER_INIT_FAILED = True
            return None


def macos_ax_is_trusted() -> bool:
    """Return True iff running on macOS with Accessibility permission granted (`AXIsProcessTrusted`)."""
    provider = _get_native_provider()
    if provider is None:
        return False
    try:
        return provider.is_trusted()
    except Exception:
        return False


def extract_macos_ax_tree(
    *,
    pid: int,
    screen_bounds: tuple[int, int, int, int],
    expected_window_id: int | None = None,
    expected_window_title: str = "",
    max_nodes: int = 120,
    max_depth: int = DEFAULT_AX_MAX_DEPTH,
    timeout_ms: int = 80,
    max_chars: int = 3200,
    is_protected_title: Callable[[str], bool] | None = None,
) -> str:
    """Extract a compact normalized `[0, 1000]` macOS AX tree; degrades cleanly to `""` on errors."""
    provider = _get_native_provider()
    if provider is None:
        return ""
    try:
        return extract_ax_tree_from_provider(
            provider,
            pid=pid,
            screen_bounds=screen_bounds,
            expected_window_id=expected_window_id,
            expected_window_title=expected_window_title,
            max_nodes=max_nodes,
            max_depth=max_depth,
            timeout_ms=timeout_ms,
            max_chars=max_chars,
            is_protected_title=is_protected_title,
        )
    except Exception:
        return ""
