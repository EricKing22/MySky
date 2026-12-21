"""Zero-dependency macOS `AXUIElement` accessibility tree extraction for MySky.

Uses macOS native `ApplicationServices` and `CoreFoundation` frameworks via `ctypes`
(zero extra third-party packages) to extract a compact, normalized `[0, 1000]` UI
element tree for the verified foreground application window.

Security and stability invariants:
- Strictly read-only: never mutates target application accessibility attributes.
- Strict coordinate alignment: normalizes global Quartz logical-point rectangles
  (`AXFrame` or `AXPosition` + `AXSize`) against the active monitor's `CGDisplayBounds`,
  clipping off-screen and zero-area elements.
- Zero credential leakage: never reads `AXValue`, `AXTitle`, `AXDescription`,
  `AXPlaceholderValue`, or children of any `AXSecureTextField` (by role or subrole),
  and never reads `AXValue` on editable text inputs (`AXTextField`/`AXTextArea`/
  `AXComboBox`). Aborts immediately (returning `""`) if the root window or any nested
  sheet/dialog/popover matches `is_protected_title`.
- Strict budgets: caps traversal wall time (`timeout_ms`), tree depth (`max_depth`),
  emitted node count (`max_nodes`), visited nodes, per-container children, and output
  characters (`max_chars`), plus per-handle Mach IPC timeout (`AXUIElementSetMessagingTimeout`).
- Cross-platform graceful degradation: returns `""` with zero errors on non-macOS,
  untrusted accessibility permissions (`AXIsProcessTrusted() == False`), or OS errors.
"""

from __future__ import annotations

import ctypes
import math
import re
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from ..protocol import COORD_MAX, COORD_MIN, truncate_ax_tree

_K_CF_STRING_ENCODING_UTF8 = 0x08000100
_K_CF_NUMBER_SINT64_TYPE = 4

_K_AX_ERROR_SUCCESS = 0
_K_AX_VALUE_CGPOINT = 1
_K_AX_VALUE_CGSIZE = 2
_K_AX_VALUE_CGRECT = 3

_MAX_LABEL_CHARS = 64
_MAX_CHILDREN_PER_NODE = 48
_MAX_VISUAL_INDENT = 3
_MAX_CFSTRING_FAST_UNITS = 2048
_MAX_CFSTRING_SLICE_UNITS = 256

_MACOS_WINDOW_PID_RE = re.compile(r"^(?:cgwin|macos|cgdesktop):([1-9]\d*)(?::\d+)?$")
_WHITESPACE_RE = re.compile(r"\s+")

# Roles whose text/value/children must NEVER be read under any circumstance.
_SECURE_ROLES: frozenset[str] = frozenset({"AXSecureTextField"})
_SECURE_SUBROLES: frozenset[str] = frozenset({"AXSecureTextField"})

# Editable text inputs whose raw `AXValue` is never read (only metadata label/placeholder).
_TEXT_INPUT_ROLES: frozenset[str] = frozenset({"AXTextField", "AXTextArea", "AXComboBox"})

# Window/overlay container roles checked against `is_protected_title` before traversing.
_WINDOW_CONTAINER_ROLES: frozenset[str] = frozenset(
    {"AXWindow", "AXSheet", "AXDialog", "AXPopover"}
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


class _ProtectedWindowAbort(Exception):
    """Internal signal to abort AX extraction immediately if a protected window/sheet appears."""


class _CGPoint(ctypes.Structure):
    _fields_ = (("x", ctypes.c_double), ("y", ctypes.c_double))


class _CGSize(ctypes.Structure):
    _fields_ = (("width", ctypes.c_double), ("height", ctypes.c_double))


class _CGRect(ctypes.Structure):
    _fields_ = (("origin", _CGPoint), ("size", _CGSize))


class _CFRange(ctypes.Structure):
    _fields_ = (("location", ctypes.c_ssize_t), ("length", ctypes.c_ssize_t))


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

    def app_element(self, pid: int, *, ipc_timeout_s: float) -> Any | None: ...

    def focused_element(self, app_node: Any) -> Any | None: ...

    def root_window(self, app_node: Any) -> Any | None: ...

    def role(self, node: Any) -> str: ...

    def subrole(self, node: Any) -> str: ...

    def title(self, node: Any) -> str: ...

    def description(self, node: Any) -> str: ...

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


def parse_macos_window_pid(window_id: str) -> int | None:
    """Extract positive OS PID from a MySky macOS `window_id` (`cgwin:`/`macos:`/`cgdesktop:`)."""
    match = _MACOS_WINDOW_PID_RE.fullmatch((window_id or "").strip())
    if not match:
        return None
    return int(match.group(1))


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
    if (x2 - x1) < 1.0 or (y2 - y1) < 1.0:
        return None

    def _norm(val: float, origin: int, extent: int) -> int:
        scaled = round((val - float(origin)) * COORD_MAX / float(extent))
        return max(COORD_MIN, min(COORD_MAX, int(scaled)))

    nx1 = _norm(x1, ox, sw)
    ny1 = _norm(y1, oy, sh)
    nx2 = _norm(x2, ox, sw)
    ny2 = _norm(y2, oy, sh)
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
    # Strip C0 control chars and NUL bytes while normalizing whitespace to single spaces.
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


def extract_ax_tree_from_provider(
    provider: AXNodeProvider,
    *,
    pid: int,
    screen_bounds: tuple[int, int, int, int],
    expected_window_title: str = "",
    max_nodes: int = 120,
    max_depth: int = 8,
    timeout_ms: int = 80,
    max_chars: int = 3200,
    is_protected_title: Callable[[str], bool] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> str:
    """Traverse a foreground application's AX hierarchy under strict safety and latency budgets."""
    if pid <= 0 or max_nodes <= 0 or max_depth <= 0 or max_chars <= 0:
        return ""
    if (
        is_protected_title is not None
        and expected_window_title
        and is_protected_title(expected_window_title)
    ):
        return ""
    if not provider.is_trusted():
        return ""

    deadline = clock() + (max(1, timeout_ms) / 1000.0)
    ipc_timeout_s = max(0.02, min(0.15, timeout_ms / 1000.0))
    app_node = provider.app_element(pid, ipc_timeout_s=ipc_timeout_s)
    if app_node is None:
        return ""

    focused_node: Any | None = None
    root_win: Any | None = None
    lines: list[str] = []
    emitted_chars = 0
    visited = 0
    max_visited = max(max_nodes * 6, 400)
    truncated = False

    def _budget_exhausted() -> bool:
        return (
            len(lines) >= max_nodes
            or visited >= max_visited
            or emitted_chars >= max_chars
            or clock() >= deadline
        )

    def _is_protected(text: str) -> bool:
        return bool(text and is_protected_title is not None and is_protected_title(text))

    def _collect_flags(
        node: Any,
        *,
        ax_role: str,
        is_secure: bool,
    ) -> tuple[str, ...]:
        flags: list[str] = []
        if (focused_node is not None and provider.is_same(node, focused_node)) or (
            provider.is_focused(node)
        ):
            flags.append("focused")
        if not is_secure and provider.is_selected(node):
            flags.append("selected")
        if not is_secure and ax_role in _CHECKABLE_ROLES:
            checked = provider.checked_state(node)
            if checked is True:
                flags.append("checked")
        enabled = provider.is_enabled(node)
        if enabled is False:
            flags.append("disabled")
        return tuple(flags)

    def _hoist_child_static_text(child_nodes: list[Any], parent_box: NormalizedBox) -> str:
        """For unlabeled buttons/links, borrow an immediate visible `AXStaticText` child's label."""
        for child in child_nodes[:4]:
            if clock() >= deadline:
                break
            c_role = provider.role(child)
            if c_role in _SECURE_ROLES:
                return ""
            c_sub = provider.subrole(child)
            if c_sub in _SECURE_SUBROLES:
                return ""
            if c_role != "AXStaticText":
                continue
            c_rect = provider.frame(child)
            if c_rect is not None:
                c_box = normalize_ax_rect(c_rect, screen_bounds)
                if c_box is not None and not _box_contains_center(parent_box, c_box):
                    continue
            raw_txt = (
                provider.static_value_text(child)
                or provider.title(child)
                or provider.description(child)
            )
            cleaned = clean_ax_label(raw_txt)
            if cleaned:
                return cleaned
        return ""

    def _emit_line(line: str) -> bool:
        nonlocal emitted_chars, truncated
        extra = len(line) + (1 if lines else 0)
        if emitted_chars + extra > max_chars:
            truncated = True
            return False
        lines.append(line)
        emitted_chars += extra
        return True

    def _visit(
        node: Any,
        *,
        depth: int,
        indent_level: int,
        parent_label_cf: str = "",
        parent_box: NormalizedBox | None = None,
    ) -> None:
        nonlocal visited, truncated
        if depth > max_depth or _budget_exhausted():
            if depth <= max_depth and _budget_exhausted():
                truncated = True
            return
        visited += 1

        ax_role = provider.role(node)
        ax_subrole = provider.subrole(node)

        # 1. Hard privacy redline: NEVER read title/value/description/placeholder/children of secure fields.
        if ax_role in _SECURE_ROLES or ax_subrole in _SECURE_SUBROLES:
            raw_rect = provider.frame(node)
            if raw_rect is not None:
                box = normalize_ax_rect(raw_rect, screen_bounds)
                if box is not None:
                    flags = _collect_flags(node, ax_role=ax_role, is_secure=True)
                    line = format_ax_line(
                        len(lines) + 1,
                        "secure_field",
                        box,
                        label="",
                        flags=flags,
                        indent_level=indent_level,
                    )
                    _emit_line(line)
            return

        # 2. Hard protected-window redline: abort entire extraction if any window/sheet/dialog is protected.
        if ax_role in _WINDOW_CONTAINER_ROLES:
            win_title = provider.title(node) or provider.description(node)
            if _is_protected(win_title):
                raise _ProtectedWindowAbort()

        # 3. Coarse screen-bounds pruning for containers with explicit off-screen geometry.
        raw_rect = provider.frame(node)
        if raw_rect is not None and not _rect_intersects_screen(raw_rect, screen_bounds):
            return
        box = normalize_ax_rect(raw_rect, screen_bounds) if raw_rect is not None else None

        compact_role, is_interactive = _resolve_compact_role(ax_role, ax_subrole)

        # 4. Read label strictly by role (never reading AXValue on editable text inputs).
        label = ""
        redacted_input = False
        if compact_role is not None:
            if ax_role in _TEXT_INPUT_ROLES:
                raw_title = provider.title(node)
                raw_desc = provider.description(node)
                raw_ph = provider.placeholder(node)
                if any(_is_protected(cand) for cand in (raw_title, raw_desc, raw_ph)):
                    compact_role = "secure_field"
                    redacted_input = True
                else:
                    label = clean_ax_label(raw_title or raw_desc or raw_ph)
            elif ax_role == "AXStaticText":
                raw_txt = (
                    provider.static_value_text(node)
                    or provider.title(node)
                    or provider.description(node)
                )
                label = clean_ax_label(raw_txt)
            else:
                label = clean_ax_label(
                    provider.title(node) or provider.description(node) or provider.placeholder(node)
                )

        if redacted_input:
            if box is not None:
                flags = _collect_flags(node, ax_role=ax_role, is_secure=True)
                line = format_ax_line(
                    len(lines) + 1,
                    "secure_field",
                    box,
                    label="",
                    flags=flags,
                    indent_level=indent_level,
                )
                _emit_line(line)
            return

        # Fetch children once if we may recurse (or hoist a label for an unlabeled button/link).
        can_recurse = depth < max_depth and not _budget_exhausted()
        child_nodes: list[Any] = []
        if can_recurse and (compact_role is None or is_interactive):
            prefer_vis = ax_role in _SCROLLABLE_CONTAINER_ROLES
            child_nodes = provider.children(
                node, prefer_visible=prefer_vis, limit=_MAX_CHILDREN_PER_NODE
            )

        try:
            emitted_here = False
            next_parent_label_cf = parent_label_cf
            next_parent_box = parent_box

            if compact_role is not None and box is not None:
                if is_interactive and not label and child_nodes:
                    label = _hoist_child_static_text(child_nodes, box)

                # Skip non-interactive text/image nodes without visible semantic text,
                # or static text duplicating its immediate parent button/link label.
                skip_emit = (not is_interactive and not label) or (
                    ax_role == "AXStaticText"
                    and bool(label)
                    and bool(parent_label_cf)
                    and label.casefold() == parent_label_cf
                    and parent_box is not None
                    and _box_contains_center(parent_box, box)
                )
                if not skip_emit:
                    flags = _collect_flags(node, ax_role=ax_role, is_secure=False)
                    line = format_ax_line(
                        len(lines) + 1,
                        compact_role,
                        box,
                        label=label,
                        flags=flags,
                        indent_level=indent_level,
                    )
                    if not _emit_line(line):
                        return
                    emitted_here = True
                    next_parent_label_cf = label.casefold() if label else ""
                    next_parent_box = box

            if not child_nodes:
                return

            next_indent = indent_level + (1 if (emitted_here or ax_role in _LANDMARK_ROLES) else 0)
            for child in child_nodes:
                if _budget_exhausted():
                    truncated = True
                    break
                _visit(
                    child,
                    depth=depth + 1,
                    indent_level=next_indent,
                    parent_label_cf=next_parent_label_cf,
                    parent_box=next_parent_box,
                )
        finally:
            for child in child_nodes:
                provider.release(child)

    try:
        app_title = provider.title(app_node)
        if _is_protected(app_title):
            return ""
        root_win = provider.root_window(app_node)
        if root_win is None:
            return ""
        focused_node = provider.focused_element(app_node)
        _visit(root_win, depth=0, indent_level=0)
    except _ProtectedWindowAbort:
        return ""
    finally:
        if focused_node is not None:
            provider.release(focused_node)
        if root_win is not None:
            provider.release(root_win)
        provider.release(app_node)

    if not lines:
        return ""
    out = "\n".join(lines)
    if truncated and len(out) + 16 <= max_chars:
        out = f"{out}\n... (truncated)"
    return truncate_ax_tree(out, max_chars=max_chars)


class _MacOSCTypesAXProvider:
    """Zero-dependency `ctypes` binding to macOS `ApplicationServices` and `CoreFoundation`."""

    _CF_PATH = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
    _AS_PATH = "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"

    def __init__(self, *, cf_lib: Any | None = None, as_lib: Any | None = None) -> None:
        self._cf = cf_lib if cf_lib is not None else ctypes.CDLL(self._CF_PATH)
        self._as = as_lib if as_lib is not None else ctypes.CDLL(self._AS_PATH)
        self._bind_signatures()
        self._cf_string_type_id = int(self._cf.CFStringGetTypeID())
        self._cf_array_type_id = int(self._cf.CFArrayGetTypeID())
        self._cf_bool_type_id = int(self._cf.CFBooleanGetTypeID())
        self._cf_number_type_id = int(self._cf.CFNumberGetTypeID())
        self._ax_element_type_id = int(self._as.AXUIElementGetTypeID())
        self._ax_value_type_id = int(self._as.AXValueGetTypeID())
        self._attr_lock = threading.Lock()
        self._attr_cache: dict[str, int] = {}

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

    def _copy_attr(self, node: Any, attr_name: str) -> int | None:
        attr_ref = self._attr_ref(attr_name)
        if not attr_ref:
            return None
        out = ctypes.c_void_p(None)
        err = int(self._as.AXUIElementCopyAttributeValue(node, attr_ref, ctypes.byref(out)))
        if err != _K_AX_ERROR_SUCCESS or not out.value:
            return None
        return int(out.value)

    def _cf_to_str(self, ref: int) -> str:
        if int(self._cf.CFGetTypeID(ref)) != self._cf_string_type_id:
            return ""
        length = int(self._cf.CFStringGetLength(ref))
        if length <= 0:
            return ""
        if length <= _MAX_CFSTRING_FAST_UNITS:
            max_bytes = int(
                self._cf.CFStringGetMaximumSizeForEncoding(length, _K_CF_STRING_ENCODING_UTF8)
            )
            if max_bytes <= 0:
                return ""
            buf = ctypes.create_string_buffer(max_bytes + 1)
            ok = self._cf.CFStringGetCString(ref, buf, max_bytes + 1, _K_CF_STRING_ENCODING_UTF8)
            return buf.value.decode("utf-8", errors="ignore") if ok else ""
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
                return buf.raw[: used.value].decode("utf-8", errors="ignore")
        return ""

    def _copy_str_attr(self, node: Any, attr_name: str) -> str:
        ref = self._copy_attr(node, attr_name)
        if ref is None:
            return ""
        try:
            return self._cf_to_str(ref)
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
        return ref

    def is_trusted(self) -> bool:
        return bool(self._as.AXIsProcessTrusted())

    def app_element(self, pid: int, *, ipc_timeout_s: float) -> Any | None:
        ref = self._as.AXUIElementCreateApplication(int(pid))
        if not ref:
            return None
        ptr = int(ref)
        self._as.AXUIElementSetMessagingTimeout(ptr, ctypes.c_float(ipc_timeout_s))
        return ptr

    def focused_element(self, app_node: Any) -> Any | None:
        return self._copy_element_attr(app_node, "AXFocusedUIElement")

    def root_window(self, app_node: Any) -> Any | None:
        for attr in ("AXFocusedWindow", "AXMainWindow"):
            win = self._copy_element_attr(app_node, attr)
            if win is not None:
                return win
        wins = self._copy_attr(app_node, "AXWindows")
        if wins is None:
            return None
        try:
            if int(self._cf.CFGetTypeID(wins)) != self._cf_array_type_id:
                return None
            count = int(self._cf.CFArrayGetCount(wins))
            for idx in range(min(count, 8)):
                item = self._cf.CFArrayGetValueAtIndex(wins, idx)
                if item and int(self._cf.CFGetTypeID(item)) == self._ax_element_type_id:
                    retained = self._cf.CFRetain(item)
                    if retained:
                        return int(retained)
            return None
        finally:
            self.release(wins)

    def role(self, node: Any) -> str:
        return self._copy_str_attr(node, "AXRole")

    def subrole(self, node: Any) -> str:
        return self._copy_str_attr(node, "AXSubrole")

    def title(self, node: Any) -> str:
        return self._copy_str_attr(node, "AXTitle")

    def description(self, node: Any) -> str:
        return self._copy_str_attr(node, "AXDescription")

    def placeholder(self, node: Any) -> str:
        return self._copy_str_attr(node, "AXPlaceholderValue")

    def static_value_text(self, node: Any) -> str:
        return self._copy_str_attr(node, "AXValue")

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

    def _copy_children_array(self, node: Any, attr_name: str, *, limit: int) -> list[Any]:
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
                        out.append(int(retained))
            return out
        finally:
            self.release(arr_ref)

    def children(
        self, node: Any, *, prefer_visible: bool = False, limit: int = _MAX_CHILDREN_PER_NODE
    ) -> list[Any]:
        if prefer_visible:
            vis = self._copy_children_array(node, "AXVisibleChildren", limit=limit)
            if vis:
                return vis
        return self._copy_children_array(node, "AXChildren", limit=limit)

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
    expected_window_title: str = "",
    max_nodes: int = 120,
    max_depth: int = 8,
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
            expected_window_title=expected_window_title,
            max_nodes=max_nodes,
            max_depth=max_depth,
            timeout_ms=timeout_ms,
            max_chars=max_chars,
            is_protected_title=is_protected_title,
        )
    except Exception:
        return ""
