"""MySky Skydive-17 line-oriented desktop-control DSL and lossless `DesktopAction` codec.

Supports the 17 atomic desktop-control and session flow-control primitives plus `<|silent|>`:

1. Mouse & pointer (5):
   - `move X,Y [SPEED]` / `move +DX,-DY [SPEED]`
   - `click [left|right|middle]`
   - `drag [left|right|middle]`
   - `scroll DY[,DX]` (`DY < 0` scrolls DOWN, `DY > 0` scrolls UP)
   - `angle DEGREES` (`[-360, 360]`)
2. Keyboard & typing (5):
   - `press <KEY|CHAR>`
   - `hold <KEY|left|right|middle>`
   - `release` (clears all active holds/drags)
   - `text <RAW_SINGLE_LINE_UTF8>`
   - `hotkey <SYMBOLIC_NAME>`
3. Timing, safety review, inspection & flow control (7):
   - `sleep [MS]`
   - `wait TIMESTAMP`
   - `confirm MS X,Y [: TEXT]`
   - `confirm cancel`
   - `inspect`
   - `stop`
   - `hangup`

Numeric fields tolerate finite floats (e.g. `move 498.0,731.0`, `scroll -3.0`, `sleep 500.0`)
rounded to integers while strictly rejecting `NaN`, `Inf`, out-of-range coordinates, and
unbalanced `hold`/`drag` sequences.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal, cast

from .protocol import (
    COORD_MAX,
    COORD_MIN,
    MODIFIER_KEYS,
    ActionKind,
    ActionRisk,
    DesktopAction,
    NormCoord,
    ProtocolError,
    clamp_scroll,
    format_platform_os_label,
    normalize_key_name,
    parse_canonical_hotkey,
    sanitize_ax_tree_for_prompt,
)
from .safety import RISKY_HOTKEY_COMBOS, RISKY_TEXT_TOKENS

SKYDIVE_DSL_VERSION = "skydive.compact.17"
SKYDIVE_SCROLL_PARSE_LIMIT = 100
SKYDIVE_SLEEP_MAX_MS = 30_000
SKYDIVE_WAIT_MAX_SECONDS = 4_102_444_800.0
SKYDIVE_CONFIRM_MIN_MS = 100
SKYDIVE_CONFIRM_MAX_MS = 60_000

MouseButton = Literal["left", "right", "middle"]
MOUSE_BUTTONS: frozenset[str] = frozenset({"left", "right", "middle"})


class SkydiveVerb(str, Enum):
    """Exact 17 desktop-control and session flow-control primitives."""

    # 1. Mouse & pointer (5)
    MOVE = "move"
    CLICK = "click"
    DRAG = "drag"
    SCROLL = "scroll"
    ANGLE = "angle"
    # 2. Keyboard & typing (5)
    PRESS = "press"
    HOLD = "hold"
    RELEASE = "release"
    TEXT = "text"
    HOTKEY = "hotkey"
    # 3. Timing, safety review, inspection & flow control (7)
    SLEEP = "sleep"
    WAIT = "wait"
    CONFIRM = "confirm"
    CONFIRM_CANCEL = "confirm cancel"
    INSPECT = "inspect"
    STOP = "stop"
    HANGUP = "hangup"


SKYDIVE_NAMED_KEYS: frozenset[str] = frozenset(
    {
        "enter",
        "return",
        "backspace",
        "delete",
        "tab",
        "escape",
        "esc",
        "space",
        "up",
        "down",
        "left",
        "right",
        "home",
        "end",
        "pageup",
        "pagedown",
        "help",
        "capslock",
        "insert",
        "printscreen",
        *(f"f{i}" for i in range(1, 21)),
    }
)

SKYDIVE_HOLD_MODIFIERS: frozenset[str] = frozenset(
    {"cmd", "ctrl", "alt", "option", "shift", "fn", "win"}
)

SKYDIVE_SYMBOLIC_HOTKEYS: frozenset[str] = frozenset(
    {
        "spotlight",
        "spotlight_window",
        "space_left",
        "space_right",
        "mission_control",
        "show_desktop",
        "application_windows",
        "next_input_source",
        "previous_input_source",
        "screenshot",
        "screenshot_region",
        "screenshot_to_clipboard",
        "screenshot_region_to_clipboard",
        "focus_menu_bar",
        "focus_dock",
        "focus_toolbar",
        "focus_next_window",
        "focus_next_control",
        "focus_status_menus",
        "focus_floating_windows",
        "focus_drawer",
        "toggle_dock_autohide",
        "character_viewer",
        "look_up_word",
        "zoom_in",
        "zoom_out",
        "toggle_zoom",
        "toggle_zoom_smoothing",
        "invert_screen",
        "toggle_voice_over",
        "show_accessibility_controls",
        "toggle_contrast_increase",
        "toggle_contrast_decrease",
        "launchpad",
    }
)

_MACOS_SYMBOLIC_HOTKEYS: dict[str, tuple[str, ...]] = {
    "spotlight": ("cmd", "space"),
    "spotlight_window": ("cmd", "alt", "space"),
    "space_left": ("ctrl", "left"),
    "space_right": ("ctrl", "right"),
    "mission_control": ("ctrl", "up"),
    "show_desktop": ("f11",),
    "application_windows": ("ctrl", "down"),
    "next_input_source": ("ctrl", "space"),
    "previous_input_source": ("ctrl", "alt", "space"),
    "screenshot": ("cmd", "shift", "3"),
    "screenshot_region": ("cmd", "shift", "4"),
    "screenshot_to_clipboard": ("cmd", "ctrl", "shift", "3"),
    "screenshot_region_to_clipboard": ("cmd", "ctrl", "shift", "4"),
    "focus_menu_bar": ("ctrl", "f2"),
    "focus_dock": ("ctrl", "f3"),
    "focus_toolbar": ("ctrl", "f5"),
    "focus_next_window": ("cmd", "`"),
    "focus_next_control": ("ctrl", "f7"),
    "focus_status_menus": ("ctrl", "f8"),
    "focus_floating_windows": ("ctrl", "f6"),
    "toggle_dock_autohide": ("cmd", "alt", "d"),
    "character_viewer": ("ctrl", "cmd", "space"),
    "look_up_word": ("ctrl", "cmd", "d"),
    "zoom_in": ("cmd", "plus"),
    "zoom_out": ("cmd", "minus"),
    "toggle_zoom": ("cmd", "alt", "8"),
    "toggle_voice_over": ("cmd", "f5"),
    "show_accessibility_controls": ("cmd", "alt", "f5"),
    "launchpad": ("f4",),
}

_LINUX_SYMBOLIC_HOTKEYS: dict[str, tuple[str, ...]] = {
    "spotlight": ("super",),
    "spotlight_window": ("super",),
    "space_left": ("ctrl", "alt", "left"),
    "space_right": ("ctrl", "alt", "right"),
    "mission_control": ("super",),
    "show_desktop": ("ctrl", "alt", "d"),
    "application_windows": ("alt", "tab"),
    "next_input_source": ("ctrl", "space"),
    "previous_input_source": ("ctrl", "alt", "space"),
    "screenshot": ("printscreen",),
    "screenshot_region": ("shift", "printscreen"),
    "screenshot_to_clipboard": ("ctrl", "printscreen"),
    "screenshot_region_to_clipboard": ("ctrl", "shift", "printscreen"),
    "focus_next_window": ("alt", "tab"),
    "zoom_in": ("ctrl", "plus"),
    "zoom_out": ("ctrl", "minus"),
    "launchpad": ("super",),
}

SKYDIVE_17_SYSTEM_PROMPT = (
    "You are MySky, a precise real-time desktop vision-action controller. "
    "Given the current desktop view and user goal, output ONLY raw Skydive-17 command line(s) "
    "— one command per line, with no prose and no code fences.\n"
    "Coordinates: normalized X,Y in [0, 1000] where (0,0) is top-left and (1000,1000) is "
    "bottom-right.\n"
    "Scroll sign (CRITICAL — wheel delta, NOT CSS scrollY): POSITIVE DY (`scroll 5` or "
    "`scroll +5`) scrolls UP toward the TOP of the page; NEGATIVE DY (`scroll -5`) scrolls "
    "DOWN toward the BOTTOM of the page.\n"
    "Apps vs websites (CRITICAL):\n"
    "- Native desktop app (Calculator/计算器, TextEdit/文本编辑, Notes/备忘录, Terminal/终端, "
    "Safari, Finder, Calendar, Settings): launch or activate/focus via `hotkey spotlight` -> "
    "`sleep 300` -> `text <app>` -> `press enter` (do NOT open a browser tab for a desktop app).\n"
    "- Website or web service (Xiaohongshu/小红书, Bilibili/B站, Zhihu/知乎, GitHub, Taobao, "
    "Google, Baidu, any URL): if a browser (Chrome/Safari/Edge/Firefox) is ALREADY the "
    "`Foreground window`, NEVER use Spotlight — open a new tab (`hold cmd` -> `press t` -> "
    "`release` on macOS; `hold ctrl` -> `press t` -> `release` on Linux) or focus the address "
    "bar (`cmd+l` / `ctrl+l`), then type the `https://...` URL and `press enter`. If the "
    "browser is NOT the `Foreground window` (even if visible behind/beside another app), NEVER "
    "send browser shortcuts directly — first focus it by clicking a safe area of its visible "
    "window (title/tab/address bar) or activating it via Spotlight (`Google Chrome`/`Safari`).\n"
    "Window focus (CRITICAL — visible on screen != focused): Before ANY keyboard shortcut "
    "(`cmd+t`, `cmd+l`, `cmd+w`, etc.) or `text`, ALWAYS verify `Foreground window:`. If the "
    "target app is not the current `Foreground window`, focus/activate it first (click its "
    "visible window or use Spotlight `open_app`), then send shortcuts on the next turn. If the "
    "previous action left the screen and foreground unchanged, do NOT loop `sleep`/`wait` — "
    "re-check `Foreground window` and recover with focus/click/open_app.\n"
    "Shortcuts by OS (CRITICAL): on macOS (darwin), ALWAYS use `cmd` (NEVER `ctrl`) for "
    "browser/app shortcuts (`cmd+t` new tab, `cmd+l` address bar, `cmd+a` select all, "
    "`cmd+c`/`cmd+v` copy/paste, `cmd+w` close tab); on Linux/Windows, use `ctrl`.\n"
    "Completion (CRITICAL): Check the current screenshot and recent commands before acting. "
    "Once the user's goal is visibly complete on screen (e.g. the requested app or website "
    "is already open, or the requested action succeeded), IMMEDIATELY output `stop` — do NOT "
    "repeat `sleep`/`wait` or redundant actions on an already-settled screen.\n"
    "Rules: Emit ONE atomic action per turn (do not chain click/hotkey and text in one turn; "
    "focus first, then type on the next turn). Always `move X,Y` before `click` or `drag`. "
    "Key combos use `hold <MOD>` -> `press <KEY>` -> `release`. Always `release` every "
    "`hold`/`drag` before turn end. Before any destructive or irreversible action (delete, "
    "erase, close unsaved, pay, send), emit `confirm 3000 X,Y : <short reason>` first. "
    "Output `<|silent|>` only during passive monitoring when no action is needed.\n"
    "Commands (17 primitives + <|silent|>):\n"
    "move X,Y [SPEED] | move +DX,-DY [SPEED] | click [left|right] | "
    "drag | scroll DY[,DX] | angle DEGREES | press <KEY|CHAR> | "
    "hold <KEY> | release | text <RAW_SINGLE_LINE_UTF8> | "
    "hotkey <SYMBOLIC_NAME> | sleep [MS] | wait TIMESTAMP | "
    "confirm MS X,Y [: TEXT] | confirm cancel | inspect | stop | hangup | <|silent|>\n"
    "Examples:\n"
    "move 420,310\n"
    "click\n"
    "---\n"
    "hotkey spotlight\n"
    "sleep 300\n"
    "text Calculator\n"
    "press enter\n"
    "---\n"
    "hold cmd\n"
    "press t\n"
    "release\n"
    "---\n"
    "scroll 5\n"
    "---\n"
    "scroll -5\n"
    "---\n"
    "stop"
)

_MOVE_RE = re.compile(
    r"^move(?:\s+|(?=[+-]?\d))(?P<x>[^\s,]+)\s*,\s*(?P<y>[^\s,]+)(?:\s+(?P<speed>\S+))?$",
    re.IGNORECASE,
)
_SCROLL_RE = re.compile(
    r"^scroll(?:\s+|(?=[+-]?\d))(?P<dy>[^\s,]+)(?:\s*,\s*(?P<dx>[^\s,]+))?$",
    re.IGNORECASE,
)
_SLEEP_RE = re.compile(r"^sleep(?:(?:\s+|(?=[+-]?\d))(?P<ms>\S+))?$", re.IGNORECASE)
_WAIT_RE = re.compile(r"^wait\s+(?P<ts>\S+)$", re.IGNORECASE)
_ANGLE_RE = re.compile(r"^angle\s+(?P<deg>\S+)$", re.IGNORECASE)
_CONFIRM_RE = re.compile(
    r"^confirm\s+(?P<ms>\S+)\s+(?P<x>[^\s,]+)\s*,\s*(?P<y>[^\s,:]+)(?:\s*:\s*(?P<text>.*))?$",
    re.IGNORECASE,
)


def _parse_finite_float(raw: str, *, label: str) -> float:
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ProtocolError(f"Invalid numeric value for {label}: {raw!r}") from exc
    if not math.isfinite(val):
        raise ProtocolError(f"{label} must be finite, got {raw!r}")
    return val


def _parse_finite_int(raw: str, *, label: str, min_val: int, max_val: int) -> int:
    val = _parse_finite_float(raw, label=label)
    if not (min_val <= val <= max_val):
        raise ProtocolError(f"{label} ({val}) out of bounds [{min_val}, {max_val}]")
    rounded = round(val)
    if not (min_val <= rounded <= max_val):
        raise ProtocolError(f"{label} ({rounded}) out of bounds [{min_val}, {max_val}]")
    return rounded


def _canonical_skydive_key(raw: str) -> str:
    cleaned = raw.strip().lower()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        raise ProtocolError(f"Invalid Skydive key token: {raw!r}")
    if cleaned in {"option", "fn", "win"}:
        return cleaned
    norm = normalize_key_name(cleaned)
    if norm == "esc":
        return "escape"
    return norm


def _is_valid_press_or_hold_key(key: str, *, allow_mouse: bool = False) -> bool:
    if allow_mouse and key in MOUSE_BUTTONS:
        return True
    if key in SKYDIVE_HOLD_MODIFIERS or key in MODIFIER_KEYS or key in SKYDIVE_NAMED_KEYS:
        return True
    return len(key) == 1 and key.isascii() and key.isprintable() and not key.isspace()


def _is_linux_platform(platform_os: str) -> bool:
    low = (platform_os or "").strip().lower()
    return low in {"linux", "x11", "ubuntu", "debian", "fedora", "arch"}


def _select_all_modifier(platform_os: str) -> str:
    low = (platform_os or "").strip().lower()
    if low in {"macos", "darwin", "osx"}:
        return "cmd"
    return "ctrl"


def _is_destructive_action(action: DesktopAction) -> bool:
    if action.risk == "destructive":
        return True
    if action.kind is ActionKind.HOTKEY and action.keys:
        try:
            combo = frozenset(parse_canonical_hotkey(action.keys))
        except ProtocolError:
            combo = frozenset()
        if combo in RISKY_HOTKEY_COMBOS:
            return True
    if action.kind is ActionKind.TYPE_TEXT:
        low = action.text.lower()
        if any(tok in low for tok in RISKY_TEXT_TOKENS):
            return True
    return False


@dataclass(frozen=True)
class SkydiveCommand:
    """Single parsed command in the Skydive-17 line-oriented DSL."""

    verb: SkydiveVerb
    x: int | None = None
    y: int | None = None
    relative: bool = False
    speed: float | None = None
    button: MouseButton = "left"
    dy: int = 0
    dx: int = 0
    degrees: float = 0.0
    key: str = ""
    text: str = ""
    symbolic_name: str = ""
    duration_ms: int = 0
    timestamp: float = 0.0

    def to_line(self) -> str:
        """Render command into a canonical Skydive-17 line."""
        v = self.verb
        if v is SkydiveVerb.MOVE:
            if self.x is None or self.y is None:
                raise ProtocolError("move requires x and y")
            if self.relative:
                xs = f"{self.x:+d}"
                ys = f"{self.y:+d}"
            else:
                xs = str(self.x)
                ys = str(self.y)
            if self.speed is not None:
                sp = int(self.speed) if float(self.speed).is_integer() else self.speed
                return f"move {xs},{ys} {sp}"
            return f"move {xs},{ys}"
        if v is SkydiveVerb.CLICK:
            return "click" if self.button == "left" else f"click {self.button}"
        if v is SkydiveVerb.DRAG:
            return "drag" if self.button == "left" else f"drag {self.button}"
        if v is SkydiveVerb.SCROLL:
            if self.dx:
                return f"scroll {self.dy},{self.dx}"
            return f"scroll {self.dy}"
        if v is SkydiveVerb.ANGLE:
            deg = int(self.degrees) if float(self.degrees).is_integer() else self.degrees
            return f"angle {deg}"
        if v is SkydiveVerb.PRESS:
            return f"press {self.key}"
        if v is SkydiveVerb.HOLD:
            return f"hold {self.key}"
        if v is SkydiveVerb.RELEASE:
            return "release"
        if v is SkydiveVerb.TEXT:
            return f"text {self.text}"
        if v is SkydiveVerb.HOTKEY:
            return f"hotkey {self.symbolic_name}"
        if v is SkydiveVerb.SLEEP:
            return f"sleep {self.duration_ms}" if self.duration_ms > 0 else "sleep"
        if v is SkydiveVerb.WAIT:
            ts = int(self.timestamp) if float(self.timestamp).is_integer() else self.timestamp
            return f"wait {ts}"
        if v is SkydiveVerb.CONFIRM:
            if self.x is None or self.y is None:
                raise ProtocolError("confirm requires x and y")
            base = f"confirm {self.duration_ms} {self.x},{self.y}"
            return f"{base} : {self.text}" if self.text else base
        if v is SkydiveVerb.CONFIRM_CANCEL:
            return "confirm cancel"
        if v is SkydiveVerb.INSPECT:
            return "inspect"
        if v is SkydiveVerb.STOP:
            return "stop"
        if v is SkydiveVerb.HANGUP:
            return "hangup"
        raise ProtocolError(f"Unsupported Skydive verb: {v!r}")


@dataclass(frozen=True)
class SkydiveProgram:
    """Validated multi-line sequence of Skydive-17 commands (or `<|silent|>`)."""

    commands: tuple[SkydiveCommand, ...]
    silent: bool = False

    def to_text(self) -> str:
        if self.silent:
            return "<|silent|>"
        return "\n".join(cmd.to_line() for cmd in self.commands)

    def has_confirm(self) -> bool:
        return any(c.verb is SkydiveVerb.CONFIRM for c in self.commands)

    def primary_move_target(self) -> NormCoord | None:
        """Return the last absolute pointer position resolved from `move` commands."""
        cur: NormCoord | None = None
        for cmd in self.commands:
            if cmd.verb is SkydiveVerb.MOVE and cmd.x is not None and cmd.y is not None:
                if not cmd.relative:
                    cur = NormCoord(cmd.x, cmd.y)
                elif cur is not None:
                    cur = NormCoord(cur.x + cmd.x, cur.y + cmd.y)
        return cur

    def click_summary(self) -> tuple[MouseButton, int] | None:
        clicks = [c for c in self.commands if c.verb is SkydiveVerb.CLICK]
        if not clicks:
            return None
        return clicks[0].button, len(clicks)

    def scroll_deltas(self) -> tuple[int, int] | None:
        scrolls = [c for c in self.commands if c.verb is SkydiveVerb.SCROLL]
        if not scrolls:
            return None
        return sum(c.dx for c in scrolls), sum(c.dy for c in scrolls)

    def hotkey_combo(self) -> tuple[str, ...] | None:
        """Extract canonical hotkey tuple from pure `hold* + press + release` or single `press`."""
        non_confirm = [c for c in self.commands if c.verb is not SkydiveVerb.CONFIRM]
        if not non_confirm:
            return None
        if len(non_confirm) == 1 and non_confirm[0].verb is SkydiveVerb.PRESS:
            return parse_canonical_hotkey([non_confirm[0].key])
        if (
            len(non_confirm) >= 3
            and non_confirm[-1].verb is SkydiveVerb.RELEASE
            and non_confirm[-2].verb is SkydiveVerb.PRESS
            and all(c.verb is SkydiveVerb.HOLD for c in non_confirm[:-2])
        ):
            mods = [normalize_key_name(c.key) for c in non_confirm[:-2]]
            primary = normalize_key_name(non_confirm[-2].key)
            if all(m in MODIFIER_KEYS for m in mods):
                return parse_canonical_hotkey([*mods, primary])
        return None


def _parse_zero_arg_or_text_line(line: str, lower: str) -> SkydiveCommand | None:
    if lower == "release":
        return SkydiveCommand(verb=SkydiveVerb.RELEASE)
    if lower.startswith("release "):
        raise ProtocolError("release takes no arguments and clears all holds")
    if lower == "inspect":
        return SkydiveCommand(verb=SkydiveVerb.INSPECT)
    if lower == "stop":
        return SkydiveCommand(verb=SkydiveVerb.STOP)
    if lower == "hangup":
        return SkydiveCommand(verb=SkydiveVerb.HANGUP)
    if lower == "confirm cancel":
        return SkydiveCommand(verb=SkydiveVerb.CONFIRM_CANCEL)
    if lower.startswith("text "):
        payload = line[5:]
        if not payload:
            raise ProtocolError("text command requires non-empty string payload")
        if "\n" in payload or "\r" in payload:
            raise ProtocolError("text payload must be a single line")
        try:
            payload.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ProtocolError("text payload contains invalid UTF-8 surrogate") from exc
        return SkydiveCommand(verb=SkydiveVerb.TEXT, text=payload)
    return None


def _parse_pointer_line(line: str, lower: str, raw_line: str) -> SkydiveCommand | None:
    if lower == "click" or lower.startswith("click "):
        parts = lower.split()
        if len(parts) == 1:
            return SkydiveCommand(verb=SkydiveVerb.CLICK, button="left")
        if len(parts) == 2 and parts[1] in MOUSE_BUTTONS:
            return SkydiveCommand(verb=SkydiveVerb.CLICK, button=cast(MouseButton, parts[1]))
        raise ProtocolError(f"Invalid click syntax: {raw_line!r}")

    if lower == "drag" or lower.startswith("drag "):
        parts = lower.split()
        if len(parts) == 1:
            return SkydiveCommand(verb=SkydiveVerb.DRAG, button="left")
        if len(parts) == 2 and parts[1] in MOUSE_BUTTONS:
            return SkydiveCommand(verb=SkydiveVerb.DRAG, button=cast(MouseButton, parts[1]))
        raise ProtocolError(f"Invalid drag syntax: {raw_line!r}")

    m = _MOVE_RE.match(line)
    if m:
        raw_x, raw_y = m.group("x"), m.group("y")
        both_signed = raw_x.startswith(("+", "-")) and raw_y.startswith(("+", "-"))
        is_rel = both_signed or raw_x.startswith("+") or raw_y.startswith("+")
        min_v = -COORD_MAX if is_rel else COORD_MIN
        x = _parse_finite_int(raw_x, label="move X", min_val=min_v, max_val=COORD_MAX)
        y = _parse_finite_int(raw_y, label="move Y", min_val=min_v, max_val=COORD_MAX)
        speed_val: float | None = None
        if m.group("speed") is not None:
            speed_val = _parse_finite_float(m.group("speed"), label="move SPEED")
            if speed_val < 1.0:
                raise ProtocolError(f"move SPEED must be >= 1, got {speed_val!r}")
        return SkydiveCommand(verb=SkydiveVerb.MOVE, x=x, y=y, relative=is_rel, speed=speed_val)

    m = _SCROLL_RE.match(line)
    if m:
        dy = _parse_finite_int(
            m.group("dy"),
            label="scroll DY",
            min_val=-SKYDIVE_SCROLL_PARSE_LIMIT,
            max_val=SKYDIVE_SCROLL_PARSE_LIMIT,
        )
        dx = (
            _parse_finite_int(
                m.group("dx"),
                label="scroll DX",
                min_val=-SKYDIVE_SCROLL_PARSE_LIMIT,
                max_val=SKYDIVE_SCROLL_PARSE_LIMIT,
            )
            if m.group("dx") is not None
            else 0
        )
        return SkydiveCommand(verb=SkydiveVerb.SCROLL, dy=dy, dx=dx)

    m = _ANGLE_RE.match(line)
    if m:
        deg = _parse_finite_float(m.group("deg"), label="angle")
        if not (-360.0 <= deg <= 360.0):
            raise ProtocolError(f"angle must be in [-360, 360], got {deg!r}")
        return SkydiveCommand(verb=SkydiveVerb.ANGLE, degrees=deg)

    return None


def _parse_keyboard_line(line: str, lower: str, raw_line: str) -> SkydiveCommand | None:
    if lower.startswith("press "):
        rest = line[6:].strip()
        if not rest or any(ch.isspace() for ch in rest):
            raise ProtocolError(f"press expects a single key/char token: {raw_line!r}")
        key = _canonical_skydive_key(rest)
        if not _is_valid_press_or_hold_key(key, allow_mouse=False):
            raise ProtocolError(f"Unsupported press key: {rest!r}")
        return SkydiveCommand(verb=SkydiveVerb.PRESS, key=key)

    if lower.startswith("hold "):
        rest = line[5:].strip()
        if not rest or any(ch.isspace() for ch in rest):
            raise ProtocolError(f"hold expects a single key or mouse button: {raw_line!r}")
        key = _canonical_skydive_key(rest)
        if not _is_valid_press_or_hold_key(key, allow_mouse=True):
            raise ProtocolError(f"Unsupported hold target: {rest!r}")
        return SkydiveCommand(verb=SkydiveVerb.HOLD, key=key)

    if lower.startswith("hotkey "):
        sym = line[7:].strip().lower()
        if sym not in SKYDIVE_SYMBOLIC_HOTKEYS:
            raise ProtocolError(
                f"Unknown Skydive symbolic hotkey {sym!r}; use hold+press+release for key combos"
            )
        return SkydiveCommand(verb=SkydiveVerb.HOTKEY, symbolic_name=sym)

    return None


def _parse_timing_confirm_line(line: str) -> SkydiveCommand | None:
    m = _SLEEP_RE.match(line)
    if m:
        ms = (
            _parse_finite_int(
                m.group("ms"), label="sleep ms", min_val=0, max_val=SKYDIVE_SLEEP_MAX_MS
            )
            if m.group("ms") is not None
            else 500
        )
        return SkydiveCommand(verb=SkydiveVerb.SLEEP, duration_ms=ms)

    m = _WAIT_RE.match(line)
    if m:
        ts = _parse_finite_float(m.group("ts"), label="wait timestamp")
        if not (0.0 <= ts <= SKYDIVE_WAIT_MAX_SECONDS):
            raise ProtocolError(
                f"wait timestamp out of valid finite range [0, {SKYDIVE_WAIT_MAX_SECONDS:g}]: {ts!r}"
            )
        return SkydiveCommand(verb=SkydiveVerb.WAIT, timestamp=ts)

    m = _CONFIRM_RE.match(line)
    if m:
        ms = _parse_finite_int(
            m.group("ms"),
            label="confirm ms",
            min_val=SKYDIVE_CONFIRM_MIN_MS,
            max_val=SKYDIVE_CONFIRM_MAX_MS,
        )
        x = _parse_finite_int(m.group("x"), label="confirm X", min_val=COORD_MIN, max_val=COORD_MAX)
        y = _parse_finite_int(m.group("y"), label="confirm Y", min_val=COORD_MIN, max_val=COORD_MAX)
        note = (m.group("text") or "").strip()[:160]
        return SkydiveCommand(verb=SkydiveVerb.CONFIRM, duration_ms=ms, x=x, y=y, text=note)

    return None


def parse_skydive_line(raw_line: str) -> SkydiveCommand:
    """Parse a single non-empty Skydive-17 command line with float coordinate tolerance."""
    line = raw_line.strip()
    if not line:
        raise ProtocolError("Empty Skydive command line")
    if "\x00" in line:
        raise ProtocolError("Skydive command must not contain NUL bytes")

    lower = line.lower()
    cmd = (
        _parse_zero_arg_or_text_line(line, lower)
        or _parse_pointer_line(line, lower, raw_line)
        or _parse_keyboard_line(line, lower, raw_line)
        or _parse_timing_confirm_line(line)
    )
    if cmd is not None:
        return cmd
    raise ProtocolError(f"Unsupported or malformed Skydive-17 command: {raw_line!r}")


def parse_skydive_program(
    raw_text: str,
    *,
    allow_markdown_fence: bool = False,
    require_balanced_release: bool = True,
) -> SkydiveProgram:
    """Parse and validate a multi-line Skydive-17 program (or standalone `<|silent|>`)."""
    text = (raw_text or "").strip()
    if not text:
        raise ProtocolError("Empty Skydive DSL output")
    if allow_markdown_fence and text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()

    if text.lower() == "<|silent|>":
        return SkydiveProgram(commands=(), silent=True)

    raw_lines = [ln for ln in text.splitlines() if ln.strip()]
    if not raw_lines:
        raise ProtocolError("Empty Skydive DSL output")

    cmds: list[SkydiveCommand] = []
    held: set[str] = set()
    for ln in raw_lines:
        cmd = parse_skydive_line(ln)
        if cmd.verb is SkydiveVerb.HOLD:
            held.add(cmd.key)
        elif cmd.verb is SkydiveVerb.DRAG:
            held.add(f"drag:{cmd.button}")
        elif cmd.verb is SkydiveVerb.RELEASE:
            held.clear()
        elif cmd.verb is SkydiveVerb.PRESS:
            if cmd.key in held:
                raise ProtocolError(
                    f"Cannot press {cmd.key!r} while it is currently held; call release first"
                )
        elif cmd.verb in {SkydiveVerb.TEXT, SkydiveVerb.HOTKEY, SkydiveVerb.CONFIRM} and held:
            raise ProtocolError(
                f"{cmd.verb.value} requires release before executing (active holds: {sorted(held)})"
            )
        cmds.append(cmd)

    if require_balanced_release and held:
        raise ProtocolError(f"Unbalanced hold/drag without trailing release: {sorted(held)}")

    return SkydiveProgram(commands=tuple(cmds))


def _map_symbolic_hotkey(symbolic_name: str, platform_os: str) -> tuple[str, ...] | None:
    if _is_linux_platform(platform_os):
        return _LINUX_SYMBOLIC_HOTKEYS.get(symbolic_name) or _MACOS_SYMBOLIC_HOTKEYS.get(
            symbolic_name
        )
    return _MACOS_SYMBOLIC_HOTKEYS.get(symbolic_name)


def _extract_typed_text(
    non_confirm: Sequence[SkydiveCommand],
) -> tuple[str, bool]:
    """Validate and extract `(text, replace)` from a `text`-bearing Skydive command sequence."""
    first_text_idx = next(
        idx for idx, cmd in enumerate(non_confirm) if cmd.verb is SkydiveVerb.TEXT
    )
    prefix = non_confirm[:first_text_idx]
    body = non_confirm[first_text_idx:]

    replace = False
    held: set[str] = set()
    for cmd in prefix:
        if cmd.verb is SkydiveVerb.HOLD:
            mod = normalize_key_name(cmd.key)
            if mod not in {"cmd", "ctrl"}:
                raise ProtocolError(
                    f"Unsupported hold {cmd.key!r} before text; only cmd/ctrl select-all is valid"
                )
            held.add(mod)
        elif cmd.verb is SkydiveVerb.PRESS:
            key = normalize_key_name(cmd.key)
            if key == "a" and held in ({"cmd"}, {"ctrl"}):
                replace = True
            elif not held and replace and key in {"backspace", "delete"}:
                continue
            else:
                raise ProtocolError(f"Unexpected press {cmd.key!r} before text command")
        elif cmd.verb is SkydiveVerb.RELEASE:
            held.clear()
        elif cmd.verb is SkydiveVerb.SLEEP:
            continue
        else:
            raise ProtocolError(
                f"Cannot combine '{cmd.verb.value}' with 'text' in a single DesktopAction"
            )

    parts: list[str] = []
    for cmd in body:
        if cmd.verb is SkydiveVerb.TEXT:
            parts.append(cmd.text)
        elif cmd.verb is SkydiveVerb.PRESS and normalize_key_name(cmd.key) == "enter":
            parts.append("\n")
        elif cmd.verb is SkydiveVerb.SLEEP:
            continue
        else:
            raise ProtocolError(
                f"Cannot combine '{cmd.verb.value}' after 'text' in a single DesktopAction"
            )

    # Collapse `["line1", "\n", "line2"]` cleanly while avoiding spurious trailing newline
    # if the model emitted a standalone trailing `press enter`.
    joined_segments: list[str] = []
    idx = 0
    while idx < len(parts):
        if parts[idx] == "\n":
            if idx + 1 < len(parts):
                joined_segments.append("\n")
        else:
            joined_segments.append(parts[idx])
        idx += 1
    text = "".join(joined_segments)
    if not text:
        raise ProtocolError("Skydive text program yielded empty text")
    return text, replace


def _wait_timestamp_to_ms(ts: float) -> int:
    if not math.isfinite(ts) or not (0.0 <= ts <= SKYDIVE_WAIT_MAX_SECONDS):
        raise ProtocolError(f"wait timestamp out of valid finite range: {ts!r}")
    delta_s = (ts - time.time()) if ts > 1_000_000_000.0 else ts
    scaled_ms = delta_s * 1000.0
    if not math.isfinite(scaled_ms):
        raise ProtocolError(f"wait timestamp overflowed milliseconds conversion: {ts!r}")
    return max(100, min(10_000, round(scaled_ms)))


@dataclass(frozen=True)
class _PointerTrace:
    cur_pos: NormCoord | None
    click_events: tuple[tuple[int, MouseButton, NormCoord], ...]
    drag_events: tuple[tuple[MouseButton, NormCoord, NormCoord | None], ...]
    scroll_pos: NormCoord | None


def _trace_pointer_events(
    non_confirm: Sequence[SkydiveCommand],
    *,
    initial_pos: NormCoord | None = None,
) -> _PointerTrace:
    cur_pos: NormCoord | None = initial_pos
    moved_in_program = False
    click_events: list[tuple[int, MouseButton, NormCoord]] = []
    drag_events: list[tuple[MouseButton, NormCoord, NormCoord | None]] = []
    active_drag: tuple[MouseButton, NormCoord] | None = None
    active_drag_end: NormCoord | None = None
    scroll_pos: NormCoord | None = None

    for idx, cmd in enumerate(non_confirm):
        if cmd.verb is SkydiveVerb.MOVE and cmd.x is not None and cmd.y is not None:
            if not cmd.relative:
                cur_pos = NormCoord(cmd.x, cmd.y)
                moved_in_program = True
            elif cur_pos is not None:
                cur_pos = NormCoord(cur_pos.x + cmd.x, cur_pos.y + cmd.y)
                moved_in_program = True
            if active_drag is not None and cur_pos is not None:
                active_drag_end = cur_pos
        elif cmd.verb is SkydiveVerb.CLICK:
            if cur_pos is None:
                raise ProtocolError("Skydive click requires a preceding move X,Y coordinate")
            click_events.append((idx, cmd.button, cur_pos))
        elif cmd.verb is SkydiveVerb.DRAG:
            if cur_pos is None:
                raise ProtocolError("Skydive drag requires a preceding move X,Y coordinate")
            active_drag = (cmd.button, cur_pos)
            active_drag_end = None
        elif cmd.verb is SkydiveVerb.RELEASE and active_drag is not None:
            drag_events.append((active_drag[0], active_drag[1], active_drag_end))
            active_drag = None
            active_drag_end = None
        elif cmd.verb is SkydiveVerb.SCROLL and moved_in_program:
            scroll_pos = cur_pos

    return _PointerTrace(
        cur_pos=cur_pos,
        click_events=tuple(click_events),
        drag_events=tuple(drag_events),
        scroll_pos=scroll_pos,
    )


def _convert_drag_program(
    non_confirm: Sequence[SkydiveCommand],
    trace: _PointerTrace,
    *,
    risk: ActionRisk,
    label: str,
) -> DesktopAction:
    verbs = [c.verb for c in non_confirm]
    disallowed = set(verbs) - {
        SkydiveVerb.MOVE,
        SkydiveVerb.DRAG,
        SkydiveVerb.RELEASE,
        SkydiveVerb.SLEEP,
    }
    if disallowed:
        raise ProtocolError(
            f"Cannot mix {[v.value for v in sorted(disallowed, key=lambda v: v.value)]} "
            "with drag in one DesktopAction"
        )
    if len(trace.drag_events) != 1 or verbs.count(SkydiveVerb.DRAG) != 1:
        raise ProtocolError("Skydive drag program must contain exactly one drag..release sequence")
    release_idx = next(idx for idx, c in enumerate(non_confirm) if c.verb is SkydiveVerb.RELEASE)
    trailing = [c for c in non_confirm[release_idx + 1 :] if c.verb is not SkydiveVerb.SLEEP]
    if trailing:
        raise ProtocolError(
            f"Unexpected trailing command '{trailing[0].verb.value}' after drag release"
        )
    drag_btn, drag_start, drag_end = trace.drag_events[0]
    if drag_btn != "left":
        raise ProtocolError(
            f"Unsupported drag button {drag_btn!r}; DesktopAction.DRAG only supports 'left'"
        )
    if drag_end is None:
        raise ProtocolError("Skydive drag requires a destination move X,Y before release")
    return DesktopAction(
        kind=ActionKind.DRAG,
        target=drag_start,
        end_target=drag_end,
        risk=risk,
        label=label,
    )


def _convert_spotlight_open_app(
    non_confirm: Sequence[SkydiveCommand],
    *,
    risk: ActionRisk,
    label: str,
) -> DesktopAction:
    allowed = {SkydiveVerb.HOTKEY, SkydiveVerb.SLEEP, SkydiveVerb.TEXT, SkydiveVerb.PRESS}
    if not {c.verb for c in non_confirm}.issubset(allowed):
        raise ProtocolError("Unsupported commands inside spotlight open_app sequence")

    phase = 0  # 0: before hotkey, 1: after hotkey/before text, 2: text, 3: after press enter
    app_parts: list[str] = []
    for cmd in non_confirm:
        if cmd.verb is SkydiveVerb.SLEEP:
            continue
        if cmd.verb is SkydiveVerb.HOTKEY:
            if phase != 0 or cmd.symbolic_name not in {"spotlight", "spotlight_window"}:
                raise ProtocolError(
                    "hotkey spotlight must appear once before text in open_app sequence"
                )
            phase = 1
        elif cmd.verb is SkydiveVerb.TEXT:
            if phase not in {1, 2}:
                raise ProtocolError("hotkey spotlight must precede text in open_app sequence")
            phase = 2
            if cmd.text.strip():
                app_parts.append(cmd.text.strip())
        elif cmd.verb is SkydiveVerb.PRESS:
            if phase != 2 or normalize_key_name(cmd.key) != "enter":
                raise ProtocolError(
                    f"Unexpected press {cmd.key!r} inside spotlight open_app sequence"
                )
            phase = 3
    app_text = " ".join(app_parts).strip()
    if not app_text:
        raise ProtocolError("Skydive spotlight open_app sequence requires app name")
    return DesktopAction(kind=ActionKind.OPEN_APP, text=app_text, risk=risk, label=label)


_FOCUS_HOTKEYS_BEFORE_TEXT: frozenset[tuple[str, ...]] = frozenset(
    {
        ("cmd", "t"),
        ("ctrl", "t"),
        ("cmd", "l"),
        ("ctrl", "l"),
        ("cmd", "f"),
        ("ctrl", "f"),
        ("cmd", "k"),
        ("ctrl", "k"),
    }
)


def _split_compound_text_prefix(
    non_confirm: Sequence[SkydiveCommand],
    first_text_idx: int,
) -> tuple[Sequence[SkydiveCommand], Sequence[SkydiveCommand]]:
    """Split a leading focus prefix from trailing text (including optional select-all)."""
    for idx in range(1, first_text_idx):
        cmd = non_confirm[idx]
        if cmd.verb is SkydiveVerb.HOLD and normalize_key_name(cmd.key) in {"cmd", "ctrl"}:
            tail = non_confirm[idx:]
            try:
                _, is_replace = _extract_typed_text(tail)
            except ProtocolError:
                continue
            if is_replace:
                return non_confirm[:idx], tail
    return non_confirm[:first_text_idx], non_confirm[first_text_idx:]


def _convert_leading_text_prefix(
    prefix: Sequence[SkydiveCommand],
    *,
    initial_pos: NormCoord | None,
    risk: ActionRisk,
    label: str,
) -> DesktopAction | None:
    """Convert an allowed single atomic focus prefix before `text`, or None if unsupported."""
    if not prefix:
        return None
    if all(
        (c.verb is SkydiveVerb.PRESS and normalize_key_name(c.key) == "enter")
        or c.verb is SkydiveVerb.SLEEP
        for c in prefix
    ) and any(c.verb is SkydiveVerb.PRESS for c in prefix):
        return DesktopAction(kind=ActionKind.HOTKEY, keys=("enter",), risk=risk, label=label)

    prefix_verbs = {c.verb for c in prefix}
    if (
        prefix_verbs <= {SkydiveVerb.MOVE, SkydiveVerb.CLICK, SkydiveVerb.SLEEP}
        and SkydiveVerb.CLICK in prefix_verbs
    ):
        prefix_trace = _trace_pointer_events(prefix, initial_pos=initial_pos)
        return _convert_click_program(prefix, prefix_trace, risk=risk, label=label)

    if prefix_verbs <= {SkydiveVerb.MOVE, SkydiveVerb.SLEEP} and SkydiveVerb.MOVE in prefix_verbs:
        prefix_trace = _trace_pointer_events(prefix, initial_pos=initial_pos)
        if prefix_trace.cur_pos is None:
            raise ProtocolError("Skydive move requires absolute X,Y coordinates")
        return DesktopAction(
            kind=ActionKind.MOVE,
            target=prefix_trace.cur_pos,
            risk=risk,
            label=label,
        )

    non_sleep = tuple(c for c in prefix if c.verb is not SkydiveVerb.SLEEP)
    if non_sleep:
        combo = SkydiveProgram(commands=non_sleep).hotkey_combo()
        if combo is not None and combo in _FOCUS_HOTKEYS_BEFORE_TEXT:
            return DesktopAction(kind=ActionKind.HOTKEY, keys=combo, risk=risk, label=label)

    return None


def _convert_text_program(
    non_confirm: Sequence[SkydiveCommand],
    *,
    initial_pos: NormCoord | None = None,
    risk: ActionRisk,
    label: str,
) -> DesktopAction:
    try:
        typed_text, replace_flag = _extract_typed_text(non_confirm)
        return DesktopAction(
            kind=ActionKind.TYPE_TEXT,
            text=typed_text,
            replace=replace_flag,
            risk=risk,
            label=label,
        )
    except ProtocolError as base_exc:
        first_text_idx = next(
            idx for idx, c in enumerate(non_confirm) if c.verb is SkydiveVerb.TEXT
        )
        if first_text_idx == 0:
            raise
        prefix, body = _split_compound_text_prefix(non_confirm, first_text_idx)
        # Validate the entire trailing text body before emitting the leading atomic action.
        _extract_typed_text(body)
        leading_action = _convert_leading_text_prefix(
            prefix, initial_pos=initial_pos, risk=risk, label=label
        )
        if leading_action is not None:
            return leading_action
        raise base_exc from None


def _convert_click_program(
    non_confirm: Sequence[SkydiveCommand],
    trace: _PointerTrace,
    *,
    risk: ActionRisk,
    label: str,
) -> DesktopAction:
    disallowed = {c.verb for c in non_confirm} - {
        SkydiveVerb.MOVE,
        SkydiveVerb.CLICK,
        SkydiveVerb.SLEEP,
    }
    if disallowed:
        raise ProtocolError(
            f"Cannot mix {[v.value for v in sorted(disallowed, key=lambda v: v.value)]} "
            "with click in one DesktopAction"
        )
    for _, btn, _ in trace.click_events:
        if btn not in {"left", "right"}:
            raise ProtocolError(
                f"Unsupported mouse click button {btn!r}; only 'left' and 'right' are supported"
            )
    last_click_idx = trace.click_events[-1][0]
    trailing = [c for c in non_confirm[last_click_idx + 1 :] if c.verb is not SkydiveVerb.SLEEP]
    if trailing:
        raise ProtocolError(f"Unexpected trailing command '{trailing[0].verb.value}' after click")
    if len(trace.click_events) == 1:
        _, btn, pos = trace.click_events[0]
        kind = ActionKind.RIGHT_CLICK if btn == "right" else ActionKind.CLICK
        return DesktopAction(kind=kind, target=pos, risk=risk, label=label)
    if len(trace.click_events) == 2:
        (idx1, btn1, pos1), (idx2, btn2, pos2) = trace.click_events
        if btn1 != "left" or btn2 != "left":
            raise ProtocolError("Multi-click is only supported for left-button double_click")
        if pos1 != pos2:
            raise ProtocolError(
                f"Cannot merge clicks at distinct coordinates {pos1} and {pos2} into one action"
            )
        between = non_confirm[idx1 + 1 : idx2]
        if any(c.verb is SkydiveVerb.MOVE for c in between):
            # Reject intervening pointer excursion away from pos1 between the two clicks.
            mid_pos = pos1
            for cmd in between:
                if cmd.verb is SkydiveVerb.MOVE and cmd.x is not None and cmd.y is not None:
                    mid_pos = (
                        NormCoord(mid_pos.x + cmd.x, mid_pos.y + cmd.y)
                        if cmd.relative
                        else NormCoord(cmd.x, cmd.y)
                    )
                    if mid_pos != pos1:
                        raise ProtocolError(
                            "Cannot merge clicks separated by a move to another coordinate"
                        )
        return DesktopAction(kind=ActionKind.DOUBLE_CLICK, target=pos1, risk=risk, label=label)
    raise ProtocolError(
        f"Unsupported multi-click count ({len(trace.click_events)}); "
        "at most 2 left clicks at the same coordinate are supported"
    )


def _convert_scroll_program(
    non_confirm: Sequence[SkydiveCommand],
    trace: _PointerTrace,
    *,
    risk: ActionRisk,
    label: str,
) -> DesktopAction:
    disallowed = {c.verb for c in non_confirm} - {
        SkydiveVerb.MOVE,
        SkydiveVerb.SCROLL,
        SkydiveVerb.SLEEP,
    }
    if disallowed:
        raise ProtocolError(
            f"Cannot mix {[v.value for v in sorted(disallowed, key=lambda v: v.value)]} "
            "with scroll in one DesktopAction"
        )
    scroll_indices = [i for i, c in enumerate(non_confirm) if c.verb is SkydiveVerb.SCROLL]
    trailing = [c for c in non_confirm[scroll_indices[-1] + 1 :] if c.verb is not SkydiveVerb.SLEEP]
    if trailing:
        raise ProtocolError(f"Unexpected trailing command '{trailing[0].verb.value}' after scroll")
    scrolls = [non_confirm[i] for i in scroll_indices]
    return DesktopAction(
        kind=ActionKind.SCROLL,
        target=trace.scroll_pos,
        delta_x=clamp_scroll(sum(c.dx for c in scrolls)),
        delta_y=clamp_scroll(sum(c.dy for c in scrolls)),
        risk=risk,
        label=label,
    )


def _convert_non_pointer_program(
    program: SkydiveProgram,
    non_confirm: Sequence[SkydiveCommand],
    trace: _PointerTrace,
    *,
    platform_os: str,
    risk: ActionRisk,
    label: str,
) -> DesktopAction:
    verbs = [c.verb for c in non_confirm]
    combo = program.hotkey_combo()
    if combo is not None:
        return DesktopAction(kind=ActionKind.HOTKEY, keys=combo, risk=risk, label=label)

    if len(non_confirm) == 1 and non_confirm[0].verb is SkydiveVerb.HOTKEY:
        sym = non_confirm[0].symbolic_name
        mapped = _map_symbolic_hotkey(sym, platform_os)
        if mapped is not None:
            return DesktopAction(kind=ActionKind.HOTKEY, keys=mapped, risk=risk, label=label or sym)
        return DesktopAction(kind=ActionKind.NOOP, reason=f"skydive_symbolic_hotkey:{sym}")

    if set(verbs).issubset({SkydiveVerb.MOVE, SkydiveVerb.SLEEP}) and SkydiveVerb.MOVE in verbs:
        if trace.cur_pos is None:
            raise ProtocolError("Skydive move requires absolute X,Y coordinates")
        return DesktopAction(kind=ActionKind.MOVE, target=trace.cur_pos, risk=risk, label=label)

    if set(verbs).issubset({SkydiveVerb.SLEEP, SkydiveVerb.WAIT}):
        total_ms = sum(c.duration_ms for c in non_confirm if c.verb is SkydiveVerb.SLEEP)
        for c in non_confirm:
            if c.verb is SkydiveVerb.WAIT:
                total_ms += _wait_timestamp_to_ms(c.timestamp)
        return DesktopAction(kind=ActionKind.WAIT, duration_ms=max(100, min(10_000, total_ms)))

    if set(verbs).issubset({SkydiveVerb.STOP, SkydiveVerb.HANGUP, SkydiveVerb.SLEEP}):
        reason = "skydive_hangup" if SkydiveVerb.HANGUP in verbs else "skydive_stop"
        return DesktopAction(kind=ActionKind.DONE, reason=reason)

    if (
        set(verbs).issubset({SkydiveVerb.RELEASE, SkydiveVerb.SLEEP})
        and SkydiveVerb.RELEASE in verbs
    ):
        return DesktopAction(kind=ActionKind.NOOP, reason="skydive_release")

    if len(non_confirm) == 1:
        only = non_confirm[0]
        if only.verb is SkydiveVerb.INSPECT:
            return DesktopAction(kind=ActionKind.NOOP, reason="skydive_inspect")
        if only.verb is SkydiveVerb.CONFIRM_CANCEL:
            return DesktopAction(kind=ActionKind.NOOP, reason="skydive_confirm_cancel")
        if only.verb is SkydiveVerb.ANGLE:
            return DesktopAction(kind=ActionKind.NOOP, reason=f"skydive_angle:{only.degrees:g}")

    raise ProtocolError(
        f"Cannot map Skydive-17 program to a single DesktopAction: {program.to_text()!r}"
    )


def skydive_program_to_desktop_action(
    program: SkydiveProgram,
    *,
    platform_os: str = "",
    initial_pos: NormCoord | None = None,
) -> DesktopAction:
    """Convert a parsed `SkydiveProgram` losslessly into a canonical `DesktopAction`."""
    if program.silent:
        return DesktopAction(kind=ActionKind.NOOP, reason="duplex_silent_gate")
    if not program.commands:
        raise ProtocolError("Empty Skydive DSL output")

    confirm_cmd = next((c for c in program.commands if c.verb is SkydiveVerb.CONFIRM), None)
    non_confirm = [c for c in program.commands if c.verb is not SkydiveVerb.CONFIRM]
    risk: ActionRisk = "destructive" if confirm_cmd is not None else "safe"
    label = confirm_cmd.text[:120] if (confirm_cmd is not None and confirm_cmd.text) else ""

    if not non_confirm:
        assert confirm_cmd is not None
        assert confirm_cmd.x is not None and confirm_cmd.y is not None
        return DesktopAction(
            kind=ActionKind.ASK,
            target=NormCoord(confirm_cmd.x, confirm_cmd.y),
            reason=confirm_cmd.text or "Confirmation required",
        )

    trace = _trace_pointer_events(non_confirm, initial_pos=initial_pos)
    verb_set = {c.verb for c in non_confirm}
    if SkydiveVerb.DRAG in verb_set:
        return _convert_drag_program(non_confirm, trace, risk=risk, label=label)
    if SkydiveVerb.HOTKEY in verb_set and SkydiveVerb.TEXT in verb_set:
        return _convert_spotlight_open_app(non_confirm, risk=risk, label=label)
    if SkydiveVerb.TEXT in verb_set:
        return _convert_text_program(non_confirm, initial_pos=initial_pos, risk=risk, label=label)
    if trace.click_events:
        return _convert_click_program(non_confirm, trace, risk=risk, label=label)
    if SkydiveVerb.SCROLL in verb_set:
        return _convert_scroll_program(non_confirm, trace, risk=risk, label=label)
    return _convert_non_pointer_program(
        program, non_confirm, trace, platform_os=platform_os, risk=risk, label=label
    )


def parse_skydive_to_desktop_action(
    raw_text: str,
    *,
    platform_os: str = "",
    initial_pos: NormCoord | None = None,
) -> DesktopAction:
    """Parse Skydive-17 line output and convert losslessly into a canonical `DesktopAction`."""
    program = parse_skydive_program(
        raw_text, allow_markdown_fence=True, require_balanced_release=True
    )
    return skydive_program_to_desktop_action(
        program, platform_os=platform_os, initial_pos=initial_pos
    )


def _text_to_skydive_cmds(raw_text: str) -> list[SkydiveCommand]:
    lines = raw_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: list[SkydiveCommand] = []
    for idx, seg in enumerate(lines):
        if seg:
            out.append(SkydiveCommand(verb=SkydiveVerb.TEXT, text=seg))
        if idx < len(lines) - 1:
            out.append(SkydiveCommand(verb=SkydiveVerb.PRESS, key="enter"))
    if not out:
        raise ProtocolError("Empty text payload cannot be rendered as Skydive text")
    return out


def desktop_action_to_skydive_program(
    action: DesktopAction,
    *,
    platform_os: str = "",
) -> SkydiveProgram:
    """Convert any canonical `DesktopAction` into a Skydive-17 program."""
    cmds: list[SkydiveCommand] = []
    k = action.kind
    is_destructive = _is_destructive_action(action)
    confirm_reason = " ".join((action.label or action.reason or k.value).split())[:120] or k.value

    def _maybe_confirm(coord: NormCoord | None) -> None:
        if is_destructive:
            cx, cy = (coord.x, coord.y) if coord is not None else (500, 500)
            cmds.append(
                SkydiveCommand(
                    verb=SkydiveVerb.CONFIRM,
                    duration_ms=3000,
                    x=cx,
                    y=cy,
                    text=confirm_reason,
                )
            )

    if k is ActionKind.CLICK and action.target is not None:
        cmds.append(SkydiveCommand(verb=SkydiveVerb.MOVE, x=action.target.x, y=action.target.y))
        _maybe_confirm(action.target)
        cmds.append(SkydiveCommand(verb=SkydiveVerb.CLICK, button="left"))
    elif k is ActionKind.DOUBLE_CLICK and action.target is not None:
        cmds.append(SkydiveCommand(verb=SkydiveVerb.MOVE, x=action.target.x, y=action.target.y))
        _maybe_confirm(action.target)
        cmds.append(SkydiveCommand(verb=SkydiveVerb.CLICK, button="left"))
        cmds.append(SkydiveCommand(verb=SkydiveVerb.CLICK, button="left"))
    elif k is ActionKind.RIGHT_CLICK and action.target is not None:
        cmds.append(SkydiveCommand(verb=SkydiveVerb.MOVE, x=action.target.x, y=action.target.y))
        _maybe_confirm(action.target)
        cmds.append(SkydiveCommand(verb=SkydiveVerb.CLICK, button="right"))
    elif k is ActionKind.MOVE and action.target is not None:
        cmds.append(SkydiveCommand(verb=SkydiveVerb.MOVE, x=action.target.x, y=action.target.y))
    elif k is ActionKind.DRAG and action.target is not None and action.end_target is not None:
        cmds.append(SkydiveCommand(verb=SkydiveVerb.MOVE, x=action.target.x, y=action.target.y))
        _maybe_confirm(action.target)
        cmds.append(SkydiveCommand(verb=SkydiveVerb.DRAG, button="left"))
        cmds.append(
            SkydiveCommand(verb=SkydiveVerb.MOVE, x=action.end_target.x, y=action.end_target.y)
        )
        cmds.append(SkydiveCommand(verb=SkydiveVerb.RELEASE))
    elif k is ActionKind.SCROLL:
        if action.target is not None:
            cmds.append(SkydiveCommand(verb=SkydiveVerb.MOVE, x=action.target.x, y=action.target.y))
        cmds.append(SkydiveCommand(verb=SkydiveVerb.SCROLL, dy=action.delta_y, dx=action.delta_x))
    elif k is ActionKind.TYPE_TEXT:
        if action.replace:
            mod = _select_all_modifier(platform_os)
            cmds.append(SkydiveCommand(verb=SkydiveVerb.HOLD, key=mod))
            cmds.append(SkydiveCommand(verb=SkydiveVerb.PRESS, key="a"))
            cmds.append(SkydiveCommand(verb=SkydiveVerb.RELEASE))
            cmds.append(SkydiveCommand(verb=SkydiveVerb.PRESS, key="backspace"))
        _maybe_confirm(action.target)
        cmds.extend(_text_to_skydive_cmds(action.text))
    elif k is ActionKind.HOTKEY and action.keys:
        _maybe_confirm(action.target)
        canon = parse_canonical_hotkey(action.keys)
        if len(canon) == 1:
            cmds.append(
                SkydiveCommand(verb=SkydiveVerb.PRESS, key=_canonical_skydive_key(canon[0]))
            )
        else:
            for mod in canon[:-1]:
                cmds.append(SkydiveCommand(verb=SkydiveVerb.HOLD, key=_canonical_skydive_key(mod)))
            cmds.append(
                SkydiveCommand(verb=SkydiveVerb.PRESS, key=_canonical_skydive_key(canon[-1]))
            )
            cmds.append(SkydiveCommand(verb=SkydiveVerb.RELEASE))
    elif k is ActionKind.OPEN_APP and action.text:
        _maybe_confirm(None)
        cmds.append(SkydiveCommand(verb=SkydiveVerb.HOTKEY, symbolic_name="spotlight"))
        cmds.append(SkydiveCommand(verb=SkydiveVerb.SLEEP, duration_ms=300))
        cmds.extend(_text_to_skydive_cmds(action.text))
        cmds.append(SkydiveCommand(verb=SkydiveVerb.PRESS, key="enter"))
    elif k is ActionKind.WAIT:
        cmds.append(SkydiveCommand(verb=SkydiveVerb.SLEEP, duration_ms=action.duration_ms or 500))
    elif k is ActionKind.DONE:
        cmds.append(SkydiveCommand(verb=SkydiveVerb.STOP))
    elif k is ActionKind.ASK:
        reason = " ".join((action.reason or "confirm").split())[:120] or "confirm"
        cx = action.target.x if action.target is not None else 500
        cy = action.target.y if action.target is not None else 500
        cmds.append(
            SkydiveCommand(verb=SkydiveVerb.CONFIRM, duration_ms=5000, x=cx, y=cy, text=reason)
        )
    elif k is ActionKind.NOOP:
        if action.reason == "duplex_silent_gate":
            return SkydiveProgram(commands=(), silent=True)
        cmds.append(SkydiveCommand(verb=SkydiveVerb.INSPECT))
    elif k is ActionKind.ANNOTATE and action.target is not None:
        cmds.append(SkydiveCommand(verb=SkydiveVerb.MOVE, x=action.target.x, y=action.target.y))
    else:
        raise ProtocolError(f"Cannot convert DesktopAction to Skydive-17: {action!r}")

    return SkydiveProgram(commands=tuple(cmds))


_NON_MUTATING_HISTORY_KINDS: frozenset[str] = frozenset({"wait", "annotate", "noop", "done", "ask"})

UNCHANGED_ACTION_WARNING = (
    "Warning: the last action produced NO screen or foreground window change. "
    "Check Foreground window and focus/activate the target app (click its visible window "
    "or open it via Spotlight) instead of repeating sleep/wait."
)


def last_mutating_action_unchanged(history: Sequence[dict[str, Any]]) -> bool:
    """Return True when the most recent mutating receipt succeeded with zero screen/window change."""
    for item in reversed(history):
        if not isinstance(item, dict):
            continue
        act_obj = item.get("action")
        act = act_obj if isinstance(act_obj, dict) else item
        kind = str(act.get("kind") or "").strip().lower()
        if not kind and isinstance(act_obj, str):
            kind = act_obj.strip().split(" ", 1)[0].lower()
        if not kind or kind in _NON_MUTATING_HISTORY_KINDS:
            continue
        return item.get("ok") is True and item.get("screen_changed") is False
    return False


def format_history_entry_skydive(entry: dict[str, Any], *, platform_os: str = "") -> str:
    """Format a receipt or `summarize_action` history entry as compact zero-JSON Skydive text."""
    act_obj = entry.get("action")
    act = act_obj if isinstance(act_obj, dict) else entry
    kind = str(act.get("kind") or "").strip().lower()
    x, y = act.get("x"), act.get("y")

    if kind == "click" and x is not None and y is not None:
        cmd_str = f"move {x},{y}; click"
    elif kind == "double_click" and x is not None and y is not None:
        cmd_str = f"move {x},{y}; click; click"
    elif kind == "right_click" and x is not None and y is not None:
        cmd_str = f"move {x},{y}; click right"
    elif kind == "move" and x is not None and y is not None:
        cmd_str = f"move {x},{y}"
    elif kind == "drag" and x is not None and y is not None:
        ex, ey = act.get("end_x", x), act.get("end_y", y)
        cmd_str = f"move {x},{y}; drag; move {ex},{ey}; release"
    elif kind == "scroll":
        dy = int(act.get("delta_y", 0))
        dx = int(act.get("delta_x", 0))
        sc = f"scroll {dy},{dx}" if dx else f"scroll {dy}"
        cmd_str = f"move {x},{y}; {sc}" if (x is not None and y is not None) else sc
    elif kind == "type_text":
        mod = _select_all_modifier(platform_os)
        prefix = f"hold {mod}; press a; release; press backspace; " if act.get("replace") else ""
        tlen = act.get("text_len", 0)
        cmd_str = f"{prefix}text <{tlen} chars>"
    elif kind == "hotkey" and act.get("keys"):
        keys = [str(k) for k in act["keys"]]
        if len(keys) == 1:
            cmd_str = f"press {keys[0]}"
        else:
            holds = "; ".join(f"hold {m}" for m in keys[:-1])
            cmd_str = f"{holds}; press {keys[-1]}; release"
    elif kind == "open_app":
        cmd_str = f"hotkey spotlight; sleep 300; text {act.get('app', '')}; press enter"
    elif kind == "wait":
        cmd_str = "sleep 500"
    elif kind == "done":
        cmd_str = "stop"
    elif kind == "noop":
        cmd_str = "inspect"
    else:
        cmd_str = kind or "stop"

    if "ok" in entry:
        ok_label = "ok" if entry.get("ok") is True else "failed"
        if ok_label == "ok" and entry.get("screen_changed") is False:
            return f"{cmd_str} [ok: screen & foreground unchanged]"
        detail = str(entry.get("detail") or "").strip()
        if detail and detail != ok_label:
            return f"{cmd_str} [{ok_label}: {detail}]"
        return f"{cmd_str} [{ok_label}]"
    return cmd_str


SKYDIVE_AX_TREE_HEADER = (
    "Foreground UI accessibility tree (normalized [0,1000] centers; "
    "prefer matching centers for `move X,Y` and cross-check the screenshot):"
)

sanitize_duplex_ax_tree = sanitize_ax_tree_for_prompt


def build_skydive_user_prompt(
    *,
    goal: str,
    step: int,
    window_title: str = "unknown",
    platform_os: str = "",
    steering_text: str = "",
    extra_instructions: str = "",
    ax_tree: str = "",
    history: Sequence[dict[str, Any]] = (),
    passive_frame: bool = False,
    has_progress: bool = False,
    suppress_unchanged_warning: bool = False,
    streaming_partial: bool = False,
) -> str:
    """Build a compact zero-JSON user prompt for Skydive-17 direct execution."""
    if streaming_partial:
        lines = [
            f"Goal: {goal}",
            f"Step: {step}",
            f"Foreground window: {window_title or 'unknown'}",
        ]
        os_label = format_platform_os_label(platform_os)
        if os_label == "macOS":
            lines.append("Target OS: macOS (use `cmd`, never `ctrl`, for shortcuts)")
        elif os_label:
            lines.append(f"Target OS: {os_label}")
        if extra_instructions:
            lines.append(f"Constraints: {extra_instructions}")
        cleaned_ax = sanitize_ax_tree_for_prompt(ax_tree)
        if cleaned_ax:
            lines.append(f"{SKYDIVE_AX_TREE_HEADER}\n{cleaned_ax}")
        if history:
            lines.append("Recent commands:")
            for idx, item in enumerate(list(history[-6:]), start=1):
                lines.append(
                    f"{idx}. {format_history_entry_skydive(item, platform_os=platform_os)}"
                )
        lines.append(f"[Live streaming speech — user is STILL speaking]: {goal}")
        lines.append(
            "The user has NOT finished speaking yet. If the spoken fragment is still "
            "incomplete, ambiguous, or only a pause/negation without a concrete target, "
            "emit `sleep 500` to wait and keep listening. ONLY if a clear, unambiguous, "
            "non-destructive target action is already named in the partial speech, emit "
            "that single Skydive-17 command now."
        )
        lines.append("Respond with Skydive-17 command line(s) only.")
        return "\n".join(lines)

    steering = steering_text.strip()
    is_passive_only = passive_frame and not steering
    lines = [
        f"Goal: {goal}",
        f"Step: {step}",
        f"Foreground window: {window_title or 'unknown'}",
    ]
    os_label = format_platform_os_label(platform_os)
    if os_label == "macOS":
        lines.append("Target OS: macOS (use `cmd`, never `ctrl`, for shortcuts)")
    elif os_label:
        lines.append(f"Target OS: {os_label}")
    if steering:
        lines.append(f"[Live user steering]: {steering}")
    if extra_instructions:
        lines.append(f"Constraints: {extra_instructions}")
    cleaned_ax = sanitize_ax_tree_for_prompt(ax_tree) if not is_passive_only else ""
    if cleaned_ax:
        lines.append(f"{SKYDIVE_AX_TREE_HEADER}\n{cleaned_ax}")
    if history:
        lines.append("Recent commands:")
        for idx, item in enumerate(list(history[-6:]), start=1):
            lines.append(f"{idx}. {format_history_entry_skydive(item, platform_os=platform_os)}")
    unchanged_last = not suppress_unchanged_warning and last_mutating_action_unchanged(history)
    if not is_passive_only and (steering or (step >= 1 and goal.strip())):
        if steering:
            lines.append(
                "Action required: follow the [Live user steering] instruction immediately. "
                "Do NOT output <|silent|>."
            )
        elif unchanged_last:
            lines.append(UNCHANGED_ACTION_WARNING)
        elif not has_progress:
            lines.append(
                "Action required: no mutating action has succeeded yet for this explicit user "
                "goal. Do NOT output <|silent|>. Emit Skydive-17 command(s) now (check "
                "Foreground window first — visible on screen != focused; use `hotkey spotlight` "
                "+ `sleep 300` + `text <app>` + `press enter` ONLY for a native desktop app "
                "(including launching or activating/focusing an unfocused browser like Google "
                "Chrome); when a browser is ALREADY the Foreground window, use the browser "
                "address bar or new tab — NEVER search a website in Spotlight)."
            )
        else:
            lines.append(
                "Verify Recent commands against the full Goal: if the goal is already visibly "
                "complete on the current screen, IMMEDIATELY emit `stop` (do NOT emit "
                "`sleep`/`wait`). Otherwise emit the next Skydive-17 command(s) now."
            )
    lines.append("Respond with Skydive-17 command line(s) only.")
    return "\n".join(lines)
