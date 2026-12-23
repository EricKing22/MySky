"""MySky Wire Protocol v1 (`mysky.v1`): coordinates, actions, and strict JSON parsing."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Literal, cast

ActionRisk = Literal["safe", "destructive"]

PROTOCOL_VERSION = "mysky.v1"
COORD_MIN = 0
COORD_MAX = 1000
SCROLL_DELTA_LIMIT = 20
MAX_AX_TREE_CHARS = 16_000
DEFAULT_AX_MAX_DEPTH: int = 26
MAX_AX_MAX_DEPTH: int = 32
DEFAULT_AX_TREE_HEADER = "Foreground UI accessibility tree (normalized [0,1000] centers):"
_PROMPT_AX_CONTROL_MARKERS: tuple[tuple[str, str], ...] = (
    ("<|im_start|>", "[im_start]"),
    ("<|im_end|>", "[im_end]"),
    ("<|endoftext|>", "[endoftext]"),
    ("<|vision_start|>", "[vision_start]"),
    ("<|vision_end|>", "[vision_end]"),
    ("<|image_pad|>", "[image_pad]"),
    ("<|video_pad|>", "[video_pad]"),
    ("<|silent|>", "[silent]"),
    ("<|respond|>", "[respond]"),
)
MODIFIER_KEYS: frozenset[str] = frozenset({"cmd", "ctrl", "alt", "shift"})

# Closed set of wire-safe client rejection codes accepted in gateway session history.
WIRE_REJECTION_CODES: frozenset[str] = frozenset(
    {
        "blocked:protected_foreground",
        "blocked:unverified_foreground",
        "blocked:window_id_unavailable",
        "blocked:foreground_changed",
        "blocked:foreground_title_changed",
        "blocked:human_takeover",
        "blocked:stale_sample",
        "blocked:clipboard_changed",
        "blocked:bounds_failed",
        "blocked:prep_failed",
        "blocked:guide_mode",
        "blocked:loop_guard",
        "blocked:invalid_hotkey",
        "blocked:safety_policy",
        "confirmation_required",
        "user_denied",
        "denied",
        "dropped:wait_timeout",
        "dropped:static_wait_settled",
    }
)

_KEY_ALIASES: dict[str, str] = {
    "command": "cmd",
    "meta": "cmd",
    "super": "cmd",
    "win": "cmd",
    "windows": "cmd",
    "control": "ctrl",
    "option": "alt",
    "return": "enter",
    "escape": "esc",
    "del": "delete",
    "bs": "backspace",
    "+": "plus",
}


def normalize_key_name(key: str) -> str:
    """Canonicalize modifier and control key aliases shared by safety and runtimes."""
    cleaned = key.strip().lower()
    return _KEY_ALIASES.get(cleaned, cleaned)


def format_platform_os_label(platform_os: str) -> str:
    """Normalize raw OS identifiers (e.g. `darwin`) into model-clear labels (`macOS`/`Linux`/`Windows`)."""
    cleaned = (platform_os or "").strip()
    if not cleaned:
        return ""
    low = cleaned.lower()
    if low in {"darwin", "macos", "osx", "mac"}:
        return "macOS"
    if low in {"linux", "x11", "ubuntu", "debian", "fedora", "arch"}:
        return "Linux"
    if low in {"windows", "win32", "win"}:
        return "Windows"
    return cleaned


def clamp_scroll(value: int) -> int:
    """Clamp scroll wheel delta to the canonical cross-platform `[-20, 20]` range."""
    return max(-SCROLL_DELTA_LIMIT, min(SCROLL_DELTA_LIMIT, int(value)))


def parse_canonical_hotkey(raw_keys: Any) -> tuple[str, ...]:
    """Parse and strictly validate an unambiguous hotkey tuple shared by safety and runtimes.

    Accepts either a `'+'`-delimited string (e.g. `"cmd+shift+w"`) or a list/tuple of
    individual key names (e.g. `["cmd", "shift", "w"]`). Rejects embedded `'+'` or
    whitespace inside list elements, empty segments, duplicate keys, extra non-modifier
    keys before the final key, and multi-key combos without a non-modifier primary key.
    """
    raw_items: list[str]
    if isinstance(raw_keys, str):
        if not raw_keys.strip():
            raise ProtocolError("Hotkey 'keys' must not be empty")
        raw_items = raw_keys.split("+")
        if any(not item.strip() or any(ch.isspace() for ch in item.strip()) for item in raw_items):
            raise ProtocolError(f"Malformed hotkey string: {raw_keys!r}")
    elif isinstance(raw_keys, list | tuple):
        if not raw_keys:
            raise ProtocolError("Hotkey 'keys' must not be empty")
        raw_items = []
        for item in raw_keys:
            if not isinstance(item, str):
                raise ProtocolError(f"Hotkey element must be a string, got {item!r}")
            stripped = item.strip()
            if (
                not stripped
                or ("+" in stripped and stripped != "+")
                or any(ch.isspace() for ch in stripped)
            ):
                raise ProtocolError(
                    f"Hotkey list item must be a single key token without '+' or spaces: {item!r}"
                )
            raw_items.append(stripped)
    else:
        raise ProtocolError("'keys' must be a list of key names or '+'-joined string")

    canonical = tuple(normalize_key_name(k) for k in raw_items)
    if len(set(canonical)) != len(canonical):
        raise ProtocolError(f"Duplicate keys in hotkey: {canonical!r}")
    for mod in canonical[:-1]:
        if mod not in MODIFIER_KEYS:
            raise ProtocolError(
                f"Non-modifier key {mod!r} cannot precede final key in hotkey {canonical!r}"
            )
    if len(canonical) > 1 and canonical[-1] in MODIFIER_KEYS:
        raise ProtocolError(f"Multi-key hotkey must end with a primary key, got {canonical!r}")
    return canonical


def parse_strict_int(value: Any, name: str) -> int:
    """Validate a strict JSON integer wire field (rejects bool, float, str, and None)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProtocolError(f"Wire field '{name}' must be an integer, got {value!r}")
    return value


def parse_non_empty_str(value: Any, name: str) -> str:
    """Validate a strict non-empty string wire field (rejects int, None, and blank strings)."""
    if not isinstance(value, str) or not value.strip():
        raise ProtocolError(f"Wire field '{name}' must be a non-empty string, got {value!r}")
    return value.strip()


def truncate_ax_tree(raw: str, *, max_chars: int = MAX_AX_TREE_CHARS) -> str:
    """Normalize line endings, strip NUL bytes, reject lone surrogates, and bound to `max_chars`."""
    if not raw or max_chars <= 0:
        return ""
    try:
        raw.encode("utf-8")
    except UnicodeEncodeError:
        return ""
    cap = min(max_chars, MAX_AX_TREE_CHARS)
    cleaned = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "").strip()
    if len(cleaned) <= cap:
        return cleaned
    if cleaned[cap] == "\n":
        return cleaned[:cap].rstrip()
    clipped = cleaned[:cap]
    last_nl = clipped.rfind("\n")
    if last_nl > 0:
        candidate = clipped[:last_nl].rstrip()
        if candidate:
            return candidate
    return clipped.rstrip()


def sanitize_ax_tree_for_prompt(raw: str, *, max_chars: int = MAX_AX_TREE_CHARS) -> str:
    """Bound an AX tree for model prompts and neutralize reserved ChatML/duplex control markers."""
    cleaned = truncate_ax_tree(raw, max_chars=max_chars)
    if not cleaned:
        return ""
    for marker, replacement in _PROMPT_AX_CONTROL_MARKERS:
        if marker in cleaned:
            cleaned = cleaned.replace(marker, replacement)
    return cleaned


def parse_wire_ax_tree(raw: Any, *, max_chars: int = MAX_AX_TREE_CHARS) -> str:
    """Validate and bound an optional wire `ax_tree` field (rejects non-str, NUL, lone surrogates)."""
    if raw is None or raw == "":
        return ""
    if not isinstance(raw, str):
        raise ProtocolError(f"Wire field 'ax_tree' must be a string, got {type(raw).__name__}")
    if "\x00" in raw:
        raise ProtocolError("Wire field 'ax_tree' must not contain NUL bytes")
    try:
        raw.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ProtocolError("Wire field 'ax_tree' contains invalid UTF-8 surrogate") from exc
    return truncate_ax_tree(raw, max_chars=max_chars)


def _parse_int_field(data: dict[str, Any], name: str, default: int = 0) -> int:
    raw = data.get(name, default)
    if raw is None or raw == "":
        return default
    if isinstance(raw, bool):
        raise ProtocolError(f"Field '{name}' must be an integer, not boolean")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        if not math.isfinite(raw) or not raw.is_integer():
            raise ProtocolError(f"Field '{name}' must be a finite integer, got {raw!r}")
        return int(raw)
    if isinstance(raw, str):
        stripped = raw.strip()
        try:
            return int(stripped, 10)
        except ValueError as exc:
            raise ProtocolError(f"Invalid integer for '{name}': {raw!r}") from exc
    raise ProtocolError(f"Invalid integer for '{name}': {raw!r}")


def now_ms() -> int:
    return int(time.time() * 1000)


class ProtocolError(ValueError):
    """Raised when a wire message or model action payload violates `mysky.v1`."""


class ActionKind(str, Enum):
    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    RIGHT_CLICK = "right_click"
    MOVE = "move"
    DRAG = "drag"
    SCROLL = "scroll"
    TYPE_TEXT = "type_text"
    HOTKEY = "hotkey"
    OPEN_APP = "open_app"
    WAIT = "wait"
    ANNOTATE = "annotate"
    ASK = "ask"
    DONE = "done"
    NOOP = "noop"


READ_ONLY_ACTIONS = frozenset(
    {
        ActionKind.ANNOTATE,
        ActionKind.ASK,
        ActionKind.WAIT,
        ActionKind.DONE,
        ActionKind.NOOP,
    }
)
TERMINAL_ACTIONS = frozenset({ActionKind.DONE, ActionKind.ASK})
SPECULATIVE_PARTIAL_ALLOWED_KINDS: frozenset[ActionKind] = frozenset(
    {
        ActionKind.CLICK,
        ActionKind.DOUBLE_CLICK,
        ActionKind.MOVE,
        ActionKind.SCROLL,
    }
)


@dataclass(frozen=True)
class NormCoord:
    """Normalized display coordinate in inclusive integer space [0, 1000]."""

    x: int
    y: int

    def __post_init__(self) -> None:
        if isinstance(self.x, bool) or isinstance(self.y, bool):
            raise ProtocolError("Coordinates must be numeric, not boolean")
        if not (COORD_MIN <= self.x <= COORD_MAX and COORD_MIN <= self.y <= COORD_MAX):
            raise ProtocolError(
                f"Coordinate ({self.x}, {self.y}) out of normalized range [{COORD_MIN}, {COORD_MAX}]"
            )

    @classmethod
    def from_raw(cls, x: Any, y: Any) -> NormCoord:
        if isinstance(x, bool) or isinstance(y, bool):
            raise ProtocolError("Coordinates must be numbers, not booleans")
        try:
            fx = float(x)
            fy = float(y)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ProtocolError(f"Invalid coordinates ({x!r}, {y!r})") from exc
        if not (math.isfinite(fx) and math.isfinite(fy)):
            raise ProtocolError(f"Coordinates ({x!r}, {y!r}) must be finite numbers")
        if not (COORD_MIN <= fx <= COORD_MAX and COORD_MIN <= fy <= COORD_MAX):
            raise ProtocolError(f"Coordinates ({fx}, {fy}) out of range [{COORD_MIN}, {COORD_MAX}]")
        return cls(x=round(fx), y=round(fy))

    def to_device_px(self, width: int, height: int) -> tuple[int, int]:
        """Project normalized `[0, 1000]` coordinates onto target display extent.

        Note on HiDPI/Retina displays: on macOS, `CGEvent` input uses logical points
        (`CGDisplayBounds`) while screenshots may be captured in 2x physical pixels;
        keeping coordinates normalized in `[0, 1000]` aligns both spaces cleanly.
        """
        if width <= 0 or height <= 0:
            raise ProtocolError(f"Invalid display dimensions ({width}x{height})")
        px = round(self.x * (width - 1) / COORD_MAX)
        py = round(self.y * (height - 1) / COORD_MAX)
        return px, py


@dataclass(frozen=True)
class DesktopAction:
    """Canonical atomic desktop action.

    Canonical scroll sign across all platforms:
      - `delta_y < 0` scrolls DOWN (revealing lower content); `delta_y > 0` scrolls UP.
      - `delta_x < 0` scrolls LEFT; `delta_x > 0` scrolls RIGHT.
    """

    kind: ActionKind
    target: NormCoord | None = None
    end_target: NormCoord | None = None
    text: str = ""
    keys: tuple[str, ...] = ()
    delta_x: int = 0
    delta_y: int = 0
    duration_ms: int = 0
    label: str = ""
    reason: str = ""
    replace: bool = False
    risk: ActionRisk = "safe"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"action": self.kind.value}
        if self.target is not None:
            out["x"] = self.target.x
            out["y"] = self.target.y
        if self.end_target is not None:
            out["end_x"] = self.end_target.x
            out["end_y"] = self.end_target.y
        if self.text:
            out["text"] = self.text
        if self.replace:
            out["replace"] = True
        if self.risk == "destructive":
            out["risk"] = "destructive"
        if self.keys:
            out["keys"] = list(self.keys)
        if self.delta_x:
            out["delta_x"] = self.delta_x
        if self.delta_y:
            out["delta_y"] = self.delta_y
        if self.duration_ms:
            out["duration_ms"] = self.duration_ms
        if self.label:
            out["label"] = self.label
        if self.reason:
            out["reason"] = self.reason
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DesktopAction:
        if not isinstance(data, dict):
            raise ProtocolError("Action payload must be a JSON object")
        raw_kind = data.get("action") or data.get("kind") or data.get("type")
        if not isinstance(raw_kind, str) or not raw_kind.strip():
            raise ProtocolError("Missing required 'action' field")
        normalized = raw_kind.strip().lower()
        alias_map = {
            "type": "type_text",
            "key": "hotkey",
            "press": "hotkey",
            "finish": "done",
        }
        normalized = alias_map.get(normalized, normalized)
        try:
            kind = ActionKind(normalized)
        except ValueError as exc:
            raise ProtocolError(f"Unsupported action kind: {raw_kind!r}") from exc

        target: NormCoord | None = None
        if "x" in data or "y" in data:
            if "x" not in data or "y" not in data:
                raise ProtocolError("Both 'x' and 'y' must be supplied together")
            target = NormCoord.from_raw(data["x"], data["y"])
        elif kind in {
            ActionKind.CLICK,
            ActionKind.DOUBLE_CLICK,
            ActionKind.RIGHT_CLICK,
            ActionKind.MOVE,
            ActionKind.DRAG,
            ActionKind.ANNOTATE,
        }:
            raise ProtocolError(f"Action '{kind.value}' requires normalized 'x' and 'y'")

        end_target: NormCoord | None = None
        if kind is ActionKind.DRAG:
            if "end_x" not in data or "end_y" not in data:
                raise ProtocolError("Action 'drag' requires 'end_x' and 'end_y'")
            end_target = NormCoord.from_raw(data["end_x"], data["end_y"])

        text = str(data.get("text") or data.get("app") or data.get("url") or "").strip()
        if "\x00" in text:
            raise ProtocolError("Action 'text' must not contain NUL bytes")
        try:
            text.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ProtocolError("Action 'text' contains invalid UTF-8 surrogate") from exc
        if kind in {ActionKind.TYPE_TEXT, ActionKind.OPEN_APP} and not text:
            raise ProtocolError(f"Action '{kind.value}' requires non-empty 'text'")

        raw_keys = data.get("keys")
        keys: tuple[str, ...] = ()
        has_non_empty_keys = raw_keys is not None and (
            bool(raw_keys.strip())
            if isinstance(raw_keys, str)
            else raw_keys != [] and raw_keys != ()
        )
        if kind is ActionKind.HOTKEY or has_non_empty_keys:
            keys = parse_canonical_hotkey(raw_keys)

        delta_x = clamp_scroll(_parse_int_field(data, "delta_x", 0))
        delta_y = clamp_scroll(_parse_int_field(data, "delta_y", 0))
        duration_ms = max(0, min(10_000, _parse_int_field(data, "duration_ms", 0)))
        if kind is ActionKind.WAIT and duration_ms == 0:
            duration_ms = 500

        raw_replace = data.get("replace", False)
        if not isinstance(raw_replace, bool):
            raise ProtocolError(f"Field 'replace' must be a boolean, got {raw_replace!r}")

        if "risk" not in data:
            risk: ActionRisk = "safe"
        else:
            raw_risk = data["risk"]
            if isinstance(raw_risk, str) and raw_risk.strip().lower() in {"safe", "destructive"}:
                risk = cast(ActionRisk, raw_risk.strip().lower())
            else:
                raise ProtocolError(
                    f"Field 'risk' must be 'safe' or 'destructive', got {raw_risk!r}"
                )

        return cls(
            kind=kind,
            target=target,
            end_target=end_target,
            text=text,
            keys=keys,
            delta_x=delta_x,
            delta_y=delta_y,
            duration_ms=duration_ms,
            label=str(data.get("label") or "").strip()[:120],
            reason=str(data.get("reason") or "").strip()[:300],
            replace=raw_replace,
            risk=risk,
        )


def summarize_action(action: DesktopAction) -> dict[str, Any]:
    """Return a compact, credential-safe structured summary of an executed action for history."""
    summary: dict[str, Any] = {"kind": action.kind.value}
    if action.target is not None:
        summary["x"] = action.target.x
        summary["y"] = action.target.y
    if action.end_target is not None:
        summary["end_x"] = action.end_target.x
        summary["end_y"] = action.end_target.y
    if action.keys:
        summary["keys"] = list(action.keys)
    if action.kind is ActionKind.TYPE_TEXT:
        summary["text_len"] = len(action.text)
        summary["replace"] = action.replace
    elif action.kind is ActionKind.OPEN_APP and action.text:
        summary["app"] = action.text[:80]
    if action.delta_x:
        summary["delta_x"] = action.delta_x
    if action.delta_y:
        summary["delta_y"] = action.delta_y
    if action.label and action.kind is not ActionKind.TYPE_TEXT:
        summary["label"] = action.label[:60]
    if action.risk == "destructive":
        summary["risk"] = "destructive"
    return summary


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ProtocolError(f"Duplicate JSON key in model output: {key!r}")
        obj[key] = value
    return obj


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Strictly extract a single JSON object from raw or markdown-fenced model output."""
    text = (raw_text or "").strip()
    if not text:
        raise ProtocolError("Empty model response")
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
    decoder = json.JSONDecoder(object_pairs_hook=_reject_duplicate_json_keys)
    start = text.find("{")
    if start < 0:
        raise ProtocolError(f"No JSON object found in model output: {text[:120]!r}")
    leading = text[:start].strip()
    if leading:
        raise ProtocolError(f"Unexpected leading content before JSON object: {leading[:60]!r}")
    try:
        obj, end_idx = decoder.raw_decode(text, start)
    except json.JSONDecodeError as exc:
        raise ProtocolError(f"Malformed JSON in model output: {exc}") from exc
    if not isinstance(obj, dict):
        raise ProtocolError("Top-level JSON value must be an object")
    trailing = text[end_idx:].strip()
    if trailing:
        raise ProtocolError(f"Unexpected trailing content after JSON object: {trailing[:60]!r}")
    return obj


def parse_action_payload(raw_text: str) -> DesktopAction:
    return DesktopAction.from_dict(extract_json_object(raw_text))


@dataclass(frozen=True)
class ActionProposal:
    session_id: str
    revision: int
    frame_seq: int
    action_id: str
    action: DesktopAction
    latency_ms: float = 0.0
    model: str = ""
    raw_text: str = ""

    def to_wire(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": "action.proposal",
            "v": PROTOCOL_VERSION,
            "session_id": self.session_id,
            "revision": self.revision,
            "frame_seq": self.frame_seq,
            "action_id": self.action_id,
            "action": self.action.to_dict(),
            "latency_ms": round(self.latency_ms, 2),
            "model": self.model,
        }
        if self.raw_text:
            payload["raw_text"] = self.raw_text
        return payload


@dataclass(frozen=True)
class ExecutionReceipt:
    action_id: str
    ok: bool
    detail: str
    latency_ms: float = 0.0
    blocked: bool = False
    denied: bool = False
    screen_changed: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FrameRecord:
    frame_seq: int
    captured_ms: int
    width: int
    height: int
    jpeg_bytes: bytes
    digest: str
    window_title: str = ""
    window_app: str = ""
    window_owner: str = ""
    window_id: str = ""
    window_readable: bool = True
    window_stable: bool = True
    pre_window_title: str = ""
    pre_window_app: str = ""
    pre_window_owner: str = ""
    pre_window_id: str = ""
    pre_handoff_target_id: str = ""
    handoff_target_id: str = ""
    pre_window_bundle_id: str = ""
    window_bundle_id: str = ""
    ax_tree: str = ""
