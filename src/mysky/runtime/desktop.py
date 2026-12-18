"""Cross-platform local desktop runtime for macOS (Quartz/pbcopy) and Linux X11 (mss/xdotool/xclip)."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import time
from typing import Any

from PIL import Image

from ..protocol import (
    ActionKind,
    DesktopAction,
    ExecutionReceipt,
    NormCoord,
    clamp_scroll,
    normalize_key_name,
    parse_canonical_hotkey,
)
from .base import DesktopRuntime, WindowInfo

# Standard macOS virtual key codes for non-printable named keys (`System Events`).
_MACOS_KEY_CODES: dict[str, int] = {
    "enter": 36,
    "tab": 48,
    "space": 49,
    "backspace": 51,
    "esc": 53,
    "delete": 117,
    "left": 123,
    "right": 124,
    "down": 125,
    "up": 126,
    "f1": 122,
    "f2": 120,
    "f3": 99,
    "f4": 118,
    "f5": 96,
    "f6": 97,
    "f7": 98,
    "f8": 100,
    "f9": 101,
    "f10": 109,
    "f11": 103,
    "f12": 111,
}


def doctor_checks() -> dict[str, Any]:
    """Report OS display/input readiness and safety warnings without mutating system state."""
    system = platform.system().lower()
    warnings: list[str] = []
    checks: dict[str, Any] = {
        "platform": system,
        "python": sys.version.split()[0],
        "mss_installed": _has_module("mss"),
    }
    if not checks["mss_installed"]:
        warnings.append(
            "mss is not installed; screen capture requires `pip install 'mysky[desktop]'`"
        )
    if system == "linux":
        checks["display"] = os.environ.get("DISPLAY", "")
        checks["xdotool"] = bool(shutil.which("xdotool"))
        checks["xclip"] = bool(shutil.which("xclip"))
        checks["xdg_open"] = bool(shutil.which("xdg-open"))
        if not checks["display"]:
            warnings.append(
                "DISPLAY is unset; X11 screen capture and input dispatch require an X display"
            )
        if not checks["xdotool"]:
            warnings.append("xdotool missing; foreground window protection and X11 input will fail")
        if not checks["xclip"]:
            warnings.append("xclip missing; clipboard-based Unicode text input will fail")
    elif system == "darwin":
        checks["quartz_installed"] = _has_module("Quartz")
        checks["pbcopy"] = bool(shutil.which("pbcopy"))
        checks["open_cli"] = bool(shutil.which("open"))
        if not checks["quartz_installed"]:
            warnings.append(
                "Quartz (pyobjc-framework-Quartz) missing; macOS pointer dispatch unavailable"
            )
    checks["warnings"] = warnings
    return checks


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False


class LocalDesktopRuntime(DesktopRuntime):
    """Real OS desktop runtime with clean platform dispatch for macOS and Linux X11."""

    def __init__(self, monitor_index: int = 1) -> None:
        self.monitor_index = max(1, monitor_index)
        self.system = platform.system().lower()

    def _select_mss_monitor(self, sct: Any) -> dict[str, int]:
        idx = min(self.monitor_index, len(sct.monitors) - 1)
        return sct.monitors[idx]

    def _grab_mss(self) -> Image.Image:
        import mss

        # Open a fresh mss context per call so worker-thread captures stay X11 thread-safe.
        with mss.mss() as sct:
            mon = self._select_mss_monitor(sct)
            shot = sct.grab(mon)
            return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")

    def screen_bounds(self) -> tuple[int, int, int, int]:
        """Return `(origin_x, origin_y, width, height)` for the target monitor."""
        if self.system == "darwin" and _has_module("Quartz"):
            import Quartz

            display_id = self._select_macos_display(Quartz)
            bounds = Quartz.CGDisplayBounds(display_id)
            return (
                round(bounds.origin.x),
                round(bounds.origin.y),
                round(bounds.size.width),
                round(bounds.size.height),
            )
        if _has_module("mss"):
            import mss

            with mss.mss() as sct:
                mon = self._select_mss_monitor(sct)
                return (
                    int(mon.get("left", 0)),
                    int(mon.get("top", 0)),
                    int(mon["width"]),
                    int(mon["height"]),
                )
        img = self.capture_image()
        return (0, 0, img.width, img.height)

    def _to_screen(
        self, target: NormCoord, bounds: tuple[int, int, int, int] | None = None
    ) -> tuple[int, int]:
        ox, oy, width, height = bounds if bounds is not None else self._effective_screen_bounds()
        rx, ry = target.to_device_px(width, height)
        return ox + rx, oy + ry

    def _select_macos_display(self, quartz: Any) -> Any:
        try:
            err, displays, count = quartz.CGGetActiveDisplayList(16, None, None)
            if err == 0 and count and displays:
                idx = min(self.monitor_index - 1, len(displays) - 1)
                return displays[idx]
        except Exception:
            pass
        return quartz.CGMainDisplayID()

    def screen_size(self) -> tuple[int, int]:
        _, _, width, height = self.screen_bounds()
        return (width, height)

    def capture_image(self) -> Image.Image:
        return self._grab_mss()

    def foreground_window(self) -> WindowInfo:
        if self.system == "linux" and shutil.which("xdotool"):
            proc = subprocess.run(
                ["xdotool", "getactivewindow", "getwindowname"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            )
            if proc.returncode == 0:
                return WindowInfo(title=proc.stdout.strip())
        elif self.system == "darwin":
            script = (
                'tell application "System Events" to get {name, title of front window} '
                "of first application process whose frontmost is true"
            )
            proc = subprocess.run(
                ["osascript", "-e", script],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parts = [p.strip() for p in proc.stdout.strip().split(",", 1)]
                return WindowInfo(app_name=parts[0], title=parts[-1])
        return WindowInfo()

    def pointer_position(self) -> tuple[int, int] | None:
        if self.system == "linux" and shutil.which("xdotool"):
            proc = subprocess.run(
                ["xdotool", "getmouselocation", "--shell"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            )
            if proc.returncode == 0:
                vals: dict[str, int] = {}
                for line in proc.stdout.splitlines():
                    if "=" in line:
                        k, v = line.split("=", 1)
                        if k in {"X", "Y"} and v.lstrip("-").isdigit():
                            vals[k] = int(v)
                if "X" in vals and "Y" in vals:
                    return (vals["X"], vals["Y"])
        elif self.system == "darwin" and _has_module("Quartz"):
            import Quartz

            loc = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
            return (round(loc.x), round(loc.y))
        return None

    def dispatch(self, action: DesktopAction, action_id: str) -> ExecutionReceipt:
        t0 = time.perf_counter()
        try:
            if action.kind is ActionKind.WAIT:
                time.sleep(action.duration_ms / 1000.0)
                detail = f"waited {action.duration_ms}ms"
            elif action.kind in {
                ActionKind.DONE,
                ActionKind.ASK,
                ActionKind.NOOP,
                ActionKind.ANNOTATE,
            }:
                detail = action.reason or action.kind.value
            elif self.system == "linux":
                detail = self._dispatch_linux(action)
            elif self.system == "darwin":
                detail = self._dispatch_macos(action)
            else:
                raise RuntimeError(f"Unsupported desktop platform: {self.system}")
            return ExecutionReceipt(
                action_id=action_id,
                ok=True,
                detail=detail,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except Exception as exc:
            return ExecutionReceipt(
                action_id=action_id,
                ok=False,
                detail=str(exc),
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

    def _dispatch_linux(self, action: DesktopAction) -> str:
        if action.kind in {
            ActionKind.CLICK,
            ActionKind.DOUBLE_CLICK,
            ActionKind.RIGHT_CLICK,
            ActionKind.MOVE,
        }:
            assert action.target is not None
            px, py = self._to_screen(action.target)
            subprocess.run(
                ["xdotool", "mousemove", "--sync", str(px), str(py)], check=True, timeout=5
            )
            if action.kind is ActionKind.CLICK:
                subprocess.run(["xdotool", "click", "1"], check=True, timeout=5)
            elif action.kind is ActionKind.DOUBLE_CLICK:
                subprocess.run(["xdotool", "click", "--repeat", "2", "1"], check=True, timeout=5)
            elif action.kind is ActionKind.RIGHT_CLICK:
                subprocess.run(["xdotool", "click", "3"], check=True, timeout=5)
            return f"x11 {action.kind.value} ({px}, {py})"
        if action.kind is ActionKind.DRAG:
            assert action.target is not None and action.end_target is not None
            bounds = self._effective_screen_bounds()
            sx, sy = self._to_screen(action.target, bounds)
            ex, ey = self._to_screen(action.end_target, bounds)
            subprocess.run(
                [
                    "xdotool",
                    "mousemove",
                    "--sync",
                    str(sx),
                    str(sy),
                    "mousedown",
                    "1",
                    "mousemove",
                    "--sync",
                    str(ex),
                    str(ey),
                    "mouseup",
                    "1",
                ],
                check=True,
                timeout=8,
            )
            return f"x11 drag ({sx},{sy})->({ex},{ey})"
        if action.kind is ActionKind.SCROLL:
            if action.target is not None:
                px, py = self._to_screen(action.target)
                subprocess.run(
                    ["xdotool", "mousemove", "--sync", str(px), str(py)], check=True, timeout=5
                )
            dx = clamp_scroll(action.delta_x)
            dy = clamp_scroll(action.delta_y)
            if dy != 0:
                v_btn = "4" if dy > 0 else "5"
                subprocess.run(
                    ["xdotool", "click", "--repeat", str(abs(dy)), v_btn], check=True, timeout=5
                )
            if dx != 0:
                h_btn = "6" if dx < 0 else "7"
                subprocess.run(
                    ["xdotool", "click", "--repeat", str(abs(dx)), h_btn], check=True, timeout=5
                )
            return f"x11 scroll dx={dx} dy={dy}"
        if action.kind is ActionKind.TYPE_TEXT:
            subprocess.run(
                ["xclip", "-selection", "clipboard"],
                input=action.text.encode("utf-8"),
                check=True,
                timeout=5,
            )
            subprocess.run(["xdotool", "key", "ctrl+v"], check=True, timeout=5)
            return f"x11 paste {len(action.text)} chars"
        if action.kind is ActionKind.HOTKEY:
            canonical = parse_canonical_hotkey(action.keys)
            combo = "+".join(self._x11_key(k) for k in canonical)
            subprocess.run(["xdotool", "key", combo], check=True, timeout=5)
            return f"x11 hotkey {combo}"
        if action.kind is ActionKind.OPEN_APP:
            subprocess.Popen(
                ["xdg-open", action.text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            return f"x11 open {action.text}"
        raise RuntimeError(f"Unhandled Linux action: {action.kind.value}")

    def _dispatch_macos(self, action: DesktopAction) -> str:
        import Quartz

        if action.kind in {
            ActionKind.CLICK,
            ActionKind.DOUBLE_CLICK,
            ActionKind.RIGHT_CLICK,
            ActionKind.MOVE,
        }:
            assert action.target is not None
            px, py = self._to_screen(action.target)
            pt = (float(px), float(py))
            if action.kind is ActionKind.MOVE:
                ev = Quartz.CGEventCreateMouseEvent(
                    None, Quartz.kCGEventMouseMoved, pt, Quartz.kCGMouseButtonLeft
                )
                Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
            elif action.kind is ActionKind.RIGHT_CLICK:
                self._cg_click(
                    Quartz,
                    pt,
                    Quartz.kCGEventRightMouseDown,
                    Quartz.kCGEventRightMouseUp,
                    Quartz.kCGMouseButtonRight,
                    1,
                )
            else:
                clicks = 2 if action.kind is ActionKind.DOUBLE_CLICK else 1
                self._cg_click(
                    Quartz,
                    pt,
                    Quartz.kCGEventLeftMouseDown,
                    Quartz.kCGEventLeftMouseUp,
                    Quartz.kCGMouseButtonLeft,
                    clicks,
                )
            return f"macos {action.kind.value} ({px}, {py})"
        if action.kind is ActionKind.DRAG:
            assert action.target is not None and action.end_target is not None
            bounds = self._effective_screen_bounds()
            sx, sy = self._to_screen(action.target, bounds)
            ex, ey = self._to_screen(action.end_target, bounds)
            down = Quartz.CGEventCreateMouseEvent(
                None,
                Quartz.kCGEventLeftMouseDown,
                (float(sx), float(sy)),
                Quartz.kCGMouseButtonLeft,
            )
            drag = Quartz.CGEventCreateMouseEvent(
                None,
                Quartz.kCGEventLeftMouseDragged,
                (float(ex), float(ey)),
                Quartz.kCGMouseButtonLeft,
            )
            up = Quartz.CGEventCreateMouseEvent(
                None, Quartz.kCGEventLeftMouseUp, (float(ex), float(ey)), Quartz.kCGMouseButtonLeft
            )
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, down)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, drag)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, up)
            return f"macos drag ({sx},{sy})->({ex},{ey})"
        if action.kind is ActionKind.SCROLL:
            if action.target is not None:
                px, py = self._to_screen(action.target)
                mv = Quartz.CGEventCreateMouseEvent(
                    None,
                    Quartz.kCGEventMouseMoved,
                    (float(px), float(py)),
                    Quartz.kCGMouseButtonLeft,
                )
                Quartz.CGEventPost(Quartz.kCGHIDEventTap, mv)
            dx = clamp_scroll(action.delta_x)
            dy = clamp_scroll(action.delta_y)
            ev = Quartz.CGEventCreateScrollWheelEvent(
                None, Quartz.kCGScrollEventUnitLine, 2, dy, dx
            )
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
            return f"macos scroll dx={dx} dy={dy}"
        if action.kind is ActionKind.TYPE_TEXT:
            subprocess.run(["pbcopy"], input=action.text.encode("utf-8"), check=True, timeout=5)
            subprocess.run(
                [
                    "osascript",
                    "-e",
                    'tell application "System Events" to keystroke "v" using command down',
                ],
                check=True,
                timeout=5,
            )
            return f"macos paste {len(action.text)} chars"
        if action.kind is ActionKind.OPEN_APP:
            cmd = ["open", action.text] if "://" in action.text else ["open", "-a", action.text]
            subprocess.run(cmd, check=True, timeout=5)
            return f"macos open {action.text}"
        if action.kind is ActionKind.HOTKEY:
            canonical = parse_canonical_hotkey(action.keys)
            script = self._macos_hotkey_script(canonical)
            subprocess.run(["osascript", "-e", script], check=True, timeout=5)
            return f"macos hotkey {'+'.join(canonical)}"
        raise RuntimeError(f"Unhandled macOS action: {action.kind.value}")

    @staticmethod
    def _cg_click(
        quartz: Any, pt: tuple[float, float], down_ev: Any, up_ev: Any, button: Any, clicks: int
    ) -> None:
        for idx in range(1, clicks + 1):
            ev_down = quartz.CGEventCreateMouseEvent(None, down_ev, pt, button)
            ev_up = quartz.CGEventCreateMouseEvent(None, up_ev, pt, button)
            quartz.CGEventSetIntegerValueField(ev_down, quartz.kCGMouseEventClickState, idx)
            quartz.CGEventSetIntegerValueField(ev_up, quartz.kCGMouseEventClickState, idx)
            quartz.CGEventPost(quartz.kCGHIDEventTap, ev_down)
            quartz.CGEventPost(quartz.kCGHIDEventTap, ev_up)

    @staticmethod
    def _x11_key(key: str) -> str:
        norm = normalize_key_name(key)
        mapping = {
            "cmd": "super",
            "enter": "Return",
            "esc": "Escape",
            "backspace": "BackSpace",
            "delete": "Delete",
            "tab": "Tab",
            "space": "space",
            "up": "Up",
            "down": "Down",
            "left": "Left",
            "right": "Right",
        }
        return mapping.get(norm, norm)

    @staticmethod
    def _macos_hotkey_script(keys: tuple[str, ...]) -> str:
        mod_map = {
            "cmd": "command down",
            "ctrl": "control down",
            "alt": "option down",
            "shift": "shift down",
        }
        canonical = parse_canonical_hotkey(keys)
        mods = [mod_map[k] for k in canonical[:-1]]
        main_key = canonical[-1]
        using_clause = f" using {{{', '.join(mods)}}}" if mods else ""
        if main_key in _MACOS_KEY_CODES:
            return (
                f'tell application "System Events" to key code '
                f"{_MACOS_KEY_CODES[main_key]}{using_clause}"
            )
        key_char = "+" if main_key == "plus" else main_key
        escaped = key_char.replace("\\", "\\\\").replace('"', '\\"')
        return f'tell application "System Events" to keystroke "{escaped}"{using_clause}'
