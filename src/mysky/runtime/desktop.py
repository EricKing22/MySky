"""Cross-platform local desktop runtime for macOS (Quartz/pbcopy) and Linux X11 (mss/xdotool)."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import math
import os
import platform
import plistlib
import re
import shutil
import subprocess
import sys
import threading
import time
import weakref
from subprocess import (
    CalledProcessError as _SubprocessCalledProcessError,
)
from subprocess import (
    TimeoutExpired as _SubprocessTimeoutError,
)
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
from .base import DesktopRuntime, DispatchAborted, WindowInfo

# Process-wide clipboard lease prevents cancelled overlapping tasks from overwriting or pasting stale text.
_CLIPBOARD_LOCK = threading.Lock()
_CLIPBOARD_IDLE = threading.Event()
_CLIPBOARD_IDLE.set()
_CLIPBOARD_WRITE_INFLIGHT = 0
_CLIPBOARD_LEASE_HOLDER: int | None = None
_CLIPBOARD_SEQ = 0
_CLIPBOARD_LAST_DIGEST: bytes | None = None

# Main-thread asyncio event loop ref so macOS worker threads (`asyncio.to_thread`) can drain
# the main thread's CFRunLoop and query `NSWorkspace.frontmostApplication()` without freezing.
_MAIN_THREAD_LOOP_LOCK = threading.Lock()
_MAIN_THREAD_LOOP_REF: weakref.ReferenceType[asyncio.AbstractEventLoop] | None = None
_LSAPPINFO_PATH = "/usr/bin/lsappinfo"
_LSAPPINFO_PID_RE = re.compile(r'(?:"pid"|\bpid)\s*=\s*(\d+)')
_LSAPPINFO_NAME_RE = re.compile(r'"(?:LSDisplayName|CFBundleName|name)"\s*=\s*"((?:[^"\\]|\\.)*)"')
_LSAPPINFO_HEADER_NAME_RE = re.compile(r'^\s*"((?:[^"\\]|\\.)*)"\s+ASN:', re.MULTILINE)
_STRINGS_BUNDLE_NAME_RE = re.compile(r'"?CFBundle(?:Display)?Name"?\s*=\s*"((?:[^"\\]|\\.)*)"\s*;')
_APP_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+")
_MACOS_APP_SEARCH_DIRS: tuple[str, ...] = (
    "/Applications",
    "/System/Applications",
    "/System/Applications/Utilities",
)
_MACOS_LOCALIZED_LPROJS: tuple[str, ...] = (
    "zh-Hans",
    "zh_CN",
    "zh-Hant",
    "zh_TW",
    "Base",
    "en",
)
_APP_NOT_FOUND_DETAIL = "app_not_found:try_canonical_name_or_https_url"


class _OpenAppNotFoundError(RuntimeError):
    """Raised when a macOS application target cannot be resolved or launched."""


def register_macos_main_loop(loop: asyncio.AbstractEventLoop | None = None) -> None:
    """Register the main thread's running asyncio loop for macOS RunLoop pumping."""
    global _MAIN_THREAD_LOOP_REF
    if threading.current_thread() is not threading.main_thread():
        return
    if loop is None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
    with _MAIN_THREAD_LOOP_LOCK:
        _MAIN_THREAD_LOOP_REF = weakref.ref(loop)


def _has_corefoundation_runloop() -> bool:
    try:
        import CoreFoundation
    except Exception:
        return False
    return callable(getattr(CoreFoundation, "CFRunLoopRunInMode", None)) and (
        getattr(CoreFoundation, "kCFRunLoopDefaultMode", None) is not None
    )


def _drain_macos_main_runloop(timeout_s: float = 0.0) -> bool:
    """Drain pending main-thread CoreFoundation RunLoop sources so NSWorkspace stays live.

    Must only execute on the main thread; returns True iff `CFRunLoopRunInMode` was pumped.
    """
    if threading.current_thread() is not threading.main_thread():
        return False
    try:
        import CoreFoundation
    except Exception:
        return False
    cf_run = getattr(CoreFoundation, "CFRunLoopRunInMode", None)
    default_mode = getattr(CoreFoundation, "kCFRunLoopDefaultMode", None)
    if not callable(cf_run) or default_mode is None:
        return False
    k_handled = int(getattr(CoreFoundation, "kCFRunLoopRunHandledSource", 4))
    for _ in range(16):
        if cf_run(default_mode, 0.0, True) != k_handled:
            break
    if timeout_s > 0.0 and cf_run(default_mode, float(timeout_s), True) == k_handled:
        for _ in range(15):
            if cf_run(default_mode, 0.0, True) != k_handled:
                break
    return True


def _objc_autorelease_pool() -> Any:
    try:
        import objc

        pool = getattr(objc, "autorelease_pool", None)
        if callable(pool):
            return pool()
    except Exception:
        pass
    return contextlib.nullcontext()


def _lsappinfo_available() -> bool:
    return bool(_LSAPPINFO_PATH) and os.path.isfile(_LSAPPINFO_PATH)


def _macos_frontmost_via_lsappinfo() -> tuple[int, str] | None:
    """Query live LaunchServices frontmost `(pid, app_name)` without relying on NSRunLoop."""
    try:
        proc_front = subprocess.run(
            [_LSAPPINFO_PATH, "front"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        )
        if proc_front.returncode != 0:
            return None
        asn = (proc_front.stdout or "").strip()
        if not asn or not asn.startswith("ASN:") or len(asn.split()) != 1:
            return None
        proc_pid = subprocess.run(
            [_LSAPPINFO_PATH, "info", "-only", "pid", asn],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        )
        if proc_pid.returncode != 0:
            return None
        m_pid = _LSAPPINFO_PID_RE.search(proc_pid.stdout or "")
        pid = _parse_positive_int(m_pid.group(1)) if m_pid else None
        if pid is None:
            return None
        proc_name = subprocess.run(
            [_LSAPPINFO_PATH, "info", "-only", "name", asn],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        )
        if proc_name.returncode != 0:
            return None
        name_out = proc_name.stdout or ""
        m_name = _LSAPPINFO_NAME_RE.search(name_out) or _LSAPPINFO_HEADER_NAME_RE.search(name_out)
        if not m_name:
            return None
        raw_name = m_name.group(1)
        try:
            decoded = json.loads(f'"{raw_name}"')
            app_name = decoded.strip() if isinstance(decoded, str) else ""
        except Exception:
            app_name = raw_name.replace('\\"', '"').replace("\\\\", "\\").strip()
        if not app_name:
            return None
        return pid, app_name
    except Exception:
        return None


def _is_macos_finder_app(app_name: str, bundle_id: str = "") -> bool:
    if bundle_id:
        return bundle_id.strip().lower() == "com.apple.finder"
    return app_name.strip().lower() in {"finder", "访达"}


def _parse_cg_window_bounds(raw_bounds: Any) -> tuple[int, int, int, int] | None:
    """Parse a Quartz `kCGWindowBounds` dict into `(x, y, width, height)` integers, or None."""
    if raw_bounds is None:
        return None
    if isinstance(raw_bounds, dict) or hasattr(raw_bounds, "get"):
        rx = raw_bounds.get("X")
        ry = raw_bounds.get("Y")
        rw = raw_bounds.get("Width")
        rh = raw_bounds.get("Height")
    else:
        return None
    vals: list[int] = []
    for raw in (rx, ry, rw, rh):
        if isinstance(raw, bool) or not isinstance(raw, int | float):
            return None
        fval = float(raw)
        if not math.isfinite(fval):
            return None
        vals.append(round(fval))
    return (vals[0], vals[1], vals[2], vals[3])


def _is_same_pid_transient_child(
    child_title: str,
    child_bounds: tuple[int, int, int, int],
    main_bounds: tuple[int, int, int, int],
    main_title: str = "",
) -> bool:
    """Return True when a smaller same-PID Layer-0 window is a transient child bubble/helper.

    Only two narrow overlay classes qualify to anchor onto an underlying same-PID main window:
    1. Ultra-thin untitled status/preview strips (e.g. bottom URL preview bar, `ch <= 40`).
    2. Small transient bubbles with a distinct non-empty title (`cw <= 440`, `ch <= 280`,
       `< 15%` area), such as translate or save-password popups.

    Independent same-title, untitled regular, or normal-sized secondary windows never qualify and
    keep their own `window_id`, `title`, and `bounds`.
    """
    cx, cy, cw, ch = child_bounds
    mx, my, mw, mh = main_bounds
    if cw <= 0 or ch <= 0 or mw < 500 or mh < 350:
        return False
    child_area = cw * ch
    main_area = mw * mh
    if main_area <= 0 or child_area >= main_area:
        return False
    ov_w = max(0, min(cx + cw, mx + mw) - max(cx, mx))
    ov_h = max(0, min(cy + ch, my + mh) - max(cy, my))
    if (ov_w * ov_h) * 2 < child_area:
        return False
    norm_child = child_title.strip()
    if not norm_child:
        return ch <= 40 and child_area * 100 <= main_area * 15
    if norm_child == main_title.strip():
        return False
    return cw <= 440 and ch <= 280 and child_area * 100 < main_area * 15


def _decode_strings_value(raw_val: str) -> str:
    try:
        decoded = json.loads(f'"{raw_val}"')
        return decoded.strip() if isinstance(decoded, str) else ""
    except Exception:
        return raw_val.replace('\\"', '"').replace("\\\\", "\\").strip()


def _read_strings_bundle_names(path: str) -> set[str]:
    names: set[str] = set()
    try:
        with open(path, "rb") as fh:
            raw = fh.read(256 * 1024)
    except OSError:
        return names
    if not raw:
        return names
    try:
        parsed = plistlib.loads(raw)
        if isinstance(parsed, dict):
            for key in ("CFBundleDisplayName", "CFBundleName"):
                val = parsed.get(key)
                if isinstance(val, str) and val.strip():
                    names.add(val.strip())
            return names
    except Exception:
        pass
    text = ""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")) or b"\x00" in raw[:64]:
        with contextlib.suppress(UnicodeDecodeError):
            text = raw.decode("utf-16")
    if not text:
        with contextlib.suppress(UnicodeDecodeError):
            text = raw.decode("utf-8")
    for m in _STRINGS_BUNDLE_NAME_RE.finditer(text):
        cleaned = _decode_strings_value(m.group(1))
        if cleaned:
            names.add(cleaned)
    return names


def _read_macos_bundle_names(app_path: str, file_manager: Any | None = None) -> set[str]:
    names: set[str] = set()
    base = os.path.basename(app_path)
    if base.lower().endswith(".app"):
        stem = base[:-4].strip()
        if stem:
            names.add(stem)
    if file_manager is not None:
        try:
            disp = str(file_manager.displayNameAtPath_(app_path) or "").strip()
            if disp.lower().endswith(".app"):
                disp = disp[:-4].strip()
            if disp:
                names.add(disp)
        except Exception:
            pass
    info_plist = os.path.join(app_path, "Contents", "Info.plist")
    if os.path.isfile(info_plist):
        try:
            with open(info_plist, "rb") as fh:
                plist = plistlib.loads(fh.read(256 * 1024))
            if isinstance(plist, dict):
                for key in ("CFBundleDisplayName", "CFBundleName"):
                    val = plist.get(key)
                    if isinstance(val, str) and val.strip():
                        names.add(val.strip())
        except Exception:
            pass
    res_dir = os.path.join(app_path, "Contents", "Resources")
    if os.path.isdir(res_dir):
        for loc in _MACOS_LOCALIZED_LPROJS:
            strings_path = os.path.join(res_dir, f"{loc}.lproj", "InfoPlist.strings")
            if os.path.isfile(strings_path):
                names.update(_read_strings_bundle_names(strings_path))
    return names


def _iter_macos_app_bundles(search_dirs: tuple[str, ...]) -> list[str]:
    bundles: list[str] = []
    seen: set[str] = set()
    for root in search_dirs:
        if not root or not os.path.isdir(root):
            continue
        try:
            entries = sorted(os.scandir(root), key=lambda e: e.name.lower())
        except OSError:
            continue
        for entry in entries:
            if entry.name.startswith("."):
                continue
            if entry.name.lower().endswith(".app") and entry.is_dir():
                if entry.path not in seen:
                    seen.add(entry.path)
                    bundles.append(entry.path)
                continue
            if entry.is_dir(follow_symlinks=False):
                try:
                    sub_entries = sorted(os.scandir(entry.path), key=lambda e: e.name.lower())
                except OSError:
                    continue
                for sub in sub_entries:
                    if sub.name.lower().endswith(".app") and sub.is_dir() and sub.path not in seen:
                        seen.add(sub.path)
                        bundles.append(sub.path)
    return bundles


def _read_nsworkspace_on_main(
    ws_cls: Any, pump_timeout_s: float
) -> tuple[bool, int | None, str, bool, str]:
    used_runloop = _drain_macos_main_runloop(timeout_s=pump_timeout_s)
    with _objc_autorelease_pool():
        ws = ws_cls.sharedWorkspace()
        app = ws.frontmostApplication()
        if app is None:
            return True, None, "", used_runloop, ""
        pid = _parse_positive_int(app.processIdentifier())
        app_name = str(app.localizedName() or "").strip()
        bid_fn = getattr(app, "bundleIdentifier", None)
        bundle_id = str(bid_fn() or "").strip() if callable(bid_fn) else ""
        return True, pid, app_name, used_runloop, bundle_id


def _read_macos_frontmost_app(
    ws_cls: Any,
    *,
    pump_timeout_s: float = 0.0,
) -> tuple[bool, int | None, str, bool, str]:
    """Read live macOS frontmost `(pid, app_name, bundle_id)` across main and worker threads.

    Returns `(ok, pid, app_name, used_runloop, bundle_id)`. When running on a worker thread
    (such as `asyncio.to_thread` inside `mysky ui`), trampolines RunLoop draining and
    `NSWorkspace` reading onto the registered main-thread asyncio loop. When no responsive
    main-thread loop exists, falls back to live `/usr/bin/lsappinfo` (or fails closed if
    CoreFoundation is present and un-pumpable) rather than returning a frozen `NSWorkspace` cache.
    """
    if threading.current_thread() is threading.main_thread():
        return _read_nsworkspace_on_main(ws_cls, pump_timeout_s)

    with _MAIN_THREAD_LOOP_LOCK:
        main_loop = _MAIN_THREAD_LOOP_REF() if _MAIN_THREAD_LOOP_REF is not None else None
    if main_loop is not None and main_loop.is_running() and not main_loop.is_closed():
        done = threading.Event()
        state_lock = threading.Lock()
        abandoned = False
        result_box: list[tuple[bool, int | None, str, bool, str]] = []
        exc_box: list[Exception] = []

        def _run_on_main() -> None:
            with state_lock:
                if abandoned:
                    return
            try:
                result_box.append(_read_nsworkspace_on_main(ws_cls, pump_timeout_s))
            except Exception as exc:
                exc_box.append(exc)
            finally:
                done.set()

        try:
            main_loop.call_soon_threadsafe(_run_on_main)
        except RuntimeError:
            pass
        else:
            wait_s = max(0.25, pump_timeout_s + 0.25)
            if done.wait(timeout=wait_s):
                if exc_box:
                    raise exc_box[0]
                if result_box:
                    return result_box[0]
            with state_lock:
                abandoned = True
            if done.is_set():
                if exc_box:
                    raise exc_box[0]
                if result_box:
                    return result_box[0]

    if _lsappinfo_available():
        live = _macos_frontmost_via_lsappinfo()
        if live is None:
            return True, None, "", False, ""
        return True, live[0], live[1], False, ""

    if _has_corefoundation_runloop():
        return True, None, "", False, ""

    ws = ws_cls.sharedWorkspace()
    app = ws.frontmostApplication()
    if app is None:
        return True, None, "", False, ""
    pid = _parse_positive_int(app.processIdentifier())
    app_name = str(app.localizedName() or "").strip()
    bid_fn = getattr(app, "bundleIdentifier", None)
    bundle_id = str(bid_fn() or "").strip() if callable(bid_fn) else ""
    return True, pid, app_name, False, bundle_id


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
        checks["xdg_open"] = bool(shutil.which("xdg-open"))
        if not checks["display"]:
            warnings.append(
                "DISPLAY is unset; X11 screen capture and input dispatch require an X display"
            )
        if not checks["xdotool"]:
            warnings.append("xdotool missing; foreground window protection and X11 input will fail")
    elif system == "darwin":
        checks["quartz_installed"] = _has_module("Quartz")
        checks["appkit_installed"] = _has_module("AppKit")
        checks["pbcopy"] = bool(shutil.which("pbcopy"))
        checks["open_cli"] = bool(shutil.which("open"))
        if not checks["quartz_installed"]:
            warnings.append(
                "Quartz (pyobjc-framework-Quartz) missing; macOS pointer dispatch unavailable; "
                "install via `pip install 'mysky[desktop]'`"
            )
        if not checks["appkit_installed"]:
            warnings.append(
                "AppKit (pyobjc-framework-Cocoa) missing; macOS clipboard/window verification "
                "requires `pip install 'mysky[desktop]'`"
            )
    checks["warnings"] = warnings
    return checks


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False


def _parse_positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str):
        raw = value.strip()
        if raw.isascii() and raw.isdigit():
            parsed = int(raw)
            return parsed if parsed > 0 else None
    return None


class LocalDesktopRuntime(DesktopRuntime):
    """Real OS desktop runtime with clean platform dispatch for macOS and Linux X11."""

    _MAX_CLIPBOARD_RESTORE_BYTES = 16 * 1024 * 1024
    _CLIPBOARD_PASTE_SETTLE_S = 0.12
    _MACOS_REPLACE_SELECT_SETTLE_S = 0.045
    _MACOS_REPLACE_DELETE_SETTLE_S = 0.025
    _MACOS_VK_ANSI_A = 0
    _MACOS_VK_DELETE = 51

    def __init__(self, monitor_index: int = 1) -> None:
        self.monitor_index = max(1, monitor_index)
        self.system = platform.system().lower()
        register_macos_main_loop()

    def requires_stable_window_id(self) -> bool:
        """Require verifiable OS window IDs when using the real platform foreground query."""
        return type(self).foreground_window is LocalDesktopRuntime.foreground_window

    @staticmethod
    def _validate_type_text(text: str) -> bytes:
        if "\x00" in text:
            raise ValueError("text must not contain NUL bytes")
        return text.encode("utf-8")

    @staticmethod
    def _supports_quartz_unicode(quartz: Any, *, require_command_flag: bool = False) -> bool:
        ok = (
            callable(getattr(quartz, "CGEventCreateKeyboardEvent", None))
            and callable(getattr(quartz, "CGEventSetFlags", None))
            and callable(getattr(quartz, "CGEventKeyboardSetUnicodeString", None))
            and callable(getattr(quartz, "CGEventPost", None))
            and isinstance(getattr(quartz, "kCGHIDEventTap", None), int)
        )
        if not ok:
            return False
        if require_command_flag:
            return isinstance(getattr(quartz, "kCGEventFlagMaskCommand", None), int)
        return True

    @staticmethod
    def _macos_pasteboard_change_count() -> int | None:
        try:
            import AppKit

            pb = AppKit.NSPasteboard.generalPasteboard()
            return int(pb.changeCount())
        except Exception:
            return None

    @staticmethod
    def _pb_env() -> dict[str, str]:
        """Ensure UTF-8 locale for macOS pbcopy/pbpaste even when launched from Finder/Electron."""
        env = dict(os.environ)
        env["LC_CTYPE"] = "UTF-8"
        return env

    def _read_clipboard_bytes(self) -> bytes:
        proc = subprocess.run(
            ["pbpaste"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=self._pb_env(),
            check=True,
            timeout=2,
        )
        return (
            proc.stdout.encode("utf-8")
            if isinstance(proc.stdout, str)
            else bytes(proc.stdout or b"")
        )

    @staticmethod
    def _release_clipboard_lease(lease_id: int | None) -> None:
        global _CLIPBOARD_LEASE_HOLDER
        if lease_id is None:
            return
        with _CLIPBOARD_LOCK:
            if lease_id == _CLIPBOARD_LEASE_HOLDER:
                _CLIPBOARD_LEASE_HOLDER = None
            if _CLIPBOARD_WRITE_INFLIGHT == 0 and _CLIPBOARD_LEASE_HOLDER is None:
                _CLIPBOARD_IDLE.set()

    @classmethod
    def _snapshot_macos_pasteboard(
        cls,
    ) -> tuple[bool, list[list[tuple[str, bytes]]] | None, int | None]:
        """Capture a bounded lossless multi-type NSPasteboard snapshot before staging paste text.

        Returns `(supported, snapshot, change_count)`. When `pasteboardItems` is present on AppKit
        (`supported=True`), any unavailable type, >16 MiB payload, or mid-snapshot `changeCount`
        mutation aborts cleanly (`snapshot=None`) so existing clipboard data is never clobbered.
        """
        try:
            import AppKit

            pb = AppKit.NSPasteboard.generalPasteboard()
            pasteboard_items = getattr(pb, "pasteboardItems", None)
            if not callable(pasteboard_items):
                return False, None, None
            cc_before = int(pb.changeCount())
            items = pasteboard_items() or ()
            snapshot: list[list[tuple[str, bytes]]] = []
            total_bytes = 0
            for item in items:
                types_fn = getattr(item, "types", None)
                data_fn = getattr(item, "dataForType_", None)
                if not callable(types_fn) or not callable(data_fn):
                    return True, None, cc_before
                entry: list[tuple[str, bytes]] = []
                for uti in types_fn() or ():
                    raw_obj = data_fn(uti)
                    if raw_obj is None:
                        return True, None, cc_before
                    raw = bytes(raw_obj)
                    total_bytes += len(raw)
                    if total_bytes > cls._MAX_CLIPBOARD_RESTORE_BYTES:
                        return True, None, cc_before
                    entry.append((str(uti), raw))
                if entry:
                    snapshot.append(entry)
            cc_after = int(pb.changeCount())
            if cc_after != cc_before:
                return True, None, cc_after
            return True, snapshot, cc_before
        except Exception:
            return True, None, None

    @staticmethod
    def _restore_macos_pasteboard(
        snapshot: list[list[tuple[str, bytes]]] | None,
        *,
        expected_change_count: int | None,
    ) -> bool:
        """Restore original NSPasteboard items strictly iff ownership changeCount still matches."""
        if snapshot is None or expected_change_count is None:
            return False
        try:
            import AppKit

            pb = AppKit.NSPasteboard.generalPasteboard()
            if int(pb.changeCount()) != expected_change_count:
                return False
            clear_fn = getattr(pb, "clearContents", None)
            if not callable(clear_fn):
                return False
            if not snapshot:
                new_cc = clear_fn()
                return not (isinstance(new_cc, int) and new_cc != expected_change_count + 1)
            item_cls = getattr(AppKit, "NSPasteboardItem", None)
            write_fn = getattr(pb, "writeObjects_", None)
            if item_cls is None or not callable(write_fn):
                return False
            ns_data_cls = getattr(AppKit, "NSData", None)
            if ns_data_cls is None:
                try:
                    import Foundation

                    ns_data_cls = getattr(Foundation, "NSData", None)
                except Exception:
                    ns_data_cls = None
            data_factory = (
                getattr(ns_data_cls, "dataWithBytes_length_", None)
                if ns_data_cls is not None
                else None
            )
            restored_items: list[Any] = []
            for entry in snapshot:
                pb_item = item_cls.alloc().init()
                for uti, raw in entry:
                    payload = data_factory(raw, len(raw)) if callable(data_factory) else raw
                    if pb_item.setData_forType_(payload, uti) is False:
                        return False
                restored_items.append(pb_item)
            if int(pb.changeCount()) != expected_change_count:
                return False
            new_cc = clear_fn()
            if isinstance(new_cc, int) and new_cc != expected_change_count + 1:
                return False
            return bool(write_fn(restored_items))
        except Exception:
            return False

    def _sleep_dispatch_settle(self, duration_s: float, *, poll_s: float = 0.01) -> bool:
        """Sleep up to `duration_s` in cancel-aware slices; returns False immediately if cancelled."""
        deadline = time.monotonic() + max(0.0, duration_s)
        while time.monotonic() < deadline:
            if self._is_dispatch_cancelled():
                return False
            time.sleep(min(poll_s, max(0.0, deadline - time.monotonic())))
        return not self._is_dispatch_cancelled()

    def _wait_clipboard_paste_settle(self) -> None:
        self._sleep_dispatch_settle(self._CLIPBOARD_PASTE_SETTLE_S, poll_s=0.02)

    def _write_clipboard(
        self, text: str, *, hold_lease: bool = False
    ) -> tuple[int, bytes, int, list[list[tuple[str, bytes]]] | None]:
        """Stage UTF-8 text into the macOS clipboard with OS-verified AppKit changeCount."""
        global _CLIPBOARD_WRITE_INFLIGHT, _CLIPBOARD_LEASE_HOLDER, _CLIPBOARD_SEQ
        global _CLIPBOARD_LAST_DIGEST

        # Validate/encode & confirm OS clipboard versioning BEFORE acquiring the process-wide lease.
        encoded = self._validate_type_text(text)
        digest = hashlib.sha256(encoded).digest()
        if self.system != "darwin":
            raise RuntimeError(f"Verified clipboard staging is unsupported on {self.system}")
        if self._macos_pasteboard_change_count() is None:
            raise RuntimeError(
                "macOS clipboard ownership cannot be verified without AppKit changeCount"
            )

        deadline = time.monotonic() + 0.25
        lease_id = 0
        while True:
            remaining = deadline - time.monotonic()
            if not _CLIPBOARD_IDLE.wait(timeout=max(0.0, remaining)):
                raise RuntimeError("previous clipboard operation still in progress")
            with _CLIPBOARD_LOCK:
                if _CLIPBOARD_WRITE_INFLIGHT == 0 and _CLIPBOARD_LEASE_HOLDER is None:
                    _CLIPBOARD_WRITE_INFLIGHT += 1
                    _CLIPBOARD_SEQ += 1
                    lease_id = _CLIPBOARD_SEQ
                    _CLIPBOARD_LEASE_HOLDER = lease_id
                    _CLIPBOARD_IDLE.clear()
                    break
            if time.monotonic() >= deadline:
                raise RuntimeError("previous clipboard operation still in progress")

        succeeded = False
        pb_count: int | None = None
        snapshot: list[list[tuple[str, bytes]]] | None = None
        cc_before: int | None = None
        pbcopy_completed = False
        try:
            if self._is_dispatch_cancelled():
                raise DispatchAborted("cancelled", "cancelled")
            snap_supported, snapshot, snap_cc = self._snapshot_macos_pasteboard()
            if self._is_dispatch_cancelled():
                raise DispatchAborted("cancelled", "cancelled")
            if snap_supported and snapshot is None:
                raise DispatchAborted(
                    "blocked", "blocked: macOS clipboard could not be safely snapshotted"
                )
            cc_before = snap_cc if snap_cc is not None else self._macos_pasteboard_change_count()
            if cc_before is None:
                raise RuntimeError(
                    "macOS clipboard ownership cannot be verified without AppKit changeCount"
                )
            subprocess.run(["pbcopy"], input=encoded, env=self._pb_env(), check=True, timeout=5)
            pbcopy_completed = True
            c1 = self._macos_pasteboard_change_count()
            if c1 is None:
                raise RuntimeError(
                    "macOS clipboard ownership cannot be verified without AppKit changeCount"
                )
            # Require exact +1 changeCount ownership increment so an external copy of the same
            # plain text with different rich types between pbcopy and changeCount() is rejected.
            if c1 != cc_before + 1:
                raise DispatchAborted("blocked", "blocked: clipboard changed before paste")
            raw_check = self._read_clipboard_bytes()
            c2 = self._macos_pasteboard_change_count()
            if hashlib.sha256(raw_check).digest() != digest or c2 != c1:
                raise DispatchAborted("blocked", "blocked: clipboard changed before paste")
            pb_count = c1
            succeeded = True
        except Exception:
            # Roll back ONLY when pbcopy returned 0 (positive proof our write occurred); never
            # overwrite a concurrent external copy when pbcopy failed or timed out ambiguously.
            if pbcopy_completed and snapshot is not None and cc_before is not None:
                expected_post_copy = cc_before + 1
                if self._macos_pasteboard_change_count() == expected_post_copy:
                    self._restore_macos_pasteboard(
                        snapshot, expected_change_count=expected_post_copy
                    )
            raise
        finally:
            with _CLIPBOARD_LOCK:
                _CLIPBOARD_WRITE_INFLIGHT = max(0, _CLIPBOARD_WRITE_INFLIGHT - 1)
                _CLIPBOARD_LAST_DIGEST = digest if succeeded else None
                if (not succeeded or not hold_lease) and lease_id == _CLIPBOARD_LEASE_HOLDER:
                    _CLIPBOARD_LEASE_HOLDER = None
                if _CLIPBOARD_WRITE_INFLIGHT == 0 and _CLIPBOARD_LEASE_HOLDER is None:
                    _CLIPBOARD_IDLE.set()
        assert pb_count is not None
        return lease_id, digest, pb_count, snapshot

    def _assert_clipboard_owned(self, expected_seq: int, expected_digest: bytes) -> None:
        with _CLIPBOARD_LOCK:
            if (
                _CLIPBOARD_WRITE_INFLIGHT > 0
                or expected_seq != _CLIPBOARD_LEASE_HOLDER
                or expected_seq != _CLIPBOARD_SEQ
                or expected_digest != _CLIPBOARD_LAST_DIGEST
            ):
                raise DispatchAborted("blocked", "blocked: clipboard modified by overlapping task")

    def has_action_prep_verification(self, prep: dict[str, Any] | None) -> bool:
        return bool(prep and prep.get("clipboard_prepared"))

    def verify_action_prep(self, prep: dict[str, Any] | None) -> None:
        """Verify staged clipboard ownership and OS pasteboard version inside live safety checks."""
        self.verify_action_prep_fast(prep)

    def verify_action_prep_fast(self, prep: dict[str, Any] | None) -> None:
        """Non-blocking check of clipboard ownership, cancel status, and AppKit changeCount."""
        if not prep or not prep.get("clipboard_prepared"):
            return
        expected_seq = int(prep["clipboard_seq"])
        expected_digest = bytes(prep["clipboard_digest"])
        self._assert_clipboard_owned(expected_seq, expected_digest)
        if self._is_dispatch_cancelled():
            raise DispatchAborted("cancelled", "cancelled")
        pb_change_count = prep.get("pb_change_count")
        if self.system != "darwin" or pb_change_count is None:
            raise DispatchAborted("blocked", "blocked: clipboard ownership unverified")
        if self._macos_pasteboard_change_count() != pb_change_count:
            raise DispatchAborted("blocked", "blocked: clipboard changed before paste")
        if self._is_dispatch_cancelled():
            raise DispatchAborted("cancelled", "cancelled")
        self._assert_clipboard_owned(expected_seq, expected_digest)

    @staticmethod
    def _compute_fallback_scroll_target(
        screen_bounds: tuple[int, int, int, int],
        window_bounds: tuple[int, int, int, int] | None,
    ) -> tuple[int, int] | None:
        ox, oy, sw, sh = screen_bounds
        if window_bounds is None:
            return (ox + sw // 2, oy + sh // 2)
        wx, wy, ww, wh = window_bounds
        ix0 = max(ox, wx)
        iy0 = max(oy, wy)
        ix1 = min(ox + sw, wx + ww)
        iy1 = min(oy + sh, wy + wh)
        if ix1 > ix0 and iy1 > iy0:
            return (ix0 + (ix1 - ix0) // 2, iy0 + (iy1 - iy0) // 2)
        return None

    @staticmethod
    def _linux_window_bounds(window_id: str) -> tuple[int, int, int, int] | None:
        if not window_id.startswith("x11:") or not shutil.which("xdotool"):
            return None
        wid = window_id[4:].strip()
        if not wid.isdigit():
            return None
        try:
            proc = subprocess.run(
                ["xdotool", "getwindowgeometry", "--shell", wid],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            )
            if proc.returncode != 0:
                return None
            vals: dict[str, int] = {}
            for line in proc.stdout.splitlines():
                if "=" in line:
                    k, v = line.split("=", 1)
                    if k in {"X", "Y", "WIDTH", "HEIGHT"} and v.lstrip("-").isdigit():
                        vals[k] = int(v)
            if (
                all(k in vals for k in ("X", "Y", "WIDTH", "HEIGHT"))
                and vals["WIDTH"] > 0
                and vals["HEIGHT"] > 0
            ):
                return (vals["X"], vals["Y"], vals["WIDTH"], vals["HEIGHT"])
        except Exception:
            return None
        return None

    def prepare_action(self, action: DesktopAction) -> dict[str, Any] | None:
        """Stage verified text input or targetless scroll anchor BEFORE final live safety checks."""
        if action.kind is ActionKind.SCROLL and action.target is None:
            if self.system in {"darwin", "linux"}:
                pinned = self._get_pinned_prep() or {}
                exp_win = pinned.get("_expected_window")
                win_bounds = exp_win.bounds if isinstance(exp_win, WindowInfo) else None
                if (
                    win_bounds is None
                    and self.system == "linux"
                    and isinstance(exp_win, WindowInfo)
                ):
                    win_bounds = self._linux_window_bounds(exp_win.window_id)
                scroll_pt = self._compute_fallback_scroll_target(
                    self._effective_screen_bounds(), win_bounds
                )
                if scroll_pt is None:
                    raise DispatchAborted(
                        "blocked",
                        "blocked: foreground window outside target display",
                    )
                return {"scroll_target_px": scroll_pt}
            return None
        if action.kind is ActionKind.TYPE_TEXT:
            self._validate_type_text(action.text)
            if self.system == "linux":
                return None
            if self.system == "darwin":
                # Prefer direct Quartz Unicode events when available so macOS text input never
                # mutates or risks racing the user's general pasteboard.
                try:
                    import Quartz

                    if self._supports_quartz_unicode(Quartz, require_command_flag=action.replace):
                        return {"direct_quartz_type": True}
                except Exception:
                    pass
                seq, digest, pb_count, snapshot = self._write_clipboard(
                    action.text, hold_lease=True
                )
                return {
                    "clipboard_prepared": True,
                    "clipboard_seq": seq,
                    "clipboard_digest": digest,
                    "pb_change_count": pb_count,
                    "clipboard_snapshot": snapshot,
                }
        return None

    def release_action_prep(self, prep: dict[str, Any] | None) -> None:
        if prep is not None and prep.get("clipboard_prepared"):
            seq = prep.get("clipboard_seq")
            try:
                snapshot = prep.get("clipboard_snapshot")
                pb_count = prep.get("pb_change_count")
                if snapshot is not None and isinstance(pb_count, int):
                    if prep.get("_clipboard_pasted"):
                        self._wait_clipboard_paste_settle()
                    self._restore_macos_pasteboard(snapshot, expected_change_count=pb_count)
            finally:
                if isinstance(seq, int):
                    self._release_clipboard_lease(seq)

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

    @staticmethod
    def _visible_layer0_windows(windows: Any) -> list[dict[str, Any]]:
        visible: list[dict[str, Any]] = []
        for win in windows:
            layer = win.get("kCGWindowLayer", 0)
            if isinstance(layer, bool) or layer != 0:
                continue
            alpha = win.get("kCGWindowAlpha", 1.0)
            if isinstance(alpha, int | float) and alpha <= 0:
                continue
            raw_bounds = win.get("kCGWindowBounds")
            if raw_bounds is not None:
                parsed = _parse_cg_window_bounds(raw_bounds)
                if parsed is not None and (parsed[2] <= 1 or parsed[3] <= 1):
                    continue
            visible.append(win)
        return visible

    @staticmethod
    def _first_visible_layer0_window(windows: Any) -> dict[str, Any] | None:
        visible = LocalDesktopRuntime._visible_layer0_windows(windows)
        return visible[0] if visible else None

    @staticmethod
    def _select_macos_primary_window(
        visible_l0: list[dict[str, Any]], pid: int
    ) -> tuple[dict[str, Any], str, tuple[int, int, int, int] | None]:
        """Anchor transient same-PID child bubbles to their underlying main Layer-0 window.

        Scans ONLY the contiguous leading block of Layer-0 windows owned by `pid` (stopping at
        the first window of any other PID) so another app covering `pid` is never bypassed. Any
        non-empty titles of skipped same-PID overlays (e.g. 'Translate this page?' or 'Save
        password?') are preserved in the returned title so protected-window checks always apply.
        """
        same_pid_run: list[dict[str, Any]] = []
        for win in visible_l0:
            if _parse_positive_int(win.get("kCGWindowOwnerPID")) != pid:
                break
            same_pid_run.append(win)
        top = same_pid_run[0]
        top_bounds = _parse_cg_window_bounds(top.get("kCGWindowBounds"))
        if top_bounds is not None and (top_bounds[2] <= 0 or top_bounds[3] <= 0):
            top_bounds = None

        primary = top
        primary_bounds = top_bounds
        skipped_overlays: list[dict[str, Any]] = []
        if top_bounds is not None and len(same_pid_run) > 1:
            for idx in range(1, len(same_pid_run)):
                cand = same_pid_run[idx]
                if _parse_positive_int(cand.get("kCGWindowNumber")) is None:
                    continue
                cand_bounds = _parse_cg_window_bounds(cand.get("kCGWindowBounds"))
                if cand_bounds is None or cand_bounds[2] <= 0 or cand_bounds[3] <= 0:
                    continue
                cand_title = str(cand.get("kCGWindowName") or "").strip()
                overlays = same_pid_run[:idx]
                all_transient = True
                for ov in overlays:
                    ov_bounds = _parse_cg_window_bounds(ov.get("kCGWindowBounds"))
                    ov_title = str(ov.get("kCGWindowName") or "").strip()
                    if ov_bounds is None or not _is_same_pid_transient_child(
                        ov_title, ov_bounds, cand_bounds, cand_title
                    ):
                        all_transient = False
                        break
                if all_transient:
                    primary = cand
                    primary_bounds = cand_bounds
                    skipped_overlays = overlays
                    break

        title_parts: list[str] = []
        primary_title = str(primary.get("kCGWindowName") or "").strip()
        if primary_title:
            title_parts.append(primary_title)
        for ov in skipped_overlays:
            ov_title = str(ov.get("kCGWindowName") or "").strip()
            if ov_title and ov_title not in title_parts:
                title_parts.append(ov_title)
        return primary, " | ".join(title_parts), primary_bounds

    @staticmethod
    def _macos_foreground_inprocess() -> WindowInfo | None:
        try:
            import AppKit
            import Quartz
        except Exception:
            return None
        ws_cls = getattr(AppKit, "NSWorkspace", None)
        copy_fn = getattr(Quartz, "CGWindowListCopyWindowInfo", None)
        if ws_cls is None or not callable(copy_fn):
            return None
        opts = int(getattr(Quartz, "kCGWindowListOptionOnScreenOnly", 1)) | int(
            getattr(Quartz, "kCGWindowListExcludeDesktopElements", 16)
        )
        null_wid = int(getattr(Quartz, "kCGNullWindowID", 0))
        try:
            ok, pid, app_name, used_runloop, bundle_id = _read_macos_frontmost_app(
                ws_cls, pump_timeout_s=0.0
            )
            if not ok:
                return None
            if pid is None or not app_name:
                return WindowInfo(readable=False)
            for attempt in range(2):
                windows = copy_fn(opts, null_wid) or []
                ok_after, pid_after, app_name_after, _, bundle_after = _read_macos_frontmost_app(
                    ws_cls, pump_timeout_s=0.0
                )
                if not ok_after:
                    return None
                if pid_after is None or not app_name_after:
                    return WindowInfo(title="", app_name=app_name, window_id="", readable=False)
                if pid_after != pid or app_name_after != app_name:
                    return WindowInfo(
                        title="",
                        app_name=app_name_after or app_name,
                        owner_name=app_name,
                        window_id="",
                        readable=False,
                    )
                if bundle_after and not bundle_id:
                    bundle_id = bundle_after
                # First visible layer-0 window unconditionally determines target ownership.
                visible_l0 = LocalDesktopRuntime._visible_layer0_windows(windows)
                top = visible_l0[0] if visible_l0 else None
                if top is None:
                    if _is_macos_finder_app(app_name, bundle_id):
                        return WindowInfo(
                            title="Desktop",
                            app_name=app_name,
                            owner_name=app_name,
                            window_id=f"cgdesktop:{pid}",
                            readable=True,
                        )
                    return WindowInfo(title="", app_name=app_name, window_id="", readable=False)
                owner_pid = _parse_positive_int(top.get("kCGWindowOwnerPID"))
                win_num = _parse_positive_int(top.get("kCGWindowNumber"))
                owner_name = str(top.get("kCGWindowOwnerName") or "").strip()
                title = str(top.get("kCGWindowName") or "").strip()
                if attempt == 0 and used_runloop and owner_pid is not None and owner_pid != pid:
                    ok_r, pid_r, name_r, _, bundle_r = _read_macos_frontmost_app(
                        ws_cls, pump_timeout_s=0.01
                    )
                    if not ok_r:
                        return None
                    if pid_r is None or not name_r:
                        return WindowInfo(title="", app_name=app_name, window_id="", readable=False)
                    if pid_r != pid or name_r != app_name:
                        pid, app_name, bundle_id = pid_r, name_r, bundle_r
                        continue
                if owner_pid != pid:
                    has_own_l0 = any(
                        _parse_positive_int(w.get("kCGWindowOwnerPID")) == pid for w in visible_l0
                    )
                    if _is_macos_finder_app(app_name, bundle_id) and not has_own_l0:
                        desk_title = f"Desktop | {title}" if title else "Desktop"
                        return WindowInfo(
                            title=desk_title,
                            app_name=app_name,
                            owner_name=owner_name or app_name,
                            window_id=f"cgdesktop:{pid}",
                            readable=True,
                        )
                    handoff_wid = (
                        f"cgwin:{owner_pid}:{win_num}"
                        if owner_pid is not None
                        and win_num is not None
                        and owner_name
                        and owner_name != app_name
                        else ""
                    )
                    return WindowInfo(
                        title=title,
                        app_name=app_name,
                        owner_name=owner_name,
                        window_id="",
                        readable=False,
                        handoff_target_id=handoff_wid,
                    )
                primary, combined_title, primary_bounds = (
                    LocalDesktopRuntime._select_macos_primary_window(visible_l0, pid)
                )
                primary_wid = _parse_positive_int(primary.get("kCGWindowNumber"))
                primary_owner = str(primary.get("kCGWindowOwnerName") or "").strip()
                if primary_wid is None:
                    return WindowInfo(
                        title=combined_title,
                        app_name=app_name,
                        owner_name=primary_owner,
                        window_id="",
                        readable=False,
                    )
                return WindowInfo(
                    title=combined_title,
                    app_name=app_name,
                    owner_name=primary_owner,
                    window_id=f"cgwin:{pid}:{primary_wid}",
                    readable=True,
                    bounds=primary_bounds,
                )
            return WindowInfo(title="", app_name=app_name, window_id="", readable=False)
        except Exception:
            return None

    def foreground_window(self) -> WindowInfo:
        if self.system == "linux":
            if not shutil.which("xdotool"):
                return WindowInfo(readable=False)
            try:
                proc_id = subprocess.run(
                    ["xdotool", "getactivewindow"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=2,
                )
                if proc_id.returncode != 0:
                    return WindowInfo(readable=False)
                wid_int = _parse_positive_int(proc_id.stdout)
                if wid_int is None:
                    return WindowInfo(readable=False)
                wid = str(wid_int)
                proc_name = subprocess.run(
                    ["xdotool", "getwindowname", wid],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=2,
                )
                if proc_name.returncode != 0:
                    return WindowInfo(readable=False)
                title = proc_name.stdout.strip()
                proc_cls = subprocess.run(
                    ["xdotool", "getwindowclassname", wid],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=2,
                )
                if proc_cls.returncode != 0:
                    return WindowInfo(readable=False)
                app_name = proc_cls.stdout.strip()
                if not app_name:
                    return WindowInfo(readable=False)
                proc_id2 = subprocess.run(
                    ["xdotool", "getactivewindow"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=2,
                )
                if proc_id2.returncode != 0 or _parse_positive_int(proc_id2.stdout) != wid_int:
                    return WindowInfo(readable=False)
                return WindowInfo(
                    title=title, app_name=app_name, window_id=f"x11:{wid}", readable=True
                )
            except Exception:
                return WindowInfo(readable=False)
        if self.system == "darwin":
            fast_win = self._macos_foreground_inprocess()
            if fast_win is not None:
                return fast_win
            script = (
                'tell application "System Events"\n'
                "set p to first application process whose frontmost is true\n"
                "set appName to name of p\n"
                "set appPid to unix id of p\n"
                'set winTitle to ""\n'
                'set winId to ""\n'
                "try\n"
                "set w to front window of p\n"
                "try\n"
                "set winTitle to title of w\n"
                "end try\n"
                "try\n"
                'set winId to (value of attribute "AXWindowNumber" of w) as text\n'
                "on error\n"
                "try\n"
                "set winId to (id of w) as text\n"
                "end try\n"
                "end try\n"
                "end try\n"
                "return appName & tab & (appPid as text) & tab & winId & tab & winTitle\n"
                "end tell"
            )
            try:
                proc = subprocess.run(
                    ["osascript", "-e", script],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=2,
                )
                raw = (proc.stdout or "").strip() if proc.returncode == 0 else ""
                if not raw:
                    return WindowInfo(readable=False)
                if "\t" in raw:
                    parts = raw.split("\t", 3)
                    app_name = parts[0].strip()
                    pid_int = _parse_positive_int(parts[1]) if len(parts) > 1 else None
                    wid_raw = parts[2].strip() if len(parts) > 2 else ""
                    wid_int = _parse_positive_int(wid_raw) if wid_raw else None
                    title = parts[3].strip() if len(parts) > 3 else ""
                    if not app_name or pid_int is None or (wid_raw and wid_int is None):
                        return WindowInfo(
                            title=title, app_name=app_name, window_id="", readable=False
                        )
                    window_id = f"macos:{pid_int}:{wid_int}" if wid_int is not None else ""
                    return WindowInfo(
                        title=title,
                        app_name=app_name,
                        window_id=window_id,
                        readable=True,
                    )
                parts = [p.strip() for p in raw.split(",", 1)]
                if not parts[0]:
                    return WindowInfo(readable=False)
                return WindowInfo(
                    app_name=parts[0],
                    title=parts[1] if len(parts) > 1 else "",
                    window_id="",
                    readable=True,
                )
            except Exception:
                return WindowInfo(readable=False)
        return WindowInfo(readable=False)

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
        except DispatchAborted:
            if self._get_pinned_prep() is not None:
                raise
            return ExecutionReceipt(
                action_id=action_id,
                ok=False,
                detail="aborted before input",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except _OpenAppNotFoundError:
            return ExecutionReceipt(
                action_id=action_id,
                ok=False,
                detail=_APP_NOT_FOUND_DETAIL,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except _SubprocessTimeoutError:
            return ExecutionReceipt(
                action_id=action_id,
                ok=False,
                detail=f"dispatch_timeout:{action.kind.value}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except _SubprocessCalledProcessError as exc:
            detail = (
                _APP_NOT_FOUND_DETAIL
                if action.kind is ActionKind.OPEN_APP and self.system == "darwin"
                else f"dispatch_exit_error:{action.kind.value}:rc={exc.returncode}"
            )
            return ExecutionReceipt(
                action_id=action_id,
                ok=False,
                detail=detail,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except Exception as exc:
            return ExecutionReceipt(
                action_id=action_id,
                ok=False,
                detail=f"dispatch_error:{action.kind.value}:{type(exc).__name__}",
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
            if action.kind is not ActionKind.MOVE:
                self._recheck_before_input((px, py))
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
            scroll_pt: tuple[int, int] | None = None
            if action.target is not None:
                scroll_pt = self._to_screen(action.target)
            else:
                prep = self._get_pinned_prep() or {}
                raw_pt = prep.get("scroll_target_px")
                if (
                    isinstance(raw_pt, tuple)
                    and len(raw_pt) == 2
                    and isinstance(raw_pt[0], int)
                    and isinstance(raw_pt[1], int)
                ):
                    scroll_pt = raw_pt
            if scroll_pt is not None:
                px, py = scroll_pt
                if self.pointer_position() != (px, py):
                    subprocess.run(
                        ["xdotool", "mousemove", "--sync", str(px), str(py)],
                        check=True,
                        timeout=5,
                    )
                self._recheck_before_input((px, py))
            dx = clamp_scroll(action.delta_x)
            dy = clamp_scroll(action.delta_y)
            if dy != 0:
                v_btn = "4" if dy > 0 else "5"
                subprocess.run(
                    ["xdotool", "click", "--repeat", str(abs(dy)), v_btn], check=True, timeout=5
                )
            if dx != 0:
                if dy != 0:
                    self._recheck_before_input(None)
                h_btn = "6" if dx < 0 else "7"
                subprocess.run(
                    ["xdotool", "click", "--repeat", str(abs(dx)), h_btn], check=True, timeout=5
                )
            return f"x11 scroll dx={dx} dy={dy}"
        if action.kind is ActionKind.TYPE_TEXT:
            self._validate_type_text(action.text)
            if self._is_dispatch_cancelled():
                raise DispatchAborted("cancelled", "cancelled")
            if action.replace:
                subprocess.run(
                    [
                        "xdotool",
                        "key",
                        "--clearmodifiers",
                        "ctrl+a",
                        "type",
                        "--clearmodifiers",
                        "--delay",
                        "0",
                        "--",
                        action.text,
                    ],
                    check=True,
                    timeout=5,
                )
            else:
                subprocess.run(
                    ["xdotool", "type", "--clearmodifiers", "--delay", "0", "--", action.text],
                    check=True,
                    timeout=5,
                )
            verb = "replace" if action.replace else "type"
            return f"x11 {verb} {len(action.text)} chars"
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

    @staticmethod
    def _macos_warp_cursor(
        quartz: Any, pt: tuple[float, float], *, label: str = "macOS cursor"
    ) -> None:
        warp = getattr(quartz, "CGWarpMouseCursorPosition", None)
        if callable(warp):
            rc = warp(pt)
            if isinstance(rc, int) and not isinstance(rc, bool) and rc != 0:
                raise DispatchAborted("blocked", f"blocked: {label} warp failed (CGError={rc})")
            assoc = getattr(quartz, "CGAssociateMouseAndMouseCursorPosition", None)
            if callable(assoc):
                arc = assoc(True)
                if isinstance(arc, int) and not isinstance(arc, bool) and arc != 0:
                    raise DispatchAborted(
                        "blocked", f"blocked: {label} associate failed (CGError={arc})"
                    )

    @classmethod
    def _macos_move_cursor(cls, quartz: Any, pt: tuple[float, float]) -> None:
        """Synchronize macOS WindowServer cursor location and emit MouseMoved for Cocoa tracking."""
        move_ev_type = getattr(quartz, "kCGEventMouseMoved", None)
        if move_ev_type is not None:
            mv = quartz.CGEventCreateMouseEvent(
                None,
                move_ev_type,
                pt,
                quartz.kCGMouseButtonLeft,
            )
            quartz.CGEventPost(quartz.kCGHIDEventTap, mv)
        cls._macos_warp_cursor(quartz, pt, label="macOS cursor")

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
            self._macos_move_cursor(Quartz, pt)
            if action.kind is ActionKind.RIGHT_CLICK:
                self._recheck_before_input((px, py))
                self._cg_click(
                    Quartz,
                    pt,
                    Quartz.kCGEventRightMouseDown,
                    Quartz.kCGEventRightMouseUp,
                    Quartz.kCGMouseButtonRight,
                    1,
                )
            elif action.kind in {ActionKind.CLICK, ActionKind.DOUBLE_CLICK}:
                self._recheck_before_input((px, py))
                clicks = 2 if action.kind is ActionKind.DOUBLE_CLICK else 1
                self._cg_click(
                    Quartz,
                    pt,
                    Quartz.kCGEventLeftMouseDown,
                    Quartz.kCGEventLeftMouseUp,
                    Quartz.kCGMouseButtonLeft,
                    clicks,
                    recheck=lambda: self._recheck_before_input((px, py)),
                )
            return f"macos {action.kind.value} ({px}, {py})"
        if action.kind is ActionKind.DRAG:
            assert action.target is not None and action.end_target is not None
            bounds = self._effective_screen_bounds()
            sx, sy = self._to_screen(action.target, bounds)
            ex, ey = self._to_screen(action.end_target, bounds)
            self._macos_move_cursor(Quartz, (float(sx), float(sy)))
            self._recheck_before_input((sx, sy))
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
            try:
                Quartz.CGEventPost(Quartz.kCGHIDEventTap, drag)
                self._macos_warp_cursor(Quartz, (float(ex), float(ey)), label="macOS drag cursor")
            finally:
                Quartz.CGEventPost(Quartz.kCGHIDEventTap, up)
            return f"macos drag ({sx},{sy})->({ex},{ey})"
        if action.kind is ActionKind.SCROLL:
            scroll_pt_mac: tuple[int, int] | None = None
            if action.target is not None:
                scroll_pt_mac = self._to_screen(action.target)
            else:
                prep = self._get_pinned_prep() or {}
                raw_pt = prep.get("scroll_target_px")
                if (
                    isinstance(raw_pt, tuple)
                    and len(raw_pt) == 2
                    and isinstance(raw_pt[0], int)
                    and isinstance(raw_pt[1], int)
                ):
                    scroll_pt_mac = raw_pt
            if scroll_pt_mac is not None:
                px, py = scroll_pt_mac
                self._macos_move_cursor(Quartz, (float(px), float(py)))
                self._recheck_before_input((px, py))
            dx = clamp_scroll(action.delta_x)
            dy = clamp_scroll(action.delta_y)
            # Synthetic CoreGraphics wheel events bypass physical HID Natural Scrolling inversion:
            # negative wheel1 always scrolls DOWN and positive wheel1 always scrolls UP.
            ev = Quartz.CGEventCreateScrollWheelEvent(
                None, Quartz.kCGScrollEventUnitLine, 2, dy, dx
            )
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
            return f"macos scroll dx={dx} dy={dy}"
        if action.kind is ActionKind.TYPE_TEXT:
            self._validate_type_text(action.text)
            prep = self._get_pinned_prep() or {}
            use_direct_quartz = bool(prep.get("direct_quartz_type")) or (
                not prep.get("clipboard_prepared")
                and self._supports_quartz_unicode(Quartz, require_command_flag=action.replace)
            )
            if use_direct_quartz:
                if self._is_dispatch_cancelled():
                    raise DispatchAborted("cancelled", "cancelled")
                if action.replace:
                    sel_down = Quartz.CGEventCreateKeyboardEvent(None, self._MACOS_VK_ANSI_A, True)
                    Quartz.CGEventSetFlags(sel_down, Quartz.kCGEventFlagMaskCommand)
                    Quartz.CGEventPost(Quartz.kCGHIDEventTap, sel_down)
                    sel_up = Quartz.CGEventCreateKeyboardEvent(None, self._MACOS_VK_ANSI_A, False)
                    Quartz.CGEventSetFlags(sel_up, Quartz.kCGEventFlagMaskCommand)
                    Quartz.CGEventPost(Quartz.kCGHIDEventTap, sel_up)
                    if not self._sleep_dispatch_settle(self._MACOS_REPLACE_SELECT_SETTLE_S):
                        raise DispatchAborted("cancelled", "cancelled")
                    self._recheck_before_input(None)
                    del_down = Quartz.CGEventCreateKeyboardEvent(None, self._MACOS_VK_DELETE, True)
                    Quartz.CGEventSetFlags(del_down, 0)
                    Quartz.CGEventPost(Quartz.kCGHIDEventTap, del_down)
                    del_up = Quartz.CGEventCreateKeyboardEvent(None, self._MACOS_VK_DELETE, False)
                    Quartz.CGEventSetFlags(del_up, 0)
                    Quartz.CGEventPost(Quartz.kCGHIDEventTap, del_up)
                    if not self._sleep_dispatch_settle(self._MACOS_REPLACE_DELETE_SETTLE_S):
                        raise DispatchAborted("cancelled", "cancelled")
                    self._recheck_before_input(None)
                for idx, ch in enumerate(action.text):
                    if idx > 0:
                        self._recheck_before_input(None)
                    u16_len = len(ch.encode("utf-16-le")) // 2
                    ev_down = Quartz.CGEventCreateKeyboardEvent(None, 0, True)
                    Quartz.CGEventSetFlags(ev_down, 0)
                    Quartz.CGEventKeyboardSetUnicodeString(ev_down, u16_len, ch)
                    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_down)
                    ev_up = Quartz.CGEventCreateKeyboardEvent(None, 0, False)
                    Quartz.CGEventSetFlags(ev_up, 0)
                    Quartz.CGEventKeyboardSetUnicodeString(ev_up, u16_len, ch)
                    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_up)
                verb = "replace" if action.replace else "type"
                return f"macos {verb} {len(action.text)} chars"
            direct_lease: int | None = None
            direct_pb_count: int | None = None
            direct_snapshot: list[list[tuple[str, bytes]]] | None = None
            direct_pasted = False
            try:
                if prep.get("clipboard_prepared"):
                    self.verify_action_prep_fast(prep)
                else:
                    direct_lease, _digest, direct_pb_count, direct_snapshot = self._write_clipboard(
                        action.text, hold_lease=True
                    )
                    if self._is_dispatch_cancelled():
                        raise DispatchAborted("cancelled", "cancelled")
                    if self._macos_pasteboard_change_count() != direct_pb_count:
                        raise DispatchAborted("blocked", "blocked: clipboard changed before paste")
                if action.replace:
                    subprocess.run(
                        [
                            "osascript",
                            "-e",
                            'tell application "System Events" to keystroke "a" using command down',
                        ],
                        check=True,
                        timeout=5,
                    )
                    if not self._sleep_dispatch_settle(self._MACOS_REPLACE_SELECT_SETTLE_S):
                        raise DispatchAborted("cancelled", "cancelled")
                    self._recheck_before_input(None)
                    if prep.get("clipboard_prepared"):
                        self.verify_action_prep_fast(prep)
                    else:
                        if self._is_dispatch_cancelled():
                            raise DispatchAborted("cancelled", "cancelled")
                        if self._macos_pasteboard_change_count() != direct_pb_count:
                            raise DispatchAborted(
                                "blocked", "blocked: clipboard changed before paste"
                            )
                subprocess.run(
                    [
                        "osascript",
                        "-e",
                        'tell application "System Events" to keystroke "v" using command down',
                    ],
                    check=True,
                    timeout=5,
                )
                if prep.get("clipboard_prepared"):
                    prep["_clipboard_pasted"] = True
                else:
                    direct_pasted = True
            finally:
                if direct_lease is not None:
                    try:
                        if direct_snapshot is not None and direct_pb_count is not None:
                            if direct_pasted:
                                self._wait_clipboard_paste_settle()
                            self._restore_macos_pasteboard(
                                direct_snapshot, expected_change_count=direct_pb_count
                            )
                    finally:
                        self._release_clipboard_lease(direct_lease)
            verb = "replace" if action.replace else "paste"
            return f"macos {verb} {len(action.text)} chars"
        if action.kind is ActionKind.OPEN_APP:
            cmd = self._resolve_macos_open_cmd(action.text)
            if cmd is None:
                raise _OpenAppNotFoundError("invalid or empty macOS open_app target")
            subprocess.run(cmd, check=True, timeout=5)
            return f"macos open {action.text}"
        if action.kind is ActionKind.HOTKEY:
            canonical = parse_canonical_hotkey(action.keys)
            script = self._macos_hotkey_script(canonical)
            subprocess.run(["osascript", "-e", script], check=True, timeout=5)
            return f"macos hotkey {'+'.join(canonical)}"
        raise RuntimeError(f"Unhandled macOS action: {action.kind.value}")

    @classmethod
    def _macos_app_search_dirs(cls) -> tuple[str, ...]:
        user_apps = os.path.expanduser("~/Applications")
        return (*_MACOS_APP_SEARCH_DIRS, user_apps)

    @classmethod
    def _resolve_macos_open_cmd(cls, raw_target: str) -> list[str] | None:
        cleaned = (raw_target or "").strip()
        if not cleaned or cleaned.startswith("-"):
            return None
        if "://" in cleaned:
            return ["open", cleaned]
        query = cleaned[:-4].strip() if cleaned.lower().endswith(".app") else cleaned
        if not query:
            return None

        file_manager: Any | None = None
        try:
            import AppKit

            ws_cls = getattr(AppKit, "NSWorkspace", None)
            if ws_cls is not None:
                ws = ws_cls.sharedWorkspace()
                full_path_fn = getattr(ws, "fullPathForApplication_", None)
                if callable(full_path_fn):
                    direct_path = full_path_fn(query)
                    if isinstance(direct_path, str) and direct_path.strip():
                        return ["open", direct_path.strip()]
            fm_cls = getattr(AppKit, "NSFileManager", None)
            if fm_cls is not None:
                file_manager = fm_cls.defaultManager()
        except Exception:
            pass

        query_cf = query.casefold()
        query_tokens = [tok.casefold() for tok in _APP_TOKEN_RE.findall(query)]
        token_matches: list[str] = []
        for app_path in _iter_macos_app_bundles(cls._macos_app_search_dirs()):
            names = _read_macos_bundle_names(app_path, file_manager=file_manager)
            names_cf = {n.casefold() for n in names}
            if query_cf in names_cf:
                return ["open", app_path]
            if query_tokens:
                matched_tokens = False
                for name in names:
                    name_tokens = [tok.casefold() for tok in _APP_TOKEN_RE.findall(name)]
                    if len(query_tokens) == 1 and query_tokens[0] in name_tokens:
                        matched_tokens = True
                        break
                    if (
                        len(query_tokens) > 1
                        and len(query_tokens) <= len(name_tokens)
                        and any(
                            name_tokens[i : i + len(query_tokens)] == query_tokens
                            for i in range(len(name_tokens) - len(query_tokens) + 1)
                        )
                    ):
                        matched_tokens = True
                        break
                if matched_tokens:
                    token_matches.append(app_path)
        if len(token_matches) == 1:
            return ["open", token_matches[0]]
        return ["open", "-a", query]

    @staticmethod
    def _cg_click(
        quartz: Any,
        pt: tuple[float, float],
        down_ev: Any,
        up_ev: Any,
        button: Any,
        clicks: int,
        *,
        recheck: Any | None = None,
    ) -> None:
        for idx in range(1, clicks + 1):
            if idx > 1 and callable(recheck):
                recheck()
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
