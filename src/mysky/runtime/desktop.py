"""Cross-platform local desktop runtime for macOS, Linux X11, and Windows Win32."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import platform
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from collections.abc import Callable
from subprocess import (
    CalledProcessError as _SubprocessCalledProcessError,
)
from subprocess import (
    TimeoutExpired as _SubprocessTimeoutError,
)
from typing import Any, NamedTuple

from PIL import Image

from ..audio import probe_local_asr_status
from ..protocol import (
    DEFAULT_AX_MAX_DEPTH,
    ActionKind,
    DesktopAction,
    ExecutionReceipt,
    FrameRecord,
    NormCoord,
    clamp_scroll,
    normalize_key_name,
    now_ms,
    parse_canonical_hotkey,
)
from .base import (
    DesktopRuntime,
    DispatchAborted,
    WindowInfo,
    compute_frame_digest,
    encode_frame_jpeg,
)
from .macos_ax import (
    extract_macos_ax_tree,
    macos_ax_is_trusted,
    parse_macos_window_identity,
)
from .win32_backend import (
    ensure_win32_dpi_awareness,
    resolve_windows_open_target,
    win32_foreground_window,
    win32_grab_screen,
    win32_is_available,
    win32_monitor_bounds,
    win32_mouse_button,
    win32_mouse_click,
    win32_mouse_scroll,
    win32_move_cursor,
    win32_open_target,
    win32_pid_is_alive,
    win32_pointer_position,
    win32_select_all,
    win32_send_hotkey,
    win32_tap_backspace,
    win32_type_text,
    win32_window_bounds,
)
from .win32_dxgi import DxgiDesktopDuplicator, dxgi_is_supported, get_shared_dxgi_duplicator

# Main-thread asyncio event loop ref so macOS worker threads (`asyncio.to_thread`) can drain
# the main thread's CFRunLoop and query `NSWorkspace.frontmostApplication()` without freezing.
_MAIN_THREAD_LOOP_LOCK = threading.Lock()
_MAIN_THREAD_LOOP_REF: weakref.ReferenceType[asyncio.AbstractEventLoop] | None = None
_LOGGER = logging.getLogger(__name__)
_MAX_RUNLOOP_DRAIN_ITERATIONS = 16
_LSAPPINFO_PATH = "/usr/bin/lsappinfo"
_SCREENCAPTURE_PATH = "/usr/sbin/screencapture"
_MACOS_MODERN_MAJOR_VERSION = 15
_MACOS_MSS_SLOW_FALLBACK_S = 2.0
_MACOS_SCREENCAPTURE_TIMEOUT_S = 5
_MACOS_FLOATING_OVERLAY_MIN_LAYER = 1000
_MACOS_CURSOR_WINDOW_MIN_LAYER = 2147483630
_CG_BITMAP_BYTE_ORDER_MASK = 0x7000
_CG_BITMAP_BYTE_ORDER_DEFAULT = 0x0000
_CG_BITMAP_BYTE_ORDER_32_LITTLE = 0x2000
_CG_BITMAP_BYTE_ORDER_32_BIG = 0x4000
_CG_BITMAP_FLOAT_COMPONENTS = 0x0100
_CG_BITMAP_ALPHA_INFO_MASK = 0x1F
_CG_ALPHA_FIRST_MODES = frozenset({2, 4, 6})
_CG_ALPHA_LAST_MODES = frozenset({1, 3, 5})
_LSAPPINFO_PID_RE = re.compile(r'(?:"pid"|\bpid)\s*=\s*(\d+)')
_LSAPPINFO_NAME_RE = re.compile(
    r'(?:"(?:LSDisplayName|CFBundleName|name)"|\b(?:LSDisplayName|CFBundleName|name))\s*=\s*"((?:[^"\\]|\\.)*)"'
)
_LSAPPINFO_HEADER_NAME_RE = re.compile(r'^\s*"((?:[^"\\]|\\.)*)"\s+ASN:', re.MULTILINE)
_LSAPPINFO_BUNDLE_ID_RE = re.compile(
    r'(?:"(?:CFBundleIdentifier|bundleid|bundleID)"|\b(?:CFBundleIdentifier|bundleid|bundleID))\s*=\s*"((?:[^"\\]|\\.)*)"'
)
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
_QUARTZ_UNICODE_UNAVAILABLE = "blocked: macOS Quartz Unicode input unavailable"

_POINTER_ACTIONS = frozenset(
    {
        ActionKind.CLICK,
        ActionKind.DOUBLE_CLICK,
        ActionKind.RIGHT_CLICK,
        ActionKind.MOVE,
    }
)


class _OpenAppNotFoundError(RuntimeError):
    """Raised when a macOS application target cannot be resolved or launched."""


class _MacFrontmostApp(NamedTuple):
    pid: int | None
    app_name: str
    used_runloop: bool
    bundle_id: str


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
    for _ in range(_MAX_RUNLOOP_DRAIN_ITERATIONS):
        if cf_run(default_mode, 0.0, True) != k_handled:
            break
    if timeout_s > 0.0 and cf_run(default_mode, float(timeout_s), True) == k_handled:
        for _ in range(_MAX_RUNLOOP_DRAIN_ITERATIONS - 1):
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


def _unescape_quoted_string(raw_val: str) -> str:
    """Decode a double-quoted string value from `lsappinfo` or `.strings` output."""
    try:
        decoded = json.loads(f'"{raw_val}"')
        return decoded.strip() if isinstance(decoded, str) else ""
    except Exception:
        return raw_val.replace('\\"', '"').replace("\\\\", "\\").strip()


def _macos_major_version() -> int | None:
    """Parse the macOS major version from `platform.mac_ver()[0]`, or None outside macOS."""
    if sys.platform != "darwin" and platform.system().lower() != "darwin":
        return None
    try:
        raw_ver = platform.mac_ver()[0]
    except Exception:
        return None
    if not isinstance(raw_ver, str):
        return None
    head = raw_ver.strip().split(".", 1)[0]
    if head.isascii() and head.isdigit():
        major = int(head)
        return major if major > 0 else None
    return None


def _screencapture_path() -> str | None:
    """Locate macOS `screencapture` CLI, preferring `/usr/sbin/screencapture`."""
    if os.path.isfile(_SCREENCAPTURE_PATH) and os.access(_SCREENCAPTURE_PATH, os.X_OK):
        return _SCREENCAPTURE_PATH
    return shutil.which("screencapture")


def _macos_capture_backend_choice(*, prefer_screencapture: bool = False) -> str:
    """Resolve active macOS screen-capture backend (`screencapture` or `mss`)."""
    raw = os.environ.get("MYSKY_MACOS_CAPTURE_BACKEND", "auto").strip().lower()
    if raw == "screencapture":
        return "screencapture"
    if raw == "mss":
        return "mss"
    if prefer_screencapture:
        return "screencapture"
    major = _macos_major_version()
    if major is not None and major >= _MACOS_MODERN_MAJOR_VERSION and _screencapture_path():
        return "screencapture"
    return "mss"


def _parse_positive_int_env(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw or not raw.isascii() or not raw.isdigit():
        return None
    val = int(raw)
    return val if 1 <= val <= 0x7FFFFFFF else None


_STDLIB_OS_KILL = os.kill


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32" and os.kill is _STDLIB_OS_KILL:
        return win32_pid_is_alive(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _macos_cgimage_raw_rgb_mode(bitmap_info: int, bpc: int, bpp: int) -> str | None:
    """Map CoreGraphics 32bpp/8bpc `bitmapInfo` to a Pillow raw RGB unpack mode."""
    if bpc != 8 or bpp != 32 or (bitmap_info & _CG_BITMAP_FLOAT_COMPONENTS):
        return None
    byte_order = bitmap_info & _CG_BITMAP_BYTE_ORDER_MASK
    alpha = bitmap_info & _CG_BITMAP_ALPHA_INFO_MASK
    if byte_order == _CG_BITMAP_BYTE_ORDER_32_LITTLE:
        if alpha in _CG_ALPHA_FIRST_MODES:
            return "BGRX"
        if alpha in _CG_ALPHA_LAST_MODES:
            return "XBGR"
        return None
    if byte_order in (_CG_BITMAP_BYTE_ORDER_DEFAULT, _CG_BITMAP_BYTE_ORDER_32_BIG):
        if alpha in _CG_ALPHA_FIRST_MODES:
            return "XRGB"
        if alpha in _CG_ALPHA_LAST_MODES:
            return "RGBX"
    return None


def _macos_cursor_window_level(quartz_mod: Any) -> int:
    """Return macOS Window Server cursor layer (`kCGCursorWindowLevelKey`, fallback `2147483630`)."""
    level_fn = getattr(quartz_mod, "CGWindowLevelForKey", None)
    cursor_key = getattr(quartz_mod, "kCGCursorWindowLevelKey", None)
    if callable(level_fn) and cursor_key is not None and not isinstance(cursor_key, bool):
        try:
            level = level_fn(cursor_key)
        except Exception:
            return _MACOS_CURSOR_WINDOW_MIN_LAYER
        if (
            not isinstance(level, bool)
            and isinstance(level, int)
            and level > _MACOS_FLOATING_OVERLAY_MIN_LAYER
        ):
            return level
    return _MACOS_CURSOR_WINDOW_MIN_LAYER


def _should_avoid_macos_appkit() -> bool:
    """Avoid `AppKit.NSWorkspace` on macOS 15+ unless explicitly opted in via env var."""
    if sys.platform != "darwin":
        return False
    mode = os.environ.get("MYSKY_MACOS_FRONTMOST_BACKEND", "auto").strip().lower()
    if mode == "nsworkspace":
        return False
    if mode == "lsappinfo":
        return True
    major = _macos_major_version()
    return major is not None and major >= _MACOS_MODERN_MAJOR_VERSION


def _use_macos_lsappinfo_frontmost() -> bool:
    return _should_avoid_macos_appkit() and _lsappinfo_available()


def _lsappinfo_available() -> bool:
    return os.path.isfile(_LSAPPINFO_PATH) and os.access(_LSAPPINFO_PATH, os.X_OK)


def _parse_lsappinfo_name(output: str) -> str:
    for pat in (_LSAPPINFO_NAME_RE, _LSAPPINFO_HEADER_NAME_RE):
        match = pat.search(output)
        if match:
            name = _unescape_quoted_string(match.group(1))
            if name:
                return name
    return ""


def _macos_frontmost_info_via_lsappinfo() -> tuple[int, str, str] | None:
    """Query live LaunchServices frontmost `(pid, app_name, bundle_id)` without AppKit."""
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
        proc_info = subprocess.run(
            [
                _LSAPPINFO_PATH,
                "info",
                "-only",
                "pid",
                "-only",
                "name",
                "-only",
                "bundleid",
                asn,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        )
        if proc_info.returncode != 0:
            return None
        info_out = proc_info.stdout or ""
        m_pid = _LSAPPINFO_PID_RE.search(info_out)
        pid = _parse_positive_int(m_pid.group(1)) if m_pid else None
        if pid is None:
            return None
        app_name = _parse_lsappinfo_name(info_out)
        if not app_name:
            return None
        m_bid = _LSAPPINFO_BUNDLE_ID_RE.search(info_out)
        bundle_id = _unescape_quoted_string(m_bid.group(1)) if m_bid else ""
        return (pid, app_name, bundle_id)
    except Exception:
        return None


def _macos_frontmost_via_lsappinfo() -> tuple[int, str] | None:
    """Query live LaunchServices frontmost `(pid, app_name)` without relying on NSRunLoop."""
    info = _macos_frontmost_info_via_lsappinfo()
    return (info[0], info[1]) if info is not None else None


def _is_macos_finder_app(app_name: str, bundle_id: str = "") -> bool:
    if bundle_id:
        return bundle_id.strip().lower() == "com.apple.finder"
    return app_name.strip().lower() in {"finder", "访达"}


def _parse_cg_window_bounds(raw_bounds: Any) -> tuple[int, int, int, int] | None:
    """Parse a Quartz `kCGWindowBounds` dict into `(x, y, width, height)` integers, or None."""
    if raw_bounds is None or not (isinstance(raw_bounds, dict) or hasattr(raw_bounds, "get")):
        return None
    vals: list[int] = []
    for key in ("X", "Y", "Width", "Height"):
        raw = raw_bounds.get(key)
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

    Only three narrow overlay classes qualify to anchor onto an underlying same-PID main window:
    1. Ultra-thin untitled status/preview strips (e.g. bottom URL preview bar, `ch <= 40`,
       `<= 15%` area).
    2. Untitled in-window dropdown/completion popups below the title bar of a titled main window
       (e.g. Chrome Omnibox autocomplete or IME candidate panel: `bool(main_title.strip())`,
       strictly smaller than main, `<= 65%` area, contained within main bounds plus `<= 8px`
       shadow slack, and `cy >= my + 20`).
    3. Small transient bubbles with a distinct non-empty title (`cw <= 440`, `ch <= 280`,
       `< 15%` area), such as translate or save-password popups.

    Independent same-title, full-size untitled, untitled-parent, or normal-sized secondary windows
    never qualify and keep their own `window_id`, `title`, and `bounds`.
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
    norm_main = main_title.strip()
    if not norm_child:
        if ch <= 40 and child_area * 100 <= main_area * 15:
            return True
        return (
            bool(norm_main)
            and cw < mw
            and ch < mh
            and child_area * 100 <= main_area * 65
            and cx >= mx - 8
            and cy >= my + 20
            and cx + cw <= mx + mw + 8
            and cy + ch <= my + mh + 8
        )
    if norm_child == norm_main:
        return False
    return cw <= 440 and ch <= 280 and child_area * 100 < main_area * 15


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
        cleaned = _unescape_quoted_string(m.group(1))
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


def _extract_nsworkspace_frontmost(ws_cls: Any, *, used_runloop: bool) -> _MacFrontmostApp:
    ws = ws_cls.sharedWorkspace()
    app = ws.frontmostApplication()
    if app is None:
        return _MacFrontmostApp(None, "", used_runloop, "")
    pid = _parse_positive_int(app.processIdentifier())
    app_name = str(app.localizedName() or "").strip()
    bid_fn = getattr(app, "bundleIdentifier", None)
    bundle_id = str(bid_fn() or "").strip() if callable(bid_fn) else ""
    return _MacFrontmostApp(pid, app_name, used_runloop, bundle_id)


def _read_nsworkspace_on_main(ws_cls: Any, pump_timeout_s: float) -> _MacFrontmostApp:
    used_runloop = _drain_macos_main_runloop(timeout_s=pump_timeout_s)
    with _objc_autorelease_pool():
        return _extract_nsworkspace_frontmost(ws_cls, used_runloop=used_runloop)


def _read_macos_frontmost_app(
    ws_cls: Any,
    *,
    pump_timeout_s: float = 0.0,
) -> _MacFrontmostApp:
    """Read live macOS frontmost `(pid, app_name, bundle_id)` across main and worker threads.

    When running on a worker thread (such as `asyncio.to_thread` inside `mysky ui`), trampolines
    RunLoop draining and `NSWorkspace` reading onto the registered main-thread asyncio loop. When
    no responsive main-thread loop exists, falls back to live `/usr/bin/lsappinfo` (or fails closed
    if CoreFoundation is present and un-pumpable) rather than returning a frozen `NSWorkspace` cache.
    """
    if threading.current_thread() is threading.main_thread():
        return _read_nsworkspace_on_main(ws_cls, pump_timeout_s)

    with _MAIN_THREAD_LOOP_LOCK:
        main_loop = _MAIN_THREAD_LOOP_REF() if _MAIN_THREAD_LOOP_REF is not None else None
    if main_loop is not None and main_loop.is_running() and not main_loop.is_closed():
        done = threading.Event()
        state_lock = threading.Lock()
        abandoned = False
        result_box: list[_MacFrontmostApp] = []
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
        live = _macos_frontmost_info_via_lsappinfo()
        if live is None:
            return _MacFrontmostApp(None, "", False, "")
        return _MacFrontmostApp(live[0], live[1], False, live[2])

    if _has_corefoundation_runloop():
        return _MacFrontmostApp(None, "", False, "")

    return _extract_nsworkspace_frontmost(ws_cls, used_runloop=False)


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
    sherpa_installed = _has_module("sherpa_onnx")
    local_asr_dir = os.environ.get("MYSKY_LOCAL_ASR_MODEL_DIR", "").strip()
    local_asr_ready, local_asr_detail = probe_local_asr_status(local_asr_dir)
    if not sherpa_installed and local_asr_ready:
        local_asr_ready = False
        local_asr_detail = (
            "未安装 sherpa-onnx（运行 pip install 'mysky[local-asr]'，或在设置里切回远端网关识别）"
        )
    checks: dict[str, Any] = {
        "platform": system,
        "python": sys.version.split()[0],
        "mss_installed": _has_module("mss"),
        "sherpa_onnx_installed": sherpa_installed,
        "local_asr_ready": bool(local_asr_ready),
        "local_asr_files_present": bool(local_asr_ready),
        "local_asr_verified": False,
        "local_asr_detail": str(local_asr_detail),
    }
    if not checks["mss_installed"]:
        warnings.append(
            "mss is not installed; screen capture requires `pip install 'mysky[desktop]'`"
        )
    raw_voice_ch = os.environ.get("MYSKY_VOICE_CHANNEL", "").strip().lower()
    voice_channel = raw_voice_ch if raw_voice_ch in {"local", "gateway", "off"} else "local"
    if voice_channel == "local" and not local_asr_ready:
        warnings.append(f"local ASR not ready (MYSKY_VOICE_CHANNEL=local): {local_asr_detail}")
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
        checks["open_cli"] = bool(shutil.which("open"))
        checks["ax_trusted"] = macos_ax_is_trusted()
        checks["screencapture_cli"] = bool(_screencapture_path())
        checks["macos_capture_backend"] = _macos_capture_backend_choice()
        if not checks["quartz_installed"]:
            warnings.append(
                "Quartz (pyobjc-framework-Quartz) missing; macOS window/pointer/Unicode text "
                "input unavailable; install via `pip install 'mysky[desktop]'`"
            )
        if not checks["appkit_installed"]:
            warnings.append(
                "AppKit (pyobjc-framework-Cocoa) missing; macOS foreground window verification "
                "requires `pip install 'mysky[desktop]'`"
            )
        if not checks["ax_trusted"]:
            warnings.append(
                "macOS Accessibility permission (AXIsProcessTrusted) not granted; UI accessibility "
                "tree extraction will gracefully degrade to screenshot-only mode"
            )
        if checks["macos_capture_backend"] == "screencapture" and not checks["screencapture_cli"]:
            warnings.append(
                "screencapture CLI missing; macOS screen capture backend 'screencapture' will fail"
            )
    elif system == "windows":
        checks["win32_available"] = win32_is_available()
        checks["dxgi_available"] = dxgi_is_supported()
        checks["dpi_aware"] = ensure_win32_dpi_awareness()
        win_mode = os.environ.get("MYSKY_WINDOWS_CAPTURE_BACKEND", "auto").strip().lower()
        if win_mode == "gdi":
            checks["windows_capture_backend"] = "win32_gdi"
        elif win_mode == "mss":
            checks["windows_capture_backend"] = "mss" if checks["mss_installed"] else "win32_gdi"
        elif checks["dxgi_available"]:
            checks["windows_capture_backend"] = "dxgi"
        else:
            checks["windows_capture_backend"] = "mss" if checks["mss_installed"] else "win32_gdi"
        if not checks["win32_available"]:
            warnings.append("Win32 user32/kernel32 ctypes bindings unavailable")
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


def _xdotool_query(*args: str) -> str | None:
    proc = subprocess.run(
        ["xdotool", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        timeout=2,
    )
    return proc.stdout if proc.returncode == 0 else None


def _parse_xdotool_shell_kv(stdout: str, keys: tuple[str, ...]) -> dict[str, int]:
    wanted = set(keys)
    vals: dict[str, int] = {}
    for line in stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            if k in wanted and v.lstrip("-").isdigit():
                vals[k] = int(v)
    return vals


class LocalDesktopRuntime(DesktopRuntime):
    """Real OS desktop runtime with clean platform dispatch for macOS and Linux X11."""

    _MACOS_REPLACE_SELECT_SETTLE_S = 0.045
    _MACOS_REPLACE_DELETE_SETTLE_S = 0.025
    _MACOS_VK_ANSI_A = 0
    _MACOS_VK_DELETE = 51

    def __init__(
        self,
        monitor_index: int = 1,
        *,
        capture_exclusions_provider: (
            Callable[[], tuple[frozenset[int], frozenset[int]]] | None
        ) = None,
    ) -> None:
        self.monitor_index = max(1, monitor_index)
        self.system = platform.system().lower()
        self._macos_prefer_screencapture = False
        self._macos_quartz_exclude_disabled = False
        self._macos_quartz_exclude_fallback_reason: str | None = None
        self._macos_quartz_exclude_warned = False
        self._capture_exclusions_provider = capture_exclusions_provider
        self._env_exclude_pid = _parse_positive_int_env("MYSKY_CAPTURE_EXCLUDE_PID")
        self._win32_dxgi: DxgiDesktopDuplicator | None = None
        self._win32_dxgi_disabled = False
        self._win32_dxgi_lock = threading.Lock()
        register_macos_main_loop()

    def _active_win32_dxgi(self) -> DxgiDesktopDuplicator | None:
        if self.system != "windows" or self._win32_dxgi_disabled:
            return None
        mode = os.environ.get("MYSKY_WINDOWS_CAPTURE_BACKEND", "auto").strip().lower()
        if mode in {"mss", "gdi"} or not dxgi_is_supported():
            return None
        with self._win32_dxgi_lock:
            if self._win32_dxgi is None:
                self._win32_dxgi = get_shared_dxgi_duplicator(self.monitor_index)
            return self._win32_dxgi

    def _disable_win32_dxgi(self, exc: Exception) -> None:
        with self._win32_dxgi_lock:
            if not self._win32_dxgi_disabled:
                self._win32_dxgi_disabled = True
                _LOGGER.warning(
                    "Windows DXGI capture unavailable (%s); falling back to mss/GDI",
                    type(exc).__name__,
                )
            self._win32_dxgi = None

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

    def _sleep_dispatch_settle(self, duration_s: float, *, poll_s: float = 0.01) -> bool:
        """Sleep up to `duration_s` in cancel-aware slices; returns False immediately if cancelled."""
        deadline = time.monotonic() + max(0.0, duration_s)
        while time.monotonic() < deadline:
            if self._is_dispatch_cancelled():
                return False
            time.sleep(min(poll_s, max(0.0, deadline - time.monotonic())))
        return not self._is_dispatch_cancelled()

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
            stdout = _xdotool_query("getwindowgeometry", "--shell", wid)
            if stdout is None:
                return None
            vals = _parse_xdotool_shell_kv(stdout, ("X", "Y", "WIDTH", "HEIGHT"))
            if (
                all(k in vals for k in ("X", "Y", "WIDTH", "HEIGHT"))
                and vals["WIDTH"] > 0
                and vals["HEIGHT"] > 0
            ):
                return (vals["X"], vals["Y"], vals["WIDTH"], vals["HEIGHT"])
        except Exception:
            return None
        return None

    def _prepare_targetless_scroll(self) -> dict[str, Any]:
        pinned = self._get_pinned_prep() or {}
        exp_win = pinned.get("_expected_window")
        win_bounds = exp_win.bounds if isinstance(exp_win, WindowInfo) else None
        if win_bounds is None and self.system == "linux" and isinstance(exp_win, WindowInfo):
            win_bounds = self._linux_window_bounds(exp_win.window_id)
        elif win_bounds is None and self.system == "windows" and isinstance(exp_win, WindowInfo):
            win_bounds = win32_window_bounds(exp_win.window_id)
        scroll_pt = self._compute_fallback_scroll_target(
            self._effective_screen_bounds(), win_bounds
        )
        if scroll_pt is None:
            raise DispatchAborted(
                "blocked",
                "blocked: foreground window outside target display",
            )
        return {"scroll_target_px": scroll_pt}

    def prepare_action(self, action: DesktopAction) -> dict[str, Any] | None:
        """Stage pre-dispatch metadata (scroll anchor, Quartz typing check, OS app lookup)
        BEFORE final live safety checks so no blocking lookup runs after verification.
        """
        if action.kind is ActionKind.SCROLL and action.target is None:
            if self.system in {"darwin", "linux", "windows"}:
                return self._prepare_targetless_scroll()
            return None
        if action.kind is ActionKind.TYPE_TEXT:
            self._validate_type_text(action.text)
            if self.system == "darwin":
                try:
                    import Quartz

                    if self._supports_quartz_unicode(Quartz, require_command_flag=action.replace):
                        return {"direct_quartz_type": True}
                except Exception:
                    pass
                raise DispatchAborted("blocked", _QUARTZ_UNICODE_UNAVAILABLE)
            return None
        if action.kind is ActionKind.OPEN_APP and self.system == "darwin":
            if self._is_dispatch_cancelled():
                raise DispatchAborted("cancelled", "cancelled")
            cmd = self._resolve_macos_open_cmd(action.text)
            if self._is_dispatch_cancelled():
                raise DispatchAborted("cancelled", "cancelled")
            if cmd is None:
                return {"macos_open_not_found": True}
            return {"macos_open_cmd": cmd}
        if action.kind is ActionKind.OPEN_APP and self.system == "windows":
            if self._is_dispatch_cancelled():
                raise DispatchAborted("cancelled", "cancelled")
            target = resolve_windows_open_target(action.text)
            if self._is_dispatch_cancelled():
                raise DispatchAborted("cancelled", "cancelled")
            if target is None:
                return {"windows_open_not_found": True}
            return {"windows_open_target": target}
        return None

    def _select_mss_monitor(self, sct: Any) -> dict[str, int]:
        idx = min(self.monitor_index, len(sct.monitors) - 1)
        return sct.monitors[idx]

    def _grab_mss(self) -> Image.Image:
        import mss

        mss_cls = getattr(mss, "MSS", mss.mss)
        # Open a fresh mss context per call so worker-thread captures stay X11/GDI thread-safe.
        with mss_cls() as sct:
            mon = self._select_mss_monitor(sct)
            shot = sct.grab(mon)
            return Image.frombuffer("RGB", shot.size, shot.bgra, "raw", "BGRX", 0, 1).copy()

    def _grab_macos_screencapture(self) -> Image.Image:
        sc_bin = _screencapture_path()
        if not sc_bin:
            raise RuntimeError("macOS screencapture binary not found")
        display_idx = max(1, int(self.monitor_index))
        fd, tmp_path = tempfile.mkstemp(prefix="mysky-cap-", suffix=".bmp")
        try:
            os.close(fd)
            cmd = [sc_bin, "-x", "-D", str(display_idx), "-t", "bmp", tmp_path]
            try:
                proc = subprocess.run(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    timeout=_MACOS_SCREENCAPTURE_TIMEOUT_S,
                    check=False,
                )
            except _SubprocessTimeoutError as exc:
                raise RuntimeError(
                    f"macOS screencapture timed out after {_MACOS_SCREENCAPTURE_TIMEOUT_S}s "
                    f"(display={display_idx})"
                ) from exc
            except OSError as exc:
                raise RuntimeError(f"macOS screencapture failed to execute: {exc}") from exc

            if proc.returncode != 0:
                raw_err = proc.stderr
                if isinstance(raw_err, bytes):
                    err_msg = raw_err.decode("utf-8", errors="replace").strip()
                else:
                    err_msg = str(raw_err or "").strip()
                detail = f": {err_msg}" if err_msg else ""
                raise RuntimeError(
                    f"macOS screencapture failed (rc={proc.returncode}, display={display_idx})"
                    f"{detail}"
                )

            try:
                file_size = os.path.getsize(tmp_path)
            except OSError as exc:
                raise RuntimeError(
                    f"macOS screencapture produced no readable output (display={display_idx})"
                ) from exc
            if file_size <= 0:
                raise RuntimeError(
                    f"macOS screencapture produced an empty capture (display={display_idx}; "
                    "check macOS Screen Recording permission)"
                )

            try:
                with Image.open(tmp_path) as im:
                    rgb = im.convert("RGB")
                    rgb.load()
                    return rgb
            except Exception as exc:
                raise RuntimeError(
                    f"macOS screencapture output could not be decoded as an image: {exc}"
                ) from exc
        finally:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)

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
        if self.system == "windows":
            ensure_win32_dpi_awareness()
            win_bounds = win32_monitor_bounds(self.monitor_index)
            if win_bounds is not None:
                return win_bounds
        if _has_module("mss"):
            import mss

            mss_cls = getattr(mss, "MSS", mss.mss)
            with mss_cls() as sct:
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

    def _active_macos_capture_exclusions(self) -> tuple[frozenset[int], frozenset[int]]:
        if self._capture_exclusions_provider is not None:
            raw_wids, raw_pids = self._capture_exclusions_provider()
            return frozenset(raw_wids), frozenset(raw_pids)
        pid = self._env_exclude_pid
        if pid is not None:
            if not _pid_is_alive(pid):
                self._env_exclude_pid = None
                return frozenset(), frozenset()
            return frozenset(), frozenset({pid})
        return frozenset(), frozenset()

    def _grab_macos_quartz_excluding_windows(
        self,
        excluded_wids: frozenset[int],
        excluded_pids: frozenset[int],
    ) -> tuple[Image.Image | None, str]:
        """Composite the target macOS display while omitting MySky's own visible overlays.

        Returns `(image, status)` where `status` distinguishes `"ok"`, `"no_overlay"`
        (no registered overlay window is currently on screen), and `"unavailable"`
        (Quartz composite failed or returned an unusable image).
        """
        if not excluded_wids and not excluded_pids:
            return None, "no_overlay"
        with _objc_autorelease_pool():
            import Quartz

            req_callables = (
                "CGWindowListCopyWindowInfo",
                "CGWindowListCreateImageFromArray",
                "CGDisplayBounds",
                "CGImageGetWidth",
                "CGImageGetHeight",
                "CGImageGetBytesPerRow",
                "CGImageGetBitsPerPixel",
                "CGImageGetBitsPerComponent",
                "CGImageGetBitmapInfo",
                "CGImageGetDataProvider",
                "CGDataProviderCopyData",
            )
            if not all(callable(getattr(Quartz, name, None)) for name in req_callables):
                return None, "unavailable"
            opt_on_screen = getattr(Quartz, "kCGWindowListOptionOnScreenOnly", None)
            null_wid = getattr(Quartz, "kCGNullWindowID", None)
            img_default = getattr(Quartz, "kCGWindowImageDefault", None)
            if opt_on_screen is None or null_wid is None or img_default is None:
                return None, "unavailable"

            raw_windows = Quartz.CGWindowListCopyWindowInfo(opt_on_screen, null_wid)
            if not raw_windows:
                return None, "unavailable"

            cursor_level = _macos_cursor_window_level(Quartz)
            keep_wids: list[int] = []
            excluded_count = 0
            for entry in raw_windows:
                if not hasattr(entry, "get"):
                    continue
                wid = entry.get("kCGWindowNumber")
                if isinstance(wid, bool) or not isinstance(wid, int) or wid <= 0:
                    continue
                pid = entry.get("kCGWindowOwnerPID")
                pid_int = pid if (not isinstance(pid, bool) and isinstance(pid, int)) else None
                layer = entry.get("kCGWindowLayer", 0)
                layer_int = layer if (not isinstance(layer, bool) and isinstance(layer, int)) else 0
                if wid in excluded_wids or (
                    pid_int is not None
                    and pid_int in excluded_pids
                    and layer_int >= _MACOS_FLOATING_OVERLAY_MIN_LAYER
                ):
                    excluded_count += 1
                    continue
                # Omit macOS Window Server cursor sprites so model frames match cursor-free
                # `screencapture -x` captures without counting them as MySky overlays.
                if layer_int >= cursor_level:
                    continue
                keep_wids.append(wid)

            if excluded_count == 0:
                return None, "no_overlay"
            if not keep_wids:
                return None, "unavailable"

            display_id = self._select_macos_display(Quartz)
            display_bounds = Quartz.CGDisplayBounds(display_id)
            cg_img = Quartz.CGWindowListCreateImageFromArray(display_bounds, keep_wids, img_default)
            if cg_img is None:
                return None, "unavailable"

            width = int(Quartz.CGImageGetWidth(cg_img))
            height = int(Quartz.CGImageGetHeight(cg_img))
            bpc = int(Quartz.CGImageGetBitsPerComponent(cg_img))
            bpp = int(Quartz.CGImageGetBitsPerPixel(cg_img))
            bpr = int(Quartz.CGImageGetBytesPerRow(cg_img))
            bitmap_info = int(Quartz.CGImageGetBitmapInfo(cg_img))
            raw_mode = _macos_cgimage_raw_rgb_mode(bitmap_info, bpc, bpp)
            if raw_mode is None or width <= 0 or height <= 0 or bpr < width * 4:
                return None, "unavailable"

            provider = Quartz.CGImageGetDataProvider(cg_img)
            if provider is None:
                return None, "unavailable"
            raw_data = Quartz.CGDataProviderCopyData(provider)
            if raw_data is None:
                return None, "unavailable"
            try:
                buf: Any = memoryview(raw_data)
            except TypeError:
                buf = bytes(raw_data)
            if len(buf) < bpr * height:
                return None, "unavailable"
            img = Image.frombuffer("RGB", (width, height), buf, "raw", raw_mode, bpr, 1)
            owned = img.convert("RGB") if img.mode != "RGB" else img.copy()
            return owned, "ok"

    def capture_image(self) -> Image.Image:
        if self.system == "windows":
            ensure_win32_dpi_awareness()
            dxgi = self._active_win32_dxgi()
            if dxgi is not None:
                try:
                    return dxgi.grab()
                except Exception as exc:
                    self._disable_win32_dxgi(exc)
            mode = os.environ.get("MYSKY_WINDOWS_CAPTURE_BACKEND", "auto").strip().lower()
            if mode != "gdi" and _has_module("mss"):
                try:
                    return self._grab_mss()
                except Exception:
                    pass
            win_bounds = win32_monitor_bounds(self.monitor_index)
            if win_bounds is not None:
                return win32_grab_screen(win_bounds)
            return self._grab_mss()
        if self.system != "darwin":
            return self._grab_mss()
        raw_mode = os.environ.get("MYSKY_MACOS_CAPTURE_BACKEND", "auto").strip().lower()
        if raw_mode not in {"screencapture", "mss"} and not self._macos_quartz_exclude_disabled:
            excluded_wids, excluded_pids = self._active_macos_capture_exclusions()
            if excluded_wids or excluded_pids:
                t0 = time.monotonic()
                excluded_img: Image.Image | None = None
                exclude_status = "unavailable"
                try:
                    excluded_img, exclude_status = self._grab_macos_quartz_excluding_windows(
                        excluded_wids, excluded_pids
                    )
                except Exception as exc:
                    excluded_img = None
                    exclude_status = f"error:{type(exc).__name__}"
                elapsed_s = time.monotonic() - t0
                if elapsed_s > _MACOS_MSS_SLOW_FALLBACK_S:
                    self._macos_quartz_exclude_disabled = True
                    self._macos_quartz_exclude_fallback_reason = "slow_capture"
                    if not self._macos_quartz_exclude_warned:
                        self._macos_quartz_exclude_warned = True
                        _LOGGER.warning(
                            "macOS Quartz overlay exclusion exceeded %.1fs (%.2fs); "
                            "falling back to standard capture for subsequent frames",
                            _MACOS_MSS_SLOW_FALLBACK_S,
                            elapsed_s,
                        )
                elif excluded_img is None and exclude_status != "no_overlay":
                    self._macos_quartz_exclude_fallback_reason = exclude_status
                    if not self._macos_quartz_exclude_warned:
                        self._macos_quartz_exclude_warned = True
                        _LOGGER.warning(
                            "macOS Quartz overlay exclusion unavailable (%s); "
                            "falling back to standard capture",
                            exclude_status,
                        )
                if excluded_img is not None:
                    return excluded_img
        backend = _macos_capture_backend_choice(
            prefer_screencapture=self._macos_prefer_screencapture
        )
        if backend == "screencapture":
            return self._grab_macos_screencapture()
        if raw_mode == "mss":
            return self._grab_mss()
        t0 = time.monotonic()
        try:
            img = self._grab_mss()
        except Exception:
            if _screencapture_path():
                self._macos_prefer_screencapture = True
                return self._grab_macos_screencapture()
            raise
        if time.monotonic() - t0 > _MACOS_MSS_SLOW_FALLBACK_S and _screencapture_path():
            self._macos_prefer_screencapture = True
        return img

    def _can_use_win32_dxgi_fast_frame(self) -> bool:
        return (
            self.system == "windows"
            and "capture_image" not in self.__dict__
            and type(self).capture_image is LocalDesktopRuntime.capture_image
            and self._active_win32_dxgi() is not None
        )

    def capture_frame(
        self,
        frame_seq: int,
        *,
        max_width: int = 1280,
        quality: int = 80,
    ) -> FrameRecord:
        if self._can_use_win32_dxgi_fast_frame():
            dxgi = self._active_win32_dxgi()
            if dxgi is not None:
                try:
                    win_before = self.foreground_window()
                    img, (nat_w, nat_h), epoch = dxgi.grab_for_encode(max_width=max_width)
                    win_after = self.foreground_window()
                    digest = dxgi.get_cached_digest(epoch)
                    if digest is None:
                        digest = compute_frame_digest(img)
                        dxgi.set_cached_digest(epoch, digest)
                    jpeg_bytes = dxgi.get_cached_jpeg(epoch, max_width, quality)
                    if jpeg_bytes is None:
                        jpeg_bytes, _ = encode_frame_jpeg(
                            img, max_width=max_width, quality=quality, digest=digest
                        )
                        dxgi.set_cached_jpeg(epoch, max_width, quality, jpeg_bytes)
                    return FrameRecord(
                        frame_seq=frame_seq,
                        captured_ms=now_ms(),
                        width=nat_w,
                        height=nat_h,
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
                except Exception as exc:
                    self._disable_win32_dxgi(exc)
        return super().capture_frame(frame_seq, max_width=max_width, quality=quality)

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
        if self._can_use_win32_dxgi_fast_frame():
            dxgi = self._active_win32_dxgi()
            if dxgi is not None:
                win_before = self.foreground_window()
                if pre_capture_allow is not None and not pre_capture_allow(win_before):
                    return None
                try:
                    img, (nat_w, nat_h), epoch = dxgi.grab_for_encode(max_width=max_width)
                    digest = dxgi.get_cached_digest(epoch)
                    if digest is None:
                        digest = compute_frame_digest(img)
                        dxgi.set_cached_digest(epoch, digest)
                    if not force and digest == last_digest:
                        return None
                    win_after = self.foreground_window()
                    jpeg_bytes = dxgi.get_cached_jpeg(epoch, max_width, quality)
                    if jpeg_bytes is None:
                        jpeg_bytes, _ = encode_frame_jpeg(
                            img, max_width=max_width, quality=quality, digest=digest
                        )
                        dxgi.set_cached_jpeg(epoch, max_width, quality, jpeg_bytes)
                    return FrameRecord(
                        frame_seq=frame_seq,
                        captured_ms=now_ms(),
                        width=nat_w,
                        height=nat_h,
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
                except Exception as exc:
                    self._disable_win32_dxgi(exc)
        return super().capture_if_changed(
            frame_seq,
            last_digest=last_digest,
            force=force,
            max_width=max_width,
            quality=quality,
            pre_capture_allow=pre_capture_allow,
        )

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
        """Extract a bounded macOS AX tree aligned to the active monitor's `CGDisplayBounds`."""
        if self.system != "darwin" or not frame.window_stable or not frame.window_readable:
            return ""
        if self._is_frame_protected(
            frame,
            is_protected_title=is_protected_title,
            is_protected_bundle_id=is_protected_bundle_id,
        ):
            return ""
        ident = parse_macos_window_identity(frame.window_id)
        if ident is None or not macos_ax_is_trusted():
            return ""
        pid, expected_window_id = ident
        try:
            bounds = self._effective_screen_bounds()
        except Exception:
            return ""
        return extract_macos_ax_tree(
            pid=pid,
            screen_bounds=bounds,
            expected_window_id=expected_window_id,
            expected_window_title=frame.window_title,
            max_nodes=max_nodes,
            max_depth=max_depth,
            timeout_ms=timeout_ms,
            max_chars=max_chars,
            is_protected_title=is_protected_title,
        )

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
                if all(
                    (ov_bounds := _parse_cg_window_bounds(ov.get("kCGWindowBounds"))) is not None
                    and _is_same_pid_transient_child(
                        str(ov.get("kCGWindowName") or "").strip(),
                        ov_bounds,
                        cand_bounds,
                        cand_title,
                    )
                    for ov in overlays
                ):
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

    @classmethod
    def _macos_resolve_foreground_windows(
        cls, visible_l0: list[dict[str, Any]], front: _MacFrontmostApp
    ) -> WindowInfo:
        pid = front.pid
        assert pid is not None
        app_name = front.app_name
        bundle_id = front.bundle_id
        top = visible_l0[0] if visible_l0 else None
        if top is None:
            if _is_macos_finder_app(app_name, bundle_id):
                return WindowInfo(
                    title="Desktop",
                    app_name=app_name,
                    owner_name=app_name,
                    window_id=f"cgdesktop:{pid}",
                    readable=True,
                    bundle_id=bundle_id,
                )
            return WindowInfo(
                title="",
                app_name=app_name,
                window_id="",
                readable=False,
                bundle_id=bundle_id,
            )

        owner_pid = _parse_positive_int(top.get("kCGWindowOwnerPID"))
        if owner_pid != pid:
            win_num = _parse_positive_int(top.get("kCGWindowNumber"))
            owner_name = str(top.get("kCGWindowOwnerName") or "").strip()
            title = str(top.get("kCGWindowName") or "").strip()
            has_own_l0 = any(
                _parse_positive_int(w.get("kCGWindowOwnerPID")) == pid for w in visible_l0
            )
            if _is_macos_finder_app(app_name, bundle_id) and not has_own_l0:
                return WindowInfo(
                    title=f"Desktop | {title}" if title else "Desktop",
                    app_name=app_name,
                    owner_name=owner_name or app_name,
                    window_id=f"cgdesktop:{pid}",
                    readable=True,
                    bundle_id=bundle_id,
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
                bundle_id=bundle_id,
            )

        primary, combined_title, primary_bounds = cls._select_macos_primary_window(visible_l0, pid)
        primary_wid = _parse_positive_int(primary.get("kCGWindowNumber"))
        primary_owner = str(primary.get("kCGWindowOwnerName") or "").strip()
        if primary_wid is None:
            return WindowInfo(
                title=combined_title,
                app_name=app_name,
                owner_name=primary_owner,
                window_id="",
                readable=False,
                bundle_id=bundle_id,
            )
        return WindowInfo(
            title=combined_title,
            app_name=app_name,
            owner_name=primary_owner,
            window_id=f"cgwin:{pid}:{primary_wid}",
            readable=True,
            bounds=primary_bounds,
            bundle_id=bundle_id,
        )

    @classmethod
    def _macos_foreground_inprocess(cls) -> WindowInfo | None:
        try:
            import Quartz
        except Exception:
            return None
        copy_fn = getattr(Quartz, "CGWindowListCopyWindowInfo", None)
        if not callable(copy_fn):
            return None

        use_lsappinfo = _use_macos_lsappinfo_frontmost()
        ws_cls: Any | None = None
        if not use_lsappinfo:
            try:
                import AppKit
            except Exception:
                return None
            ws_cls = getattr(AppKit, "NSWorkspace", None)
            if ws_cls is None:
                return None

        def _read_front(pump_timeout_s: float = 0.0) -> _MacFrontmostApp:
            if use_lsappinfo:
                live = _macos_frontmost_info_via_lsappinfo()
                if live is None:
                    return _MacFrontmostApp(None, "", False, "")
                return _MacFrontmostApp(live[0], live[1], False, live[2])
            return _read_macos_frontmost_app(ws_cls, pump_timeout_s=pump_timeout_s)

        opts = int(getattr(Quartz, "kCGWindowListOptionOnScreenOnly", 1)) | int(
            getattr(Quartz, "kCGWindowListExcludeDesktopElements", 16)
        )
        null_wid = int(getattr(Quartz, "kCGNullWindowID", 0))
        try:
            front = _read_front(0.0)
            if front.pid is None or not front.app_name:
                return WindowInfo(readable=False, bundle_id=front.bundle_id)
            used_runloop = front.used_runloop
            for attempt in range(2):
                windows = copy_fn(opts, null_wid) or []
                after = _read_front(0.0)
                if after.pid is None or not after.app_name:
                    return WindowInfo(
                        title="",
                        app_name=front.app_name,
                        window_id="",
                        readable=False,
                        bundle_id=after.bundle_id or front.bundle_id,
                    )
                if (
                    after.pid != front.pid
                    or after.app_name != front.app_name
                    or (front.bundle_id and after.bundle_id and after.bundle_id != front.bundle_id)
                ):
                    return WindowInfo(
                        title="",
                        app_name=after.app_name or front.app_name,
                        owner_name=front.app_name,
                        window_id="",
                        readable=False,
                        bundle_id=after.bundle_id or front.bundle_id,
                    )
                if after.bundle_id and not front.bundle_id:
                    front = _MacFrontmostApp(
                        front.pid, front.app_name, used_runloop, after.bundle_id
                    )
                visible_l0 = cls._visible_layer0_windows(windows)
                top = visible_l0[0] if visible_l0 else None
                owner_pid = _parse_positive_int(top.get("kCGWindowOwnerPID")) if top else None
                if (
                    attempt == 0
                    and used_runloop
                    and owner_pid is not None
                    and owner_pid != front.pid
                ):
                    refreshed = _read_front(0.01)
                    if refreshed.pid is None or not refreshed.app_name:
                        return WindowInfo(
                            title="",
                            app_name=front.app_name,
                            window_id="",
                            readable=False,
                            bundle_id=refreshed.bundle_id or front.bundle_id,
                        )
                    if refreshed.pid != front.pid or refreshed.app_name != front.app_name:
                        front = refreshed
                        continue
                return cls._macos_resolve_foreground_windows(visible_l0, front)
            return WindowInfo(
                title="",
                app_name=front.app_name,
                window_id="",
                readable=False,
                bundle_id=front.bundle_id,
            )
        except Exception:
            return None

    @staticmethod
    def _linux_foreground_window() -> WindowInfo:
        if not shutil.which("xdotool"):
            return WindowInfo(readable=False)
        try:
            wid_int = _parse_positive_int(_xdotool_query("getactivewindow"))
            if wid_int is None:
                return WindowInfo(readable=False)
            wid = str(wid_int)
            raw_title = _xdotool_query("getwindowname", wid)
            raw_cls = _xdotool_query("getwindowclassname", wid)
            if raw_title is None or raw_cls is None:
                return WindowInfo(readable=False)
            app_name = raw_cls.strip()
            if not app_name:
                return WindowInfo(readable=False)
            if _parse_positive_int(_xdotool_query("getactivewindow")) != wid_int:
                return WindowInfo(readable=False)
            return WindowInfo(
                title=raw_title.strip(),
                app_name=app_name,
                window_id=f"x11:{wid}",
                readable=True,
            )
        except Exception:
            return WindowInfo(readable=False)

    @staticmethod
    def _macos_foreground_applescript() -> WindowInfo:
        script = (
            'tell application "System Events"\n'
            "set p to first application process whose frontmost is true\n"
            "set appName to name of p\n"
            "set appPid to unix id of p\n"
            'set bundleId to ""\n'
            "try\n"
            "set rawBid to bundle identifier of p\n"
            "if rawBid is not missing value then\n"
            "set bundleId to rawBid as text\n"
            "end if\n"
            "end try\n"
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
            "return appName & tab & (appPid as text) & tab & winId "
            "& tab & winTitle & tab & bundleId\n"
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
            raw = (proc.stdout or "").rstrip("\r\n") if proc.returncode == 0 else ""
            if not raw.strip():
                return WindowInfo(readable=False)
            if "\t" in raw:
                parts = raw.split("\t", 3)
                app_name = parts[0].strip()
                pid_int = _parse_positive_int(parts[1]) if len(parts) > 1 else None
                wid_raw = parts[2].strip() if len(parts) > 2 else ""
                wid_int = _parse_positive_int(wid_raw) if wid_raw else None
                rest = parts[3] if len(parts) > 3 else ""
                if "\t" in rest:
                    title_raw, bid_raw = rest.rsplit("\t", 1)
                else:
                    title_raw, bid_raw = rest, ""
                title = title_raw.strip()
                bundle_id = bid_raw.strip()
                if bundle_id.lower() == "missing value":
                    bundle_id = ""
                if not app_name or pid_int is None or (wid_raw and wid_int is None):
                    return WindowInfo(
                        title=title,
                        app_name=app_name,
                        owner_name=app_name,
                        window_id="",
                        bundle_id=bundle_id,
                        readable=False,
                    )
                if not bundle_id and _lsappinfo_available():
                    live = _macos_frontmost_info_via_lsappinfo()
                    if live is not None:
                        live_pid, live_app, live_bid = live
                        if live_pid != pid_int:
                            return WindowInfo(
                                title="",
                                app_name=live_app or app_name,
                                owner_name=app_name,
                                window_id="",
                                bundle_id=live_bid or bundle_id,
                                readable=False,
                            )
                        bundle_id = live_bid.strip()
                        if bundle_id.lower() == "missing value":
                            bundle_id = ""
                if not bundle_id:
                    return WindowInfo(
                        title=title,
                        app_name=app_name,
                        owner_name=app_name,
                        window_id="",
                        bundle_id="",
                        readable=False,
                    )
                window_id = f"macos:{pid_int}:{wid_int}" if wid_int is not None else ""
                return WindowInfo(
                    title=title,
                    app_name=app_name,
                    owner_name=app_name,
                    window_id=window_id,
                    bundle_id=bundle_id,
                    readable=True,
                )
            parts = [p.strip() for p in raw.split(",", 1)]
            if not parts[0]:
                return WindowInfo(readable=False)
            return WindowInfo(
                app_name=parts[0],
                owner_name=parts[0],
                title=parts[1] if len(parts) > 1 else "",
                window_id="",
                bundle_id="",
                readable=False,
            )
        except Exception:
            return WindowInfo(readable=False)

    def foreground_window(self) -> WindowInfo:
        if self.system == "linux":
            return self._linux_foreground_window()
        if self.system == "darwin":
            fast_win = self._macos_foreground_inprocess()
            return fast_win if fast_win is not None else self._macos_foreground_applescript()
        if self.system == "windows":
            return win32_foreground_window()
        return WindowInfo(readable=False)

    def pointer_position(self) -> tuple[int, int] | None:
        if self.system == "linux" and shutil.which("xdotool"):
            stdout = _xdotool_query("getmouselocation", "--shell")
            if stdout is not None:
                vals = _parse_xdotool_shell_kv(stdout, ("X", "Y"))
                if "X" in vals and "Y" in vals:
                    return (vals["X"], vals["Y"])
        elif self.system == "darwin" and _has_module("Quartz"):
            import Quartz

            loc = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
            return (round(loc.x), round(loc.y))
        elif self.system == "windows":
            return win32_pointer_position()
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
            elif self.system == "windows":
                detail = self._dispatch_windows(action)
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

    def _linux_dispatch_pointer(self, action: DesktopAction) -> str:
        assert action.target is not None
        px, py = self._to_screen(action.target)
        if self.pointer_position() != (px, py):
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

    def _linux_dispatch_drag(self, action: DesktopAction) -> str:
        assert action.target is not None and action.end_target is not None
        bounds = self._effective_screen_bounds()
        sx, sy = self._to_screen(action.target, bounds)
        ex, ey = self._to_screen(action.end_target, bounds)
        if self.pointer_position() != (sx, sy):
            subprocess.run(
                ["xdotool", "mousemove", "--sync", str(sx), str(sy)], check=True, timeout=5
            )
        self._recheck_before_input((sx, sy))
        subprocess.run(["xdotool", "mousedown", "1"], check=True, timeout=5)
        try:
            if (ex, ey) != (sx, sy):
                subprocess.run(
                    ["xdotool", "mousemove", "--sync", str(ex), str(ey)],
                    check=True,
                    timeout=8,
                )
        finally:
            subprocess.run(["xdotool", "mouseup", "1"], check=True, timeout=5)
        return f"x11 drag ({sx},{sy})->({ex},{ey})"

    def _linux_dispatch_scroll(self, action: DesktopAction) -> str:
        scroll_pt = (
            self._to_screen(action.target)
            if action.target is not None
            else self._pinned_scroll_target()
        )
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

    def _linux_dispatch_type_text(self, action: DesktopAction) -> str:
        self._validate_type_text(action.text)
        if self._is_dispatch_cancelled():
            raise DispatchAborted("cancelled", "cancelled")
        cmd = ["xdotool"]
        if action.replace:
            cmd.extend(["key", "--clearmodifiers", "ctrl+a"])
        cmd.extend(["type", "--clearmodifiers", "--delay", "0", "--", action.text])
        subprocess.run(cmd, check=True, timeout=5)
        verb = "replace" if action.replace else "type"
        return f"x11 {verb} {len(action.text)} chars"

    def _dispatch_linux(self, action: DesktopAction) -> str:
        if action.kind in _POINTER_ACTIONS:
            return self._linux_dispatch_pointer(action)
        if action.kind is ActionKind.DRAG:
            return self._linux_dispatch_drag(action)
        if action.kind is ActionKind.SCROLL:
            return self._linux_dispatch_scroll(action)
        if action.kind is ActionKind.TYPE_TEXT:
            return self._linux_dispatch_type_text(action)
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

    def _windows_dispatch_pointer(self, action: DesktopAction) -> str:
        assert action.target is not None
        px, py = self._to_screen(action.target)
        win32_move_cursor(px, py)
        if action.kind is not ActionKind.MOVE:
            self._recheck_before_input((px, py))
        if action.kind is ActionKind.CLICK:
            win32_mouse_click("left")
        elif action.kind is ActionKind.DOUBLE_CLICK:
            win32_mouse_click("left")
            self._recheck_before_input((px, py))
            win32_mouse_click("left")
        elif action.kind is ActionKind.RIGHT_CLICK:
            win32_mouse_click("right")
        return f"win32 {action.kind.value} ({px}, {py})"

    def _windows_dispatch_drag(self, action: DesktopAction) -> str:
        assert action.target is not None and action.end_target is not None
        bounds = self._effective_screen_bounds()
        sx, sy = self._to_screen(action.target, bounds)
        ex, ey = self._to_screen(action.end_target, bounds)
        win32_move_cursor(sx, sy)
        self._recheck_before_input((sx, sy))
        win32_mouse_button("left", down=True)
        try:
            if (ex, ey) != (sx, sy):
                steps = 8
                for idx in range(1, steps + 1):
                    if self._is_dispatch_cancelled():
                        raise DispatchAborted("cancelled", "cancelled")
                    t = idx / steps
                    mx = round(sx + (ex - sx) * t)
                    my = round(sy + (ey - sy) * t)
                    win32_move_cursor(mx, my)
                    if idx < steps:
                        time.sleep(0.008)
        finally:
            win32_mouse_button("left", down=False)
        return f"win32 drag ({sx},{sy})->({ex},{ey})"

    def _windows_dispatch_scroll(self, action: DesktopAction) -> str:
        scroll_pt = (
            self._to_screen(action.target)
            if action.target is not None
            else self._pinned_scroll_target()
        )
        if scroll_pt is not None:
            px, py = scroll_pt
            win32_move_cursor(px, py)
            self._recheck_before_input((px, py))
        dx = clamp_scroll(action.delta_x)
        dy = clamp_scroll(action.delta_y)
        win32_mouse_scroll(dx, dy)
        return f"win32 scroll dx={dx} dy={dy}"

    def _windows_dispatch_type_text(self, action: DesktopAction) -> str:
        self._validate_type_text(action.text)
        if self._is_dispatch_cancelled():
            raise DispatchAborted("cancelled", "cancelled")
        if action.replace:
            win32_select_all()
            if not self._sleep_dispatch_settle(self._MACOS_REPLACE_SELECT_SETTLE_S):
                raise DispatchAborted("cancelled", "cancelled")
            win32_tap_backspace()
            if not self._sleep_dispatch_settle(self._MACOS_REPLACE_DELETE_SETTLE_S):
                raise DispatchAborted("cancelled", "cancelled")
        if self._is_dispatch_cancelled():
            raise DispatchAborted("cancelled", "cancelled")
        win32_type_text(action.text)
        verb = "replace" if action.replace else "type"
        return f"win32 {verb} {len(action.text)} chars"

    def _windows_dispatch_open_app(self, action: DesktopAction) -> str:
        prep = self._get_pinned_prep() or {}
        if prep.get("windows_open_not_found"):
            raise _OpenAppNotFoundError("invalid or empty Windows open_app target")
        prepared_target = prep.get("windows_open_target")
        if isinstance(prepared_target, str) and prepared_target.strip():
            target: str | None = prepared_target.strip()
        else:
            target = resolve_windows_open_target(action.text)
        if target is None:
            raise _OpenAppNotFoundError("invalid or empty Windows open_app target")
        if self._is_dispatch_cancelled():
            raise DispatchAborted("cancelled", "cancelled")
        win32_open_target(target)
        return f"win32 open {action.text}"

    def _dispatch_windows(self, action: DesktopAction) -> str:
        if action.kind in _POINTER_ACTIONS:
            return self._windows_dispatch_pointer(action)
        if action.kind is ActionKind.DRAG:
            return self._windows_dispatch_drag(action)
        if action.kind is ActionKind.SCROLL:
            return self._windows_dispatch_scroll(action)
        if action.kind is ActionKind.TYPE_TEXT:
            return self._windows_dispatch_type_text(action)
        if action.kind is ActionKind.HOTKEY:
            canonical = parse_canonical_hotkey(action.keys)
            combo = win32_send_hotkey(canonical)
            return f"win32 hotkey {combo}"
        if action.kind is ActionKind.OPEN_APP:
            return self._windows_dispatch_open_app(action)
        raise RuntimeError(f"Unhandled Windows action: {action.kind.value}")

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

    @staticmethod
    def _macos_post_key(
        quartz: Any,
        keycode: int,
        *,
        flags: int = 0,
        text: str | None = None,
    ) -> None:
        u16_len = len(text.encode("utf-16-le")) // 2 if text is not None else 0
        for is_down in (True, False):
            ev = quartz.CGEventCreateKeyboardEvent(None, keycode, is_down)
            quartz.CGEventSetFlags(ev, flags)
            if text is not None:
                quartz.CGEventKeyboardSetUnicodeString(ev, u16_len, text)
            quartz.CGEventPost(quartz.kCGHIDEventTap, ev)

    def _macos_dispatch_pointer(self, action: DesktopAction) -> str:
        import Quartz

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

    def _macos_dispatch_drag(self, action: DesktopAction) -> str:
        import Quartz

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

    def _macos_dispatch_scroll(self, action: DesktopAction) -> str:
        import Quartz

        scroll_pt = (
            self._to_screen(action.target)
            if action.target is not None
            else self._pinned_scroll_target()
        )
        if scroll_pt is not None:
            px, py = scroll_pt
            self._macos_move_cursor(Quartz, (float(px), float(py)))
            self._recheck_before_input((px, py))
        dx = clamp_scroll(action.delta_x)
        dy = clamp_scroll(action.delta_y)
        # Synthetic CoreGraphics wheel events bypass physical HID Natural Scrolling inversion:
        # negative wheel1 always scrolls DOWN and positive wheel1 always scrolls UP.
        ev = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitLine, 2, dy, dx)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
        return f"macos scroll dx={dx} dy={dy}"

    def _macos_dispatch_type_text(self, action: DesktopAction) -> str:
        self._validate_type_text(action.text)
        try:
            import Quartz
        except Exception as exc:
            raise DispatchAborted("blocked", _QUARTZ_UNICODE_UNAVAILABLE) from exc
        if not self._supports_quartz_unicode(Quartz, require_command_flag=action.replace):
            raise DispatchAborted("blocked", _QUARTZ_UNICODE_UNAVAILABLE)
        if self._is_dispatch_cancelled():
            raise DispatchAborted("cancelled", "cancelled")
        if action.replace:
            self._macos_post_key(
                Quartz, self._MACOS_VK_ANSI_A, flags=Quartz.kCGEventFlagMaskCommand
            )
            if not self._sleep_dispatch_settle(self._MACOS_REPLACE_SELECT_SETTLE_S):
                raise DispatchAborted("cancelled", "cancelled")
            self._recheck_before_input(None)
            self._macos_post_key(Quartz, self._MACOS_VK_DELETE, flags=0)
            if not self._sleep_dispatch_settle(self._MACOS_REPLACE_DELETE_SETTLE_S):
                raise DispatchAborted("cancelled", "cancelled")
            self._recheck_before_input(None)
        for idx, ch in enumerate(action.text):
            if self._is_dispatch_cancelled():
                raise DispatchAborted("cancelled", "cancelled")
            if idx > 0:
                self._recheck_before_input(None)
            self._macos_post_key(Quartz, 0, flags=0, text=ch)
        verb = "replace" if action.replace else "type"
        return f"macos {verb} {len(action.text)} chars"

    def _macos_dispatch_open_app(self, action: DesktopAction) -> str:
        prep = self._get_pinned_prep() or {}
        if prep.get("macos_open_not_found"):
            raise _OpenAppNotFoundError("invalid or empty macOS open_app target")
        prepared_cmd = prep.get("macos_open_cmd")
        if (
            isinstance(prepared_cmd, list)
            and prepared_cmd
            and all(isinstance(part, str) for part in prepared_cmd)
        ):
            cmd: list[str] | None = prepared_cmd
        else:
            cmd = self._resolve_macos_open_cmd(action.text)
        if cmd is None:
            raise _OpenAppNotFoundError("invalid or empty macOS open_app target")
        if self._is_dispatch_cancelled():
            raise DispatchAborted("cancelled", "cancelled")
        subprocess.run(cmd, check=True, timeout=5)
        return f"macos open {action.text}"

    def _dispatch_macos(self, action: DesktopAction) -> str:
        if action.kind in _POINTER_ACTIONS:
            return self._macos_dispatch_pointer(action)
        if action.kind is ActionKind.DRAG:
            return self._macos_dispatch_drag(action)
        if action.kind is ActionKind.SCROLL:
            return self._macos_dispatch_scroll(action)
        if action.kind is ActionKind.TYPE_TEXT:
            return self._macos_dispatch_type_text(action)
        if action.kind is ActionKind.OPEN_APP:
            return self._macos_dispatch_open_app(action)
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
        if not _should_avoid_macos_appkit():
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
            if query_cf in {n.casefold() for n in names}:
                return ["open", app_path]
            if query_tokens and cls._bundle_names_match_tokens(names, query_tokens):
                token_matches.append(app_path)
        if len(token_matches) == 1:
            return ["open", token_matches[0]]
        return ["open", "-a", query]

    @staticmethod
    def _bundle_names_match_tokens(names: set[str], query_tokens: list[str]) -> bool:
        n_q = len(query_tokens)
        for name in names:
            name_tokens = [tok.casefold() for tok in _APP_TOKEN_RE.findall(name)]
            if n_q == 1 and query_tokens[0] in name_tokens:
                return True
            if (
                n_q > 1
                and n_q <= len(name_tokens)
                and any(
                    name_tokens[i : i + n_q] == query_tokens
                    for i in range(len(name_tokens) - n_q + 1)
                )
            ):
                return True
        return False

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
