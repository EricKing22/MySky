"""Native Win32 desktop backend (DPI-aware capture, foreground verification, and SendInput)."""

from __future__ import annotations

import contextlib
import ctypes
import os
import re
import shutil
import sys
import time
from typing import Any, Literal

from PIL import Image

from ..protocol import normalize_key_name
from .base import WindowInfo

_CTYPES_ANY: Any = ctypes
_DPI_INITIALIZED = False

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_STILL_ACTIVE = 259
_MONITORINFOF_PRIMARY = 0x00000001
_SRCCOPY = 0x00CC0020
_DIB_RGB_COLORS = 0
_BI_RGB = 0

_SM_CXSCREEN = 0
_SM_CYSCREEN = 1
_SM_XVIRTUALSCREEN = 76
_SM_YVIRTUALSCREEN = 77
_SM_CXVIRTUALSCREEN = 78
_SM_CYVIRTUALSCREEN = 79

_INPUT_MOUSE = 0
_INPUT_KEYBOARD = 1

_MOUSEEVENTF_MOVE = 0x0001
_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004
_MOUSEEVENTF_RIGHTDOWN = 0x0008
_MOUSEEVENTF_RIGHTUP = 0x0010
_MOUSEEVENTF_WHEEL = 0x0800
_MOUSEEVENTF_HWHEEL = 0x01000
_MOUSEEVENTF_VIRTUALDESK = 0x4000
_MOUSEEVENTF_ABSOLUTE = 0x8000
_WHEEL_DELTA = 120

_KEYEVENTF_EXTENDEDKEY = 0x0001
_KEYEVENTF_KEYUP = 0x0002
_KEYEVENTF_UNICODE = 0x0004

_VK_BACK = 0x08
_VK_TAB = 0x09
_VK_RETURN = 0x0D
_VK_SHIFT = 0x10
_VK_CONTROL = 0x11
_VK_MENU = 0x12
_VK_PAUSE = 0x13
_VK_CAPITAL = 0x14
_VK_ESCAPE = 0x1B
_VK_SPACE = 0x20
_VK_PRIOR = 0x21
_VK_NEXT = 0x22
_VK_END = 0x23
_VK_HOME = 0x24
_VK_LEFT = 0x25
_VK_UP = 0x26
_VK_RIGHT = 0x27
_VK_DOWN = 0x28
_VK_SNAPSHOT = 0x2C
_VK_INSERT = 0x2D
_VK_DELETE = 0x2E
_VK_LWIN = 0x5B
_VK_RWIN = 0x5C
_VK_APPS = 0x5D

_EXTENDED_VKS: frozenset[int] = frozenset(
    {
        _VK_PRIOR,
        _VK_NEXT,
        _VK_END,
        _VK_HOME,
        _VK_LEFT,
        _VK_UP,
        _VK_RIGHT,
        _VK_DOWN,
        _VK_SNAPSHOT,
        _VK_INSERT,
        _VK_DELETE,
        _VK_LWIN,
        _VK_RWIN,
        _VK_APPS,
    }
)

_VK_MAP: dict[str, int] = {
    "cmd": _VK_LWIN,
    "win": _VK_LWIN,
    "super": _VK_LWIN,
    "meta": _VK_LWIN,
    "ctrl": _VK_CONTROL,
    "control": _VK_CONTROL,
    "alt": _VK_MENU,
    "option": _VK_MENU,
    "shift": _VK_SHIFT,
    "enter": _VK_RETURN,
    "return": _VK_RETURN,
    "esc": _VK_ESCAPE,
    "escape": _VK_ESCAPE,
    "backspace": _VK_BACK,
    "delete": _VK_DELETE,
    "tab": _VK_TAB,
    "space": _VK_SPACE,
    "up": _VK_UP,
    "down": _VK_DOWN,
    "left": _VK_LEFT,
    "right": _VK_RIGHT,
    "home": _VK_HOME,
    "end": _VK_END,
    "pageup": _VK_PRIOR,
    "page_up": _VK_PRIOR,
    "pgup": _VK_PRIOR,
    "pagedown": _VK_NEXT,
    "page_down": _VK_NEXT,
    "pgdn": _VK_NEXT,
    "insert": _VK_INSERT,
    "printscreen": _VK_SNAPSHOT,
    "print_screen": _VK_SNAPSHOT,
    "prtsc": _VK_SNAPSHOT,
    "capslock": _VK_CAPITAL,
    "caps_lock": _VK_CAPITAL,
    "pause": _VK_PAUSE,
    "plus": 0xBB,  # VK_OEM_PLUS
    "=": 0xBB,
    "minus": 0xBD,  # VK_OEM_MINUS
    "-": 0xBD,
    ",": 0xBC,  # VK_OEM_COMMA
    ".": 0xBE,  # VK_OEM_PERIOD
    "/": 0xBF,  # VK_OEM_2
    ";": 0xBA,  # VK_OEM_1
    "'": 0xDE,  # VK_OEM_7
    "[": 0xDB,  # VK_OEM_4
    "]": 0xDD,  # VK_OEM_6
    "\\": 0xDC,  # VK_OEM_5
    "`": 0xC0,  # VK_OEM_3
}
for _fn_idx in range(1, 25):
    _VK_MAP[f"f{_fn_idx}"] = 0x70 + (_fn_idx - 1)

_APP_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+")

_WINDOWS_APP_ALIASES: dict[str, tuple[str, ...]] = {
    "calculator": ("calc.exe",),
    "calc": ("calc.exe",),
    "计算器": ("calc.exe",),
    "notepad": ("notepad.exe",),
    "textedit": ("notepad.exe",),
    "notes": ("notepad.exe",),
    "记事本": ("notepad.exe",),
    "文本编辑": ("notepad.exe",),
    "备忘录": ("notepad.exe",),
    "explorer": ("explorer.exe",),
    "file explorer": ("explorer.exe",),
    "finder": ("explorer.exe",),
    "文件资源管理器": ("explorer.exe",),
    "资源管理器": ("explorer.exe",),
    "terminal": ("wt.exe", "powershell.exe", "cmd.exe"),
    "终端": ("wt.exe", "powershell.exe", "cmd.exe"),
    "powershell": ("powershell.exe",),
    "cmd": ("cmd.exe",),
    "command prompt": ("cmd.exe",),
    "命令提示符": ("cmd.exe",),
    "paint": ("mspaint.exe",),
    "画图": ("mspaint.exe",),
    "settings": ("ms-settings:",),
    "system settings": ("ms-settings:",),
    "system preferences": ("ms-settings:",),
    "设置": ("ms-settings:",),
    "系统设置": ("ms-settings:",),
    "edge": ("msedge.exe",),
    "microsoft edge": ("msedge.exe",),
    "safari": ("msedge.exe", "chrome.exe"),
    "chrome": ("chrome.exe",),
    "google chrome": ("chrome.exe",),
    "firefox": ("firefox.exe",),
}


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class _RECT(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]


class _MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.c_ulong),
        ("rcMonitor", _RECT),
        ("rcWork", _RECT),
        ("dwFlags", ctypes.c_ulong),
    ]


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", ctypes.c_ulong),
        ("biWidth", ctypes.c_long),
        ("biHeight", ctypes.c_long),
        ("biPlanes", ctypes.c_ushort),
        ("biBitCount", ctypes.c_ushort),
        ("biCompression", ctypes.c_ulong),
        ("biSizeImage", ctypes.c_ulong),
        ("biXPelsPerMeter", ctypes.c_long),
        ("biYPelsPerMeter", ctypes.c_long),
        ("biClrUsed", ctypes.c_ulong),
        ("biClrImportant", ctypes.c_ulong),
    ]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_ushort),
        ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", ctypes.c_ulong),
        ("wParamL", ctypes.c_ushort),
        ("wParamH", ctypes.c_ushort),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", _MOUSEINPUT),
        ("ki", _KEYBDINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_ulong),
        ("union", _INPUT_UNION),
    ]


def win32_is_available() -> bool:
    if sys.platform != "win32":
        return False
    windll = getattr(ctypes, "windll", None)
    return windll is not None and hasattr(windll, "user32") and hasattr(windll, "kernel32")


def _windll() -> Any:
    return _CTYPES_ANY.windll


def ensure_win32_dpi_awareness() -> bool:
    """Promote the process to Per-Monitor DPI Aware v2 so GDI/mss/SendInput coordinates align."""
    global _DPI_INITIALIZED
    if not win32_is_available():
        return False
    if _DPI_INITIALIZED:
        return True
    windll = _windll()
    user32 = windll.user32
    set_ctx = getattr(user32, "SetProcessDpiAwarenessContext", None)
    if callable(set_ctx):
        try:
            # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = (DPI_AWARENESS_CONTEXT)-4
            if set_ctx(ctypes.c_void_p(-4)):
                _DPI_INITIALIZED = True
                return True
        except Exception:
            pass
    shcore = getattr(windll, "shcore", None)
    if shcore is not None and hasattr(shcore, "SetProcessDpiAwareness"):
        try:
            rc = shcore.SetProcessDpiAwareness(2)
            # S_OK (0) or E_ACCESSDENIED (0x80070005, already set via manifest/mss)
            if rc in (0, -2147024891, 0x80070005):
                _DPI_INITIALIZED = True
                return True
        except Exception:
            pass
    set_legacy = getattr(user32, "SetProcessDPIAware", None)
    if callable(set_legacy):
        try:
            if set_legacy():
                _DPI_INITIALIZED = True
                return True
        except Exception:
            pass
    _DPI_INITIALIZED = True
    return True


def win32_pid_is_alive(pid: int) -> bool:
    if pid <= 0 or not win32_is_available():
        return False
    kernel32 = _windll().kernel32
    kernel32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel32.OpenProcess.restype = ctypes.c_void_p
    handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, 0, int(pid))
    if not handle:
        # ERROR_ACCESS_DENIED (5) means the process exists at a higher integrity level.
        return int(kernel32.GetLastError()) == 5
    try:
        exit_code = ctypes.c_ulong(0)
        ok = kernel32.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(exit_code))
        return bool(ok and exit_code.value == _STILL_ACTIVE)
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(handle))


def win32_monitor_bounds(monitor_index: int = 1) -> tuple[int, int, int, int] | None:
    """Return `(origin_x, origin_y, width, height)` for the 1-indexed monitor (primary first)."""
    if not win32_is_available():
        return None
    ensure_win32_dpi_awareness()
    user32 = _windll().user32
    monitors: list[tuple[bool, int, int, int, int]] = []

    callback_type = _CTYPES_ANY.WINFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(_RECT),
        ctypes.c_ssize_t,
    )

    def _enum_cb(hmonitor: int, _hdc: int, _lprect: Any, _lparam: int) -> int:
        info = _MONITORINFO()
        info.cbSize = ctypes.sizeof(_MONITORINFO)
        if user32.GetMonitorInfoW(ctypes.c_void_p(hmonitor), ctypes.byref(info)):
            rc = info.rcMonitor
            w = int(rc.right - rc.left)
            h = int(rc.bottom - rc.top)
            if w > 0 and h > 0:
                is_primary = bool(info.dwFlags & _MONITORINFOF_PRIMARY)
                monitors.append((is_primary, int(rc.left), int(rc.top), w, h))
        return 1

    try:
        cb = callback_type(_enum_cb)
        user32.EnumDisplayMonitors(None, None, cb, 0)
    except Exception:
        monitors.clear()

    if monitors:
        monitors.sort(key=lambda item: (0 if item[0] else 1, item[1], item[2]))
        idx = min(max(1, int(monitor_index)) - 1, len(monitors) - 1)
        _, ox, oy, w, h = monitors[idx]
        return (ox, oy, w, h)

    sw = int(user32.GetSystemMetrics(_SM_CXSCREEN))
    sh = int(user32.GetSystemMetrics(_SM_CYSCREEN))
    if sw > 0 and sh > 0:
        return (0, 0, sw, sh)
    return None


def win32_grab_screen(bounds: tuple[int, int, int, int]) -> Image.Image:
    """Capture `bounds` via Win32 GDI BitBlt (automatically respects WDA_EXCLUDEFROMCAPTURE)."""
    if not win32_is_available():
        raise RuntimeError("Win32 GDI screen capture is only available on Windows")
    ensure_win32_dpi_awareness()
    ox, oy, width, height = bounds
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid Win32 screen capture bounds: {bounds}")

    windll = _windll()
    user32 = windll.user32
    gdi32 = windll.gdi32

    user32.GetDC.argtypes = [ctypes.c_void_p]
    user32.GetDC.restype = ctypes.c_void_p
    user32.ReleaseDC.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    gdi32.CreateCompatibleDC.argtypes = [ctypes.c_void_p]
    gdi32.CreateCompatibleDC.restype = ctypes.c_void_p
    gdi32.CreateCompatibleBitmap.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    gdi32.CreateCompatibleBitmap.restype = ctypes.c_void_p
    gdi32.SelectObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    gdi32.SelectObject.restype = ctypes.c_void_p
    gdi32.BitBlt.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_ulong,
    ]
    gdi32.BitBlt.restype = ctypes.c_int
    gdi32.GetDIBits.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint,
    ]
    gdi32.GetDIBits.restype = ctypes.c_int
    gdi32.DeleteObject.argtypes = [ctypes.c_void_p]
    gdi32.DeleteDC.argtypes = [ctypes.c_void_p]

    hdc_screen = user32.GetDC(None)
    if not hdc_screen:
        raise RuntimeError("Win32 GetDC(NULL) failed")
    hdc_mem = None
    hbmp = None
    old_obj = None
    try:
        hdc_mem = gdi32.CreateCompatibleDC(hdc_screen)
        if not hdc_mem:
            raise RuntimeError("Win32 CreateCompatibleDC failed")
        hbmp = gdi32.CreateCompatibleBitmap(hdc_screen, width, height)
        if not hbmp:
            raise RuntimeError("Win32 CreateCompatibleBitmap failed")
        old_obj = gdi32.SelectObject(hdc_mem, hbmp)
        ok = gdi32.BitBlt(
            hdc_mem,
            0,
            0,
            width,
            height,
            hdc_screen,
            ox,
            oy,
            _SRCCOPY,
        )
        if not ok:
            raise RuntimeError("Win32 BitBlt failed")

        bmi = _BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.biWidth = width
        bmi.biHeight = -height  # top-down DIB
        bmi.biPlanes = 1
        bmi.biBitCount = 32
        bmi.biCompression = _BI_RGB

        buf_len = width * height * 4
        buf = ctypes.create_string_buffer(buf_len)
        lines = gdi32.GetDIBits(
            hdc_mem,
            hbmp,
            0,
            height,
            buf,
            ctypes.byref(bmi),
            _DIB_RGB_COLORS,
        )
        if lines != height:
            raise RuntimeError(f"Win32 GetDIBits returned {lines} scanlines (expected {height})")
        return Image.frombytes("RGB", (width, height), buf.raw, "raw", "BGRX")
    finally:
        if hdc_mem and old_obj:
            gdi32.SelectObject(hdc_mem, old_obj)
        if hbmp:
            gdi32.DeleteObject(hbmp)
        if hdc_mem:
            gdi32.DeleteDC(hdc_mem)
        user32.ReleaseDC(None, hdc_screen)


def _query_process_exe_name(pid: int) -> str:
    if pid <= 0 or not win32_is_available():
        return ""
    kernel32 = _windll().kernel32
    kernel32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel32.OpenProcess.restype = ctypes.c_void_p
    handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, 0, int(pid))
    if not handle:
        return ""
    try:
        buf_size = ctypes.c_ulong(1024)
        buf = ctypes.create_unicode_buffer(1024)
        ok = kernel32.QueryFullProcessImageNameW(
            ctypes.c_void_p(handle), 0, buf, ctypes.byref(buf_size)
        )
        if not ok:
            return ""
        full_path = buf.value.strip()
        return os.path.basename(full_path) if full_path else ""
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(handle))


def parse_win32_window_identity(window_id: str) -> tuple[int, int] | None:
    if not window_id.startswith("win32:"):
        return None
    parts = window_id.split(":")
    if len(parts) != 3:
        return None
    if not (parts[1].isdigit() and parts[2].isdigit()):
        return None
    pid = int(parts[1])
    hwnd = int(parts[2])
    if pid <= 0 or hwnd <= 0:
        return None
    return (pid, hwnd)


def win32_window_bounds(window_id: str) -> tuple[int, int, int, int] | None:
    if not win32_is_available():
        return None
    ident = parse_win32_window_identity(window_id)
    if ident is None:
        return None
    _, hwnd = ident
    ensure_win32_dpi_awareness()
    user32 = _windll().user32
    user32.GetWindowRect.argtypes = [ctypes.c_void_p, ctypes.POINTER(_RECT)]
    rect = _RECT()
    if not user32.GetWindowRect(ctypes.c_void_p(hwnd), ctypes.byref(rect)):
        return None
    w = int(rect.right - rect.left)
    h = int(rect.bottom - rect.top)
    if w <= 0 or h <= 0:
        return None
    return (int(rect.left), int(rect.top), w, h)


def win32_foreground_window() -> WindowInfo:
    """Query the active Win32 foreground window with atomic pre/post handle verification."""
    if not win32_is_available():
        return WindowInfo(readable=False)
    ensure_win32_dpi_awareness()
    user32 = _windll().user32
    user32.GetForegroundWindow.restype = ctypes.c_void_p
    user32.IsWindowVisible.argtypes = [ctypes.c_void_p]
    user32.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    user32.GetWindowTextLengthW.argtypes = [ctypes.c_void_p]
    user32.GetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
    user32.GetClassNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
    user32.GetWindowRect.argtypes = [ctypes.c_void_p, ctypes.POINTER(_RECT)]

    try:
        hwnd = user32.GetForegroundWindow()
        if not hwnd or not user32.IsWindowVisible(ctypes.c_void_p(hwnd)):
            return WindowInfo(readable=False)

        pid = ctypes.c_ulong(0)
        user32.GetWindowThreadProcessId(ctypes.c_void_p(hwnd), ctypes.byref(pid))
        pid_int = int(pid.value)
        if pid_int <= 0:
            return WindowInfo(readable=False)

        text_len = int(user32.GetWindowTextLengthW(ctypes.c_void_p(hwnd)))
        title = ""
        if text_len > 0:
            tbuf = ctypes.create_unicode_buffer(text_len + 2)
            copied = int(user32.GetWindowTextW(ctypes.c_void_p(hwnd), tbuf, text_len + 2))
            if copied > 0:
                title = tbuf.value.strip()

        cbuf = ctypes.create_unicode_buffer(256)
        ccopied = int(user32.GetClassNameW(ctypes.c_void_p(hwnd), cbuf, 256))
        class_name = cbuf.value.strip() if ccopied > 0 else ""

        exe_name = _query_process_exe_name(pid_int)
        exe_stem = os.path.splitext(exe_name)[0].strip() if exe_name else ""
        app_name = exe_stem or class_name
        if not app_name:
            return WindowInfo(readable=False)

        bounds: tuple[int, int, int, int] | None = None
        rect = _RECT()
        if user32.GetWindowRect(ctypes.c_void_p(hwnd), ctypes.byref(rect)):
            rw = int(rect.right - rect.left)
            rh = int(rect.bottom - rect.top)
            if rw > 0 and rh > 0:
                bounds = (int(rect.left), int(rect.top), rw, rh)

        # Fail closed if foreground focus changed while inspecting metadata.
        if user32.GetForegroundWindow() != hwnd:
            return WindowInfo(readable=False)

        hwnd_int = int(hwnd)
        return WindowInfo(
            title=title,
            app_name=app_name,
            owner_name=app_name,
            window_id=f"win32:{pid_int}:{hwnd_int}",
            bounds=bounds,
            bundle_id=exe_name.lower(),
            readable=True,
        )
    except Exception:
        return WindowInfo(readable=False)


def win32_pointer_position() -> tuple[int, int] | None:
    if not win32_is_available():
        return None
    ensure_win32_dpi_awareness()
    pt = _POINT()
    if not _windll().user32.GetCursorPos(ctypes.byref(pt)):
        return None
    return (int(pt.x), int(pt.y))


def _send_inputs(inputs: list[_INPUT]) -> None:
    if not inputs:
        return
    user32 = _windll().user32
    arr_type = _INPUT * len(inputs)
    arr = arr_type(*inputs)
    sent = int(user32.SendInput(len(inputs), arr, ctypes.sizeof(_INPUT)))
    if sent != len(inputs):
        err = int(_windll().kernel32.GetLastError())
        raise RuntimeError(f"Win32 SendInput dispatched {sent}/{len(inputs)} events (err={err})")


def _normalize_virtual_desktop_xy(px: int, py: int) -> tuple[int, int]:
    user32 = _windll().user32
    vx = int(user32.GetSystemMetrics(_SM_XVIRTUALSCREEN))
    vy = int(user32.GetSystemMetrics(_SM_YVIRTUALSCREEN))
    vw = int(user32.GetSystemMetrics(_SM_CXVIRTUALSCREEN))
    vh = int(user32.GetSystemMetrics(_SM_CYVIRTUALSCREEN))
    if vw <= 1 or vh <= 1:
        vw = max(2, int(user32.GetSystemMetrics(_SM_CXSCREEN)))
        vh = max(2, int(user32.GetSystemMetrics(_SM_CYSCREEN)))
        vx = 0
        vy = 0
    nx = round(((px - vx) * 65535) / (vw - 1))
    ny = round(((py - vy) * 65535) / (vh - 1))
    return (max(0, min(65535, nx)), max(0, min(65535, ny)))


def win32_move_cursor(px: int, py: int) -> None:
    """Move cursor via SetCursorPos + absolute SendInput so hover tracking and position match."""
    ensure_win32_dpi_awareness()
    _windll().user32.SetCursorPos(int(px), int(py))
    nx, ny = _normalize_virtual_desktop_xy(int(px), int(py))
    inp = _INPUT(type=_INPUT_MOUSE)
    inp.union.mi = _MOUSEINPUT(
        dx=nx,
        dy=ny,
        mouseData=0,
        dwFlags=_MOUSEEVENTF_MOVE | _MOUSEEVENTF_ABSOLUTE | _MOUSEEVENTF_VIRTUALDESK,
        time=0,
        dwExtraInfo=0,
    )
    _send_inputs([inp])
    _windll().user32.SetCursorPos(int(px), int(py))


def win32_mouse_button(button: Literal["left", "right"], *, down: bool) -> None:
    ensure_win32_dpi_awareness()
    if button == "right":
        flag = _MOUSEEVENTF_RIGHTDOWN if down else _MOUSEEVENTF_RIGHTUP
    else:
        flag = _MOUSEEVENTF_LEFTDOWN if down else _MOUSEEVENTF_LEFTUP
    inp = _INPUT(type=_INPUT_MOUSE)
    inp.union.mi = _MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=flag, time=0, dwExtraInfo=0)
    _send_inputs([inp])


def win32_mouse_click(button: Literal["left", "right"] = "left") -> None:
    ensure_win32_dpi_awareness()
    if button == "right":
        down_flag, up_flag = _MOUSEEVENTF_RIGHTDOWN, _MOUSEEVENTF_RIGHTUP
    else:
        down_flag, up_flag = _MOUSEEVENTF_LEFTDOWN, _MOUSEEVENTF_LEFTUP
    down_inp = _INPUT(type=_INPUT_MOUSE)
    down_inp.union.mi = _MOUSEINPUT(
        dx=0, dy=0, mouseData=0, dwFlags=down_flag, time=0, dwExtraInfo=0
    )
    up_inp = _INPUT(type=_INPUT_MOUSE)
    up_inp.union.mi = _MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=up_flag, time=0, dwExtraInfo=0)
    _send_inputs([down_inp, up_inp])


def _signed_dword(val: int) -> int:
    return ctypes.c_ulong(ctypes.c_long(val).value).value


def win32_mouse_scroll(dx: int, dy: int) -> None:
    """Emit Win32 vertical (+dy = UP, -dy = DOWN) and horizontal (+dx = RIGHT) wheel events."""
    ensure_win32_dpi_awareness()
    events: list[_INPUT] = []
    if dy != 0:
        inp_v = _INPUT(type=_INPUT_MOUSE)
        inp_v.union.mi = _MOUSEINPUT(
            dx=0,
            dy=0,
            mouseData=_signed_dword(int(dy) * _WHEEL_DELTA),
            dwFlags=_MOUSEEVENTF_WHEEL,
            time=0,
            dwExtraInfo=0,
        )
        events.append(inp_v)
    if dx != 0:
        inp_h = _INPUT(type=_INPUT_MOUSE)
        inp_h.union.mi = _MOUSEINPUT(
            dx=0,
            dy=0,
            mouseData=_signed_dword(int(dx) * _WHEEL_DELTA),
            dwFlags=_MOUSEEVENTF_HWHEEL,
            time=0,
            dwExtraInfo=0,
        )
        events.append(inp_h)
    _send_inputs(events)


def _make_vk_input(vk: int, *, down: bool) -> _INPUT:
    user32 = _windll().user32
    scan = int(user32.MapVirtualKeyW(int(vk), 0)) & 0xFFFF
    flags = 0 if down else _KEYEVENTF_KEYUP
    if vk in _EXTENDED_VKS:
        flags |= _KEYEVENTF_EXTENDEDKEY
    inp = _INPUT(type=_INPUT_KEYBOARD)
    inp.union.ki = _KEYBDINPUT(
        wVk=int(vk) & 0xFFFF,
        wScan=scan,
        dwFlags=flags,
        time=0,
        dwExtraInfo=0,
    )
    return inp


def win32_tap_vk(vk: int) -> None:
    _send_inputs([_make_vk_input(vk, down=True), _make_vk_input(vk, down=False)])


def win32_select_all() -> None:
    vk_a = ord("A")
    _send_inputs(
        [
            _make_vk_input(_VK_CONTROL, down=True),
            _make_vk_input(vk_a, down=True),
            _make_vk_input(vk_a, down=False),
            _make_vk_input(_VK_CONTROL, down=False),
        ]
    )


def win32_tap_backspace() -> None:
    win32_tap_vk(_VK_BACK)


def _char_to_key_inputs(ch: str) -> list[_INPUT]:
    if ch == "\n":
        return [_make_vk_input(_VK_RETURN, down=True), _make_vk_input(_VK_RETURN, down=False)]
    if ch == "\r":
        return []
    if ch == "\t":
        return [_make_vk_input(_VK_TAB, down=True), _make_vk_input(_VK_TAB, down=False)]
    raw = ch.encode("utf-16-le")
    events: list[_INPUT] = []
    for offset in range(0, len(raw), 2):
        unit = int.from_bytes(raw[offset : offset + 2], "little")
        down_inp = _INPUT(type=_INPUT_KEYBOARD)
        down_inp.union.ki = _KEYBDINPUT(
            wVk=0,
            wScan=unit,
            dwFlags=_KEYEVENTF_UNICODE,
            time=0,
            dwExtraInfo=0,
        )
        up_inp = _INPUT(type=_INPUT_KEYBOARD)
        up_inp.union.ki = _KEYBDINPUT(
            wVk=0,
            wScan=unit,
            dwFlags=_KEYEVENTF_UNICODE | _KEYEVENTF_KEYUP,
            time=0,
            dwExtraInfo=0,
        )
        events.extend((down_inp, up_inp))
    return events


def win32_type_char(ch: str) -> None:
    """Inject one Unicode character (including CJK and astral emoji surrogate pairs) cleanly."""
    _send_inputs(_char_to_key_inputs(ch))


def win32_type_text(text: str) -> None:
    """Inject an entire UTF-8 string in bounded atomic SendInput batches."""
    batch: list[_INPUT] = []
    for ch in text:
        batch.extend(_char_to_key_inputs(ch))
        if len(batch) >= 256:
            _send_inputs(batch)
            batch.clear()
    if batch:
        _send_inputs(batch)


def resolve_win32_vk(key: str) -> int:
    raw = key.strip().lower()
    if raw in _VK_MAP:
        return _VK_MAP[raw]
    norm = normalize_key_name(raw)
    if norm in _VK_MAP:
        return _VK_MAP[norm]
    if len(norm) == 1 and norm.isascii():
        upper = norm.upper()
        if ("A" <= upper <= "Z") or ("0" <= upper <= "9"):
            return ord(upper)
        if win32_is_available():
            vk_scan = int(_windll().user32.VkKeyScanW(ord(norm)))
            if vk_scan != -1 and (vk_scan & 0xFF) != 0xFF:
                return vk_scan & 0xFF
    raise ValueError(f"Unsupported Windows hotkey token: {key!r}")


def win32_send_hotkey(canonical_keys: tuple[str, ...]) -> str:
    vks = [resolve_win32_vk(k) for k in canonical_keys]
    if not vks:
        raise ValueError("Empty hotkey sequence")
    mods = vks[:-1]
    primary = vks[-1]
    pressed_mods: list[int] = []
    try:
        for mod_vk in mods:
            _send_inputs([_make_vk_input(mod_vk, down=True)])
            pressed_mods.append(mod_vk)
        _send_inputs([_make_vk_input(primary, down=True), _make_vk_input(primary, down=False)])
    finally:
        for mod_vk in reversed(pressed_mods):
            _send_inputs([_make_vk_input(mod_vk, down=False)])
    return "+".join(canonical_keys)


def _lookup_app_paths_registry(exe_name: str) -> str | None:
    if sys.platform != "win32":
        return None
    try:
        import winreg
    except Exception:
        return None
    subkey = f"Software\\Microsoft\\Windows\\CurrentVersion\\App Paths\\{exe_name}"
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            with winreg.OpenKey(hive, subkey) as key:
                val, _ = winreg.QueryValueEx(key, "")
                if isinstance(val, str):
                    cleaned = val.strip().strip('"')
                    if cleaned and os.path.isfile(cleaned):
                        return cleaned
        except OSError:
            continue
    return None


def _iter_start_menu_shortcuts() -> list[tuple[str, str]]:
    roots: list[str] = []
    for env_key in ("APPDATA", "ProgramData"):
        base = os.environ.get(env_key, "").strip()
        if base:
            candidate = os.path.join(base, "Microsoft", "Windows", "Start Menu", "Programs")
            if os.path.isdir(candidate):
                roots.append(candidate)
    shortcuts: list[tuple[str, str]] = []
    for root in roots:
        for dirpath, _dirnames, filenames in os.walk(root):
            for fname in filenames:
                if fname.lower().endswith(".lnk"):
                    stem = fname[:-4].strip()
                    if stem:
                        shortcuts.append((stem, os.path.join(dirpath, fname)))
    return shortcuts


def _resolve_candidate_executable(candidate: str) -> str | None:
    if candidate.endswith(":"):
        return candidate
    found = shutil.which(candidate)
    if found:
        return found
    exe_name = candidate if candidate.lower().endswith(".exe") else f"{candidate}.exe"
    found_exe = shutil.which(exe_name)
    if found_exe:
        return found_exe
    reg_hit = _lookup_app_paths_registry(exe_name)
    if reg_hit:
        return reg_hit
    sys_root = os.environ.get("SYSTEMROOT", r"C:\Windows")
    for sub in ("System32", ""):
        p = os.path.join(sys_root, sub, exe_name) if sub else os.path.join(sys_root, exe_name)
        if os.path.isfile(p):
            return p
    return None


def resolve_windows_open_target(raw_target: str) -> str | None:
    """Resolve an `open_app` target (URL, executable, alias, or Start Menu shortcut) on Windows."""
    cleaned = (raw_target or "").strip()
    if not cleaned or cleaned.startswith("-"):
        return None
    low = cleaned.lower()
    if low.startswith(("http://", "https://")) or low == "ms-settings:":
        return cleaned

    query = cleaned[:-4].strip() if low.endswith((".app", ".exe")) else cleaned
    if not query:
        return None
    q_low = query.casefold()

    if os.path.isfile(cleaned):
        return cleaned

    alias_candidates = _WINDOWS_APP_ALIASES.get(q_low)
    if alias_candidates:
        for cand in alias_candidates:
            resolved = _resolve_candidate_executable(cand)
            if resolved:
                return resolved

    direct = _resolve_candidate_executable(query)
    if direct:
        return direct

    shortcuts = _iter_start_menu_shortcuts()
    for stem, full_lnk in shortcuts:
        if stem.casefold() == q_low:
            return full_lnk

    query_tokens = [tok.casefold() for tok in _APP_TOKEN_RE.findall(query)]
    if query_tokens:
        token_matches: list[str] = []
        n_q = len(query_tokens)
        for stem, full_lnk in shortcuts:
            stem_tokens = [tok.casefold() for tok in _APP_TOKEN_RE.findall(stem)]
            if (n_q == 1 and query_tokens[0] in stem_tokens) or (
                n_q > 1
                and n_q <= len(stem_tokens)
                and any(
                    stem_tokens[i : i + n_q] == query_tokens
                    for i in range(len(stem_tokens) - n_q + 1)
                )
            ):
                token_matches.append(full_lnk)
        if len(token_matches) == 1:
            return token_matches[0]
    return None


_SHELL_IGNORE_CLASSES: frozenset[str] = frozenset(
    {"progman", "workerw", "shell_traywnd", "shell_secondarytraywnd"}
)
_SHELL_IGNORE_TITLES: frozenset[str] = frozenset(
    {"program manager", "windows input experience", "microsoft text input application"}
)


def _list_visible_titled_windows() -> dict[int, tuple[str, str]]:
    """Return {hwnd: (title_lower, exe_name_lower)} for visible top-level non-shell windows."""
    if not win32_is_available():
        return {}
    user32 = _windll().user32
    kernel32 = _windll().kernel32
    out: dict[int, tuple[str, str]] = {}
    enum_proc_t = _CTYPES_ANY.WINFUNCTYPE(
        _CTYPES_ANY.c_bool, _CTYPES_ANY.c_void_p, _CTYPES_ANY.c_void_p
    )

    def _cb(hwnd: Any, _lp: Any) -> bool:
        try:
            if not hwnd or not user32.IsWindowVisible(hwnd):
                return True
            cls_buf = _CTYPES_ANY.create_unicode_buffer(128)
            user32.GetClassNameW(hwnd, cls_buf, 128)
            if cls_buf.value.strip().lower() in _SHELL_IGNORE_CLASSES:
                return True
            length = int(user32.GetWindowTextLengthW(hwnd))
            if length <= 0:
                return True
            title_buf = _CTYPES_ANY.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, title_buf, length + 1)
            title_low = title_buf.value.strip().lower()
            if not title_low or title_low in _SHELL_IGNORE_TITLES:
                return True
            pid = _CTYPES_ANY.c_ulong(0)
            user32.GetWindowThreadProcessId(hwnd, _CTYPES_ANY.byref(pid))
            exe_low = ""
            if pid.value:
                hproc = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
                if hproc:
                    try:
                        exe_buf = _CTYPES_ANY.create_unicode_buffer(512)
                        exe_len = _CTYPES_ANY.c_ulong(512)
                        if kernel32.QueryFullProcessImageNameW(
                            hproc, 0, exe_buf, _CTYPES_ANY.byref(exe_len)
                        ):
                            exe_low = os.path.basename(exe_buf.value).lower()
                    finally:
                        kernel32.CloseHandle(hproc)
            out[int(hwnd)] = (title_low, exe_low)
        except Exception:
            pass
        return True

    with contextlib.suppress(Exception):
        user32.EnumWindows(enum_proc_t(_cb), 0)
    return out


def _force_foreground_hwnd(hwnd: int) -> bool:
    """Activate `hwnd` reliably across Windows foreground lock timeouts."""
    if not win32_is_available() or not hwnd:
        return False
    user32 = _windll().user32
    kernel32 = _windll().kernel32
    try:
        h = _CTYPES_ANY.c_void_p(hwnd)
        if user32.IsIconic(h):
            user32.ShowWindow(h, 9)  # SW_RESTORE
        fg = user32.GetForegroundWindow()
        if fg and int(fg) == int(hwnd):
            return True
        fg_tid = int(user32.GetWindowThreadProcessId(fg, None)) if fg else 0
        tgt_tid = int(user32.GetWindowThreadProcessId(h, None))
        cur_tid = int(kernel32.GetCurrentThreadId())
        if fg_tid and fg_tid != cur_tid:
            user32.AttachThreadInput(cur_tid, fg_tid, True)
        if tgt_tid and tgt_tid != cur_tid:
            user32.AttachThreadInput(cur_tid, tgt_tid, True)
        try:
            user32.BringWindowToTop(h)
            user32.SetForegroundWindow(h)
        finally:
            if tgt_tid and tgt_tid != cur_tid:
                user32.AttachThreadInput(cur_tid, tgt_tid, False)
            if fg_tid and fg_tid != cur_tid:
                user32.AttachThreadInput(cur_tid, fg_tid, False)
        return int(user32.GetForegroundWindow() or 0) == int(hwnd)
    except Exception:
        return False


def _target_stem_keywords(target: str) -> tuple[str, ...]:
    stem = os.path.splitext(os.path.basename(target))[0].strip().lower()
    if stem == "calc":
        return ("calc", "calculator", "计算器")
    if stem == "notepad":
        return ("notepad", "记事本")
    if stem == "explorer":
        return ("explorer", "文件资源管理器", "file explorer")
    if stem:
        return (stem,)
    return ()


def win32_open_target(target: str, *, wait_focus_s: float = 1.8) -> None:
    startfile = getattr(os, "startfile", None)
    if not callable(startfile):
        raise RuntimeError("os.startfile is unavailable on this platform")
    is_uri = target.strip().lower().startswith(("http://", "https://", "ms-settings:"))
    can_focus = (not is_uri) and win32_is_available() and wait_focus_s > 0.0
    before = _list_visible_titled_windows() if can_focus else {}
    startfile(target)
    if not can_focus:
        return
    keywords = _target_stem_keywords(target)
    deadline = time.monotonic() + wait_focus_s
    fallback_after = time.monotonic() + min(0.65, wait_focus_s * 0.5)
    while time.monotonic() < deadline:
        time.sleep(0.06)
        after = _list_visible_titled_windows()
        for hwnd, (title_low, exe_low) in after.items():
            if hwnd not in before and (
                not keywords or any(k in title_low or k in exe_low for k in keywords)
            ):
                _force_foreground_hwnd(hwnd)
                return
        # Any brand-new titled window (e.g. launcher redirected to UWP host) after initial wait
        for hwnd in after:
            if hwnd not in before:
                _force_foreground_hwnd(hwnd)
                return
        # Single-instance apps may reuse an existing window without spawning a new hwnd
        if keywords and time.monotonic() >= fallback_after:
            for hwnd, (title_low, exe_low) in after.items():
                if any(k in title_low or k in exe_low for k in keywords):
                    _force_foreground_hwnd(hwnd)
                    return
