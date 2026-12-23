"""Unit and live-OS integration tests for the Windows Win32 desktop runtime adaptation."""

from __future__ import annotations

import sys
from typing import Any

import pytest

from mysky.config import SafetySettings
from mysky.protocol import ActionKind, DesktopAction, NormCoord
from mysky.runtime import LocalDesktopRuntime
from mysky.runtime.base import WindowInfo
from mysky.runtime.desktop import doctor_checks
from mysky.runtime.win32_backend import (
    parse_win32_window_identity,
    resolve_win32_vk,
    resolve_windows_open_target,
    win32_grab_screen,
    win32_monitor_bounds,
)
from mysky.safety import SafetyGuard
from mysky.skydive_dsl import parse_skydive_to_desktop_action


def test_windows_symbolic_hotkeys_and_open_app_dsl() -> None:
    assert parse_skydive_to_desktop_action(
        "hotkey spotlight", platform_os="windows"
    ) == DesktopAction(
        kind=ActionKind.HOTKEY,
        keys=("cmd", "s"),
        label="spotlight",
    )
    assert parse_skydive_to_desktop_action(
        "hotkey show_desktop", platform_os="win32"
    ) == DesktopAction(
        kind=ActionKind.HOTKEY,
        keys=("cmd", "d"),
        label="show_desktop",
    )
    assert parse_skydive_to_desktop_action(
        "hotkey screenshot_region", platform_os="Windows"
    ) == DesktopAction(
        kind=ActionKind.HOTKEY,
        keys=("cmd", "shift", "s"),
        label="screenshot_region",
    )
    assert parse_skydive_to_desktop_action(
        "hotkey zoom_in", platform_os="windows"
    ) == DesktopAction(
        kind=ActionKind.HOTKEY,
        keys=("ctrl", "plus"),
        label="zoom_in",
    )
    open_calc = parse_skydive_to_desktop_action(
        "hotkey spotlight\nsleep 300\ntext 计算器\npress enter",
        platform_os="windows",
    )
    assert open_calc == DesktopAction(kind=ActionKind.OPEN_APP, text="计算器")


def test_windows_protected_executables_blocklist() -> None:
    guard = SafetyGuard(SafetySettings())
    for exe in (
        "systemsettings.exe",
        "SYSTEMSETTINGS.EXE",
        "1password.exe",
        "bitwarden.exe",
        "keepass.exe",
        "keepassxc.exe",
        "credentialuibroker.exe",
        "consent.exe",
    ):
        assert guard.is_protected_bundle_id(exe) is True, exe
    for safe_exe in ("notepad.exe", "msedge.exe", "chrome.exe", "explorer.exe"):
        assert guard.is_protected_bundle_id(safe_exe) is False, safe_exe


def test_windows_vk_and_window_id_helpers() -> None:
    assert parse_win32_window_identity("win32:1234:567890") == (1234, 567890)
    assert parse_win32_window_identity("macos:1234:56") is None
    assert parse_win32_window_identity("win32:0:10") is None

    assert resolve_win32_vk("cmd") == 0x5B
    assert resolve_win32_vk("ctrl") == 0x11
    assert resolve_win32_vk("alt") == 0x12
    assert resolve_win32_vk("shift") == 0x10
    assert resolve_win32_vk("enter") == 0x0D
    assert resolve_win32_vk("f5") == 0x74
    assert resolve_win32_vk("a") == ord("A")
    assert resolve_win32_vk("plus") == 0xBB


def test_windows_dispatch_pointer_drag_scroll_type_hotkey_and_open_app(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, Any]] = []
    rt = LocalDesktopRuntime()
    rt.system = "windows"
    rt.screen_bounds = lambda: (0, 0, 1920, 1080)  # type: ignore[method-assign]

    monkeypatch.setattr(
        "mysky.runtime.desktop.win32_move_cursor",
        lambda x, y: events.append(("move", (x, y))),
    )
    monkeypatch.setattr(
        "mysky.runtime.desktop.win32_mouse_click",
        lambda btn: events.append(("click", btn)),
    )
    monkeypatch.setattr(
        "mysky.runtime.desktop.win32_mouse_button",
        lambda btn, *, down: events.append(("btn", (btn, down))),
    )
    monkeypatch.setattr(
        "mysky.runtime.desktop.win32_mouse_scroll",
        lambda dx, dy: events.append(("scroll", (dx, dy))),
    )
    monkeypatch.setattr(
        "mysky.runtime.desktop.win32_select_all",
        lambda: events.append(("select_all", None)),
    )
    monkeypatch.setattr(
        "mysky.runtime.desktop.win32_tap_backspace",
        lambda: events.append(("backspace", None)),
    )
    monkeypatch.setattr(
        "mysky.runtime.desktop.win32_type_text",
        lambda txt: events.append(("text", txt)),
    )
    monkeypatch.setattr(
        "mysky.runtime.desktop.win32_send_hotkey",
        lambda keys: (events.append(("hotkey", keys)), "+".join(keys))[1],
    )
    monkeypatch.setattr(
        "mysky.runtime.desktop.win32_open_target",
        lambda target: events.append(("open", target)),
    )

    # 1. Click & double click
    r_click = rt.dispatch(DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)), "w1")
    assert r_click.ok and r_click.detail == "win32 click (960, 540)"
    assert ("move", (960, 540)) in events and ("click", "left") in events

    events.clear()
    r_dbl = rt.dispatch(
        DesktopAction(kind=ActionKind.DOUBLE_CLICK, target=NormCoord(250, 250)), "w2"
    )
    assert r_dbl.ok
    assert [e for e in events if e[0] == "click"] == [("click", "left"), ("click", "left")]

    # 2. Interpolated drag
    events.clear()
    r_drag = rt.dispatch(
        DesktopAction(
            kind=ActionKind.DRAG,
            target=NormCoord(100, 100),
            end_target=NormCoord(500, 500),
        ),
        "w3",
    )
    assert r_drag.ok and "win32 drag" in r_drag.detail
    assert events[1] == ("btn", ("left", True))
    assert events[-1] == ("btn", ("left", False))
    assert len([e for e in events if e[0] == "move"]) == 9  # start + 8 interpolation steps

    # 3. Targetless scroll with pinned foreground window bounds
    events.clear()
    act_scroll = DesktopAction(kind=ActionKind.SCROLL, delta_x=0, delta_y=-5)
    win = WindowInfo(
        title="Edge",
        app_name="msedge",
        window_id="win32:100:200",
        bounds=(100, 100, 800, 600),
    )
    with rt.pin_action_prep({"_expected_window": win}):
        prep = rt.prepare_action(act_scroll)
    assert prep == {"scroll_target_px": (500, 400)}
    with rt.pin_action_prep(prep):
        r_scroll = rt.dispatch(act_scroll, "w4")
    assert r_scroll.ok and r_scroll.detail == "win32 scroll dx=0 dy=-5"
    assert events == [("move", (500, 400)), ("scroll", (0, -5))]

    # 4. Unicode replace type_text (CJK + ASCII)
    events.clear()
    r_type = rt.dispatch(
        DesktopAction(kind=ActionKind.TYPE_TEXT, text="你好Win", replace=True),
        "w5",
    )
    assert r_type.ok and r_type.detail == "win32 replace 5 chars"
    assert events == [("select_all", None), ("backspace", None), ("text", "你好Win")]

    # 5. Hotkey
    events.clear()
    r_hk = rt.dispatch(DesktopAction(kind=ActionKind.HOTKEY, keys=("ctrl", "l")), "w6")
    assert r_hk.ok and r_hk.detail == "win32 hotkey ctrl+l"
    assert events == [("hotkey", ("ctrl", "l"))]

    # 6. Open app (valid URL vs non-existent target)
    events.clear()
    act_open = DesktopAction(kind=ActionKind.OPEN_APP, text="https://example.com")
    prep_open = rt.prepare_action(act_open)
    assert prep_open == {"windows_open_target": "https://example.com"}
    with rt.pin_action_prep(prep_open):
        r_open = rt.dispatch(act_open, "w7")
    assert r_open.ok and "win32 open" in r_open.detail
    assert events == [("open", "https://example.com")]

    act_bad = DesktopAction(kind=ActionKind.OPEN_APP, text="__nonexistent_mysky_app_xyz__")
    prep_bad = rt.prepare_action(act_bad)
    assert prep_bad == {"windows_open_not_found": True}
    with rt.pin_action_prep(prep_bad):
        r_bad = rt.dispatch(act_bad, "w8")
    assert not r_bad.ok and "app_not_found" in r_bad.detail


@pytest.mark.skipif(sys.platform != "win32", reason="Live Win32 API checks require Windows")
def test_live_win32_screen_capture_foreground_and_app_aliases() -> None:
    rep = doctor_checks()
    assert rep["platform"] == "windows"
    assert rep["win32_available"] is True
    assert rep["dxgi_available"] is True
    assert rep["windows_capture_backend"] == "dxgi"
    assert rep["dpi_aware"] is True

    bounds = win32_monitor_bounds(1)
    assert bounds is not None
    ox, oy, w, h = bounds
    assert w >= 640 and h >= 480

    # Direct Win32 GDI BitBlt fallback matches physical monitor dimensions.
    gdi_img = win32_grab_screen((ox, oy, min(320, w), min(240, h)))
    assert gdi_img.size == (min(320, w), min(240, h))
    assert gdi_img.mode == "RGB"

    rt = LocalDesktopRuntime()
    assert rt.screen_size() == (w, h)
    pt = rt.pointer_position()
    assert pt is not None and isinstance(pt[0], int) and isinstance(pt[1], int)

    frame = rt.capture_frame(1)
    assert frame.width == w and frame.height == h
    assert len(frame.jpeg_bytes) > 20_000

    # Multiple LocalDesktopRuntime instances share the process-wide DXGI output session cleanly.
    rt2 = LocalDesktopRuntime()
    frame2 = rt2.capture_frame(2)
    assert frame2.width == w and frame2.height == h
    assert len(frame2.jpeg_bytes) > 20_000

    for alias in ("Calculator", "计算器", "Notepad", "记事本", "Explorer", "Settings"):
        assert resolve_windows_open_target(alias) is not None, alias
