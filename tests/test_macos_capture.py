"""Unit tests for macOS 15+/26.6 screencapture backend and zero-AppKit lsappinfo frontmost."""

from __future__ import annotations

import hashlib
import os
import stat
import subprocess
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from PIL import Image

from mysky.runtime import LocalDesktopRuntime
from mysky.runtime import desktop as desktop_mod


def _write_test_bmp(path: str, *, color: tuple[int, int, int] = (12, 34, 56)) -> None:
    img = Image.new("RGBA", (32, 20), (*color, 255))
    img.save(path, format="BMP")


def _make_mac_ver(version: str) -> Any:
    def _mac_ver() -> tuple[str, tuple[str, str, str], str]:
        return (version, ("", "", ""), "arm64")

    return _mac_ver


def test_macos_major_version_and_screencapture_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(desktop_mod.sys, "platform", "linux")
    monkeypatch.setattr(desktop_mod.platform, "system", lambda: "Linux")
    monkeypatch.setattr(desktop_mod.platform, "mac_ver", _make_mac_ver("26.6"))
    assert desktop_mod._macos_major_version() is None

    monkeypatch.setattr(desktop_mod.sys, "platform", "darwin")
    for raw, expected in (
        ("26.6", 26),
        ("15.4.1", 15),
        ("14.7", 14),
        ("10.15.7", 10),
        ("", None),
        ("not-a-version", None),
        ("0.1", None),
        ("-1.0", None),
        ("\uff12\uff16.6", None),
    ):
        monkeypatch.setattr(desktop_mod.platform, "mac_ver", _make_mac_ver(raw))
        assert desktop_mod._macos_major_version() == expected

    def _boom() -> tuple[str, tuple[str, str, str], str]:
        raise RuntimeError("mac_ver failed")

    monkeypatch.setattr(desktop_mod.platform, "mac_ver", _boom)
    assert desktop_mod._macos_major_version() is None

    # Also works when platform.system() is mocked to Darwin (as in doctor_checks tests).
    monkeypatch.setattr(desktop_mod.sys, "platform", "linux")
    monkeypatch.setattr(desktop_mod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(desktop_mod.platform, "mac_ver", _make_mac_ver("26.6"))
    assert desktop_mod._macos_major_version() == 26

    # _screencapture_path prefers /usr/sbin/screencapture, else falls back to shutil.which.
    monkeypatch.setattr(
        desktop_mod.os.path, "isfile", lambda p: p == desktop_mod._SCREENCAPTURE_PATH
    )
    monkeypatch.setattr(
        desktop_mod.os, "access", lambda p, _m: p == desktop_mod._SCREENCAPTURE_PATH
    )
    monkeypatch.setattr(desktop_mod.shutil, "which", lambda _n: "/opt/bin/screencapture")
    assert desktop_mod._screencapture_path() == "/usr/sbin/screencapture"

    monkeypatch.setattr(desktop_mod.os.path, "isfile", lambda _p: False)
    assert desktop_mod._screencapture_path() == "/opt/bin/screencapture"

    monkeypatch.setattr(desktop_mod.shutil, "which", lambda _n: None)
    assert desktop_mod._screencapture_path() is None


def test_macos_26_auto_capture_uses_screencapture_without_mss_and_cleans_temp_bmp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MYSKY_MACOS_CAPTURE_BACKEND", raising=False)
    monkeypatch.setattr(desktop_mod.sys, "platform", "darwin")
    monkeypatch.setattr(desktop_mod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(desktop_mod.platform, "mac_ver", _make_mac_ver("26.6"))
    monkeypatch.setattr(desktop_mod, "_screencapture_path", lambda: "/usr/sbin/screencapture")

    seen_cmds: list[list[str]] = []
    seen_paths: list[str] = []
    seen_modes: list[int] = []
    mss_calls = 0

    def _fake_run(cmd: list[str], **kwargs: Any) -> Any:
        assert kwargs["stdout"] is desktop_mod.subprocess.DEVNULL
        assert kwargs["stderr"] is desktop_mod.subprocess.PIPE
        assert kwargs["timeout"] == 5
        assert kwargs["check"] is False
        seen_cmds.append(list(cmd))
        out_path = cmd[-1]
        seen_paths.append(out_path)
        assert os.path.basename(out_path).startswith("mysky-cap-")
        assert out_path.endswith(".bmp")
        seen_modes.append(stat.S_IMODE(os.stat(out_path).st_mode))
        _write_test_bmp(out_path, color=(100, 150, 200))
        return SimpleNamespace(returncode=0, stderr=b"")

    def _forbid_mss(_self: Any) -> Image.Image:
        nonlocal mss_calls
        mss_calls += 1
        raise AssertionError("mss must never be called on macOS 26.6 in auto mode")

    rt = LocalDesktopRuntime(monitor_index=2)
    monkeypatch.setattr(LocalDesktopRuntime, "_grab_mss", _forbid_mss)
    monkeypatch.setattr(desktop_mod.subprocess, "run", _fake_run)

    img1 = rt.capture_image()
    img2 = rt.capture_image()

    assert mss_calls == 0
    assert img1.mode == "RGB"
    assert img1.size == (32, 20)
    assert img1.getpixel((0, 0)) == (100, 150, 200)
    assert hashlib.sha256(img1.tobytes()).digest() == hashlib.sha256(img2.tobytes()).digest()
    assert len(seen_cmds) == 2
    assert seen_cmds[0][:-1] == ["/usr/sbin/screencapture", "-x", "-D", "2", "-t", "bmp"]
    assert seen_modes == [0o600, 0o600]
    assert all(not os.path.exists(p) for p in seen_paths)


@pytest.mark.parametrize(
    "failure_mode",
    ["nonzero_rc", "timeout", "oserror", "empty_file", "corrupt_bmp"],
)
def test_macos_screencapture_failures_raise_and_clean_temp_without_mss_fallback(
    monkeypatch: pytest.MonkeyPatch,
    failure_mode: str,
) -> None:
    monkeypatch.delenv("MYSKY_MACOS_CAPTURE_BACKEND", raising=False)
    monkeypatch.setattr(desktop_mod.sys, "platform", "darwin")
    monkeypatch.setattr(desktop_mod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(desktop_mod.platform, "mac_ver", _make_mac_ver("26.6"))
    monkeypatch.setattr(desktop_mod, "_screencapture_path", lambda: "/usr/sbin/screencapture")

    created_paths: list[str] = []
    mss_calls = 0

    def _forbid_mss(_self: Any) -> Image.Image:
        nonlocal mss_calls
        mss_calls += 1
        raise AssertionError("screencapture failure must never fall back to mss")

    def _fake_run(cmd: list[str], **_kwargs: Any) -> Any:
        out_path = cmd[-1]
        created_paths.append(out_path)
        if failure_mode == "nonzero_rc":
            return SimpleNamespace(returncode=1, stderr=b"could not create image from display")
        if failure_mode == "timeout":
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=5)
        if failure_mode == "oserror":
            raise OSError("exec error")
        if failure_mode == "empty_file":
            return SimpleNamespace(returncode=0, stderr=b"")
        with open(out_path, "wb") as fh:
            fh.write(b"not-a-valid-bmp")
        return SimpleNamespace(returncode=0, stderr=b"")

    rt = LocalDesktopRuntime(monitor_index=1)
    monkeypatch.setattr(LocalDesktopRuntime, "_grab_mss", _forbid_mss)
    monkeypatch.setattr(desktop_mod.subprocess, "run", _fake_run)

    with pytest.raises(RuntimeError, match="screencapture"):
        rt.capture_image()

    assert mss_calls == 0
    assert len(created_paths) == 1
    assert not os.path.exists(created_paths[0])


def test_macos_capture_backend_env_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(desktop_mod.sys, "platform", "darwin")
    monkeypatch.setattr(desktop_mod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(desktop_mod.platform, "mac_ver", _make_mac_ver("26.6"))
    monkeypatch.setattr(desktop_mod, "_screencapture_path", lambda: "/usr/sbin/screencapture")

    mss_img = Image.new("RGB", (8, 8), (1, 2, 3))
    sc_img = Image.new("RGB", (8, 8), (4, 5, 6))
    calls: list[str] = []

    def _fake_mss(_self: Any) -> Image.Image:
        calls.append("mss")
        return mss_img

    def _fake_sc(_self: Any) -> Image.Image:
        calls.append("screencapture")
        return sc_img

    with (
        patch.object(LocalDesktopRuntime, "_grab_mss", _fake_mss),
        patch.object(LocalDesktopRuntime, "_grab_macos_screencapture", _fake_sc),
    ):
        # Explicit mss override works on macOS 26.6 (even if latch was set).
        monkeypatch.setenv("MYSKY_MACOS_CAPTURE_BACKEND", "mss")
        rt_mss = LocalDesktopRuntime()
        rt_mss._macos_prefer_screencapture = True
        assert rt_mss.capture_image() is mss_img
        assert calls == ["mss"]

        # Explicit screencapture override works on macOS 14.
        calls.clear()
        monkeypatch.setattr(desktop_mod.platform, "mac_ver", _make_mac_ver("14.7"))
        monkeypatch.setenv("MYSKY_MACOS_CAPTURE_BACKEND", "screencapture")
        rt_sc = LocalDesktopRuntime()
        assert rt_sc.capture_image() is sc_img
        assert calls == ["screencapture"]

        # Non-darwin runtime always uses mss even when MYSKY_MACOS_CAPTURE_BACKEND=screencapture.
        calls.clear()
        rt_linux = LocalDesktopRuntime()
        rt_linux.system = "linux"
        assert rt_linux.capture_image() is mss_img
        assert calls == ["mss"]

    # Explicit mss override does NOT silently switch to screencapture when mss raises.
    monkeypatch.setenv("MYSKY_MACOS_CAPTURE_BACKEND", "mss")
    with (
        patch.object(
            LocalDesktopRuntime,
            "_grab_mss",
            side_effect=RuntimeError("explicit mss failure"),
        ),
        patch.object(LocalDesktopRuntime, "_grab_macos_screencapture", _fake_sc),
    ):
        calls.clear()
        rt_mss_err = LocalDesktopRuntime()
        with pytest.raises(RuntimeError, match="explicit mss failure"):
            rt_mss_err.capture_image()
        assert calls == []

    # Explicit screencapture without binary raises clear RuntimeError (no mss fallback).
    monkeypatch.setenv("MYSKY_MACOS_CAPTURE_BACKEND", "screencapture")
    monkeypatch.setattr(desktop_mod, "_screencapture_path", lambda: None)
    with patch.object(LocalDesktopRuntime, "_grab_mss", _fake_mss):
        calls.clear()
        rt_missing = LocalDesktopRuntime()
        with pytest.raises(RuntimeError, match="not found"):
            rt_missing.capture_image()
        assert calls == []


def test_macos_14_auto_uses_mss_and_latches_screencapture_on_slow_or_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MYSKY_MACOS_CAPTURE_BACKEND", raising=False)
    monkeypatch.setattr(desktop_mod.sys, "platform", "darwin")
    monkeypatch.setattr(desktop_mod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(desktop_mod.platform, "mac_ver", _make_mac_ver("14.7"))
    monkeypatch.setattr(desktop_mod, "_screencapture_path", lambda: "/usr/sbin/screencapture")

    mss_img = Image.new("RGB", (10, 10), (10, 20, 30))
    sc_img = Image.new("RGB", (10, 10), (40, 50, 60))

    # 1) Fast mss stays on mss without setting latch.
    clock_fast = iter([100.0, 100.05])
    calls: list[str] = []
    monkeypatch.setattr(desktop_mod.time, "monotonic", lambda: next(clock_fast))
    monkeypatch.setattr(
        LocalDesktopRuntime, "_grab_mss", lambda _self: (calls.append("mss"), mss_img)[1]
    )
    monkeypatch.setattr(
        LocalDesktopRuntime,
        "_grab_macos_screencapture",
        lambda _self: (calls.append("screencapture"), sc_img)[1],
    )
    rt_fast = LocalDesktopRuntime()
    assert rt_fast.capture_image() is mss_img
    assert rt_fast._macos_prefer_screencapture is False
    assert calls == ["mss"]

    # 2) Slow mss (> 2.0s) latches screencapture so subsequent captures never call mss again.
    calls.clear()
    clock_slow = iter([200.0, 202.5])
    monkeypatch.setattr(desktop_mod.time, "monotonic", lambda: next(clock_slow))
    rt_slow = LocalDesktopRuntime()
    assert rt_slow.capture_image() is mss_img
    assert rt_slow._macos_prefer_screencapture is True
    assert rt_slow.capture_image() is sc_img
    assert calls == ["mss", "screencapture"]

    # 3) Raising mss latches screencapture and smoothly falls back on the same call + next calls.
    calls.clear()

    def _broken_mss(_self: Any) -> Image.Image:
        calls.append("mss_err")
        raise RuntimeError("CGWindowListCreateImage failed")

    monkeypatch.setattr(LocalDesktopRuntime, "_grab_mss", _broken_mss)
    monkeypatch.setattr(desktop_mod.time, "monotonic", lambda: 300.0)
    rt_err = LocalDesktopRuntime()
    assert rt_err.capture_image() is sc_img
    assert rt_err._macos_prefer_screencapture is True
    assert rt_err.capture_image() is sc_img
    assert calls == ["mss_err", "screencapture", "screencapture"]

    # 4) Raising mss with no screencapture CLI re-raises cleanly without latching.
    monkeypatch.setattr(desktop_mod, "_screencapture_path", lambda: None)
    rt_no_sc = LocalDesktopRuntime()
    with pytest.raises(RuntimeError, match="CGWindowListCreateImage failed"):
        rt_no_sc.capture_image()
    assert rt_no_sc._macos_prefer_screencapture is False


def test_macos_frontmost_info_via_lsappinfo_parsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    samples: dict[str, tuple[str, str]] = {
        "finder": (
            "ASN:0x0-0x12012:\n",
            '"Finder" ASN:0x0-0x12012:\n'
            '    "LSDisplayName"="Finder"\n'
            '    "pid"=659\n'
            '    "CFBundleIdentifier"="com.apple.finder"\n',
        ),
        "finder_zh_header_only": (
            "ASN:0x0-0x12013:\n",
            '"访达" ASN:0x0-0x12013:\n    "pid"=659\n    "CFBundleIdentifier"="com.apple.finder"\n',
        ),
        "loginwindow": (
            "ASN:0x0-0x1001:\n",
            '"loginwindow" ASN:0x0-0x1001:\n'
            '    "LSDisplayName"="loginwindow"\n'
            '    "pid"=152\n'
            '    "CFBundleIdentifier"="com.apple.loginwindow"\n',
        ),
        "no_bundle_id": (
            "ASN:0x0-0x99099:\n",
            '"Python \\"CLI\\"" ASN:0x0-0x99099:\n'
            '    "pid"=4242\n'
            '    "CFBundleIdentifier"=[ NULL ]\n',
        ),
    }
    active = {"key": "finder"}
    seen_info_cmds: list[list[str]] = []

    def _fake_run(argv: list[str], **_kwargs: Any) -> Any:
        front_out, info_out = samples[active["key"]]
        if argv == ["/usr/bin/lsappinfo", "front"]:
            return SimpleNamespace(returncode=0, stdout=front_out)
        if argv[:8] == [
            "/usr/bin/lsappinfo",
            "info",
            "-only",
            "pid",
            "-only",
            "name",
            "-only",
            "bundleid",
        ]:
            seen_info_cmds.append(list(argv))
            return SimpleNamespace(returncode=0, stdout=info_out)
        return SimpleNamespace(returncode=1, stdout="")

    monkeypatch.setattr(desktop_mod.subprocess, "run", _fake_run)

    active["key"] = "finder"
    assert desktop_mod._macos_frontmost_info_via_lsappinfo() == (659, "Finder", "com.apple.finder")

    active["key"] = "finder_zh_header_only"
    assert desktop_mod._macos_frontmost_info_via_lsappinfo() == (659, "访达", "com.apple.finder")

    active["key"] = "loginwindow"
    assert desktop_mod._macos_frontmost_info_via_lsappinfo() == (
        152,
        "loginwindow",
        "com.apple.loginwindow",
    )

    active["key"] = "no_bundle_id"
    assert desktop_mod._macos_frontmost_info_via_lsappinfo() == (4242, 'Python "CLI"', "")

    assert seen_info_cmds[0] == [
        "/usr/bin/lsappinfo",
        "info",
        "-only",
        "pid",
        "-only",
        "name",
        "-only",
        "bundleid",
        "ASN:0x0-0x12012:",
    ]

    # Invalid ASN fails closed (returns None).
    monkeypatch.setattr(
        desktop_mod.subprocess,
        "run",
        lambda _argv, **_kw: SimpleNamespace(returncode=0, stdout="[ NULL ]\n"),
    )
    assert desktop_mod._macos_frontmost_info_via_lsappinfo() is None

    # Legacy 2-tuple helper signature and return value remain unchanged.
    def _fake_legacy_run(argv: list[str], **_kw: Any) -> Any:
        if argv[1:] == ["front"]:
            return SimpleNamespace(returncode=0, stdout="ASN:0x0-0x12012:\n")
        if argv[1:] == ["info", "-only", "pid", "ASN:0x0-0x12012:"]:
            return SimpleNamespace(returncode=0, stdout='"pid"=659\n')
        if argv[1:] == ["info", "-only", "name", "ASN:0x0-0x12012:"]:
            return SimpleNamespace(returncode=0, stdout='"Finder" ASN:0x0-0x12012:\n')
        return SimpleNamespace(returncode=1, stdout="")

    monkeypatch.setattr(desktop_mod.subprocess, "run", _fake_legacy_run)
    assert desktop_mod._macos_frontmost_via_lsappinfo() == (659, "Finder")


def test_macos_26_foreground_inprocess_uses_lsappinfo_without_appkit_and_checks_race(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    monkeypatch.delenv("MYSKY_MACOS_FRONTMOST_BACKEND", raising=False)
    monkeypatch.setattr(desktop_mod.sys, "platform", "darwin")
    monkeypatch.setattr(desktop_mod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(desktop_mod.platform, "mac_ver", _make_mac_ver("26.6"))
    monkeypatch.setattr(desktop_mod, "_lsappinfo_available", lambda: True)

    appkit_touched = 0

    class _PoisonWS:
        @classmethod
        def sharedWorkspace(cls) -> Any:
            nonlocal appkit_touched
            appkit_touched += 1
            raise AssertionError("AppKit.NSWorkspace must not be called on macOS 26.6")

    poison_appkit = SimpleNamespace(NSWorkspace=_PoisonWS)

    state: dict[str, Any] = {
        "ls_seq": [(300, "Google Chrome", "com.google.Chrome")] * 2,
        "windows": [
            {
                "kCGWindowLayer": 0,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerPID": 300,
                "kCGWindowOwnerName": "Google Chrome",
                "kCGWindowName": "MySky Docs",
                "kCGWindowNumber": 7001,
                "kCGWindowBounds": {"X": 0.0, "Y": 25.0, "Width": 1440.0, "Height": 875.0},
            }
        ],
    }

    def _next_ls() -> tuple[int, str, str] | None:
        seq = state["ls_seq"]
        return seq.pop(0) if len(seq) > 1 else seq[0]

    fake_quartz = SimpleNamespace(
        kCGWindowListOptionOnScreenOnly=1,
        kCGWindowListExcludeDesktopElements=16,
        kCGNullWindowID=0,
        CGWindowListCopyWindowInfo=lambda _o, _n: list(state["windows"]),
    )

    monkeypatch.setattr(desktop_mod, "_macos_frontmost_info_via_lsappinfo", _next_ls)

    rt = LocalDesktopRuntime()
    with patch.dict(sys.modules, {"AppKit": poison_appkit, "Quartz": fake_quartz}):
        # 1) Normal foreground window via lsappinfo + Quartz, zero AppKit touch.
        win = rt.foreground_window()
        assert win.readable is True
        assert win.app_name == "Google Chrome"
        assert win.title == "MySky Docs"
        assert win.window_id == "cgwin:300:7001"
        assert appkit_touched == 0

        # 2) Localized Finder Desktop detected via bundle_id == "com.apple.finder".
        state["ls_seq"] = [(659, "访达", "com.apple.finder")] * 2
        state["windows"] = []
        win_desk = rt.foreground_window()
        assert win_desk.readable is True
        assert win_desk.window_id == "cgdesktop:659"
        assert win_desk.app_name == "访达"
        assert appkit_touched == 0

        # 3) Mid-query window switch between pre- and post-CGWindowList fails closed.
        state["ls_seq"] = [
            (300, "Google Chrome", "com.google.Chrome"),
            (999, "1Password", "com.1password.1password"),
        ]
        state["windows"] = [
            {
                "kCGWindowLayer": 0,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerPID": 300,
                "kCGWindowOwnerName": "Google Chrome",
                "kCGWindowName": "MySky Docs",
                "kCGWindowNumber": 7001,
            }
        ]
        win_race = rt.foreground_window()
        assert win_race.readable is False
        assert win_race.window_id == ""
        assert win_race.app_name == "1Password"
        assert appkit_touched == 0

        # 4) lsappinfo failure fails closed without falling back to AppKit.
        state["ls_seq"] = [None]
        win_none = rt.foreground_window()
        assert win_none.readable is False
        assert appkit_touched == 0

        # 5) _resolve_macos_open_cmd also skips AppKit.NSWorkspace on macOS 26.6.
        apps_dir = tmp_path / "Applications"
        safari = apps_dir / "Safari.app"
        (safari / "Contents").mkdir(parents=True)
        with patch.object(
            LocalDesktopRuntime, "_macos_app_search_dirs", return_value=(str(apps_dir),)
        ):
            assert LocalDesktopRuntime._resolve_macos_open_cmd("Safari") == ["open", str(safari)]
        assert appkit_touched == 0

    # 6) Also works when AppKit is completely absent from sys.modules (never imported).
    state["ls_seq"] = [(300, "Google Chrome", "com.google.Chrome")] * 2
    state["windows"] = [
        {
            "kCGWindowLayer": 0,
            "kCGWindowAlpha": 1.0,
            "kCGWindowOwnerPID": 300,
            "kCGWindowOwnerName": "Google Chrome",
            "kCGWindowName": "MySky Docs",
            "kCGWindowNumber": 7001,
        }
    ]
    with patch.dict(sys.modules, {"AppKit": None, "Quartz": fake_quartz}):
        win_no_appkit = rt._macos_foreground_inprocess()
    assert win_no_appkit is not None
    assert win_no_appkit.readable is True
    assert win_no_appkit.window_id == "cgwin:300:7001"

    # 7) Missing Quartz returns None (preserving existing fallback contract).
    with patch.dict(sys.modules, {"Quartz": None}):
        assert rt._macos_foreground_inprocess() is None

    # 8) Explicit MYSKY_MACOS_FRONTMOST_BACKEND=nsworkspace and macOS 14 use AppKit.NSWorkspace.
    ns_calls = 0

    class _OkApp:
        def processIdentifier(self) -> int:
            return 300

        def localizedName(self) -> str:
            return "Google Chrome"

        def bundleIdentifier(self) -> str:
            return "com.google.Chrome"

    class _OkWS:
        @classmethod
        def sharedWorkspace(cls) -> Any:
            nonlocal ns_calls
            ns_calls += 1
            return cls()

        def frontmostApplication(self) -> Any:
            return _OkApp()

    ok_appkit = SimpleNamespace(NSWorkspace=_OkWS)
    monkeypatch.setenv("MYSKY_MACOS_FRONTMOST_BACKEND", "nsworkspace")
    with patch.dict(sys.modules, {"AppKit": ok_appkit, "Quartz": fake_quartz}):
        win_ns = rt._macos_foreground_inprocess()
    assert win_ns is not None and win_ns.readable is True
    assert ns_calls >= 2

    ns_calls = 0
    monkeypatch.setenv("MYSKY_MACOS_FRONTMOST_BACKEND", "auto")
    monkeypatch.setattr(desktop_mod.platform, "mac_ver", _make_mac_ver("14.7"))
    with patch.dict(sys.modules, {"AppKit": ok_appkit, "Quartz": fake_quartz}):
        win_14 = rt._macos_foreground_inprocess()
    assert win_14 is not None and win_14.readable is True
    assert ns_calls >= 2


def test_doctor_checks_reports_macos_capture_backend_and_screencapture_cli(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MYSKY_MACOS_CAPTURE_BACKEND", raising=False)
    monkeypatch.setattr(desktop_mod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(desktop_mod.platform, "mac_ver", _make_mac_ver("26.6"))
    monkeypatch.setattr(desktop_mod, "_has_module", lambda _name: True)
    monkeypatch.setattr(desktop_mod, "_screencapture_path", lambda: "/usr/sbin/screencapture")
    monkeypatch.setattr(desktop_mod, "macos_ax_is_trusted", lambda: True)
    monkeypatch.setattr(desktop_mod.shutil, "which", lambda _name: "/usr/bin/open")

    rep_26 = desktop_mod.doctor_checks()
    assert rep_26["screencapture_cli"] is True
    assert rep_26["macos_capture_backend"] == "screencapture"
    assert rep_26["quartz_installed"] is True
    assert rep_26["appkit_installed"] is True
    assert rep_26["warnings"] == []

    monkeypatch.setenv("MYSKY_MACOS_CAPTURE_BACKEND", "mss")
    rep_26_mss = desktop_mod.doctor_checks()
    assert rep_26_mss["screencapture_cli"] is True
    assert rep_26_mss["macos_capture_backend"] == "mss"

    monkeypatch.setenv("MYSKY_MACOS_CAPTURE_BACKEND", "auto")
    monkeypatch.setattr(desktop_mod.platform, "mac_ver", _make_mac_ver("14.7"))
    rep_14 = desktop_mod.doctor_checks()
    assert rep_14["screencapture_cli"] is True
    assert rep_14["macos_capture_backend"] == "mss"

    monkeypatch.setenv("MYSKY_MACOS_CAPTURE_BACKEND", "screencapture")
    monkeypatch.setattr(desktop_mod, "_screencapture_path", lambda: None)
    rep_missing_sc = desktop_mod.doctor_checks()
    assert rep_missing_sc["screencapture_cli"] is False
    assert rep_missing_sc["macos_capture_backend"] == "screencapture"
    assert any("screencapture CLI missing" in w for w in rep_missing_sc["warnings"])


@pytest.mark.asyncio
async def test_macos_lsappinfo_type_text_rechecks_every_char_zero_leak_on_protected_switch_and_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Astra P1-3: lsappinfo typing rechecks every char with 0 leaked chars on protected switch."""
    import asyncio

    from mysky.client.controller import MySkyController, _DispatchOutcome, _RunToken
    from mysky.config import AppSettings, SafetySettings
    from mysky.protocol import ActionKind, DesktopAction
    from mysky.runtime.base import WindowInfo

    monkeypatch.delenv("MYSKY_MACOS_FRONTMOST_BACKEND", raising=False)
    monkeypatch.setattr(desktop_mod.sys, "platform", "darwin")
    monkeypatch.setattr(desktop_mod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(desktop_mod.platform, "mac_ver", _make_mac_ver("26.6"))
    monkeypatch.setattr(desktop_mod, "_lsappinfo_available", lambda: True)
    assert desktop_mod._use_macos_lsappinfo_frontmost() is True

    text_50 = "测试受保护窗口零泄字" * 5
    assert len(text_50) == 50

    async def _run_case(
        *,
        switch_at: int | None = None,
        switch_app: tuple[int, str, str] = (999, "1Password", "com.1password.1password"),
        cancel_at: int | None = None,
    ) -> tuple[_DispatchOutcome, str, list[str], int]:
        posted_downs: list[str] = []
        recheck_count = [0]
        front_state: dict[str, Any] = {
            "app": (300, "Google Chrome", "com.google.Chrome"),
            "windows": [
                {
                    "kCGWindowLayer": 0,
                    "kCGWindowAlpha": 1.0,
                    "kCGWindowOwnerPID": 300,
                    "kCGWindowOwnerName": "Google Chrome",
                    "kCGWindowName": "Search Page",
                    "kCGWindowNumber": 7001,
                    "kCGWindowBounds": {"X": 0.0, "Y": 25.0, "Width": 1440.0, "Height": 875.0},
                }
            ],
        }
        ctrl_box: list[MySkyController] = []

        def _post(_tap: int, ev: dict[str, Any]) -> None:
            if ev.get("down") and "text" in ev:
                posted_downs.append(ev["text"])
            elif not ev.get("down") and "text" in ev:
                n = len(posted_downs)
                if switch_at is not None and n == switch_at:
                    pid, name, bid = switch_app
                    front_state["app"] = (pid, name, bid)
                    front_state["windows"] = [
                        {
                            "kCGWindowLayer": 0,
                            "kCGWindowAlpha": 1.0,
                            "kCGWindowOwnerPID": pid,
                            "kCGWindowOwnerName": name,
                            "kCGWindowName": name,
                            "kCGWindowNumber": 9001,
                            "kCGWindowBounds": {
                                "X": 0.0,
                                "Y": 25.0,
                                "Width": 900.0,
                                "Height": 600.0,
                            },
                        }
                    ]
                if cancel_at is not None and n == cancel_at and ctrl_box:
                    ctrl_box[0].cancel()

        fake_quartz = SimpleNamespace(
            kCGHIDEventTap=0,
            kCGEventFlagMaskCommand=0x100000,
            kCGWindowListOptionOnScreenOnly=1,
            kCGWindowListExcludeDesktopElements=16,
            kCGNullWindowID=0,
            CGWindowListCopyWindowInfo=lambda _o, _n: list(front_state["windows"]),
            CGEventCreate=lambda _s: object(),
            CGEventGetLocation=lambda _e: SimpleNamespace(x=200.0, y=200.0),
            CGEventCreateKeyboardEvent=lambda _s, kc, down: {"kc": kc, "down": down, "flags": 0},
            CGEventSetFlags=lambda ev, flags: ev.__setitem__("flags", flags),
            CGEventKeyboardSetUnicodeString=lambda ev, n, s: ev.update({"text": s, "u16_len": n}),
            CGEventPost=_post,
        )

        class _CountingMacRt(LocalDesktopRuntime):
            def _recheck_before_input(
                self, expected_pointer: tuple[int, int] | None = None
            ) -> None:
                recheck_count[0] += 1
                super()._recheck_before_input(expected_pointer)

        monkeypatch.setattr(
            desktop_mod,
            "_macos_frontmost_info_via_lsappinfo",
            lambda: front_state["app"],
        )

        rt = _CountingMacRt()
        rt.system = "darwin"
        cfg = AppSettings(safety=SafetySettings(mode="autonomous"))
        ctrl = MySkyController(rt, cfg)
        ctrl_box.append(ctrl)
        tok = _RunToken(1, asyncio.get_running_loop(), guard=ctrl.guard)
        ctrl._active_token = tok
        ctrl.guard.record_dispatched_pointer((200, 200))
        expected_win = WindowInfo(
            title="Search Page",
            app_name="Google Chrome",
            owner_name="Google Chrome",
            window_id="cgwin:300:7001",
            readable=True,
        )
        act = DesktopAction(kind=ActionKind.TYPE_TEXT, text=text_50)
        with patch.dict(sys.modules, {"Quartz": fake_quartz, "AppKit": None}):
            outcome, _rec, detail = await asyncio.to_thread(
                ctrl._safe_dispatch_sync,
                act,
                "act-lsappinfo-type",
                "Search Page",
                tok,
                expected_window=expected_win,
            )
        return outcome, detail, posted_downs, recheck_count[0]

    # 1) Switch to 1Password after char 3 -> strictly 0 leaked chars (stops at 3).
    out_3, det_3, posted_3, rec_3 = await _run_case(
        switch_at=3, switch_app=(999, "1Password", "com.1password.1password")
    )
    assert out_3 is _DispatchOutcome.BLOCKED
    assert "protected" in det_3.lower()
    assert len(posted_3) == 3
    assert rec_3 == 3

    # 2) Switch to Keychain Access after char 17 -> strictly 0 leaked chars (stops at 17).
    out_17, det_17, posted_17, rec_17 = await _run_case(
        switch_at=17, switch_app=(998, "Keychain Access", "com.apple.keychainaccess")
    )
    assert out_17 is _DispatchOutcome.BLOCKED
    assert "protected" in det_17.lower()
    assert len(posted_17) == 17
    assert rec_17 == 17

    # 3) Mid-typing cancel after char 5 -> immediate O(1) abort before char 6.
    out_can, _det_can, posted_can, _rec_can = await _run_case(cancel_at=5)
    assert out_can is _DispatchOutcome.CANCELLED
    assert len(posted_can) == 5

    # 4) Clean 50-char typing under lsappinfo completes all 50 chars with 49 mid-loop rechecks.
    out_ok, _det_ok, posted_ok, rec_ok = await _run_case()
    assert out_ok is _DispatchOutcome.DISPATCHED
    assert "".join(posted_ok) == text_50
    assert rec_ok == 49
