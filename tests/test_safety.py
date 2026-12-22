"""Unit tests for `mysky.safety` guardrails: protected windows, Guide mode, loop & takeover."""

from __future__ import annotations

import pytest

from mysky.config import SafetySettings
from mysky.protocol import ActionKind, DesktopAction, NormCoord
from mysky.safety import SafetyGuard


def test_protected_window_blocks_action() -> None:
    guard = SafetyGuard(SafetySettings(mode="autonomous"))
    verdict = guard.check_action(
        DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
        window_title="1Password - Personal Vault",
        frame_digest="abc",
    )
    assert not verdict.allowed
    assert verdict.blocked


def test_guide_mode_permits_only_read_only_actions() -> None:
    guard = SafetyGuard(SafetySettings(mode="guide"))
    click_v = guard.check_action(
        DesktopAction(kind=ActionKind.CLICK, target=NormCoord(100, 100)),
        window_title="Browser",
        frame_digest="f1",
    )
    assert not click_v.allowed and click_v.blocked

    ann_v = guard.check_action(
        DesktopAction(kind=ActionKind.ANNOTATE, target=NormCoord(100, 100), label="Here"),
        window_title="Browser",
        frame_digest="f1",
    )
    assert ann_v.allowed


def test_loop_guard_blocks_repeated_identical_clicks_on_static_screen() -> None:
    guard = SafetyGuard(SafetySettings(mode="autonomous", loop_repeat_limit=3))
    act = DesktopAction(kind=ActionKind.CLICK, target=NormCoord(300, 400))
    assert guard.check_action(act, window_title="App", frame_digest="same").allowed
    assert guard.check_action(act, window_title="App", frame_digest="same").allowed
    third = guard.check_action(act, window_title="App", frame_digest="same")
    assert not third.allowed and third.blocked

    # Screen digest changes -> counter resets.
    assert guard.check_action(act, window_title="App", frame_digest="new-frame").allowed


def test_human_takeover_and_destructive_confirmation() -> None:
    guard = SafetyGuard(SafetySettings(mode="supervised", takeover_mouse_threshold_px=30))
    guard.record_dispatched_pointer((100, 100))
    v = guard.check_action(
        DesktopAction(kind=ActionKind.CLICK, target=NormCoord(200, 200)),
        window_title="Browser",
        frame_digest="f2",
        current_pointer_px=(180, 100),
    )
    assert not v.allowed and v.blocked

    guard.reset_task_state()
    risky = DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "q"))
    denied = guard.check_action(risky, window_title="Browser", frame_digest="f3")
    assert not denied.allowed and denied.requires_confirmation

    approved_guard = SafetyGuard(
        SafetySettings(mode="supervised"), confirm_callback=lambda a, r: True
    )
    assert approved_guard.check_action(risky, window_title="Browser", frame_digest="f3").allowed


def test_model_flagged_destructive_risk_and_os_tab_close_hotkeys() -> None:
    # 1) Model-flagged risk='destructive' gates ANY mutating action (including modal '确定' or
    #    unlabeled red trash-can icons) in supervised mode, while harmless safe clicks proceed.
    seen_confirm: list[tuple[ActionKind, str]] = []

    def _deny(action: DesktopAction, reason: str) -> bool:
        seen_confirm.append((action.kind, reason))
        return False

    guard = SafetyGuard(SafetySettings(mode="supervised"), confirm_callback=_deny)

    safe_confirm_click = DesktopAction(
        kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM"
    )
    assert guard.check_action(safe_confirm_click, window_title="App", frame_digest="f0").allowed
    assert seen_confirm == []

    for idx, risky_action in enumerate(
        [
            DesktopAction(
                kind=ActionKind.CLICK,
                target=NormCoord(500, 620),
                label="确定",
                risk="destructive",
            ),
            DesktopAction(
                kind=ActionKind.CLICK,
                target=NormCoord(820, 140),
                label="",
                risk="destructive",
            ),
            DesktopAction(
                kind=ActionKind.DOUBLE_CLICK,
                target=NormCoord(300, 400),
                label="删除全部记录",
                risk="destructive",
            ),
            DesktopAction(
                kind=ActionKind.DRAG,
                target=NormCoord(100, 100),
                end_target=NormCoord(900, 900),
                risk="destructive",
            ),
        ]
    ):
        verdict = guard.check_action(risky_action, window_title="App", frame_digest=f"fd-{idx}")
        assert not verdict.allowed
        assert verdict.requires_confirmation
        assert "model-flagged destructive" in verdict.reason
    assert len(seen_confirm) == 4

    # Read-only annotations never require destructive confirmation even if marked destructive.
    ro = DesktopAction(
        kind=ActionKind.ANNOTATE, target=NormCoord(100, 100), label="Trash", risk="destructive"
    )
    assert guard.check_action(ro, window_title="App", frame_digest="f-ro").allowed

    # Autonomous mode bypasses confirmation; supervised with approval executes.
    auto_guard = SafetyGuard(SafetySettings(mode="autonomous"))
    modal_delete = DesktopAction(
        kind=ActionKind.CLICK, target=NormCoord(500, 620), label="确定", risk="destructive"
    )
    assert auto_guard.check_action(modal_delete, window_title="App", frame_digest="fa").allowed
    ok_guard = SafetyGuard(SafetySettings(mode="supervised"), confirm_callback=lambda a, r: True)
    assert ok_guard.check_action(modal_delete, window_title="App", frame_digest="fb").allowed

    # 2) Deterministic OS shortcuts (macOS + Linux/Windows parity) always require confirmation
    #    in supervised mode.
    no_cb_guard = SafetyGuard(SafetySettings(mode="supervised"))
    assert not no_cb_guard.check_action(
        modal_delete, window_title="App", frame_digest="f-sup-force"
    ).allowed
    for keys in (
        ("cmd", "w"),
        ("ctrl", "w"),
        ("ctrl", "q"),
        ("ctrl", "shift", "w"),
        ("cmd", "shift", "backspace"),
        ("shift", "delete"),
    ):
        v = no_cb_guard.check_action(
            DesktopAction(kind=ActionKind.HOTKEY, keys=keys),
            window_title="Browser",
            frame_digest=f"hk-{keys}",
        )
        assert not v.allowed
        assert v.requires_confirmation
        assert "risky hotkey" in v.reason


def test_loop_guard_blocks_repeated_type_text_and_static_scroll() -> None:
    """Issue #15: block consecutive identical type_text (even as frame changes) & static scrolls."""
    from mysky.providers.openai_compat import SYSTEM_PROMPT

    guard = SafetyGuard(SafetySettings(mode="autonomous", loop_repeat_limit=3))

    # 1) Identical consecutive type_text blocks on the 2nd attempt even when frame_digest changes.
    t_act = DesktopAction(kind=ActionKind.TYPE_TEXT, text="今天下午三点开会", replace=False)
    assert guard.check_action(t_act, window_title="TextEdit", frame_digest="f1").allowed
    second = guard.check_action(t_act, window_title="TextEdit", frame_digest="f2")
    assert not second.allowed and second.blocked
    assert "repeated type_text" in second.reason
    assert "今天下午三点开会" not in second.reason  # never echo user text into loop reason

    # An intervening click/hotkey resets the consecutive type_text guard cleanly.
    assert guard.check_action(
        DesktopAction(kind=ActionKind.HOTKEY, keys=("enter",)),
        window_title="TextEdit",
        frame_digest="f3",
    ).allowed
    assert guard.check_action(t_act, window_title="TextEdit", frame_digest="f4").allowed

    # Replace=True loops are also blocked even when caret blink changes frame_digest.
    rep_act = DesktopAction(kind=ActionKind.TYPE_TEXT, text="明天上午十点开会", replace=True)
    assert guard.check_action(rep_act, window_title="TextEdit", frame_digest="r1").allowed
    rep_second = guard.check_action(rep_act, window_title="TextEdit", frame_digest="r2")
    assert not rep_second.allowed and rep_second.blocked

    # 2) Repeated scroll on an unchanged screen blocks at loop_repeat_limit, while real page
    #    scrolling (changing frame_digest) continues unobstructed.
    scroll_down = DesktopAction(kind=ActionKind.SCROLL, delta_y=-3)
    for idx in range(5):
        assert guard.check_action(
            scroll_down, window_title="Browser", frame_digest=f"page-{idx}"
        ).allowed
    assert guard.check_action(scroll_down, window_title="Browser", frame_digest="bottom").allowed
    assert guard.check_action(scroll_down, window_title="Browser", frame_digest="bottom").allowed
    stuck = guard.check_action(scroll_down, window_title="Browser", frame_digest="bottom")
    assert not stuck.allowed and stuck.blocked
    assert "repeated scroll" in stuck.reason

    # 3) SYSTEM_PROMPT explicitly shows both scroll directions, open_app guidance, and done reminder.
    assert '"delta_y":-3' in SYSTEM_PROMPT and '"delta_y":3' in SYSTEM_PROMPT
    assert "Recent actions & receipts" in SYSTEM_PROMPT
    assert "Google Chrome" in SYSTEM_PROMPT


def test_failed_type_text_rollback_allows_retry_without_weakening_repeat_guard() -> None:
    """Issue #8: failed type_text dispatch rolls back loop state so a retry is not falsely blocked."""
    guard = SafetyGuard(SafetySettings(mode="autonomous", loop_repeat_limit=3))
    t_act = DesktopAction(kind=ActionKind.TYPE_TEXT, text="retry payload", replace=False)

    # First attempt fails -> rollback restores loop state -> immediate retry is allowed.
    snap1 = guard.snapshot_loop_state()
    assert guard.check_action(t_act, window_title="Notes", frame_digest="f1").allowed
    guard.rollback_failed_dispatch(t_act, snap1)

    # Retry succeeds (no rollback) -> the next identical type_text is still blocked on attempt 2.
    assert guard.check_action(t_act, window_title="Notes", frame_digest="f2").allowed
    repeat = guard.check_action(t_act, window_title="Notes", frame_digest="f3")
    assert not repeat.allowed and repeat.blocked
    assert "repeated type_text" in repeat.reason

    # Click/scroll on an unchanged screen still trip loop_repeat_limit even if dispatch fails.
    guard.reset_task_state()
    click_act = DesktopAction(kind=ActionKind.CLICK, target=NormCoord(200, 200))
    for _ in range(2):
        snap_c = guard.snapshot_loop_state()
        assert guard.check_action(click_act, window_title="App", frame_digest="same").allowed
        guard.rollback_failed_dispatch(click_act, snap_c)
    stuck_click = guard.check_action(click_act, window_title="App", frame_digest="same")
    assert not stuck_click.allowed and stuck_click.blocked
    assert "repeated click" in stuck_click.reason


def test_loop_guard_blocks_oscillating_scroll_digests_without_false_positive_on_real_scroll() -> (
    None
):
    """R3-P2-1: catch A/B and period-3/4 ping-pong scrolls while allowing continuous real scrolls."""
    scroll_up = DesktopAction(kind=ActionKind.SCROLL, delta_y=4)
    scroll_down = DesktopAction(kind=ActionKind.SCROLL, delta_y=-4)

    # 1) A <-> B ping-pong with screen_changed=None trips loop_guard at step 4 (limit=3).
    guard = SafetyGuard(SafetySettings(mode="autonomous", loop_repeat_limit=3))
    assert guard.check_action(scroll_up, window_title="Browser", frame_digest="A").allowed
    assert guard.check_action(scroll_up, window_title="Browser", frame_digest="B").allowed
    assert guard.check_action(scroll_up, window_title="Browser", frame_digest="A").allowed
    blocked_ab = guard.check_action(scroll_up, window_title="Browser", frame_digest="B")
    assert not blocked_ab.allowed and blocked_ab.blocked
    assert "repeated scroll" in blocked_ab.reason

    # 2) Same A <-> B ping-pong when controller computes adjacent screen_changed=True (A != B).
    guard.reset_loop_state()
    assert guard.check_action(
        scroll_up, window_title="Browser", frame_digest="A", screen_changed=None
    ).allowed
    assert guard.check_action(
        scroll_up, window_title="Browser", frame_digest="B", screen_changed=True
    ).allowed
    assert guard.check_action(
        scroll_up, window_title="Browser", frame_digest="A", screen_changed=True
    ).allowed
    blocked_ab_ctrl = guard.check_action(
        scroll_up, window_title="Browser", frame_digest="B", screen_changed=True
    )
    assert not blocked_ab_ctrl.allowed and blocked_ab_ctrl.blocked
    assert "repeated scroll" in blocked_ab_ctrl.reason

    # 3) Period-4 oscillation (A -> B -> C -> D -> A -> B) also triggers loop_guard cleanly.
    guard.reset_loop_state()
    for d in ("A", "B", "C", "D", "A"):
        assert guard.check_action(scroll_up, window_title="Browser", frame_digest=d).allowed
    blocked_p4 = guard.check_action(scroll_up, window_title="Browser", frame_digest="B")
    assert not blocked_p4.allowed and blocked_p4.blocked

    # 4) Continuous real scrolling (every frame has a distinct digest) never false-triggers.
    guard.reset_loop_state()
    for idx in range(15):
        assert guard.check_action(
            scroll_down,
            window_title="Browser",
            frame_digest=f"scroll-pos-{idx}",
            screen_changed=(None if idx == 0 else True),
        ).allowed

    # 5) Direction change, non-scroll action, and snapshot/restore isolate the digest window.
    guard.reset_loop_state()
    assert guard.check_action(scroll_up, window_title="Browser", frame_digest="A").allowed
    assert guard.check_action(scroll_up, window_title="Browser", frame_digest="B").allowed
    snap = guard.snapshot_loop_state()
    assert guard.check_action(scroll_up, window_title="Browser", frame_digest="A").allowed
    # Restoring snapshot rolls back both count and recent digest window cleanly.
    guard.restore_loop_state(snap)
    assert guard.check_action(scroll_up, window_title="Browser", frame_digest="A").allowed
    # Switching direction clears the window -> returning to "A" is allowed fresh.
    assert guard.check_action(scroll_down, window_title="Browser", frame_digest="A").allowed
    # Switching to non-scroll action clears the window cleanly.
    assert guard.check_action(
        DesktopAction(kind=ActionKind.HOTKEY, keys=("tab",)),
        window_title="Browser",
        frame_digest="A",
    ).allowed
    assert guard.check_action(scroll_up, window_title="Browser", frame_digest="A").allowed
    assert guard.check_action(scroll_up, window_title="Browser", frame_digest="B").allowed


def test_protected_titles_chinese_and_bundle_id_blocklist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R4-P1-1: Chinese protected titles + language-independent macOS bundle_id blocklist."""
    from typing import Any

    from PIL import Image

    from mysky import ui_server
    from mysky.client.controller import MySkyController
    from mysky.runtime.base import DesktopRuntime, WindowInfo

    # 1) Single source of truth between SafetySettings and ui_server.
    defaults = SafetySettings()
    assert defaults.protected_titles == ui_server._DEFAULT_PROTECTED_TITLES
    for expected_title in (
        "1password",
        "bitwarden",
        "keychain",
        "password",
        "system settings",
        "system preferences",
        "系统设置",
        "系统偏好设置",
        "钥匙串",
        "密码",
    ):
        assert expected_title in defaults.protected_titles

    # 2) MYSKY_PROTECTED_BUNDLE_IDS env override + whitespace-only fallback.
    monkeypatch.setenv("MYSKY_PROTECTED_BUNDLE_IDS", " , , ")
    assert SafetySettings.from_env().protected_bundle_ids == SafetySettings.protected_bundle_ids
    monkeypatch.setenv("MYSKY_PROTECTED_BUNDLE_IDS", "Com.Example.Vault, com.custom.secret.")
    custom_cfg = SafetySettings.from_env()
    assert custom_cfg.protected_bundle_ids == ("com.example.vault", "com.custom.secret.")
    monkeypatch.delenv("MYSKY_PROTECTED_BUNDLE_IDS", raising=False)

    # 3) SafetyGuard title & bundle_id matching (including dot-boundary precision).
    guard = SafetyGuard(SafetySettings(mode="autonomous"))
    for title in ("系统设置", "系统偏好设置", "钥匙串访问", "密码", "System Preferences"):
        assert guard.is_protected_window(title) is True
    for title in ("Google Chrome", "微信", "备忘录", ""):
        assert guard.is_protected_window(title) is False

    for bid in (
        "com.apple.systempreferences",
        "com.apple.systempreferences.Extension",
        "COM.APPLE.SYSTEMPREFERENCES",
        "com.apple.Passwords",
        "com.apple.passwords.helper",
        "com.apple.keychainaccess",
        "com.1password.1password",
        "com.1password.browser-helper",
        "com.agilebits.onepassword",
        "com.agilebits.onepassword.helper",
        "com.agilebits.onepassword7",
        "com.agilebits.onepassword7.helper",
        "com.bitwarden.desktop",
    ):
        assert guard.is_protected_bundle_id(bid) is True, bid
    for bid in (
        "",
        "   ",
        "com.google.Chrome",
        "com.apple.finder",
        "com.apple.systempreferences2",
        "com.1password",
        "com.bitwarden",
    ):
        assert guard.is_protected_bundle_id(bid) is False, bid

    # 4) Controller _window_is_protected, _frame_window_violation, and capture_frame propagation.
    for fg in (
        WindowInfo(title="", app_name="系统设置", owner_name="系统设置", window_id="cgwin:1:1"),
        WindowInfo(title="钥匙串访问", app_name="Keychain", window_id="cgwin:1:2"),
        WindowInfo(title="", app_name="密码", window_id="cgwin:1:3"),
        WindowInfo(
            title="",
            app_name="Systemeinstellungen",
            owner_name="Systemeinstellungen",
            window_id="cgwin:1:4",
            bundle_id="com.apple.systempreferences",
        ),
        WindowInfo(
            title="",
            app_name="Mots de passe",
            owner_name="Mots de passe",
            window_id="cgwin:1:5",
            bundle_id="com.apple.Passwords",
        ),
        WindowInfo(
            title="",
            app_name="VaultApp",
            owner_name="VaultApp",
            window_id="cgwin:1:6",
            bundle_id="com.1password.1password",
        ),
    ):
        assert MySkyController._window_is_protected(guard, fg) is not None, fg

    safe_win = WindowInfo(
        title="New Tab",
        app_name="Google Chrome",
        owner_name="Google Chrome",
        window_id="cgwin:300:1",
        bundle_id="com.google.Chrome",
    )
    assert MySkyController._window_is_protected(guard, safe_win) is None

    class _SeqRuntime(DesktopRuntime):
        def __init__(self, seq: list[WindowInfo]) -> None:
            self._seq = list(seq)

        def screen_size(self) -> tuple[int, int]:
            return (64, 48)

        def capture_image(self) -> Image.Image:
            return Image.new("RGB", (64, 48), (120, 140, 160))

        def foreground_window(self) -> WindowInfo:
            return self._seq.pop(0) if len(self._seq) > 1 else self._seq[0]

        def pointer_position(self) -> tuple[int, int] | None:
            return (10, 10)

        def dispatch(self, action: DesktopAction, action_id: str) -> Any:
            raise AssertionError("not used")

    # 4a) Protected pre-capture bundle_id or post-capture bundle_id blocks frame.
    prot_sys_de = WindowInfo(
        title="",
        app_name="Systemeinstellungen",
        owner_name="Systemeinstellungen",
        window_id="cgwin:800:1",
        bundle_id="com.apple.systempreferences",
    )
    prot_pw_fr = WindowInfo(
        title="",
        app_name="Mots de passe",
        owner_name="Mots de passe",
        window_id="cgwin:801:1",
        bundle_id="com.apple.Passwords",
    )
    prot_zh = WindowInfo(
        title="",
        app_name="系统设置",
        owner_name="系统设置",
        window_id="cgwin:802:1",
        bundle_id="",
    )
    for pre_w, post_w in (
        (prot_sys_de, safe_win),
        (safe_win, prot_pw_fr),
        (prot_zh, prot_zh),
    ):
        rt = _SeqRuntime([pre_w, post_w])
        frame = rt.capture_frame(1)
        assert frame.pre_window_bundle_id == pre_w.bundle_id
        assert frame.window_bundle_id == post_w.bundle_id
        assert (
            MySkyController._frame_window_violation(guard, frame)
            == MySkyController._PROTECTED_FOREGROUND
        )

        rt2 = _SeqRuntime([pre_w, post_w])
        frame2 = rt2.capture_if_changed(2, last_digest="", force=True)
        assert frame2 is not None
        assert frame2.pre_window_bundle_id == pre_w.bundle_id
        assert frame2.window_bundle_id == post_w.bundle_id
        assert (
            MySkyController._frame_window_violation(guard, frame2)
            == MySkyController._PROTECTED_FOREGROUND
        )

    # 4b) Non-protected window captures cleanly with bundle_id populated.
    ok_frame = _SeqRuntime([safe_win, safe_win]).capture_frame(3)
    assert ok_frame.pre_window_bundle_id == "com.google.Chrome"
    assert ok_frame.window_bundle_id == "com.google.Chrome"
    assert MySkyController._frame_window_violation(guard, ok_frame) is None


def test_issue23_loop_guard_blocks_repeated_hotkey_on_unchanged_screen_only() -> None:
    """Issue #23: block repeated identical hotkeys on static screen; allow when screen changes."""
    guard = SafetyGuard(SafetySettings(mode="autonomous", loop_repeat_limit=3))

    # 1) Repeating `esc` on an unchanged screen trips loop_repeat_limit on the 3rd attempt.
    esc = DesktopAction(kind=ActionKind.HOTKEY, keys=("esc",))
    assert guard.check_action(esc, window_title="Browser", frame_digest="static-1").allowed
    assert guard.check_action(esc, window_title="Browser", frame_digest="static-1").allowed
    blocked = guard.check_action(esc, window_title="Browser", frame_digest="static-1")
    assert not blocked.allowed and blocked.blocked
    assert blocked.reason == "Loop guard triggered: repeated hotkey esc on unchanged screen"

    # 2) Alias drift (`escape` vs `esc` vs `ESC`) shares canonical loop signature and still trips.
    guard.reset_loop_state()
    assert guard.check_action(
        DesktopAction(kind=ActionKind.HOTKEY, keys=("escape",)),
        window_title="Browser",
        frame_digest="static-2",
    ).allowed
    assert guard.check_action(
        DesktopAction(kind=ActionKind.HOTKEY, keys=("ESC",)),
        window_title="Browser",
        frame_digest="static-2",
    ).allowed
    alias_blocked = guard.check_action(esc, window_title="Browser", frame_digest="static-2")
    assert not alias_blocked.allowed and alias_blocked.blocked
    assert "repeated hotkey esc" in alias_blocked.reason

    # 3) Multi-key combos with permuted modifier order share canonical loop signature.
    guard.reset_loop_state()
    assert guard.check_action(
        DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "shift", "t")),
        window_title="Browser",
        frame_digest="static-3",
    ).allowed
    assert guard.check_action(
        DesktopAction(kind=ActionKind.HOTKEY, keys=("shift", "command", "t")),
        window_title="Browser",
        frame_digest="static-3",
    ).allowed
    combo_blocked = guard.check_action(
        DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "shift", "t")),
        window_title="Browser",
        frame_digest="static-3",
    )
    assert not combo_blocked.allowed and combo_blocked.blocked
    assert combo_blocked.reason == (
        "Loop guard triggered: repeated hotkey cmd+shift+t on unchanged screen"
    )

    # 4) Legitimate repeated hotkeys where screen digest changes every step stay ALLOWED.
    guard.reset_loop_state()
    down = DesktopAction(kind=ActionKind.HOTKEY, keys=("down",))
    for idx in range(6):
        assert guard.check_action(down, window_title="Editor", frame_digest=f"line-{idx}").allowed

    # 5) Different hotkeys on the same unchanged screen reset the counter cleanly.
    guard.reset_loop_state()
    assert guard.check_action(esc, window_title="Editor", frame_digest="same").allowed
    assert guard.check_action(esc, window_title="Editor", frame_digest="same").allowed
    assert guard.check_action(
        DesktopAction(kind=ActionKind.HOTKEY, keys=("tab",)),
        window_title="Editor",
        frame_digest="same",
    ).allowed
    assert guard.check_action(esc, window_title="Editor", frame_digest="same").allowed

    # 6) Failed hotkey dispatch does NOT roll back loop state; snapshot/restore DOES;
    #    invalid hotkey fails fast without perturbing existing hotkey loop count.
    guard.reset_loop_state()
    snap = guard.snapshot_loop_state()
    assert guard.check_action(esc, window_title="Editor", frame_digest="fail-1").allowed
    guard.rollback_failed_dispatch(esc, snap)
    bad = guard.check_action(
        DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "shift")),
        window_title="Editor",
        frame_digest="fail-1",
    )
    assert not bad.allowed and bad.blocked
    assert "Invalid hotkey specification" in bad.reason
    assert guard.check_action(esc, window_title="Editor", frame_digest="fail-1").allowed
    snap_before_3rd = guard.snapshot_loop_state()
    third_blocked = guard.check_action(esc, window_title="Editor", frame_digest="fail-1")
    assert not third_blocked.allowed and third_blocked.blocked
    guard.restore_loop_state(snap_before_3rd)
    assert guard.check_action(esc, window_title="Editor", frame_digest="changed").allowed
