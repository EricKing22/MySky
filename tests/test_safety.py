"""Unit tests for `mysky.safety` guardrails: protected windows, Guide mode, loop & takeover."""

from __future__ import annotations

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
    #    in supervised mode, even if legacy require_confirm_for_destructive=False is supplied.
    no_cb_guard = SafetyGuard(
        SafetySettings(mode="supervised", require_confirm_for_destructive=False)
    )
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
