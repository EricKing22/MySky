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
