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
