"""Unit tests for the Skydive-17 line-oriented DSL parser, validator, and DesktopAction codec."""

from __future__ import annotations

import pytest

from mysky.protocol import ActionKind, DesktopAction, NormCoord, ProtocolError
from mysky.skydive_dsl import (
    SKYDIVE_17_SYSTEM_PROMPT,
    SkydiveVerb,
    build_skydive_user_prompt,
    desktop_action_to_skydive_program,
    format_history_entry_skydive,
    parse_skydive_line,
    parse_skydive_program,
    parse_skydive_to_desktop_action,
)


def test_all_17_primitives_and_silent_parse_cleanly() -> None:
    assert len(SkydiveVerb) == 17

    samples = [
        ("move 420,310", SkydiveVerb.MOVE, "move 420,310"),
        ("move 420,310 2.5", SkydiveVerb.MOVE, "move 420,310 2.5"),
        ("move +15,-20", SkydiveVerb.MOVE, "move +15,-20"),
        ("click", SkydiveVerb.CLICK, "click"),
        ("click right", SkydiveVerb.CLICK, "click right"),
        ("click middle", SkydiveVerb.CLICK, "click middle"),
        ("drag", SkydiveVerb.DRAG, "drag"),
        ("drag right", SkydiveVerb.DRAG, "drag right"),
        ("scroll -5", SkydiveVerb.SCROLL, "scroll -5"),
        ("scroll -5,3", SkydiveVerb.SCROLL, "scroll -5,3"),
        ("angle -45.5", SkydiveVerb.ANGLE, "angle -45.5"),
        ("press enter", SkydiveVerb.PRESS, "press enter"),
        ("hold cmd", SkydiveVerb.HOLD, "hold cmd"),
        ("hold left", SkydiveVerb.HOLD, "hold left"),
        ("release", SkydiveVerb.RELEASE, "release"),
        ("text Hello, 世界! 123", SkydiveVerb.TEXT, "text Hello, 世界! 123"),
        ("hotkey spotlight", SkydiveVerb.HOTKEY, "hotkey spotlight"),
        ("sleep", SkydiveVerb.SLEEP, "sleep 500"),
        ("sleep 300", SkydiveVerb.SLEEP, "sleep 300"),
        ("wait 1.5", SkydiveVerb.WAIT, "wait 1.5"),
        (
            "confirm 3000 500,500 : Delete file",
            SkydiveVerb.CONFIRM,
            "confirm 3000 500,500 : Delete file",
        ),
        ("confirm cancel", SkydiveVerb.CONFIRM_CANCEL, "confirm cancel"),
        ("inspect", SkydiveVerb.INSPECT, "inspect"),
        ("stop", SkydiveVerb.STOP, "stop"),
        ("hangup", SkydiveVerb.HANGUP, "hangup"),
    ]
    for raw, expected_verb, expected_line in samples:
        cmd = parse_skydive_line(raw)
        assert cmd.verb is expected_verb
        assert cmd.to_line() == expected_line

    silent_prog = parse_skydive_program("<|silent|>")
    assert silent_prog.silent is True
    assert silent_prog.commands == ()
    assert silent_prog.to_text() == "<|silent|>"


def test_float_tolerance_and_strict_bounds_and_finite_validation() -> None:
    c_move = parse_skydive_line("move 498.0,731.0")
    assert (c_move.x, c_move.y, c_move.relative) == (498, 731, False)

    c_round = parse_skydive_line("move 498.6, 731.4 2.0")
    assert (c_round.x, c_round.y, c_round.speed) == (499, 731, 2.0)

    c_rel = parse_skydive_line("move +10.4,-5.6")
    assert (c_rel.x, c_rel.y, c_rel.relative) == (10, -6, True)

    c_scroll = parse_skydive_line("scroll -3.0")
    assert (c_scroll.dy, c_scroll.dx) == (-3, 0)

    c_scroll2 = parse_skydive_line("scroll -3.6, 1.4")
    assert (c_scroll2.dy, c_scroll2.dx) == (-4, 1)

    c_sleep = parse_skydive_line("sleep 500.0")
    assert c_sleep.duration_ms == 500

    c_confirm = parse_skydive_line("confirm 3000.0 498.0,731.0 : Erase disk")
    assert (c_confirm.duration_ms, c_confirm.x, c_confirm.y) == (3000, 498, 731)

    # Reject NaN, Inf, overflow, out-of-bounds, invalid speed, NUL, and malformed commands
    invalid_lines = [
        "move NaN,500",
        "move 500,inf",
        "move 1e999,500",
        "move 1001,500",
        "move 500,1000.5",
        "move -5,500",
        "move 500,-5",
        "move -1001,+0",
        "move 500,500 0.5",
        "move 500,500 NaN",
        "scroll NaN",
        "scroll inf",
        "scroll 101",
        "sleep NaN",
        "sleep -10",
        "sleep 50000",
        "wait NaN",
        "wait -1.0",
        "wait 1e308",
        "angle inf",
        "angle 361",
        "confirm 50 500,500 : too short",
        "confirm 3000 1001,500 : out of range",
        "confirm 3000 NaN,500 : nan",
        "hotkey unknown_shortcut",
        "release extra",
        "text \x00bad",
        '{"action":"click","x":500,"y":500}',
    ]
    for bad in invalid_lines:
        with pytest.raises(ProtocolError):
            parse_skydive_line(bad)


def test_unbalanced_hold_drag_and_state_errors_rejected() -> None:
    with pytest.raises(ProtocolError, match="Unbalanced hold/drag"):
        parse_skydive_program("hold cmd\npress c")

    with pytest.raises(ProtocolError, match="Unbalanced hold/drag"):
        parse_skydive_program("move 100,100\ndrag\nmove 200,200")

    with pytest.raises(ProtocolError, match="currently held"):
        parse_skydive_program("hold cmd\npress cmd\nrelease")

    with pytest.raises(ProtocolError, match="requires release"):
        parse_skydive_program("hold cmd\ntext hello\nrelease")

    with pytest.raises(
        ProtocolError, match="Skydive click requires a preceding move X,Y coordinate"
    ):
        parse_skydive_to_desktop_action("click")

    with pytest.raises(
        ProtocolError, match="Skydive click requires a preceding move X,Y coordinate"
    ):
        parse_skydive_to_desktop_action("click right")

    with pytest.raises(
        ProtocolError, match="Skydive click requires a preceding move X,Y coordinate"
    ):
        parse_skydive_to_desktop_action("move +10,-20\nclick")

    with pytest.raises(
        ProtocolError, match="Skydive drag requires a preceding move X,Y coordinate"
    ):
        parse_skydive_to_desktop_action("drag\nmove 300,300\nrelease")

    with pytest.raises(ProtocolError, match="destination move"):
        parse_skydive_to_desktop_action("move 100,100\ndrag\nrelease")


def test_parse_skydive_to_desktop_action_all_mappings() -> None:
    # Click / Double-click / Right-click / Middle-click / Pure move
    a_click = parse_skydive_to_desktop_action("move 498.0,731.0\nclick")
    assert a_click == DesktopAction(kind=ActionKind.CLICK, target=NormCoord(498, 731))

    a_dbl = parse_skydive_to_desktop_action("move 420,310\nclick\nclick")
    assert a_dbl == DesktopAction(kind=ActionKind.DOUBLE_CLICK, target=NormCoord(420, 310))

    a_rclick = parse_skydive_to_desktop_action("move 120,240\nclick right")
    assert a_rclick == DesktopAction(kind=ActionKind.RIGHT_CLICK, target=NormCoord(120, 240))

    a_move = parse_skydive_to_desktop_action("move 100,200\nmove +15,-20")
    assert a_move == DesktopAction(kind=ActionKind.MOVE, target=NormCoord(115, 180))

    # Drag
    a_drag = parse_skydive_to_desktop_action("move 100.0,200.0\ndrag\nmove 600.0,700.0\nrelease")
    assert a_drag == DesktopAction(
        kind=ActionKind.DRAG, target=NormCoord(100, 200), end_target=NormCoord(600, 700)
    )

    # Scroll with and without move + clamp_scroll
    a_scroll_plain = parse_skydive_to_desktop_action("scroll -3.0")
    assert a_scroll_plain == DesktopAction(kind=ActionKind.SCROLL, delta_y=-3, delta_x=0)

    a_scroll_clamped = parse_skydive_to_desktop_action("move 500,500\nscroll -50, 35")
    assert a_scroll_clamped == DesktopAction(
        kind=ActionKind.SCROLL, target=NormCoord(500, 500), delta_y=-20, delta_x=20
    )

    # Type text (append & replace)
    a_type = parse_skydive_to_desktop_action("text Hello MySky")
    assert a_type == DesktopAction(kind=ActionKind.TYPE_TEXT, text="Hello MySky", replace=False)

    a_replace = parse_skydive_to_desktop_action(
        "hold cmd\npress a\nrelease\npress backspace\ntext updated query"
    )
    assert a_replace == DesktopAction(kind=ActionKind.TYPE_TEXT, text="updated query", replace=True)

    a_replace_ctrl_del = parse_skydive_to_desktop_action(
        "hold ctrl\npress a\nrelease\npress delete\ntext line1\npress enter\ntext line2"
    )
    assert a_replace_ctrl_del == DesktopAction(
        kind=ActionKind.TYPE_TEXT, text="line1\nline2", replace=True
    )

    # Compound newline-then-type (`press enter` + `text ...`) executes atomic Enter first
    a_newline_then_text = parse_skydive_to_desktop_action("press enter\ntext 第二行测试内容")
    assert a_newline_then_text == DesktopAction(kind=ActionKind.HOTKEY, keys=("enter",))

    a_ret_sleep_text = parse_skydive_to_desktop_action("press return\nsleep 100\ntext line two")
    assert a_ret_sleep_text == DesktopAction(kind=ActionKind.HOTKEY, keys=("enter",))

    # Hotkey combos and single press
    a_combo = parse_skydive_to_desktop_action("hold cmd\nhold shift\npress s\nrelease")
    assert a_combo == DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "shift", "s"))

    a_press = parse_skydive_to_desktop_action("press return")
    assert a_press == DesktopAction(kind=ActionKind.HOTKEY, keys=("enter",))

    # Open app via spotlight sequence
    a_open = parse_skydive_to_desktop_action(
        "hotkey spotlight\nsleep 300\ntext Safari\npress enter"
    )
    assert a_open == DesktopAction(kind=ActionKind.OPEN_APP, text="Safari")

    # Single-line symbolic hotkeys (macOS vs Linux)
    a_spot_mac = parse_skydive_to_desktop_action("hotkey spotlight", platform_os="Darwin")
    assert a_spot_mac.kind is ActionKind.HOTKEY
    assert a_spot_mac.keys == ("cmd", "space")

    a_spot_linux = parse_skydive_to_desktop_action("hotkey spotlight", platform_os="Linux")
    assert a_spot_linux.kind is ActionKind.HOTKEY
    assert a_spot_linux.keys == ("super",)

    a_space_left = parse_skydive_to_desktop_action("hotkey space_left", platform_os="macOS")
    assert a_space_left.kind is ActionKind.HOTKEY
    assert a_space_left.keys == ("ctrl", "left")

    # Sleep / wait -> WAIT
    a_sleep = parse_skydive_to_desktop_action("sleep 500.0")
    assert a_sleep == DesktopAction(kind=ActionKind.WAIT, duration_ms=500)

    a_wait = parse_skydive_to_desktop_action("wait 1.5")
    assert a_wait == DesktopAction(kind=ActionKind.WAIT, duration_ms=1500)

    # Confirm + action -> destructive + label; standalone confirm -> ASK
    a_destr = parse_skydive_to_desktop_action(
        "move 700,800\nconfirm 3000 700,800 : Permanently delete files\nclick"
    )
    assert a_destr == DesktopAction(
        kind=ActionKind.CLICK,
        target=NormCoord(700, 800),
        risk="destructive",
        label="Permanently delete files",
    )

    a_ask = parse_skydive_to_desktop_action("confirm 5000 500,500 : Approve payment")
    assert a_ask == DesktopAction(
        kind=ActionKind.ASK, target=NormCoord(500, 500), reason="Approve payment"
    )

    # Stop / hangup -> DONE; silent / inspect / confirm cancel / angle -> NOOP
    assert parse_skydive_to_desktop_action("stop").kind is ActionKind.DONE
    assert parse_skydive_to_desktop_action("hangup").kind is ActionKind.DONE

    a_silent = parse_skydive_to_desktop_action("<|silent|>")
    assert a_silent == DesktopAction(kind=ActionKind.NOOP, reason="duplex_silent_gate")
    assert parse_skydive_to_desktop_action("inspect").kind is ActionKind.NOOP
    assert parse_skydive_to_desktop_action("confirm cancel").kind is ActionKind.NOOP
    assert parse_skydive_to_desktop_action("angle 30").kind is ActionKind.NOOP


def test_roundtrip_and_zero_json_prompts() -> None:
    actions = [
        DesktopAction(kind=ActionKind.CLICK, target=NormCoord(420, 310)),
        DesktopAction(kind=ActionKind.DOUBLE_CLICK, target=NormCoord(200, 300)),
        DesktopAction(kind=ActionKind.RIGHT_CLICK, target=NormCoord(800, 150)),
        DesktopAction(kind=ActionKind.DRAG, target=NormCoord(10, 20), end_target=NormCoord(90, 80)),
        DesktopAction(kind=ActionKind.SCROLL, target=NormCoord(500, 500), delta_y=-4, delta_x=1),
        DesktopAction(kind=ActionKind.TYPE_TEXT, text="MySky search", replace=True),
        DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "l")),
        DesktopAction(kind=ActionKind.OPEN_APP, text="Safari"),
        DesktopAction(kind=ActionKind.WAIT, duration_ms=400),
        DesktopAction(kind=ActionKind.DONE, reason="done"),
        DesktopAction(kind=ActionKind.NOOP, reason="duplex_silent_gate"),
    ]
    for action in actions:
        dsl = desktop_action_to_skydive_program(action, platform_os="Darwin").to_text()
        parsed = parse_skydive_to_desktop_action(dsl, platform_os="Darwin")
        assert parsed.kind is action.kind
        assert parsed.target == action.target
        assert parsed.end_target == action.end_target
        assert parsed.text == action.text
        assert parsed.keys == action.keys
        assert parsed.replace == action.replace

    # System prompt contains concise examples, zero JSON braces, and only lossless mouse buttons
    assert "move 420,310\nclick" in SKYDIVE_17_SYSTEM_PROMPT
    assert "hotkey spotlight\nsleep 300\ntext Safari\npress enter" in SKYDIVE_17_SYSTEM_PROMPT
    assert "\nstop" in SKYDIVE_17_SYSTEM_PROMPT
    assert "{" not in SKYDIVE_17_SYSTEM_PROMPT and "}" not in SKYDIVE_17_SYSTEM_PROMPT
    assert "middle" not in SKYDIVE_17_SYSTEM_PROMPT
    assert "drag [" not in SKYDIVE_17_SYSTEM_PROMPT

    # History & user prompt contain zero JSON
    hist_entry = {
        "action": {"kind": "click", "x": 420, "y": 310},
        "ok": True,
        "detail": "ok",
    }
    hist_line = format_history_entry_skydive(hist_entry, platform_os="Darwin")
    assert hist_line == "move 420,310; click [ok]"
    assert "{" not in hist_line and "}" not in hist_line

    prompt = build_skydive_user_prompt(
        goal="Open Safari and search",
        step=2,
        window_title="Finder",
        platform_os="Darwin",
        history=(hist_entry,),
        has_progress=True,
    )
    assert "Goal: Open Safari and search" in prompt
    assert "move 420,310; click [ok]" in prompt
    assert "{" not in prompt and "}" not in prompt


def test_strict_mouse_button_fidelity_multiclick_and_full_sequence_validation() -> None:
    # Unsupported mouse buttons MUST fail closed (never degrade to left click/drag)
    with pytest.raises(ProtocolError, match="Unsupported mouse click button 'middle'"):
        parse_skydive_to_desktop_action("move 120,240\nclick middle")

    with pytest.raises(ProtocolError, match="Unsupported drag button 'right'"):
        parse_skydive_to_desktop_action("move 100,100\ndrag right\nmove 200,200\nrelease")

    with pytest.raises(ProtocolError, match="Unsupported drag button 'middle'"):
        parse_skydive_to_desktop_action("move 100,100\ndrag middle\nmove 200,200\nrelease")

    # Strict multi-click validation: distinct coords, mixed buttons, excursion, or >=3 clicks rejected
    with pytest.raises(ProtocolError, match="distinct coordinates"):
        parse_skydive_to_desktop_action("move 700,500\nclick\nmove 800,500\nclick")

    with pytest.raises(ProtocolError, match="left-button double_click"):
        parse_skydive_to_desktop_action("move 700,500\nclick right\nmove 800,500\nclick")

    with pytest.raises(ProtocolError, match="left-button double_click"):
        parse_skydive_to_desktop_action("move 700,500\nclick right\nclick right")

    with pytest.raises(ProtocolError, match="move to another coordinate"):
        parse_skydive_to_desktop_action("move 500,500\nclick\nmove 600,600\nmove 500,500\nclick")

    with pytest.raises(ProtocolError, match="Unsupported multi-click count"):
        parse_skydive_to_desktop_action("move 500,500\nclick\nclick\nclick")

    with pytest.raises(ProtocolError, match="Unexpected trailing command"):
        parse_skydive_to_desktop_action("move 500,500\nclick\nmove 600,600")

    # Full-sequence tail & ordering validation on drag, press-enter+text, and spotlight open_app
    with pytest.raises(ProtocolError):
        parse_skydive_to_desktop_action("move 100,100\ndrag\nmove 200,200\nrelease\nclick")

    with pytest.raises(ProtocolError):
        parse_skydive_to_desktop_action("move 100,100\ndrag\nmove 200,200\nrelease\ntext bad")

    with pytest.raises(ProtocolError):
        parse_skydive_to_desktop_action("move 100,100\ndrag\nmove 200,200\nrelease\nconfirm cancel")

    with pytest.raises(ProtocolError, match="Unexpected trailing command"):
        parse_skydive_to_desktop_action("move 100,100\ndrag\nmove 200,200\nrelease\nmove 300,300")

    with pytest.raises(ProtocolError):
        parse_skydive_to_desktop_action("press enter\ntext hello\nstop")

    with pytest.raises(ProtocolError):
        parse_skydive_to_desktop_action("press enter\ntext hello\nmove 100,100\nclick")

    with pytest.raises(ProtocolError, match="must precede text"):
        parse_skydive_to_desktop_action("text Safari\nhotkey spotlight")

    with pytest.raises(ProtocolError):
        parse_skydive_to_desktop_action("hotkey spotlight\ntext Safari\npress enter\ntext extra")

    # Overflow wait timestamp rejected
    with pytest.raises(ProtocolError, match="valid finite range"):
        parse_skydive_to_desktop_action("wait 1e308")
