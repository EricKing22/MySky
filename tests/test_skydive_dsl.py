"""Unit tests for the Skydive-17 line-oriented DSL parser, validator, and DesktopAction codec."""

from __future__ import annotations

from typing import Any

import pytest

from mysky.protocol import ActionKind, DesktopAction, NormCoord, ProtocolError
from mysky.skydive_dsl import (
    SKYDIVE_17_SYSTEM_PROMPT,
    SkydiveProgram,
    SkydiveVerb,
    build_skydive_user_prompt,
    desktop_action_to_skydive_program,
    format_history_entry_skydive,
    parse_skydive_line,
    parse_skydive_program,
    parse_skydive_to_desktop_action,
    skydive_program_to_desktop_action,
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
        DesktopAction(kind=ActionKind.SCROLL, target=NormCoord(500, 500), delta_y=5, delta_x=-2),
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
        assert parsed.delta_x == action.delta_x
        assert parsed.delta_y == action.delta_y
        assert parsed.text == action.text
        assert parsed.keys == action.keys
        assert parsed.replace == action.replace

    # System prompt contains explicit scroll sign guidance, concise examples, zero JSON braces,
    # and only lossless mouse buttons
    assert (
        "Scroll sign (CRITICAL — wheel delta, NOT CSS scrollY): "
        "POSITIVE DY (`scroll 5` or `scroll +5`) scrolls UP toward the TOP of the page; "
        "NEGATIVE DY (`scroll -5`) scrolls DOWN toward the BOTTOM of the page.\n"
    ) in SKYDIVE_17_SYSTEM_PROMPT
    assert "move 420,310\nclick" in SKYDIVE_17_SYSTEM_PROMPT
    assert "hotkey spotlight\nsleep 300\ntext Calculator\npress enter" in SKYDIVE_17_SYSTEM_PROMPT
    assert "hold cmd\npress t\nrelease" in SKYDIVE_17_SYSTEM_PROMPT
    assert "\nscroll 5\n" in SKYDIVE_17_SYSTEM_PROMPT
    assert "\nscroll -5\n" in SKYDIVE_17_SYSTEM_PROMPT
    assert "\nstop" in SKYDIVE_17_SYSTEM_PROMPT
    assert "{" not in SKYDIVE_17_SYSTEM_PROMPT and "}" not in SKYDIVE_17_SYSTEM_PROMPT
    assert "middle" not in SKYDIVE_17_SYSTEM_PROMPT
    assert "drag [" not in SKYDIVE_17_SYSTEM_PROMPT

    examples_section = SKYDIVE_17_SYSTEM_PROMPT.split("Examples:\n", maxsplit=1)[1]
    example_blocks = [blk.strip() for blk in examples_section.split("\n---\n") if blk.strip()]
    assert "scroll 5" in example_blocks
    assert "scroll -5" in example_blocks
    for block in example_blocks:
        parsed_example = parse_skydive_to_desktop_action(block, platform_os="Darwin")
        assert isinstance(parsed_example, DesktopAction)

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


def test_scroll_sign_parsing_and_desktop_action_roundtrip() -> None:
    cases = [
        ("scroll +5", 5, 0, "scroll 5"),
        ("scroll 5", 5, 0, "scroll 5"),
        ("scroll -5", -5, 0, "scroll -5"),
        ("scroll +5,-2", 5, -2, "scroll 5,-2"),
        ("scroll +5, +2", 5, 2, "scroll 5,2"),
        ("scroll+5", 5, 0, "scroll 5"),
        ("scroll+5,-2", 5, -2, "scroll 5,-2"),
        ("scroll +5.0", 5, 0, "scroll 5"),
    ]
    for raw, expected_dy, expected_dx, canonical_line in cases:
        cmd = parse_skydive_line(raw)
        assert cmd.verb is SkydiveVerb.SCROLL
        assert (cmd.dy, cmd.dx) == (expected_dy, expected_dx)
        assert cmd.to_line() == canonical_line

        action = parse_skydive_to_desktop_action(raw)
        assert action == DesktopAction(
            kind=ActionKind.SCROLL,
            delta_y=expected_dy,
            delta_x=expected_dx,
        )
        roundtrip_dsl = desktop_action_to_skydive_program(action).to_text()
        assert roundtrip_dsl == canonical_line
        assert parse_skydive_to_desktop_action(roundtrip_dsl) == action

    # Positive scroll clamping preserves upward sign (> 0); negative preserves downward (< 0)
    up_clamped = parse_skydive_to_desktop_action("move 500,500\nscroll +50")
    assert up_clamped == DesktopAction(
        kind=ActionKind.SCROLL, target=NormCoord(500, 500), delta_y=20, delta_x=0
    )
    up_dsl = desktop_action_to_skydive_program(up_clamped).to_text()
    assert up_dsl == "move 500,500\nscroll 20"
    assert parse_skydive_to_desktop_action(up_dsl) == up_clamped

    down_clamped = parse_skydive_to_desktop_action("move 500,500\nscroll -50")
    assert down_clamped == DesktopAction(
        kind=ActionKind.SCROLL, target=NormCoord(500, 500), delta_y=-20, delta_x=0
    )
    down_dsl = desktop_action_to_skydive_program(down_clamped).to_text()
    assert down_dsl == "move 500,500\nscroll -20"
    assert parse_skydive_to_desktop_action(down_dsl) == down_clamped

    for bad in ("scroll +", "scroll +101", "scroll -101", "scroll +inf", "scroll +NaN"):
        with pytest.raises(ProtocolError):
            parse_skydive_line(bad)


def test_cross_step_initial_pos_supports_bare_pointer_actions_and_preserves_none_strictness() -> (
    None
):
    """R3-P0-1: `initial_pos` enables cross-step bare click/drag/relative move while None stays strict."""
    assert len(SkydiveVerb) == 17

    # 1) Backward-compatible strictness when initial_pos is omitted or None.
    for bare_click in ("click", "click right", "click\nclick", "move +10,-20\nclick"):
        with pytest.raises(
            ProtocolError, match="Skydive click requires a preceding move X,Y coordinate"
        ):
            parse_skydive_to_desktop_action(bare_click)
        with pytest.raises(
            ProtocolError, match="Skydive click requires a preceding move X,Y coordinate"
        ):
            skydive_program_to_desktop_action(parse_skydive_program(bare_click), initial_pos=None)

    with pytest.raises(
        ProtocolError, match="Skydive drag requires a preceding move X,Y coordinate"
    ):
        parse_skydive_to_desktop_action("drag\nmove 600,700\nrelease", initial_pos=None)

    with pytest.raises(ProtocolError, match="Skydive move requires absolute X,Y coordinates"):
        parse_skydive_to_desktop_action("move +15,-20", initial_pos=None)

    with pytest.raises(ProtocolError, match="Empty Skydive DSL output"):
        skydive_program_to_desktop_action(SkydiveProgram(commands=(), silent=False))

    # 2) Non-empty initial_pos resolves cross-step bare click, right_click, double_click, drag, move.
    origin = NormCoord(420, 310)
    assert parse_skydive_to_desktop_action("click", initial_pos=origin) == DesktopAction(
        kind=ActionKind.CLICK, target=origin
    )
    assert skydive_program_to_desktop_action(
        parse_skydive_program("click"), initial_pos=origin
    ) == DesktopAction(kind=ActionKind.CLICK, target=origin)

    assert parse_skydive_to_desktop_action("click right", initial_pos=origin) == DesktopAction(
        kind=ActionKind.RIGHT_CLICK, target=origin
    )
    assert parse_skydive_to_desktop_action("click\nclick", initial_pos=origin) == DesktopAction(
        kind=ActionKind.DOUBLE_CLICK, target=origin
    )
    assert parse_skydive_to_desktop_action(
        "drag\nmove 600,700\nrelease", initial_pos=origin
    ) == DesktopAction(kind=ActionKind.DRAG, target=origin, end_target=NormCoord(600, 700))
    assert parse_skydive_to_desktop_action(
        "drag\nmove +80,-50\nrelease", initial_pos=origin
    ) == DesktopAction(kind=ActionKind.DRAG, target=origin, end_target=NormCoord(500, 260))
    assert parse_skydive_to_desktop_action("move +15,-20", initial_pos=origin) == DesktopAction(
        kind=ActionKind.MOVE, target=NormCoord(435, 290)
    )
    assert parse_skydive_to_desktop_action(
        "move +15,-20\nclick", initial_pos=origin
    ) == DesktopAction(kind=ActionKind.CLICK, target=NormCoord(435, 290))
    assert parse_skydive_to_desktop_action(
        "confirm 3000 420,310 : Delete item\nclick", initial_pos=origin
    ) == DesktopAction(
        kind=ActionKind.CLICK,
        target=origin,
        risk="destructive",
        label="Delete item",
    )

    # Explicit move in the current turn overrides initial_pos.
    assert parse_skydive_to_desktop_action(
        "move 800,900\nclick", initial_pos=origin
    ) == DesktopAction(kind=ActionKind.CLICK, target=NormCoord(800, 900))

    # Bare scroll stays targetless (active-window center), while relative move+scroll carries target.
    assert parse_skydive_to_desktop_action("scroll -5", initial_pos=origin) == DesktopAction(
        kind=ActionKind.SCROLL, target=None, delta_y=-5, delta_x=0
    )
    assert parse_skydive_to_desktop_action(
        "move +10,+20\nscroll -5", initial_pos=origin
    ) == DesktopAction(kind=ActionKind.SCROLL, target=NormCoord(430, 330), delta_y=-5, delta_x=0)

    # Missing drag destination or out-of-bounds relative move still fails closed.
    with pytest.raises(ProtocolError, match="destination move"):
        parse_skydive_to_desktop_action("drag\nrelease", initial_pos=origin)
    with pytest.raises(ProtocolError, match="out of normalized range"):
        parse_skydive_to_desktop_action("move +700,+0", initial_pos=origin)


def test_issue19_skydive_prompts_distinguish_native_apps_vs_foreground_browser_websites() -> None:
    """Issue #19: Skydive-17 system & user prompts separate native apps from foreground web nav."""
    assert len(SkydiveVerb) == 17
    assert "{" not in SKYDIVE_17_SYSTEM_PROMPT and "}" not in SKYDIVE_17_SYSTEM_PROMPT

    assert "Apps vs websites (CRITICAL):" in SKYDIVE_17_SYSTEM_PROMPT
    assert "do NOT open a browser tab for a desktop app" in SKYDIVE_17_SYSTEM_PROMPT
    assert "NEVER use Spotlight" in SKYDIVE_17_SYSTEM_PROMPT
    assert "`hold cmd` -> `press t` -> `release` on macOS" in SKYDIVE_17_SYSTEM_PROMPT
    assert "`hold ctrl` -> `press t` -> `release` on Linux" in SKYDIVE_17_SYSTEM_PROMPT
    assert "`cmd+l` / `ctrl+l`" in SKYDIVE_17_SYSTEM_PROMPT
    assert "`https://...`" in SKYDIVE_17_SYSTEM_PROMPT

    examples_section = SKYDIVE_17_SYSTEM_PROMPT.split("Examples:\n", maxsplit=1)[1]
    example_blocks = [blk.strip() for blk in examples_section.split("\n---\n") if blk.strip()]
    calc_block = "hotkey spotlight\nsleep 300\ntext Calculator\npress enter"
    new_tab_block = "hold cmd\npress t\nrelease"
    assert calc_block in example_blocks
    assert new_tab_block in example_blocks
    for block in example_blocks:
        parsed = parse_skydive_to_desktop_action(block, platform_os="Darwin")
        assert isinstance(parsed, DesktopAction)
    assert parse_skydive_to_desktop_action(calc_block, platform_os="Darwin") == DesktopAction(
        kind=ActionKind.OPEN_APP, text="Calculator"
    )
    assert parse_skydive_to_desktop_action(new_tab_block, platform_os="Darwin") == DesktopAction(
        kind=ActionKind.HOTKEY, keys=("cmd", "t")
    )

    user_prompt = build_skydive_user_prompt(
        goal="打开小红书",
        step=1,
        window_title="Google Chrome",
        platform_os="Darwin",
        has_progress=False,
    )
    assert "{" not in user_prompt and "}" not in user_prompt
    assert "ONLY for a native desktop app" in user_prompt
    assert (
        "use the browser address bar or new tab — NEVER search a website in Spotlight"
        in user_prompt
    )


def test_r4_p0_2b_compound_focus_plus_text_first_step_split_and_fail_closed() -> None:
    """R4-P0-2b: safely emit leading atomic focus action when chained with valid trailing text."""
    assert len(SkydiveVerb) == 17
    assert (
        "Emit ONE atomic action per turn (do not chain click/hotkey and text in one turn; "
        "focus first, then type on the next turn)."
    ) in SKYDIVE_17_SYSTEM_PROMPT
    assert "{" not in SKYDIVE_17_SYSTEM_PROMPT and "}" not in SKYDIVE_17_SYSTEM_PROMPT

    # 1) Leading click / double-click / right-click / move / focus hotkey + valid text body
    assert parse_skydive_to_desktop_action(
        "move 500,320\nclick\ntext 百度一下\npress enter"
    ) == DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 320))

    assert parse_skydive_to_desktop_action("move 500,320\ntext 百度一下") == DesktopAction(
        kind=ActionKind.MOVE, target=NormCoord(500, 320)
    )

    assert parse_skydive_to_desktop_action("move 500,320\nclick\nclick\ntext foo") == DesktopAction(
        kind=ActionKind.DOUBLE_CLICK, target=NormCoord(500, 320)
    )

    assert parse_skydive_to_desktop_action("move 500,320\nclick right\ntext foo") == DesktopAction(
        kind=ActionKind.RIGHT_CLICK, target=NormCoord(500, 320)
    )

    for mod, key, payload in (
        ("cmd", "t", "https://www.xiaohongshu.com"),
        ("ctrl", "t", "https://www.xiaohongshu.com"),
        ("cmd", "l", "https://www.baidu.com"),
        ("ctrl", "l", "https://example.com"),
        ("cmd", "f", "search term"),
        ("ctrl", "f", "search term"),
        ("cmd", "k", "command palette"),
        ("ctrl", "k", "command palette"),
    ):
        assert parse_skydive_to_desktop_action(
            f"hold {mod}\npress {key}\nrelease\nsleep 300\ntext {payload}\npress enter"
        ) == DesktopAction(kind=ActionKind.HOTKEY, keys=(mod, key))

    # Focus action followed by select-all (`cmd+a`/`ctrl+a` + optional backspace) + text
    assert parse_skydive_to_desktop_action(
        "move 500,320\nclick\nhold cmd\npress a\nrelease\ntext new"
    ) == DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 320))

    assert parse_skydive_to_desktop_action(
        "move 500,320\nclick\nsleep 100\nhold ctrl\npress a\nrelease\npress backspace\ntext new\npress enter"
    ) == DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 320))

    assert parse_skydive_to_desktop_action(
        "hold cmd\npress l\nrelease\nsleep 100\nhold cmd\npress a\nrelease\ntext https://example.com"
    ) == DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "l"))

    # Confirm risk & label are preserved on split leading action
    assert parse_skydive_to_desktop_action(
        "confirm 3000 500,320 : Send\nmove 500,320\nclick\ntext hi"
    ) == DesktopAction(
        kind=ActionKind.CLICK,
        target=NormCoord(500, 320),
        risk="destructive",
        label="Send",
    )

    # Cross-step initial_pos works for bare click/relative move + text, while None stays strict
    origin = NormCoord(500, 320)
    assert parse_skydive_to_desktop_action("click\ntext hi", initial_pos=origin) == DesktopAction(
        kind=ActionKind.CLICK, target=origin
    )
    assert parse_skydive_to_desktop_action(
        "move +10,-20\ntext hi", initial_pos=origin
    ) == DesktopAction(kind=ActionKind.MOVE, target=NormCoord(510, 300))

    # 2) Existing behaviors remain 100% unchanged
    assert parse_skydive_to_desktop_action("press x") == DesktopAction(
        kind=ActionKind.HOTKEY, keys=("x",)
    )
    assert parse_skydive_to_desktop_action(
        "hold cmd\npress a\nrelease\ntext replacement"
    ) == DesktopAction(kind=ActionKind.TYPE_TEXT, text="replacement", replace=True)
    assert parse_skydive_to_desktop_action(
        "hold ctrl\npress a\nrelease\npress backspace\nsleep 50\ntext replacement"
    ) == DesktopAction(kind=ActionKind.TYPE_TEXT, text="replacement", replace=True)
    assert parse_skydive_to_desktop_action("press enter\ntext hi") == DesktopAction(
        kind=ActionKind.HOTKEY, keys=("enter",)
    )
    assert parse_skydive_to_desktop_action(
        "press enter\nsleep 100\ntext next line"
    ) == DesktopAction(kind=ActionKind.HOTKEY, keys=("enter",))
    assert parse_skydive_to_desktop_action(
        "hotkey spotlight\nsleep 300\ntext Calculator\npress enter"
    ) == DesktopAction(kind=ActionKind.OPEN_APP, text="Calculator")

    # 3) Negative / fail-closed cases MUST still raise ProtocolError
    invalid_programs = [
        "move 500,320\nclick\ntext hi\nstop",
        "move 500,320\nclick\ntext hi\nmove 100,100\nclick",
        "move 500,320\nclick\nhold cmd\npress a\nrelease\ntext new\nstop",
        "move 500,320\nclick middle\ntext hi",
        "move 100,100\nclick\nmove 200,200\nclick\ntext hi",
        "move 500,320\nclick\nmove 600,400\ntext hi",
        "move 500,320\nclick\nclick\nclick\ntext hi",
        "move +10,-20\ntext hi",
        "click\ntext hi",
        "scroll -3\ntext hi",
        "move 500,500\nscroll -3\ntext hi",
        "move 100,100\ndrag\nmove 200,200\nrelease\ntext hi",
        "hold cmd\npress t\nrelease\nhold cmd\npress l\nrelease\ntext hi",
        "move 500,320\nclick\npress enter\ntext hi",
        "hold cmd\npress shift\nrelease\ntext hi",
        # Bare single keys and non-focus hotkeys before `text` MUST fail closed
        "press x\ntext hi",
        "press delete\ntext hi",
        "press backspace\ntext hi",
        "hold ctrl\npress x\nrelease\ntext hi",
        "press x\nhold cmd\npress a\nrelease\ntext hi",
        "hold cmd\npress w\nrelease\ntext hi",
        "hold cmd\npress q\nrelease\ntext hi",
        "hold cmd\npress v\nrelease\ntext hi",
    ]
    for bad in invalid_programs:
        with pytest.raises(ProtocolError):
            parse_skydive_to_desktop_action(bad)


def test_standalone_release_maps_to_noop_and_keeps_invalid_release_combos_closed() -> None:
    """EXP-P0-1: lone `release` after completing a turn degrades to NOOP instead of crashing."""
    assert parse_skydive_to_desktop_action("release") == DesktopAction(
        kind=ActionKind.NOOP, reason="skydive_release"
    )
    assert parse_skydive_to_desktop_action("sleep 150\nrelease") == DesktopAction(
        kind=ActionKind.NOOP, reason="skydive_release"
    )
    assert parse_skydive_to_desktop_action("release\nrelease") == DesktopAction(
        kind=ActionKind.NOOP, reason="skydive_release"
    )

    for bad in ("release extra", "hold cmd\nrelease", "move 500,500\nclick\nrelease"):
        with pytest.raises(ProtocolError):
            parse_skydive_to_desktop_action(bad)


def test_issue20_and_21_os_normalization_completion_rule_and_delta_prompt() -> None:
    """Issues #20 & #21: darwin->macOS normalization, cmd reinforcement, and stop completion rule."""
    from mysky.config import DuplexSettings
    from mysky.duplex import RealtimeDuplexPlanner
    from mysky.protocol import format_platform_os_label
    from mysky.providers.base import TurnContext
    from mysky.runtime.virtual import VirtualDesktopRuntime

    assert format_platform_os_label("darwin") == "macOS"
    assert format_platform_os_label("Darwin") == "macOS"
    assert format_platform_os_label("macos") == "macOS"
    assert format_platform_os_label("linux") == "Linux"
    assert format_platform_os_label("win32") == "Windows"
    assert format_platform_os_label("") == ""

    assert "{" not in SKYDIVE_17_SYSTEM_PROMPT and "}" not in SKYDIVE_17_SYSTEM_PROMPT
    assert "Shortcuts by OS (CRITICAL):" in SKYDIVE_17_SYSTEM_PROMPT
    assert "ALWAYS use `cmd` (NEVER `ctrl`)" in SKYDIVE_17_SYSTEM_PROMPT
    assert "Completion (CRITICAL):" in SKYDIVE_17_SYSTEM_PROMPT
    assert "IMMEDIATELY output `stop`" in SKYDIVE_17_SYSTEM_PROMPT

    u_darwin = build_skydive_user_prompt(
        goal="用chrome打开小红书",
        step=1,
        window_title="New Tab - Google Chrome",
        platform_os="darwin",
        has_progress=False,
    )
    assert "Target OS: macOS (use `cmd`, never `ctrl`, for shortcuts)" in u_darwin
    assert "Target OS: darwin" not in u_darwin

    u_progress = build_skydive_user_prompt(
        goal="打开chrome",
        step=2,
        window_title="New Tab - Google Chrome",
        platform_os="darwin",
        has_progress=True,
    )
    assert "IMMEDIATELY emit `stop`" in u_progress

    planner = RealtimeDuplexPlanner(
        DuplexSettings(profile="aura_silent", action_format="skydive_17")
    )
    frame = VirtualDesktopRuntime().capture_frame(2)
    delta = planner._format_delta_turn(
        TurnContext(
            session_id="s-20-21",
            revision=1,
            step=2,
            goal="打开chrome",
            frame=frame,
            platform_os="darwin",
            history=({"kind": "open_app", "app": "Chrome", "ok": True},),
        ),
        "打开chrome",
        last_goal="打开chrome",
        has_speech=False,
    )
    assert "Target OS: macOS (use `cmd`, never `ctrl`, for shortcuts)" in delta
    assert "emit `stop` immediately" in delta
    assert "{" not in delta and "}" not in delta

    # Active live steering must not append completion stop/done reminder in delta turn.
    delta_steered = planner._format_delta_turn(
        TurnContext(
            session_id="s-20-21",
            revision=1,
            step=2,
            goal="打开chrome",
            frame=frame,
            platform_os="darwin",
            steering_text="点右上角设置",
            history=({"kind": "open_app", "app": "Chrome", "ok": True},),
        ),
        "打开chrome",
        last_goal="打开chrome",
        has_speech=False,
    )
    assert "emit `stop` immediately" not in delta_steered

    # Direct JSON full user turn instructs {"action":"done"} when visibly complete.
    json_planner = RealtimeDuplexPlanner(
        DuplexSettings(profile="aura_silent", action_format="json")
    )
    json_turn = json_planner._format_user_turn(
        TurnContext(
            session_id="s-json",
            revision=1,
            step=2,
            goal="打开chrome",
            frame=frame,
            platform_os="darwin",
            history=({"action": {"kind": "click", "x": 500, "y": 500}, "ok": True},),
        ),
        "打开chrome",
    )
    assert '{"action":"done"}' in json_turn

    # Session trace telemetry classifies wait_without_progress alongside noop_without_progress.
    from mysky.ui_server import _classify_end_reason_code

    assert (
        _classify_end_reason_code(
            completed=False, has_ask=False, raw_reason="wait_without_progress"
        )
        == "no_progress"
    )


@pytest.mark.asyncio
async def test_issue21_static_wait_convergence_and_default_takeover_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #21 static-screen WAIT settles cleanly; mouse movement is not intercepted by default."""
    import asyncio

    import uvicorn

    from mysky.client.controller import MySkyController
    from mysky.config import AppSettings, SafetySettings
    from mysky.gateway.server import create_gateway_app
    from mysky.providers.mock import ScriptedPlanner
    from mysky.runtime.virtual import VirtualDesktopRuntime
    from mysky.ui_server import UiSettings

    # 1. Default settings disable mouse-takeover interception on both CLI and UI; opt-in still works.
    monkeypatch.delenv("MYSKY_TAKEOVER_PX", raising=False)
    default_cfg = AppSettings.from_env()
    assert default_cfg.safety.takeover_mouse_threshold_px == 0
    default_ui = UiSettings()
    assert default_ui.takeover_guard is False
    assert default_ui.to_app_settings(default_cfg).safety.takeover_mouse_threshold_px == 0
    assert (
        UiSettings(takeover_guard=True)
        .to_app_settings(default_cfg)
        .safety.takeover_mouse_threshold_px
        == 40
    )
    monkeypatch.setenv("MYSKY_TAKEOVER_PX", "40")
    assert SafetySettings.from_env().takeover_mouse_threshold_px == 40
    assert UiSettings.from_app_settings(AppSettings.from_env()).takeover_guard is True

    # 2. Moving the mouse 500px mid-run does NOT block clicks under default settings.
    class _MovingPointerRuntime(VirtualDesktopRuntime):
        def __init__(self) -> None:
            super().__init__()
            self._reads = 0

        def pointer_position(self) -> tuple[int, int]:
            self._reads += 1
            return (100 + self._reads * 250, 100)

    cfg_auto = AppSettings(safety=SafetySettings(mode="autonomous", max_steps=12))
    assert cfg_auto.safety.takeover_mouse_threshold_px == 0
    app_move = create_gateway_app(
        cfg_auto,
        planner=ScriptedPlanner(
            [
                DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
                DesktopAction(kind=ActionKind.DONE, reason="clicked"),
            ]
        ),
    )
    srv = uvicorn.Server(uvicorn.Config(app_move, host="127.0.0.1", port=0, log_level="error"))
    srv_task = asyncio.create_task(srv.serve())
    while not srv.started:
        await asyncio.sleep(0.02)
    try:
        port = srv.servers[0].sockets[0].getsockname()[1]
        rt_move = _MovingPointerRuntime()
        res_move = await MySkyController(rt_move, cfg_auto).run_goal(
            "Click CONFIRM", gateway_url=f"ws://127.0.0.1:{port}/ws/session"
        )
        assert res_move.completed is True
        assert rt_move.buttons[0].clicked_count == 1
    finally:
        srv.should_exit = True
        await srv_task

    # 3. Static-screen consecutive WAITs halt honestly with completed=False (even after prior mutations).
    for has_mutating in (True, False):
        actions = (
            [DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500))]
            if has_mutating
            else []
        ) + [DesktopAction(kind=ActionKind.WAIT, duration_ms=10)] * 8
        app_wait = create_gateway_app(cfg_auto, planner=ScriptedPlanner(actions))
        srv_w = uvicorn.Server(
            uvicorn.Config(app_wait, host="127.0.0.1", port=0, log_level="error")
        )
        task_w = asyncio.create_task(srv_w.serve())
        while not srv_w.started:
            await asyncio.sleep(0.02)
        try:
            port_w = srv_w.servers[0].sockets[0].getsockname()[1]
            rt_w = VirtualDesktopRuntime()
            res_w = await MySkyController(rt_w, cfg_auto).run_goal(
                "Wait loop", gateway_url=f"ws://127.0.0.1:{port_w}/ws/session"
            )
            assert res_w.completed is False
            assert res_w.reason == "wait_without_progress"
            assert res_w.steps == (4 if has_mutating else 3)
            if has_mutating:
                assert rt_w.buttons[0].clicked_count == 1
        finally:
            srv_w.should_exit = True
            await task_w

    # 4. Changing frames during WAIT (real loading animation) do NOT trigger premature static-wait settle.
    class _LoadingRuntime(VirtualDesktopRuntime):
        def __init__(self) -> None:
            super().__init__()
            self._frame_idx = 0

        def capture_image(self) -> Any:
            self._frame_idx += 1
            self.alert_banner = f"Loading step {self._frame_idx}..."
            return super().capture_image()

    actions_loading = [DesktopAction(kind=ActionKind.WAIT, duration_ms=10)] * 4 + [
        DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
        DesktopAction(kind=ActionKind.DONE, reason="loaded"),
    ]
    app_load = create_gateway_app(cfg_auto, planner=ScriptedPlanner(actions_loading))
    srv_l = uvicorn.Server(uvicorn.Config(app_load, host="127.0.0.1", port=0, log_level="error"))
    task_l = asyncio.create_task(srv_l.serve())
    while not srv_l.started:
        await asyncio.sleep(0.02)
    try:
        port_l = srv_l.servers[0].sockets[0].getsockname()[1]
        rt_l = _LoadingRuntime()
        res_l = await MySkyController(rt_l, cfg_auto).run_goal(
            "Wait for load", gateway_url=f"ws://127.0.0.1:{port_l}/ws/session"
        )
        assert res_l.completed is True
        assert res_l.reason == "loaded"
        assert rt_l.buttons[0].clicked_count == 1
    finally:
        srv_l.should_exit = True
        await task_l


@pytest.mark.asyncio
async def test_issue21_wait_resets_on_midwait_change_and_barge_in_resume() -> None:
    """Mid-wait screen change / prefetched proposal and pure barge-in resume reset static WAIT."""
    import asyncio
    import json

    import uvicorn

    from mysky.client.controller import MySkyController, _GoalLoopState, _RunToken
    from mysky.config import AppSettings, SafetySettings
    from mysky.gateway.server import create_gateway_app
    from mysky.protocol import ExecutionReceipt
    from mysky.providers.mock import ScriptedPlanner
    from mysky.runtime.virtual import VirtualDesktopRuntime
    from mysky.safety import SafetyGuard

    # 1. Unit checks for _handle_noop_outcome mid-wait signals (prefetch, stream/passive change, heartbeat WAIT).
    rt = VirtualDesktopRuntime()
    cfg = AppSettings(safety=SafetySettings(mode="autonomous", max_steps=12))
    ctrl = MySkyController(rt, cfg)
    f1 = rt.capture_frame(1)
    rt.alert_banner = "Loaded!"
    f2 = rt.capture_frame(2)
    wait_act = DesktopAction(kind=ActionKind.WAIT, duration_ms=1000)
    click_act = DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500))
    ok_receipt = ExecutionReceipt(action_id="a-3", ok=True, detail="waited")

    def _state_after_two_waits() -> _GoalLoopState:
        tok = _RunToken(1, asyncio.get_running_loop())
        st = _GoalLoopState(
            goal="g", token=tok, guard=SafetyGuard(cfg.safety), platform_os="darwin"
        )
        st.consecutive_static_waits = 2
        st.last_static_wait_digest = f1.digest
        st.last_pushed_digest = f1.digest
        return st

    # 1a) Prefetched CLICK on new frame f2 must NOT settle; resets counter cleanly.
    st_pf = _state_after_two_waits()
    st_pf.last_pushed_digest = f2.digest
    st_pf.prefetched_proposal = (f2, "a-4", click_act)
    assert ctrl._handle_noop_outcome(st_pf, 3, wait_act, ok_receipt, frame_digest=f1.digest) is None
    assert st_pf.consecutive_static_waits == 0
    assert st_pf.prefetched_proposal is not None

    # 1b) Mid-wait stream / silent frame update (no prefetch) must NOT settle; resets counter cleanly.
    st_stream = _state_after_two_waits()
    st_stream.last_pushed_digest = f2.digest
    st_stream.wait_screen_changed = True
    assert (
        ctrl._handle_noop_outcome(st_stream, 3, wait_act, ok_receipt, frame_digest=f1.digest)
        is None
    )
    assert st_stream.consecutive_static_waits == 0

    # 1c) Same-digest heartbeat WAIT prefetch STILL halts at step 3 (honest incomplete cap).
    st_hb = _state_after_two_waits()
    st_hb.prefetched_proposal = (f1, "a-4", wait_act)
    settled = ctrl._handle_noop_outcome(st_hb, 3, wait_act, ok_receipt, frame_digest=f1.digest)
    assert settled is not None
    assert settled.completed is False
    assert settled.reason == "wait_without_progress"
    for removed_attr in (
        "succeeded_mutating_steps",
        "last_mutating_frame_digest",
        "last_mutating_window_key",
        "observed_visual_progress",
    ):
        assert not hasattr(st_hb, removed_attr)
    assert not hasattr(MySkyController, "_frame_progress_key")
    assert not hasattr(MySkyController, "_update_visual_progress")

    # 2. Pure barge_in() -> resume_after_barge_in() without steer resets static-WAIT counter.
    rt_b = VirtualDesktopRuntime()
    ack_ev = asyncio.Event()
    wait_short = DesktopAction(kind=ActionKind.WAIT, duration_ms=20)
    planner = ScriptedPlanner(
        [
            wait_short,
            wait_short,
            wait_short,
            click_act,
            DesktopAction(kind=ActionKind.DONE, reason="ok"),
        ]
    )
    app_b = create_gateway_app(cfg, planner=planner)

    async def _tap(scope: Any, receive: Any, send: Any) -> None:
        async def _send(msg: Any) -> None:
            if msg.get("text") and json.loads(msg["text"]).get("type") == "goal.barge_in.ack":
                ack_ev.set()
            await send(msg)

        await app_b(scope, receive, _send)

    ctrl_b: MySkyController

    def _on_step(step: int, _act: DesktopAction, _rec: ExecutionReceipt) -> None:
        if step == 2:
            ctrl_b.barge_in()

    ctrl_b = MySkyController(rt_b, cfg, on_step=_on_step)
    srv_b = uvicorn.Server(uvicorn.Config(_tap, host="127.0.0.1", port=0, log_level="error"))
    srv_task = asyncio.create_task(srv_b.serve())
    while not srv_b.started:
        await asyncio.sleep(0.02)
    try:
        port_b = srv_b.servers[0].sockets[0].getsockname()[1]
        run_task = asyncio.create_task(
            ctrl_b.run_goal("Click CONFIRM", gateway_url=f"ws://127.0.0.1:{port_b}/ws/session")
        )
        await asyncio.wait_for(ack_ev.wait(), timeout=5.0)
        assert ctrl_b.resume_after_barge_in() is True
        res_b = await asyncio.wait_for(run_task, timeout=8.0)
        assert res_b.completed is True
        assert res_b.reason == "ok"
        assert rt_b.buttons[0].clicked_count == 1
    finally:
        srv_b.should_exit = True
        await srv_task


@pytest.mark.asyncio
async def test_issue22_window_focus_prompt_unchanged_receipt_and_no_false_wait_settled() -> None:
    """Issue #22: focus discipline, unchanged-screen history warning, and no false wait_settled."""
    import asyncio

    import uvicorn

    from mysky.client.controller import MySkyController
    from mysky.config import AppSettings, DuplexSettings, SafetySettings
    from mysky.duplex import RealtimeDuplexPlanner
    from mysky.gateway.server import create_gateway_app
    from mysky.protocol import WIRE_REJECTION_CODES
    from mysky.providers.base import PlannerResult, TurnContext, VisionPlanner
    from mysky.runtime.virtual import VirtualDesktopRuntime
    from mysky.skydive_dsl import (
        UNCHANGED_ACTION_WARNING,
        format_history_entry_skydive,
        last_mutating_action_unchanged,
    )

    # 1. System prompt includes Window focus rule (visible != focused) and remains zero-brace.
    assert "Window focus (CRITICAL — visible on screen != focused):" in SKYDIVE_17_SYSTEM_PROMPT
    assert "{" not in SKYDIVE_17_SYSTEM_PROMPT and "}" not in SKYDIVE_17_SYSTEM_PROMPT
    assert "dropped:static_wait_settled" in WIRE_REJECTION_CODES

    # 2. History formatter & unchanged-action detector handle unchanged mutating receipts cleanly.
    misfire = {
        "action_id": "a-1",
        "ok": True,
        "detail": "macos hotkey cmd+t",
        "screen_changed": False,
        "action": {"kind": "hotkey", "keys": ["cmd", "t"]},
    }
    wait_entry = {
        "action_id": "a-2",
        "ok": True,
        "detail": "waited 500ms",
        "action": {"kind": "wait"},
    }
    ok_open = {
        "action_id": "a-3",
        "ok": True,
        "detail": "ok",
        "action": {"kind": "open_app", "app": "Google Chrome"},
    }
    assert (
        format_history_entry_skydive(misfire, platform_os="darwin")
        == "hold cmd; press t; release [ok: screen & foreground unchanged]"
    )
    assert last_mutating_action_unchanged([misfire]) is True
    assert last_mutating_action_unchanged([misfire, wait_entry]) is True
    assert last_mutating_action_unchanged([misfire, ok_open]) is False
    assert last_mutating_action_unchanged([wait_entry]) is False

    # 3. Full & delta user prompts emit recovery warning (and suppress stop nudge) on unchanged action.
    u_warn = build_skydive_user_prompt(
        goal="chrome打开小红书",
        step=2,
        window_title="WorkspaceApp",
        platform_os="darwin",
        history=(misfire,),
        has_progress=False,
    )
    assert "[ok: screen & foreground unchanged]" in u_warn
    assert UNCHANGED_ACTION_WARNING in u_warn
    assert "IMMEDIATELY emit `stop`" not in u_warn
    assert "{" not in u_warn and "}" not in u_warn

    planner = RealtimeDuplexPlanner(
        DuplexSettings(profile="aura_silent", action_format="skydive_17")
    )
    frame = VirtualDesktopRuntime().capture_frame(2)
    delta_warn = planner._format_delta_turn(
        TurnContext(
            session_id="s-22",
            revision=1,
            step=2,
            goal="chrome打开小红书",
            frame=frame,
            platform_os="darwin",
            history=(misfire,),
        ),
        "chrome打开小红书",
        last_goal="chrome打开小红书",
        has_speech=False,
    )
    assert UNCHANGED_ACTION_WARNING in delta_warn
    assert "emit `stop` immediately" not in delta_warn

    # 4. E2E gateway + controller: misfired hotkey (zero screen/window change) + 3 static WAITs
    #    must annotate history with screen_changed=False AND settle as completed=False (NOT wait_settled).
    seen_histories: list[tuple[dict[str, Any], ...]] = []

    class _MisfirePlanner(VisionPlanner):
        def __init__(self) -> None:
            self._calls = 0

        async def plan(self, ctx: TurnContext) -> PlannerResult:
            self._calls += 1
            seen_histories.append(ctx.history)
            if self._calls == 1:
                return PlannerResult(
                    action=DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "t")),
                    model="mock",
                    latency_ms=1.0,
                )
            return PlannerResult(
                action=DesktopAction(kind=ActionKind.WAIT, duration_ms=15),
                model="mock",
                latency_ms=1.0,
            )

    rt = VirtualDesktopRuntime(window_title="WorkspaceApp")
    cfg = AppSettings(safety=SafetySettings(mode="autonomous", max_steps=12))
    app = create_gateway_app(cfg, planner=_MisfirePlanner())
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    srv_task = asyncio.create_task(srv.serve())
    while not srv.started:
        await asyncio.sleep(0.02)
    try:
        port = srv.servers[0].sockets[0].getsockname()[1]
        res = await MySkyController(rt, cfg).run_goal(
            "chrome打开小红书", gateway_url=f"ws://127.0.0.1:{port}/ws/session"
        )
        assert res.completed is False
        assert res.reason == "wait_without_progress"
        assert res.steps == 4
        # Step 2 and Step 3 planners both received screen_changed=False on the misfired hotkey receipt.
        assert len(seen_histories) >= 3
        assert seen_histories[1][-1].get("screen_changed") is False
        assert last_mutating_action_unchanged(seen_histories[2]) is True
    finally:
        srv.should_exit = True
        await srv_task

    # 5. Slow-launch recovery: if a mutating action initially shows unchanged screen on step 2,
    #    then screen + window title update on step 3, gateway clears screen_changed=False, while
    #    subsequent static WAITs still halt honestly with completed=False (never wait_settled).
    seen_slow: list[tuple[dict[str, Any], ...]] = []
    rt_slow = VirtualDesktopRuntime(window_title="WorkspaceApp")

    class _SlowLaunchPlanner(VisionPlanner):
        def __init__(self, *, finish_with_stop: bool = False) -> None:
            self._calls = 0
            self._finish_with_stop = finish_with_stop

        async def plan(self, ctx: TurnContext) -> PlannerResult:
            self._calls += 1
            seen_slow.append(ctx.history)
            if self._calls == 1:
                return PlannerResult(
                    action=DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "t")),
                    model="mock",
                    latency_ms=1.0,
                )
            if self._calls == 2:
                # App finishes coming to foreground after step 2 wait.
                rt_slow.window_title = "New Tab - Google Chrome"
                rt_slow.alert_banner = "Chrome active"
                return PlannerResult(
                    action=DesktopAction(kind=ActionKind.WAIT, duration_ms=15),
                    model="mock",
                    latency_ms=1.0,
                )
            if self._finish_with_stop:
                return PlannerResult(
                    action=DesktopAction(kind=ActionKind.DONE, reason="skydive_stop"),
                    model="mock",
                    latency_ms=1.0,
                )
            return PlannerResult(
                action=DesktopAction(kind=ActionKind.WAIT, duration_ms=15),
                model="mock",
                latency_ms=1.0,
            )

    app_slow = create_gateway_app(cfg, planner=_SlowLaunchPlanner())
    srv_s = uvicorn.Server(uvicorn.Config(app_slow, host="127.0.0.1", port=0, log_level="error"))
    task_s = asyncio.create_task(srv_s.serve())
    while not srv_s.started:
        await asyncio.sleep(0.02)
    try:
        port_s = srv_s.servers[0].sockets[0].getsockname()[1]
        res_s = await MySkyController(rt_slow, cfg).run_goal(
            "chrome打开小红书", gateway_url=f"ws://127.0.0.1:{port_s}/ws/session"
        )
        assert res_s.completed is False
        assert res_s.reason == "wait_without_progress"
        assert res_s.steps == 5
        assert seen_slow[1][0].get("screen_changed") is False
        assert "screen_changed" not in seen_slow[2][0]
    finally:
        srv_s.should_exit = True
        await task_s

    # Explicit `stop` (ActionKind.DONE) after slow-launch recovery still completes cleanly.
    seen_slow.clear()
    rt_slow = VirtualDesktopRuntime(window_title="WorkspaceApp")
    app_d = create_gateway_app(cfg, planner=_SlowLaunchPlanner(finish_with_stop=True))
    srv_d = uvicorn.Server(uvicorn.Config(app_d, host="127.0.0.1", port=0, log_level="error"))
    task_d = asyncio.create_task(srv_d.serve())
    while not srv_d.started:
        await asyncio.sleep(0.02)
    try:
        port_d = srv_d.servers[0].sockets[0].getsockname()[1]
        res_d = await MySkyController(rt_slow, cfg).run_goal(
            "chrome打开小红书", gateway_url=f"ws://127.0.0.1:{port_d}/ws/session"
        )
        assert res_d.completed is True
        assert res_d.reason == "skydive_stop"
        assert res_d.steps == 3
        assert seen_slow[1][0].get("screen_changed") is False
        assert "screen_changed" not in seen_slow[2][0]
    finally:
        srv_d.should_exit = True
        await task_d

    # 6. Multi-step click + hotkey followed by static WAIT or NOOP halts honestly as incomplete.
    class _ClickThenMisfirePlanner(VisionPlanner):
        def __init__(self, settle_kind: ActionKind) -> None:
            self._calls = 0
            self._settle_kind = settle_kind

        async def plan(self, ctx: TurnContext) -> PlannerResult:
            self._calls += 1
            if self._calls == 1:
                return PlannerResult(
                    action=DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
                    model="mock",
                    latency_ms=1.0,
                )
            if self._calls == 2:
                return PlannerResult(
                    action=DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "t")),
                    model="mock",
                    latency_ms=1.0,
                )
            if self._settle_kind is ActionKind.NOOP:
                return PlannerResult(
                    action=DesktopAction(kind=ActionKind.NOOP, reason="duplex_silent_gate"),
                    model="mock",
                    latency_ms=1.0,
                )
            return PlannerResult(
                action=DesktopAction(kind=ActionKind.WAIT, duration_ms=15),
                model="mock",
                latency_ms=1.0,
            )

    for settle_kind, expected_reason in (
        (ActionKind.WAIT, "wait_without_progress"),
        (ActionKind.NOOP, "duplex_silent_no_progress"),
    ):
        rt_m = VirtualDesktopRuntime(window_title="Editor")
        app_m = create_gateway_app(cfg, planner=_ClickThenMisfirePlanner(settle_kind))
        srv_m = uvicorn.Server(uvicorn.Config(app_m, host="127.0.0.1", port=0, log_level="error"))
        task_m = asyncio.create_task(srv_m.serve())
        while not srv_m.started:
            await asyncio.sleep(0.02)
        try:
            port_m = srv_m.servers[0].sockets[0].getsockname()[1]
            res_m = await MySkyController(rt_m, cfg).run_goal(
                "Click then open new tab", gateway_url=f"ws://127.0.0.1:{port_m}/ws/session"
            )
            assert res_m.completed is False
            assert res_m.reason == expected_reason
        finally:
            srv_m.should_exit = True
            await task_m

    # 7. Steer boundary isolates stale unchanged warnings while keeping pre-steer misfire non-progress,
    #    and proposal_frames binds stream-only audio proposals for receipt effect checks.
    from mysky.gateway.server import (
        SessionState,
        _reconcile_action_effect,
        _record_action_receipt,
        _remember_proposal_frame,
        _should_suppress_unchanged_warning,
    )

    rt_g = VirtualDesktopRuntime(window_title="Editor")
    f_ed = rt_g.capture_frame(1)
    rt_g.window_title = "Browser"
    rt_g.alert_banner = "Browser active"
    f_br = rt_g.capture_frame(2)

    sess = SessionState(session_id="s-r11-steer", goal="open tab")
    sess.latest_frame = f_ed
    _remember_proposal_frame(sess, "act-1", f_ed)
    _record_action_receipt(
        sess,
        {"action_id": "act-1", "ok": True, "action": {"kind": "hotkey", "keys": ["cmd", "t"]}},
    )
    _reconcile_action_effect(sess, f_ed, is_stream=False)
    assert sess.history[0]["screen_changed"] is False
    assert _should_suppress_unchanged_warning(sess) is False
    # Simulate steer boundary: pre-steer screen_changed=False stays immutable, warning suppressed.
    sess.steer_history_floor = len(sess.history)
    sess.pending_effect_check = None
    sess.last_unchanged_effect = None
    assert _should_suppress_unchanged_warning(sess) is True
    assert sess.history[0]["screen_changed"] is False
    steered_prompt = build_skydive_user_prompt(
        goal="search page",
        step=4,
        window_title="Browser",
        platform_os="darwin",
        history=sess.history,
        has_progress=False,
        suppress_unchanged_warning=True,
    )
    assert UNCHANGED_ACTION_WARNING not in steered_prompt

    # Stream-only proposal bound to f_br even when latest_frame is None.
    sess_stream = SessionState(session_id="s-r11-stream", goal="voice tab")
    sess_stream.latest_stream_frame = f_br
    _remember_proposal_frame(sess_stream, "act-voice", f_br)
    _record_action_receipt(
        sess_stream,
        {"action_id": "act-voice", "ok": True, "action": {"kind": "hotkey", "keys": ["cmd", "t"]}},
    )
    assert "act-voice" not in sess_stream.proposal_frames
    _reconcile_action_effect(sess_stream, f_br, is_stream=False)
    assert sess_stream.history[0]["screen_changed"] is False
    assert _should_suppress_unchanged_warning(sess_stream) is False
