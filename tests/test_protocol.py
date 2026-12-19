"""Unit tests for `mysky.protocol` coordinates, action schema, and strict JSON parsing."""

from __future__ import annotations

import pytest

from mysky.protocol import (
    ActionKind,
    DesktopAction,
    NormCoord,
    ProtocolError,
    parse_action_payload,
)


def test_norm_coord_projection_and_bounds() -> None:
    assert NormCoord(0, 0).to_device_px(1920, 1080) == (0, 0)
    assert NormCoord(1000, 1000).to_device_px(1920, 1080) == (1919, 1079)
    assert NormCoord(500, 500).to_device_px(1280, 720) == (640, 360)

    with pytest.raises(ProtocolError):
        NormCoord(-1, 500)
    with pytest.raises(ProtocolError):
        NormCoord(500, 1001)
    with pytest.raises(ProtocolError):
        NormCoord.from_raw(True, 500)


def test_parse_action_payload_valid_and_fenced() -> None:
    act = parse_action_payload('{"action": "click", "x": 499.6, "y": 220.4, "label": "Search"}')
    assert act.kind is ActionKind.CLICK
    assert act.target == NormCoord(500, 220)
    assert act.label == "Search"

    fenced = '```json\n{"action": "hotkey", "keys": "cmd+shift+w"}\n```'
    hk = parse_action_payload(fenced)
    assert hk.kind is ActionKind.HOTKEY
    assert hk.keys == ("cmd", "shift", "w")


def test_parse_action_payload_rejects_malformed_or_trailing() -> None:
    with pytest.raises(ProtocolError):
        parse_action_payload("")
    with pytest.raises(ProtocolError):
        parse_action_payload('{"action": "click"}')  # missing x/y
    with pytest.raises(ProtocolError):
        parse_action_payload('{"action": "drag", "x": 10, "y": 10}')  # missing end_x/end_y
    with pytest.raises(ProtocolError):
        parse_action_payload('{"action": "done"} trailing junk')
    with pytest.raises(ProtocolError):
        DesktopAction.from_dict({"action": "open_app"})  # missing text


def test_action_risk_field_roundtrip_and_strict_validation() -> None:
    safe_act = parse_action_payload('{"action": "click", "x": 100, "y": 200, "label": "确定"}')
    assert safe_act.risk == "safe"
    assert "risk" not in safe_act.to_dict()

    risky_act = parse_action_payload(
        '{"action": "click", "x": 500, "y": 620, "label": "确定", "risk": "DESTRUCTIVE"}'
    )
    assert risky_act.risk == "destructive"
    assert risky_act.to_dict()["risk"] == "destructive"

    for bad in (None, "", " ", True, False, 1, "high"):
        with pytest.raises(ProtocolError):
            DesktopAction.from_dict({"action": "click", "x": 100, "y": 200, "risk": bad})

    for dup_payload in (
        '{"action": "click", "x": 100, "y": 200, "risk": "destructive", "risk": "safe"}',
        '{"action": "click", "x": 100, "y": 200, "risk": "safe", "risk": "destructive"}',
        '{"action": "click", "x": 100, "y": 200, "risk": false, "risk": "safe"}',
        '{"action": "click", "x": 100, "y": 200, "risk": null, "risk": "safe"}',
    ):
        with pytest.raises(ProtocolError, match="Duplicate JSON key"):
            parse_action_payload(dup_payload)
