"""Unit and integration tests for macOS AXUIElement extraction, safety redlines, and A/B parity."""

from __future__ import annotations

import asyncio
import base64
import ctypes
import json
import sys
from dataclasses import dataclass, field, replace
from typing import Any
from unittest.mock import patch

import pytest
import uvicorn
from fastapi.testclient import TestClient

from mysky.cli import build_parser
from mysky.client import MySkyController
from mysky.config import AppSettings, AxTreeSettings, ModelSettings, SafetySettings
from mysky.gateway import create_gateway_app
from mysky.protocol import (
    ActionKind,
    DesktopAction,
    FrameRecord,
    NormCoord,
    ProtocolError,
    parse_wire_ax_tree,
)
from mysky.providers import OpenAICompatPlanner, PlannerResult, TurnContext, VisionPlanner
from mysky.providers.openai_compat import AX_TREE_SYSTEM_ADDENDUM, SYSTEM_PROMPT
from mysky.runtime import (
    LocalDesktopRuntime,
    VirtualDesktopRuntime,
    doctor_checks,
    extract_macos_ax_tree,
    normalize_ax_rect,
    parse_macos_window_pid,
)
from mysky.runtime.macos_ax import (
    _K_AX_ERROR_SUCCESS,
    _K_AX_VALUE_CGPOINT,
    _K_AX_VALUE_CGRECT,
    _K_AX_VALUE_CGSIZE,
    _CGPoint,
    _CGRect,
    _CGSize,
    _MacOSCTypesAXProvider,
    extract_ax_tree_from_provider,
)
from mysky.safety import SafetyGuard


@dataclass
class _FakeNode:
    role: str
    subrole: str = ""
    title: str = ""
    description: str = ""
    placeholder: str = ""
    value_text: str = ""
    checked: bool | None = None
    enabled: bool | None = True
    focused: bool = False
    selected: bool = False
    frame: tuple[float, float, float, float] | None = None
    children: list[_FakeNode] = field(default_factory=list)
    visible_children: list[_FakeNode] | None = None


class _FakeAXProvider:
    """In-memory AXNodeProvider recording attribute reads and retain/release balance."""

    def __init__(
        self,
        *,
        root_win: _FakeNode | None,
        app_title: str = "DemoApp",
        focused: _FakeNode | None = None,
        trusted: bool = True,
    ) -> None:
        self._root_win = root_win
        self._app_node = _FakeNode(role="AXApplication", title=app_title)
        self._focused = focused
        self._trusted = trusted
        self.app_element_calls = 0
        self.attr_reads: list[tuple[int, str]] = []
        self.live_handles: dict[int, int] = {}

    def _retain(self, node: _FakeNode) -> _FakeNode:
        self.live_handles[id(node)] = self.live_handles.get(id(node), 0) + 1
        return node

    def is_trusted(self) -> bool:
        return self._trusted

    def app_element(self, pid: int, *, ipc_timeout_s: float) -> Any | None:
        _ = (pid, ipc_timeout_s)
        self.app_element_calls += 1
        return self._retain(self._app_node)

    def focused_element(self, app_node: Any) -> Any | None:
        _ = app_node
        return self._retain(self._focused) if self._focused is not None else None

    def root_window(self, app_node: Any) -> Any | None:
        _ = app_node
        return self._retain(self._root_win) if self._root_win is not None else None

    def role(self, node: _FakeNode) -> str:
        self.attr_reads.append((id(node), "AXRole"))
        return node.role

    def subrole(self, node: _FakeNode) -> str:
        self.attr_reads.append((id(node), "AXSubrole"))
        return node.subrole

    def title(self, node: _FakeNode) -> str:
        self.attr_reads.append((id(node), "AXTitle"))
        return node.title

    def description(self, node: _FakeNode) -> str:
        self.attr_reads.append((id(node), "AXDescription"))
        return node.description

    def placeholder(self, node: _FakeNode) -> str:
        self.attr_reads.append((id(node), "AXPlaceholderValue"))
        return node.placeholder

    def static_value_text(self, node: _FakeNode) -> str:
        self.attr_reads.append((id(node), "AXValue"))
        return node.value_text

    def checked_state(self, node: _FakeNode) -> bool | None:
        self.attr_reads.append((id(node), "AXValueBool"))
        return node.checked

    def is_enabled(self, node: _FakeNode) -> bool | None:
        return node.enabled

    def is_focused(self, node: _FakeNode) -> bool:
        return node.focused

    def is_selected(self, node: _FakeNode) -> bool:
        return node.selected

    def frame(self, node: _FakeNode) -> tuple[float, float, float, float] | None:
        return node.frame

    def children(
        self, node: _FakeNode, *, prefer_visible: bool = False, limit: int = 48
    ) -> list[_FakeNode]:
        self.attr_reads.append((id(node), "AXVisibleChildren" if prefer_visible else "AXChildren"))
        src = (
            node.visible_children
            if prefer_visible and node.visible_children is not None and len(node.visible_children)
            else node.children
        )
        return [self._retain(ch) for ch in src[:limit]]

    def is_same(self, a: Any, b: Any) -> bool:
        return a is b

    def release(self, node: Any) -> None:
        key = id(node)
        assert self.live_handles.get(key, 0) > 0, f"Over-released handle {node!r}"
        self.live_handles[key] -= 1
        if self.live_handles[key] == 0:
            del self.live_handles[key]


def test_parse_macos_window_pid_and_coordinate_normalization_across_displays() -> None:
    assert parse_macos_window_pid("cgwin:4321:99") == 4321
    assert parse_macos_window_pid("macos:55:12") == 55
    assert parse_macos_window_pid("cgdesktop:777") == 777
    assert parse_macos_window_pid("x11:12345") is None
    assert parse_macos_window_pid("cgwin:0:99") is None
    assert parse_macos_window_pid("") is None

    # 1. Primary display (0, 0, 1280, 720): center button aligns with NormCoord(500, 500).
    box_primary = normalize_ax_rect((540.0, 310.0, 200.0, 100.0), (0, 0, 1280, 720))
    assert box_primary is not None
    assert (box_primary.cx, box_primary.cy) == (500, 500)
    assert (box_primary.x1, box_primary.y1, box_primary.x2, box_primary.y2) == (422, 431, 578, 569)
    assert NormCoord(box_primary.cx, box_primary.cy).to_device_px(1280, 720) == (640, 360)

    # 2. Secondary monitor with negative X and positive Y offset (-1920, 100, 1920, 1080).
    sec_bounds = (-1920, 100, 1920, 1080)
    box_sec = normalize_ax_rect((-1010.0, 620.0, 100.0, 40.0), sec_bounds)
    assert box_sec is not None
    assert (box_sec.cx, box_sec.cy) == (500, 500)
    rx, ry = NormCoord(box_sec.cx, box_sec.cy).to_device_px(1920, 1080)
    assert (sec_bounds[0] + rx, sec_bounds[1] + ry) == (-960, 640)

    # 3. Element on primary monitor is clipped out when targeting the left secondary monitor.
    assert normalize_ax_rect((100.0, 100.0, 120.0, 40.0), sec_bounds) is None

    # 4. Partial off-screen element is clipped to visible intersection on display.
    clipped = normalize_ax_rect((-50.0, 100.0, 150.0, 100.0), (0, 0, 1000, 1000))
    assert clipped is not None
    assert clipped.x1 == 0 and clipped.x2 == 100 and clipped.cx == 50

    # 5. Zero-area, negative-size, and non-finite coordinates are rejected.
    assert normalize_ax_rect((10.0, 10.0, 0.0, 40.0), (0, 0, 1280, 720)) is None
    assert normalize_ax_rect((10.0, 10.0, 40.0, -5.0), (0, 0, 1280, 720)) is None
    assert normalize_ax_rect((float("nan"), 10.0, 40.0, 20.0), (0, 0, 1280, 720)) is None


def test_secure_text_field_zero_read_and_zero_leakage() -> None:
    guard = SafetyGuard(SafetySettings())
    secret_role_pw = "SuperSecretRolePass!99"
    secret_subrole_pw = "SuperSecretSubrolePass!88"
    secret_labeled_pw = "SuperSecretLabeledPass!77"

    secure_by_role = _FakeNode(
        role="AXSecureTextField",
        title="MasterSecretTitle",
        description="SecretDesc",
        placeholder="EnterMasterSecret",
        value_text=secret_role_pw,
        focused=True,
        frame=(300.0, 200.0, 400.0, 40.0),
        children=[
            _FakeNode(role="AXStaticText", value_text=secret_role_pw, frame=(310, 205, 100, 20))
        ],
    )
    secure_by_subrole = _FakeNode(
        role="AXTextField",
        subrole="AXSecureTextField",
        title="ChromePasswordTitle",
        value_text=secret_subrole_pw,
        frame=(300.0, 260.0, 400.0, 40.0),
        children=[
            _FakeNode(role="AXStaticText", value_text=secret_subrole_pw, frame=(310, 265, 100, 20))
        ],
    )
    labeled_password_input = _FakeNode(
        role="AXTextField",
        title="Account Password",
        value_text=secret_labeled_pw,
        frame=(300.0, 320.0, 400.0, 40.0),
    )
    normal_search = _FakeNode(
        role="AXTextField",
        subrole="AXSearchField",
        placeholder="Search docs",
        value_text="should_not_upload_raw_input_value",
        frame=(300.0, 100.0, 400.0, 40.0),
    )
    submit_btn = _FakeNode(
        role="AXButton",
        title="",
        frame=(400.0, 400.0, 200.0, 50.0),
        children=[
            _FakeNode(role="AXStaticText", value_text="Sign In", frame=(450.0, 415.0, 100.0, 20.0))
        ],
    )
    root = _FakeNode(
        role="AXWindow",
        title="Login Portal",
        frame=(0.0, 0.0, 1000.0, 1000.0),
        children=[
            normal_search,
            secure_by_role,
            secure_by_subrole,
            labeled_password_input,
            submit_btn,
        ],
    )

    provider = _FakeAXProvider(root_win=root, focused=secure_by_role)
    tree = extract_ax_tree_from_provider(
        provider,
        pid=101,
        screen_bounds=(0, 0, 1000, 1000),
        expected_window_title="Login Portal",
        is_protected_title=guard.is_protected_window,
    )

    assert provider.live_handles == {}
    # No password values, titles, descriptions, or editable text field values may ever leak.
    for forbidden in (
        secret_role_pw,
        secret_subrole_pw,
        secret_labeled_pw,
        "MasterSecretTitle",
        "SecretDesc",
        "EnterMasterSecret",
        "ChromePasswordTitle",
        "Account Password",
        "should_not_upload_raw_input_value",
    ):
        assert forbidden not in tree

    # Secure nodes MUST never even invoke AXTitle/AXValue/AXDescription/AXPlaceholderValue/AXChildren.
    forbidden_attrs = {
        "AXTitle",
        "AXDescription",
        "AXPlaceholderValue",
        "AXValue",
        "AXChildren",
        "AXVisibleChildren",
    }
    for secure_node in (secure_by_role, secure_by_subrole):
        read_attrs = {attr for nid, attr in provider.attr_reads if nid == id(secure_node)}
        assert read_attrs.isdisjoint(forbidden_attrs), f"Leaked attr reads: {read_attrs}"

    # Regular AXTextField never invokes AXValue.
    search_reads = {attr for nid, attr in provider.attr_reads if nid == id(normal_search)}
    assert "AXValue" not in search_reads

    assert 'search_field "Search docs" @(500,120) [300,100,700,140]' in tree
    assert tree.count("secure_field ") == 3
    assert "secure_field @(500,220) [300,200,700,240] focused" in tree
    # Hoisted child static text onto unlabeled button AND deduplicated redundant child text.
    assert 'button "Sign In" @(500,425) [400,400,600,450]' in tree
    assert 'text "Sign In"' not in tree


def test_protected_window_and_nested_sheet_abort_zero_output() -> None:
    guard = SafetyGuard(SafetySettings())

    # 1. Protected expected_window_title short-circuits BEFORE querying AX application element.
    btn = _FakeNode(role="AXButton", title="Unlock", frame=(100.0, 100.0, 100.0, 40.0))
    win = _FakeNode(
        role="AXWindow", title="1Password Vault", frame=(0, 0, 1000, 1000), children=[btn]
    )
    p1 = _FakeAXProvider(root_win=win)
    out1 = extract_ax_tree_from_provider(
        p1,
        pid=202,
        screen_bounds=(0, 0, 1000, 1000),
        expected_window_title="1Password Vault",
        is_protected_title=guard.is_protected_window,
    )
    assert out1 == ""
    assert p1.app_element_calls == 0

    # 2. Protected nested AXSheet inside an otherwise allowed window aborts entire extraction.
    safe_btn = _FakeNode(role="AXButton", title="Home", frame=(50.0, 50.0, 100.0, 40.0))
    pwd_sheet = _FakeNode(
        role="AXSheet",
        title="Save Password?",
        frame=(200.0, 200.0, 400.0, 200.0),
        children=[_FakeNode(role="AXButton", title="Save", frame=(250.0, 300.0, 80.0, 30.0))],
    )
    browser_win = _FakeNode(
        role="AXWindow",
        title="Docs Browser",
        frame=(0.0, 0.0, 1000.0, 1000.0),
        children=[safe_btn, pwd_sheet],
    )
    p2 = _FakeAXProvider(root_win=browser_win, app_title="Browser")
    out2 = extract_ax_tree_from_provider(
        p2,
        pid=203,
        screen_bounds=(0, 0, 1000, 1000),
        expected_window_title="Docs Browser",
        is_protected_title=guard.is_protected_window,
    )
    assert out2 == ""
    assert p2.live_handles == {}


def test_budgets_depth_nodes_timeout_chars_visible_children_and_zero_size_container() -> None:
    # 1. Node cap + zero-size WebKit container traversal + AXVisibleChildren preference.
    vis_btns = [
        _FakeNode(role="AXButton", title=f"Item {i}", frame=(100.0, 50.0 + i * 30.0, 120.0, 24.0))
        for i in range(6)
    ]
    hidden_btns = [
        _FakeNode(role="AXButton", title=f"Hidden {i}", frame=(100.0, 50.0 + i * 30.0, 120.0, 24.0))
        for i in range(6)
    ]
    scroll_area = _FakeNode(
        role="AXScrollArea",
        frame=(0.0, 0.0, 0.0, 0.0),  # 0x0 wrapper must NOT prune visible children
        children=hidden_btns,
        visible_children=vis_btns,
    )
    offscreen_group = _FakeNode(
        role="AXGroup",
        frame=(5000.0, 5000.0, 400.0, 400.0),
        children=[_FakeNode(role="AXButton", title="Offscreen", frame=(100.0, 100.0, 80.0, 30.0))],
    )
    root = _FakeNode(
        role="AXWindow",
        title="Workspace",
        frame=(0.0, 0.0, 1000.0, 1000.0),
        children=[offscreen_group, scroll_area],
    )
    p_cap = _FakeAXProvider(root_win=root)
    capped = extract_ax_tree_from_provider(
        p_cap, pid=301, screen_bounds=(0, 0, 1000, 1000), max_nodes=3
    )
    assert p_cap.live_handles == {}
    assert "Hidden" not in capped
    assert "Offscreen" not in capped
    assert "Item 0" in capped and "Item 2" in capped and "Item 3" not in capped
    assert "... (truncated)" in capped

    # 2. Depth cap: chain deeper than max_depth stops cleanly.
    leaf = _FakeNode(role="AXButton", title="DeepLeaf", frame=(100.0, 100.0, 80.0, 30.0))
    cur = leaf
    for _ in range(10):
        cur = _FakeNode(role="AXGroup", frame=(0.0, 0.0, 1000.0, 1000.0), children=[cur])
    deep_win = _FakeNode(role="AXWindow", title="Deep", frame=(0, 0, 1000, 1000), children=[cur])
    p_depth = _FakeAXProvider(root_win=deep_win)
    assert (
        extract_ax_tree_from_provider(
            p_depth, pid=302, screen_bounds=(0, 0, 1000, 1000), max_depth=8
        )
        == ""
    )
    assert p_depth.live_handles == {}

    # 3. Timeout budget stops gracefully mid-tree and still releases all handles.
    ticks = iter([0.0, 0.01, 0.02, 0.03, 0.25, 0.30, 0.35, 0.40])
    p_time = _FakeAXProvider(root_win=root)
    timed = extract_ax_tree_from_provider(
        p_time,
        pid=303,
        screen_bounds=(0, 0, 1000, 1000),
        timeout_ms=80,
        clock=lambda: next(ticks, 1.0),
    )
    assert p_time.live_handles == {}
    assert "Item 5" not in timed

    # 4. Character cap enforces hard ceiling.
    p_chars = _FakeAXProvider(root_win=root)
    short = extract_ax_tree_from_provider(
        p_chars, pid=304, screen_bounds=(0, 0, 1000, 1000), max_chars=90
    )
    assert p_chars.live_handles == {}
    assert len(short) <= 90


def test_macos_ctypes_provider_abi_memory_ownership_and_secure_zero_read() -> None:
    """Verify exact C ABI bindings, CGRect/Position+Size paths, CFRelease balance, and untrusted degrade."""
    type_ids = {
        "str": 1,
        "arr": 2,
        "bool": 3,
        "num": 4,
        "elem": 5,
        "val": 6,
    }
    objects: dict[int, tuple[str, Any]] = {}
    refcounts: dict[int, int] = {}
    next_id = 100
    copied_attrs: list[tuple[int, str]] = []
    timeouts_seen: list[tuple[int, float]] = []

    def alloc(kind: str, payload: Any) -> int:
        nonlocal next_id
        next_id += 1
        objects[next_id] = (kind, payload)
        refcounts[next_id] = 1
        return next_id

    # Build a synthetic AX tree in fake CoreFoundation memory:
    # root_win -> [btn_frame (AXFrame CGRect), btn_pos_size (AXPosition+AXSize), secure_node]
    btn_frame = alloc(
        "elem",
        {
            "AXRole": ("str", "AXButton"),
            "AXTitle": ("str", "Confirm"),
            "AXFrame": ("rect", (500.0, 250.0, 200.0, 100.0)),
            "AXEnabled": ("bool", True),
        },
    )
    btn_pos_size = alloc(
        "elem",
        {
            "AXRole": ("str", "AXCheckBox"),
            "AXTitle": ("str", "Auto"),
            "AXPosition": ("point", (100.0, 100.0)),
            "AXSize": ("size", (80.0, 40.0)),
            "AXValue": ("num", 1),
        },
    )
    secure_elem = alloc(
        "elem",
        {
            "AXRole": ("str", "AXSecureTextField"),
            "AXTitle": ("str", "DoNotReadTitle"),
            "AXValue": ("str", "DoNotReadPassword"),
            "AXFrame": ("rect", (200.0, 400.0, 300.0, 40.0)),
        },
    )
    root_win = alloc(
        "elem",
        {
            "AXRole": ("str", "AXWindow"),
            "AXTitle": ("str", "Editor"),
            "AXFrame": ("rect", (0.0, 0.0, 1000.0, 1000.0)),
            "AXChildren": ("arr", [btn_frame, btn_pos_size, secure_elem]),
        },
    )
    app_elem = alloc(
        "elem",
        {
            "AXRole": ("str", "AXApplication"),
            "AXTitle": ("str", "Editor"),
            "AXFocusedWindow": ("elem_ref", root_win),
            "AXFocusedUIElement": ("elem_ref", btn_frame),
        },
    )
    # These pre-seeded graph nodes represent system-owned references (not owned by caller).
    initial_live = dict(refcounts)

    class _Fn:
        def __init__(self, impl: Any) -> None:
            self.impl = impl
            self.argtypes: Any = None
            self.restype: Any = None

        def __call__(self, *args: Any) -> Any:
            return self.impl(*args)

    trusted_flag = [1]

    def _cf_retain(ptr: int) -> int:
        assert ptr in refcounts and refcounts[ptr] > 0
        refcounts[ptr] += 1
        return ptr

    def _cf_release(ptr: int) -> None:
        assert ptr in refcounts and refcounts[ptr] > 0, f"Invalid CFRelease({ptr})"
        refcounts[ptr] -= 1

    def _cf_str_create(_alloc: Any, cstr: bytes, _enc: int) -> int:
        return alloc("str", cstr.decode("utf-8"))

    def _cf_str_get_cstring(ptr: int, buf: Any, buf_len: int, _enc: int) -> int:
        raw = objects[ptr][1].encode("utf-8")
        if len(raw) + 1 > buf_len:
            return 0
        buf.value = raw
        return 1

    def _cf_num_get_value(ptr: int, _ntype: int, out_ptr: Any) -> int:
        val_obj = out_ptr._obj
        val_obj.value = int(objects[ptr][1])
        return 1

    def _ax_create_app(_pid: int) -> int:
        return _cf_retain(app_elem)

    def _ax_set_timeout(ptr: int, sec: Any) -> int:
        val = float(sec.value) if isinstance(sec, ctypes.c_float) else float(sec)
        timeouts_seen.append((ptr, val))
        return _K_AX_ERROR_SUCCESS

    def _ax_copy_attr(node_ptr: int, attr_ptr: int, out_ref: Any) -> int:
        attr_name = objects[attr_ptr][1]
        copied_attrs.append((node_ptr, attr_name))
        node_map = objects[node_ptr][1]
        if attr_name not in node_map:
            return -25212
        kind, val = node_map[attr_name]
        if kind == "elem_ref":
            out_ref._obj.value = _cf_retain(val)
            return _K_AX_ERROR_SUCCESS
        if kind == "arr":
            out_ref._obj.value = alloc("arr", list(val))
            return _K_AX_ERROR_SUCCESS
        if kind in {"rect", "point", "size"}:
            out_ref._obj.value = alloc("val", (kind, val))
            return _K_AX_ERROR_SUCCESS
        out_ref._obj.value = alloc(kind, val)
        return _K_AX_ERROR_SUCCESS

    def _ax_val_type(ptr: int) -> int:
        vkind = objects[ptr][1][0]
        return {
            "point": _K_AX_VALUE_CGPOINT,
            "size": _K_AX_VALUE_CGSIZE,
            "rect": _K_AX_VALUE_CGRECT,
        }[vkind]

    def _ax_val_get(ptr: int, vtype: int, out_ptr: Any) -> int:
        vkind, data = objects[ptr][1]
        target = out_ptr._obj
        if vtype == _K_AX_VALUE_CGRECT and vkind == "rect":
            assert isinstance(target, _CGRect)
            target.origin.x, target.origin.y, target.size.width, target.size.height = data
            return 1
        if vtype == _K_AX_VALUE_CGPOINT and vkind == "point":
            assert isinstance(target, _CGPoint)
            target.x, target.y = data
            return 1
        if vtype == _K_AX_VALUE_CGSIZE and vkind == "size":
            assert isinstance(target, _CGSize)
            target.width, target.height = data
            return 1
        return 0

    cf_lib = type(
        "FakeCF",
        (),
        {
            "CFRetain": _Fn(_cf_retain),
            "CFRelease": _Fn(_cf_release),
            "CFGetTypeID": _Fn(lambda ptr: type_ids[objects[ptr][0]]),
            "CFEqual": _Fn(lambda a, b: 1 if a == b else 0),
            "CFStringGetTypeID": _Fn(lambda: type_ids["str"]),
            "CFArrayGetTypeID": _Fn(lambda: type_ids["arr"]),
            "CFBooleanGetTypeID": _Fn(lambda: type_ids["bool"]),
            "CFNumberGetTypeID": _Fn(lambda: type_ids["num"]),
            "CFStringCreateWithCString": _Fn(_cf_str_create),
            "CFStringGetLength": _Fn(lambda ptr: len(objects[ptr][1])),
            "CFStringGetMaximumSizeForEncoding": _Fn(lambda n, _enc: n * 4),
            "CFStringGetCString": _Fn(_cf_str_get_cstring),
            "CFArrayGetCount": _Fn(lambda ptr: len(objects[ptr][1])),
            "CFArrayGetValueAtIndex": _Fn(lambda ptr, idx: objects[ptr][1][idx]),
            "CFBooleanGetValue": _Fn(lambda ptr: 1 if objects[ptr][1] else 0),
            "CFNumberGetValue": _Fn(_cf_num_get_value),
        },
    )()
    as_lib = type(
        "FakeAS",
        (),
        {
            "AXIsProcessTrusted": _Fn(lambda: trusted_flag[0]),
            "AXUIElementGetTypeID": _Fn(lambda: type_ids["elem"]),
            "AXValueGetTypeID": _Fn(lambda: type_ids["val"]),
            "AXUIElementCreateApplication": _Fn(_ax_create_app),
            "AXUIElementSetMessagingTimeout": _Fn(_ax_set_timeout),
            "AXUIElementCopyAttributeValue": _Fn(_ax_copy_attr),
            "AXValueGetType": _Fn(_ax_val_type),
            "AXValueGetValue": _Fn(_ax_val_get),
        },
    )()

    provider = _MacOSCTypesAXProvider(cf_lib=cf_lib, as_lib=as_lib)
    # Critical C ABI checks (macOS Boolean is 1-byte unsigned char; messaging timeout is float).
    assert as_lib.AXIsProcessTrusted.restype is ctypes.c_ubyte
    assert as_lib.AXUIElementSetMessagingTimeout.argtypes == [ctypes.c_void_p, ctypes.c_float]

    tree = extract_ax_tree_from_provider(provider, pid=999, screen_bounds=(0, 0, 1000, 1000))
    assert '[e1] button "Confirm" @(600,300) [500,250,700,350] focused' in tree
    assert '[e2] checkbox "Auto" @(140,120) [100,100,180,140] checked' in tree
    assert "[e3] secure_field @(350,420) [200,400,500,440]" in tree
    assert "DoNotReadTitle" not in tree and "DoNotReadPassword" not in tree
    assert timeouts_seen and 0.02 <= timeouts_seen[0][1] <= 0.15

    # Secure field must NEVER have AXValue/AXTitle requested via AXUIElementCopyAttributeValue.
    secure_copied = {attr for ptr, attr in copied_attrs if ptr == secure_elem}
    assert secure_copied.isdisjoint(
        {"AXValue", "AXTitle", "AXDescription", "AXPlaceholderValue", "AXChildren"}
    )

    # Every non-cached temporary CoreFoundation allocation must be released back to initial refcounts.
    cached_ptrs = set(provider._attr_cache.values())
    for ptr, rc in refcounts.items():
        if ptr in cached_ptrs:
            assert rc == 1
        elif ptr in initial_live:
            assert rc == initial_live[ptr], f"Refcount leak on seeded node {ptr}: {rc}"
        else:
            assert rc == 0, f"Leaked CoreFoundation object {ptr} ({objects[ptr]}): rc={rc}"

    # Untrusted process degrades cleanly to "".
    trusted_flag[0] = 0
    assert extract_ax_tree_from_provider(provider, pid=999, screen_bounds=(0, 0, 1000, 1000)) == ""


def test_cross_platform_degrade_doctor_config_and_cli_switches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt_linux = LocalDesktopRuntime()
    rt_linux.system = "linux"
    frame = VirtualDesktopRuntime().capture_frame(1)
    assert rt_linux.capture_ax_tree(frame) == ""
    if sys.platform != "darwin":
        assert extract_macos_ax_tree(pid=123, screen_bounds=(0, 0, 1280, 720)) == ""

    with (
        patch("mysky.runtime.desktop.platform.system", lambda: "Darwin"),
        patch("mysky.runtime.desktop._has_module", lambda _name: True),
        patch("mysky.runtime.desktop.shutil.which", lambda _name: "/usr/bin/open"),
        patch("mysky.runtime.desktop.macos_ax_is_trusted", lambda: False),
    ):
        report = doctor_checks()
    assert report["ax_trusted"] is False
    assert any("AXIsProcessTrusted" in w for w in report["warnings"])

    # Config env defaults & overrides.
    for key in (
        "MYSKY_AX_TREE_ENABLED",
        "MYSKY_AX_TREE_MAX_NODES",
        "MYSKY_AX_TREE_MAX_DEPTH",
        "MYSKY_AX_TREE_TIMEOUT_MS",
        "MYSKY_AX_TREE_MAX_CHARS",
    ):
        monkeypatch.delenv(key, raising=False)
    default_ax = AxTreeSettings.from_env()
    assert default_ax == AxTreeSettings(
        enabled=True, max_nodes=120, max_depth=8, timeout_ms=80, max_chars=3200
    )

    monkeypatch.setenv("MYSKY_AX_TREE_ENABLED", "false")
    monkeypatch.setenv("MYSKY_AX_TREE_MAX_NODES", "60")
    monkeypatch.setenv("MYSKY_AX_TREE_MAX_DEPTH", "6")
    monkeypatch.setenv("MYSKY_AX_TREE_TIMEOUT_MS", "50")
    monkeypatch.setenv("MYSKY_AX_TREE_MAX_CHARS", "2000")
    custom_ax = AxTreeSettings.from_env()
    assert custom_ax == AxTreeSettings(
        enabled=False, max_nodes=60, max_depth=6, timeout_ms=50, max_chars=2000
    )

    # CLI switches on both `run` and `ui`.
    parser = build_parser()
    assert parser.parse_args(["run", "Click OK"]).ax_tree is None
    assert parser.parse_args(["run", "Click OK", "--ax-tree"]).ax_tree is True
    assert parser.parse_args(["run", "Click OK", "--no-ax-tree"]).ax_tree is False
    assert parser.parse_args(["ui"]).ax_tree is None
    assert parser.parse_args(["ui", "--ax-tree"]).ax_tree is True
    assert parser.parse_args(["ui", "--no-ax-tree"]).ax_tree is False


def test_openai_compat_prompt_byte_identical_baseline_when_ax_tree_empty() -> None:
    rt = VirtualDesktopRuntime()
    base_frame = rt.capture_frame(1)
    ws_frame = replace(base_frame, ax_tree="   \n\t  ")
    ax_frame = replace(base_frame, ax_tree=rt.capture_ax_tree(base_frame))
    assert '[e1] button "CONFIRM" @(500,500)' in ax_frame.ax_tree

    planner = OpenAICompatPlanner(
        ModelSettings(provider="openai_compat", base_url="http://127.0.0.1:8000/v1", model="vlm")
    )
    ctx_base = TurnContext(
        session_id="s1",
        revision=1,
        step=1,
        goal="Click CONFIRM",
        frame=base_frame,
        platform_os="darwin",
        history=({"action_id": "a0", "ok": True, "detail": "ok", "blocked": False},),
    )
    ctx_ws = replace(ctx_base, frame=ws_frame)
    ctx_ax = replace(ctx_base, frame=ax_frame)

    body_base = planner.build_request_body(ctx_base)
    body_ws = planner.build_request_body(ctx_ws)
    body_ax = planner.build_request_body(ctx_ax)

    # Byte-for-byte identical baseline when ax_tree is empty or whitespace-only.
    assert json.dumps(body_base, sort_keys=True) == json.dumps(body_ws, sort_keys=True)
    assert body_base["messages"][0]["content"] == SYSTEM_PROMPT
    user_base = body_base["messages"][1]["content"][0]["text"]
    assert "Foreground UI accessibility tree" not in user_base
    expected_baseline_user = "\n".join(
        [
            "Goal: Click CONFIRM",
            "Step: 1",
            f"Foreground window: {base_frame.window_title}",
            "Target OS: darwin",
            f"Recent actions & receipts: {json.dumps(list(ctx_base.history), ensure_ascii=False)}",
            "Respond with exactly one JSON action object.",
        ]
    )
    assert user_base == expected_baseline_user

    # When ax_tree is present, system prompt gets concise guidance and user prompt gets AX section.
    assert body_ax["messages"][0]["content"] == SYSTEM_PROMPT + AX_TREE_SYSTEM_ADDENDUM
    user_ax = body_ax["messages"][1]["content"][0]["text"]
    assert "Foreground UI accessibility tree (normalized [0,1000] centers):\n" in user_ax
    assert '[e1] button "CONFIRM" @(500,500)' in user_ax


def test_gateway_ws_and_http_plan_ax_tree_passthrough_truncation_and_validation() -> None:
    seen_ax: list[str] = []

    class _CapturePlanner(VisionPlanner):
        model_name = "capture-ax"

        async def plan(self, ctx: TurnContext) -> PlannerResult:
            seen_ax.append(ctx.frame.ax_tree)
            return PlannerResult(
                action=DesktopAction(kind=ActionKind.DONE, reason="captured"),
                latency_ms=1.0,
                model=self.model_name,
            )

    cfg = AppSettings(ax_tree=AxTreeSettings(enabled=True, max_chars=256))
    app = create_gateway_app(cfg, planner=_CapturePlanner())
    client = TestClient(app)

    rt = VirtualDesktopRuntime()
    frame = rt.capture_frame(1)
    b64 = base64.b64encode(frame.jpeg_bytes).decode("ascii")
    sample_ax = '[e1] button "CONFIRM" @(500,500) [422,431,578,569]'
    long_ax = "\n".join(
        f'[e{i}] button "Button {i}" @(500,{i * 10}) [400,{i * 10},600,{i * 10 + 10}]'
        for i in range(1, 30)
    )

    # 1. HTTP /v1/plan passthrough, truncation, and NUL rejection.
    resp_ok = client.post(
        "/v1/plan",
        json={"goal": "Click CONFIRM", "image_b64": b64, "ax_tree": sample_ax},
    )
    assert resp_ok.status_code == 200
    assert seen_ax[-1] == sample_ax

    resp_trunc = client.post(
        "/v1/plan",
        json={"goal": "Click CONFIRM", "image_b64": b64, "ax_tree": long_ax},
    )
    assert resp_trunc.status_code == 200
    assert 0 < len(seen_ax[-1]) <= 256

    resp_nul = client.post(
        "/v1/plan",
        json={"goal": "Click CONFIRM", "image_b64": b64, "ax_tree": "bad\x00value"},
    )
    assert resp_nul.status_code == 400

    # 2. WS /ws/session frame.push validation, passthrough, and truncation.
    with client.websocket_connect("/ws/session") as ws:
        assert ws.receive_json()["type"] == "welcome"
        ws.send_json({"type": "goal.set", "goal": "Test AX", "revision": 1})
        assert ws.receive_json()["type"] == "goal.ack"

        # Invalid non-string and NUL ax_tree return error without dropping the session.
        ws.send_json({"type": "frame.push", "frame_seq": 1, "image_b64": b64, "ax_tree": 12345})
        assert ws.receive_json()["type"] == "error"
        ws.send_json(
            {"type": "frame.push", "frame_seq": 1, "image_b64": b64, "ax_tree": "evil\x00byte"}
        )
        assert ws.receive_json()["type"] == "error"

        # Valid ax_tree passes through cleanly.
        ws.send_json({"type": "frame.push", "frame_seq": 1, "image_b64": b64, "ax_tree": sample_ax})
        assert ws.receive_json()["type"] == "frame.ack"
        ws.send_json({"type": "turn.request", "revision": 1})
        assert ws.receive_json()["type"] == "action.proposal"
        assert seen_ax[-1] == sample_ax

        # Oversized ax_tree is cleanly truncated to gateway max_chars.
        ws.send_json({"type": "frame.push", "frame_seq": 2, "image_b64": b64, "ax_tree": long_ax})
        assert ws.receive_json()["type"] == "frame.ack"
        ws.send_json({"type": "turn.request", "revision": 1})
        assert ws.receive_json()["type"] == "action.proposal"
        assert 0 < len(seen_ax[-1]) <= 256

    with pytest.raises(ProtocolError):
        parse_wire_ax_tree("\ud800")


@pytest.mark.asyncio
async def test_controller_virtual_e2e_ab_toggle_and_protected_or_unstable_skip() -> None:
    seen_contexts: list[TurnContext] = []

    class _RecordingPlanner(VisionPlanner):
        model_name = "record-ax"

        async def plan(self, ctx: TurnContext) -> PlannerResult:
            seen_contexts.append(ctx)
            if ctx.step == 1:
                return PlannerResult(
                    action=DesktopAction(
                        kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM"
                    ),
                    latency_ms=1.0,
                    model=self.model_name,
                )
            return PlannerResult(
                action=DesktopAction(kind=ActionKind.DONE, reason="done"),
                latency_ms=1.0,
                model=self.model_name,
            )

    cfg_on = AppSettings(
        safety=SafetySettings(mode="autonomous"),
        ax_tree=AxTreeSettings(enabled=True),
    )
    cfg_off = AppSettings(
        safety=SafetySettings(mode="autonomous"),
        ax_tree=AxTreeSettings(enabled=False),
    )
    app = create_gateway_app(cfg_on, planner=_RecordingPlanner())
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)
    try:
        port = server.servers[0].sockets[0].getsockname()[1]
        url = f"ws://127.0.0.1:{port}/ws/session"

        # 1. Enabled (default): VirtualDesktopRuntime generates AX tree and completes end-to-end.
        rt_on = VirtualDesktopRuntime()
        res_on = await MySkyController(rt_on, cfg_on).run_goal("Click CONFIRM", gateway_url=url)
        assert res_on.completed is True and rt_on.buttons[0].clicked_count == 1
        assert len(seen_contexts) == 2
        assert '[e1] button "CONFIRM" @(500,500)' in seen_contexts[0].frame.ax_tree
        assert '[e1] button "CONFIRM (1)" @(500,500)' in seen_contexts[1].frame.ax_tree

        # 2. Disabled (--no-ax-tree): runtime.capture_ax_tree is NEVER called and ax_tree is "".
        seen_contexts.clear()
        ax_calls = 0

        class _CountingVirtual(VirtualDesktopRuntime):
            def capture_ax_tree(self, frame: FrameRecord, **kwargs: Any) -> str:
                nonlocal ax_calls
                ax_calls += 1
                return super().capture_ax_tree(frame, **kwargs)

        rt_off = _CountingVirtual()
        res_off = await MySkyController(rt_off, cfg_off).run_goal("Click CONFIRM", gateway_url=url)
        assert res_off.completed is True and rt_off.buttons[0].clicked_count == 1
        assert ax_calls == 0
        assert all(ctx.frame.ax_tree == "" for ctx in seen_contexts)

        # 3. Protected window or unstable frame NEVER calls capture_ax_tree.
        prot_calls = 0

        class _ProtVirtual(VirtualDesktopRuntime):
            def capture_ax_tree(self, frame: FrameRecord, **kwargs: Any) -> str:
                nonlocal prot_calls
                prot_calls += 1
                return super().capture_ax_tree(frame, **kwargs)

        rt_prot = _ProtVirtual(window_title="1Password - Personal Vault")
        res_prot = await MySkyController(rt_prot, cfg_on).run_goal("Click CONFIRM", gateway_url=url)
        assert res_prot.completed is False
        assert "protected" in res_prot.reason.lower()
        assert prot_calls == 0

        # Direct defense-in-depth check on unstable frame.
        ctrl_check = MySkyController(rt_prot, cfg_on)
        unstable_frame = replace(VirtualDesktopRuntime().capture_frame(1), window_stable=False)
        assert ctrl_check._capture_ax_tree_safe(ctrl_check.guard, unstable_frame) == ""
        assert prot_calls == 0

        # Direct check on VirtualDesktopRuntime.capture_ax_tree with unstable/protected inputs.
        rt_plain = VirtualDesktopRuntime(window_title="Keychain Access")
        assert (
            rt_plain.capture_ax_tree(
                rt_plain.capture_frame(1), is_protected_title=ctrl_check.guard.is_protected_window
            )
            == ""
        )
        assert rt_plain.capture_ax_tree(unstable_frame) == ""
    finally:
        server.should_exit = True
        await task


def test_bench_ax_tree_ab_virtual_mock_modes(
    tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    import importlib.util
    import pathlib

    script_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "bench_ax_tree_ab.py"
    spec = importlib.util.spec_from_file_location("mysky_bench_ax_tree_ab", script_path)
    assert spec is not None and spec.loader is not None
    bench = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = bench
    spec.loader.exec_module(bench)

    out_single = tmp_path / "single.json"
    assert (
        bench.main(
            [
                "--virtual",
                "--provider",
                "mock",
                "--mode",
                "single-turn",
                "--json-out",
                str(out_single),
            ]
        )
        == 0
    )
    single_stdout = capsys.readouterr().out
    assert "no_ax_tree" in single_stdout and "ax_tree" in single_stdout
    single_rows = json.loads(out_single.read_text(encoding="utf-8"))
    assert len(single_rows) == 6
    assert all(r["prompt_delta_chars"] == 0 for r in single_rows if r["arm"] == "no_ax_tree")
    assert all(r["prompt_delta_chars"] > 0 for r in single_rows if r["arm"] == "ax_tree")

    out_e2e = tmp_path / "e2e.json"
    assert (
        bench.main(["--virtual", "--provider", "mock", "--mode", "e2e", "--json-out", str(out_e2e)])
        == 0
    )
    e2e_rows = json.loads(out_e2e.read_text(encoding="utf-8"))
    assert len(e2e_rows) == 6
    assert all(r["completed"] is True for r in e2e_rows)
