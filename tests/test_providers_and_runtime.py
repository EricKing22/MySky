"""Unit tests for `OpenAICompatPlanner` and `VirtualDesktopRuntime`."""

from __future__ import annotations

import json
import sys
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest

from mysky.config import ModelSettings
from mysky.protocol import ActionKind, DesktopAction, NormCoord, ProtocolError, summarize_action
from mysky.providers import OpenAICompatPlanner, PlannerError, TurnContext
from mysky.runtime import LocalDesktopRuntime, VirtualDesktopRuntime


def test_virtual_desktop_dispatch_and_change_digest() -> None:
    rt = VirtualDesktopRuntime()
    f1 = rt.capture_frame(1)
    receipt = rt.dispatch(DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)), "a1")
    assert receipt.ok and receipt.screen_changed
    assert rt.buttons[0].clicked_count == 1

    f2 = rt.capture_frame(2)
    assert f2.digest != f1.digest

    type_r = rt.dispatch(DesktopAction(kind=ActionKind.TYPE_TEXT, text="hello mysky"), "a2")
    assert type_r.ok and rt.typed_text == "hello mysky"

    # `replace=True` overwrites existing field text cleanly instead of appending.
    rep_r = rt.dispatch(
        DesktopAction.from_dict({"action": "type_text", "text": "fresh query", "replace": True}),
        "a3",
    )
    assert rep_r.ok and rt.typed_text == "fresh query"
    with pytest.raises(ProtocolError):
        DesktopAction.from_dict({"action": "type_text", "text": "x", "replace": "true"})

    summary = summarize_action(
        DesktopAction(
            kind=ActionKind.TYPE_TEXT, text="sensitive-value", label="sensitive-value", replace=True
        )
    )
    assert summary == {"kind": "type_text", "text_len": 15, "replace": True}
    assert "sensitive-value" not in json.dumps(summary)


@pytest.mark.asyncio
async def test_openai_compat_planner_standard_body_extra_body_and_error_wrapping() -> None:
    captured_bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        assert request.url.path.endswith("/v1/chat/completions")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '{"action": "click", "x": 500, "y": 500, "label": "CONFIRM"}'
                        }
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    rt = VirtualDesktopRuntime()
    frame = rt.capture_frame(1)
    ctx = TurnContext(session_id="s1", revision=1, step=1, goal="Click CONFIRM", frame=frame)

    async with httpx.AsyncClient(transport=transport) as client:
        # Default settings must emit strictly standard OpenAI fields (no non-standard kwargs).
        default_planner = OpenAICompatPlanner(
            ModelSettings(
                provider="openai_compat", base_url="http://mock.local/v1", model="test-vlm"
            ),
            client=client,
        )
        res1 = await default_planner.plan(ctx)
        assert res1.action.kind is ActionKind.CLICK
        assert res1.action.target == NormCoord(500, 500)
        assert "chat_template_kwargs" not in captured_bodies[0]
        assert captured_bodies[0]["model"] == "test-vlm"

        # Explicit extra_body forwards vendor-specific options cleanly.
        extra_planner = OpenAICompatPlanner(
            ModelSettings(
                provider="openai_compat",
                base_url="http://mock.local/v1",
                model="test-vlm",
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            ),
            client=client,
        )
        await extra_planner.plan(ctx)
        assert captured_bodies[1]["chat_template_kwargs"] == {"enable_thinking": False}

    # Non-JSON 200 HTML error page or null message must raise PlannerError (never raw JSONDecodeError).
    for bad_resp in (
        httpx.Response(200, text="<html>bad gateway</html>"),
        httpx.Response(200, json={"choices": [{"message": None}]}),
    ):
        bad_client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _r, r=bad_resp: r))
        try:
            planner = OpenAICompatPlanner(ModelSettings(), client=bad_client)
            with pytest.raises(PlannerError):
                await planner.plan(ctx)
        finally:
            await bad_client.aclose()


@pytest.mark.asyncio
async def test_openai_compat_planner_bounded_schema_retry_recovers_out_of_range_coords() -> None:
    calls: list[dict[str, Any]] = []
    replies = [
        '{"action": "click", "x": 1440, "y": 900}',  # out-of-range pixel coordinates
        '{"action": "click", "x": 500, "y": 500, "label": "CONFIRM"}',
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content.decode("utf-8")))
        idx = min(len(calls) - 1, len(replies) - 1)
        return httpx.Response(200, json={"choices": [{"message": {"content": replies[idx]}}]})

    rt = VirtualDesktopRuntime()
    ctx = TurnContext(
        session_id="s-retry",
        revision=1,
        step=1,
        goal="Click CONFIRM",
        frame=rt.capture_frame(1),
        platform_os="darwin",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        planner = OpenAICompatPlanner(
            ModelSettings(
                provider="openai_compat",
                base_url="http://mock.local/v1",
                model="test-vlm",
                max_parse_retries=1,
            ),
            client=client,
        )
        res = await planner.plan(ctx)
        assert res.action.kind is ActionKind.CLICK
        assert res.action.target == NormCoord(500, 500)
        assert len(calls) == 2
        # Retry includes neutral schema/range feedback and target OS context.
        first_user_text = calls[0]["messages"][1]["content"][0]["text"]
        assert "Target OS: darwin" in first_user_text
        retry_feedback = calls[1]["messages"][-1]["content"]
        assert "[0, 1000]" in retry_feedback

        # Persistently invalid output exhausts retries cleanly and raises PlannerError.
        bad_calls = 0

        def always_bad(_req: httpx.Request) -> httpx.Response:
            nonlocal bad_calls
            bad_calls += 1
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": '{"action":"click","x":9999,"y":0}'}}]},
            )

        bad_client = httpx.AsyncClient(transport=httpx.MockTransport(always_bad))
        try:
            bad_planner = OpenAICompatPlanner(
                ModelSettings(provider="openai_compat", max_parse_retries=1),
                client=bad_client,
            )
            with pytest.raises(PlannerError):
                await bad_planner.plan(ctx)
            assert bad_calls == 2
        finally:
            await bad_client.aclose()


def test_local_desktop_macos_scroll_sign_cursor_sync_and_type_replace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Synthetic CoreGraphics scroll wheel events bypass physical HID Natural Scrolling:
    # canonical delta_y < 0 MUST pass negative wheel1 directly (no double-inversion).
    q_scroll = MagicMock()
    rt_scroll = LocalDesktopRuntime()
    rt_scroll.system = "darwin"
    act_scroll = DesktopAction.from_dict({"action": "scroll", "delta_x": 2, "delta_y": -5})
    with patch.dict(sys.modules, {"Quartz": q_scroll}):
        rec = rt_scroll.dispatch(act_scroll, "s1")
    assert rec.ok is True
    assert q_scroll.CGEventCreateScrollWheelEvent.call_args.args[-2:] == (-5, 2)

    # 2. macOS click synchronizes cursor position via MouseMoved + CGWarpMouseCursorPosition
    # and re-associates physical mouse input so WindowServer cursor stays current without lag.
    q_click = MagicMock()
    rt_click = LocalDesktopRuntime()
    rt_click.system = "darwin"
    rt_click.screen_bounds = lambda: (0, 0, 1280, 720)  # type: ignore[method-assign]
    act_click = DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500))
    with patch.dict(sys.modules, {"Quartz": q_click}):
        rec_click = rt_click.dispatch(act_click, "c1")
    assert rec_click.ok is True
    q_click.CGWarpMouseCursorPosition.assert_called_once_with((640.0, 360.0))
    q_click.CGAssociateMouseAndMouseCursorPosition.assert_called_once_with(True)

    # 3. `type_text` with `replace=True` uses direct atomic xdotool on Linux and verified AppKit on macOS.
    linux_cmds: list[list[str]] = []
    rt_linux = LocalDesktopRuntime()
    rt_linux.system = "linux"
    monkeypatch.setattr(
        "mysky.runtime.desktop.subprocess.run",
        lambda cmd, **_kw: (
            linux_cmds.append(cmd),
            type("P", (), {"returncode": 0, "stdout": ""})(),
        )[1],
    )
    rep_act = DesktopAction(kind=ActionKind.TYPE_TEXT, text="updated", replace=True)
    rec_linux = rt_linux.dispatch(rep_act, "r1")
    assert rec_linux.ok and "replace" in rec_linux.detail
    assert linux_cmds == [
        [
            "xdotool",
            "key",
            "--clearmodifiers",
            "ctrl+a",
            "type",
            "--clearmodifiers",
            "--delay",
            "0",
            "--",
            "updated",
        ]
    ]

    mac_cmds: list[list[str]] = []
    mac_clip = b""
    mac_pb_count = 8
    rt_mac = LocalDesktopRuntime()
    rt_mac.system = "darwin"

    def _mac_run(cmd: list[str], **kw: Any) -> Any:
        nonlocal mac_clip, mac_pb_count
        mac_cmds.append(cmd)
        if cmd[0] == "pbcopy":
            mac_clip = bytes(kw.get("input", b""))
            mac_pb_count += 1
            return type("P", (), {"returncode": 0, "stdout": b""})()
        if cmd[0] == "pbpaste":
            return type("P", (), {"returncode": 0, "stdout": mac_clip})()
        return type("P", (), {"returncode": 0, "stdout": ""})()

    fake_appkit = type(
        "AppKit",
        (),
        {
            "NSPasteboard": type(
                "PB",
                (),
                {
                    "generalPasteboard": staticmethod(
                        lambda: type("P", (), {"changeCount": lambda self: mac_pb_count})()
                    )
                },
            )
        },
    )()
    monkeypatch.setattr("mysky.runtime.desktop.subprocess.run", _mac_run)
    with patch.dict(sys.modules, {"Quartz": MagicMock(), "AppKit": fake_appkit}):
        rec_mac = rt_mac.dispatch(rep_act, "r2")
    assert rec_mac.ok and "replace" in rec_mac.detail
    assert mac_cmds[0] == ["pbcopy"]
    assert mac_cmds[1] == ["pbpaste"]
    assert len(mac_cmds) == 4
    assert 'keystroke "a" using command down' in " ".join(mac_cmds[2])
    assert 'keystroke "v" using command down' in " ".join(mac_cmds[3])
    assert "key code 51" not in " ".join(mac_cmds[2] + mac_cmds[3])

    # 4. Clipboard failure on macOS (or missing AppKit/Quartz Unicode) executes ZERO selection/paste commands.
    fail_cmds: list[list[str]] = []

    def _fail_clip(cmd: list[str], **_kw: Any) -> Any:
        fail_cmds.append(cmd)
        if cmd[0] == "pbcopy":
            raise FileNotFoundError("pbcopy unavailable")
        return type("P", (), {"returncode": 0, "stdout": b""})()

    rt_fail = LocalDesktopRuntime()
    rt_fail.system = "darwin"
    monkeypatch.setattr("mysky.runtime.desktop.subprocess.run", _fail_clip)
    with patch.dict(sys.modules, {"Quartz": MagicMock(), "AppKit": fake_appkit}):
        rec_fail = rt_fail.dispatch(rep_act, "rf")
    assert rec_fail.ok is False
    assert [c[0] for c in fail_cmds] == ["pbcopy"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("os_name", "kind", "mode"),
    [
        ("darwin", ActionKind.SCROLL, "cancel"),
        ("darwin", ActionKind.SCROLL, "focus"),
        ("darwin", ActionKind.TYPE_TEXT, "cancel"),
        ("darwin", ActionKind.TYPE_TEXT, "focus"),
    ],
)
async def test_pre_dispatch_prep_blocks_scroll_and_replace_on_cancel_or_protected_focus(
    os_name: str,
    kind: ActionKind,
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from mysky.client.controller import MySkyController, _DispatchOutcome, _RunToken
    from mysky.config import AppSettings
    from mysky.runtime.base import WindowInfo

    trace: list[str] = []
    focus_title = "Editor"

    class _TraceRt(LocalDesktopRuntime):
        def screen_bounds(self) -> tuple[int, int, int, int]:
            nonlocal focus_title
            trace.append("bounds")
            if kind is ActionKind.SCROLL:
                if mode == "cancel":
                    ctrl.cancel()
                else:
                    focus_title = "1Password"
            return (0, 0, 1280, 720)

        def foreground_window(self) -> WindowInfo:
            trace.append("focus")
            return WindowInfo(title=focus_title)

        def pointer_position(self) -> tuple[int, int] | None:
            return (50, 50)

    rt = _TraceRt()
    rt.system = os_name
    ctrl = MySkyController(rt, AppSettings())
    tok = _RunToken(1, asyncio.get_running_loop(), guard=ctrl.guard)
    ctrl._active_token = tok

    clip_buf = b""
    pb_gen = 10

    def _fake_run(cmd: list[str], **kw: Any) -> Any:
        nonlocal focus_title, clip_buf, pb_gen
        if cmd[0] == "pbpaste":
            trace.append("readback")
            return type("P", (), {"returncode": 0, "stdout": clip_buf})()
        if cmd[0] == "pbcopy":
            trace.append(cmd[0])
            if "input" in kw:
                clip_buf = bytes(kw["input"])
            pb_gen += 1
            if mode == "cancel":
                ctrl.cancel()
            else:
                focus_title = "1Password"
            return type("P", (), {"returncode": 0, "stdout": ""})()
        trace.append(f"INPUT:{cmd[0]}")
        return type("P", (), {"returncode": 0, "stdout": ""})()

    fake_appkit = type(
        "AppKit",
        (),
        {
            "NSPasteboard": type(
                "PB",
                (),
                {
                    "generalPasteboard": staticmethod(
                        lambda: type("P", (), {"changeCount": lambda self: pb_gen})()
                    )
                },
            )
        },
    )()
    q_mock = MagicMock()
    q_mock.CGEventPost.side_effect = lambda *_a: trace.append("INPUT:wheel")
    act = (
        DesktopAction(kind=ActionKind.SCROLL, target=NormCoord(500, 500), delta_y=-2)
        if kind is ActionKind.SCROLL
        else DesktopAction(kind=ActionKind.TYPE_TEXT, text="new", replace=True)
    )
    monkeypatch.setattr("mysky.runtime.desktop.subprocess.run", _fake_run)
    monkeypatch.setattr("mysky.runtime.desktop.shutil.which", lambda name: f"/usr/bin/{name}")
    with patch.dict(sys.modules, {"Quartz": q_mock, "AppKit": fake_appkit}):
        outcome, rec, _ = await asyncio.to_thread(
            ctrl._safe_dispatch_sync, act, "a1", "Editor", tok
        )
    assert rec is None
    assert outcome is (_DispatchOutcome.CANCELLED if mode == "cancel" else _DispatchOutcome.BLOCKED)
    assert not any(t.startswith("INPUT:") for t in trace), f"{os_name}/{kind}/{mode}: {trace}"


@pytest.mark.asyncio
async def test_openai_compat_planner_empty_response_retry_uses_non_empty_assistant_placeholder() -> (
    None
):
    sent: list[dict[str, Any]] = []
    replies = ["", '{"action": "done", "reason": "ok"}']

    def _handler(req: httpx.Request) -> httpx.Response:
        sent.append(json.loads(req.content.decode("utf-8")))
        idx = min(len(sent) - 1, len(replies) - 1)
        return httpx.Response(200, json={"choices": [{"message": {"content": replies[idx]}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        planner = OpenAICompatPlanner(ModelSettings(max_parse_retries=1), client=client)
        res = await planner.plan(
            TurnContext("s-empty", 1, 1, "test", VirtualDesktopRuntime().capture_frame(1))
        )
    assert res.action.kind is ActionKind.DONE
    assert sent[1]["messages"][-2]["role"] == "assistant"
    assert sent[1]["messages"][-2]["content"] == "(empty response)"
