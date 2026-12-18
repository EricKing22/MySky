"""Unit tests for `OpenAICompatPlanner` and `VirtualDesktopRuntime`."""

from __future__ import annotations

import json

import httpx
import pytest

from mysky.config import ModelSettings
from mysky.protocol import ActionKind, DesktopAction, NormCoord
from mysky.providers import OpenAICompatPlanner, PlannerError, TurnContext
from mysky.runtime import VirtualDesktopRuntime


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
