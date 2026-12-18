"""Generic OpenAI-compatible multimodal chat-completions vision-action planner."""

from __future__ import annotations

import base64
import json
import time
from typing import Any

import httpx

from ..config import ModelSettings
from ..protocol import ProtocolError, parse_action_payload
from .base import PlannerError, PlannerResult, TurnContext, VisionPlanner

SYSTEM_PROMPT = (
    "You are MySky, a precise real-time desktop vision-action controller. "
    "Given the current desktop screenshot and user goal, output exactly ONE atomic action "
    "as a single JSON object with no markdown commentary.\n"
    "Normalized coordinate system: x and y are integers in [0, 1000] where (0,0) is top-left "
    "and (1000,1000) is bottom-right.\n"
    "Allowed actions:\n"
    '- {"action":"click","x":500,"y":500,"label":"short target name"}\n'
    '- {"action":"double_click","x":500,"y":500}\n'
    '- {"action":"right_click","x":500,"y":500}\n'
    '- {"action":"drag","x":100,"y":100,"end_x":400,"end_y":400}\n'
    '- {"action":"scroll","delta_y":-3}\n'
    '- {"action":"type_text","text":"..."}\n'
    '- {"action":"hotkey","keys":["cmd","l"]}\n'
    '- {"action":"open_app","text":"AppName or https://..."}\n'
    '- {"action":"wait","duration_ms":500}\n'
    '- {"action":"annotate","x":500,"y":500,"label":"..."}\n'
    '- {"action":"ask","reason":"clarifying question"}\n'
    '- {"action":"done","reason":"verified completion summary"}\n'
)


class OpenAICompatPlanner(VisionPlanner):
    """Stateless vision-action planner targeting any OpenAI-compatible `/chat/completions` API."""

    def __init__(self, settings: ModelSettings, *, client: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        self.model_name = settings.model
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=settings.timeout_s)

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def build_request_body(self, ctx: TurnContext) -> dict[str, Any]:
        b64_img = base64.b64encode(ctx.frame.jpeg_bytes).decode("ascii")
        user_lines = [
            f"Goal: {ctx.goal}",
            f"Step: {ctx.step}",
            f"Foreground window: {ctx.frame.window_title or 'unknown'}",
        ]
        if ctx.extra_instructions:
            user_lines.append(f"Constraints: {ctx.extra_instructions}")
        if ctx.history:
            compact_hist = json.dumps(list(ctx.history[-6:]), ensure_ascii=False)
            user_lines.append(f"Recent receipts: {compact_hist}")
        user_lines.append("Respond with exactly one JSON action object.")

        body: dict[str, Any] = {
            "model": self.settings.model,
            "temperature": self.settings.temperature,
            "max_tokens": self.settings.max_tokens,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "\n".join(user_lines)},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                        },
                    ],
                },
            ],
        }
        # Only forward optional vendor-specific fields when explicitly configured via extra_body.
        for key, value in self.settings.extra_body.items():
            if key not in {"model", "messages"}:
                body[key] = value
        return body

    async def plan(self, ctx: TurnContext) -> PlannerResult:
        t0 = time.perf_counter()
        endpoint = self.settings.base_url.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"

        try:
            resp = await self._client.post(
                endpoint, headers=headers, json=self.build_request_body(ctx)
            )
            resp.raise_for_status()
            payload = resp.json()
            if not isinstance(payload, dict):
                raise PlannerError("Vision backend returned non-object JSON payload")
            choices = payload.get("choices")
            if not isinstance(choices, list) or not choices:
                raise PlannerError("Vision backend returned empty choices")
            first_choice = choices[0]
            if not isinstance(first_choice, dict):
                raise PlannerError("Vision backend choice entry must be an object")
            message = first_choice.get("message")
            if not isinstance(message, dict):
                raise PlannerError("Vision backend choice missing message object")
            raw_content = message.get("content", "")
        except PlannerError:
            raise
        except (httpx.HTTPError, ValueError, TypeError, AttributeError, KeyError) as exc:
            raise PlannerError(f"Vision backend request failed: {exc}") from exc

        if isinstance(raw_content, list):
            raw_content = "".join(
                str(part.get("text", "")) for part in raw_content if isinstance(part, dict)
            )
        raw_text = str(raw_content or "").strip()

        try:
            action = parse_action_payload(raw_text)
        except ProtocolError as exc:
            raise PlannerError(f"Model produced invalid action JSON: {exc}") from exc

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return PlannerResult(
            action=action,
            latency_ms=elapsed_ms,
            model=self.settings.model,
            raw_text=raw_text,
        )
