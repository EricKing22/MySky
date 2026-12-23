"""Generic OpenAI-compatible multimodal chat-completions vision-action planner."""

from __future__ import annotations

import base64
import json
import time
from typing import Any

import httpx

from ..config import ModelSettings
from ..protocol import (
    DEFAULT_AX_TREE_HEADER,
    ProtocolError,
    parse_action_payload,
    sanitize_ax_tree_for_prompt,
)
from .base import PlannerError, PlannerResult, TurnContext, VisionPlanner

SYSTEM_PROMPT = (
    "You are MySky, a precise real-time desktop vision-action controller. "
    "Given the current desktop screenshot and user goal, output exactly ONE atomic action "
    "as a single JSON object with no markdown commentary.\n"
    "Normalized coordinate system: x and y are integers in [0, 1000] where (0,0) is top-left "
    "and (1000,1000) is bottom-right.\n"
    "Canonical scroll convention: delta_y < 0 scrolls DOWN (revealing lower page content), "
    "delta_y > 0 scrolls UP; delta_x < 0 scrolls LEFT, delta_x > 0 scrolls RIGHT. Include x,y "
    "inside the scrollable pane when scrolling.\n"
    'Text input convention: set "replace": true on type_text to select-all and clear the '
    "focused field before pasting; omit or set false to insert at the current caret. For "
    'newline-then-type requests, emit hotkey ["enter"] before type_text.\n'
    "Completion & receipts: check Recent actions & receipts before acting; once requested text "
    'has been typed or the goal is visibly complete, immediately emit {"action":"done",...} '
    "instead of repeating type_text or scroll.\n"
    "Keyboard convention: use standard OS modifiers (`cmd` on macOS/darwin, `ctrl` on Linux/Windows) "
    "and prefer unambiguous shortcuts when safer than clicking small adjacent controls.\n"
    'Risk tagging: set "risk": "destructive" on ANY irreversible or high-impact mutating action '
    "(deleting/clearing/erasing data, uninstalling, revoking/closing accounts or windows/tabs, "
    "submitting payments/orders/transfers, sending external messages, or confirming destructive "
    "warning dialogs even when the button itself is only labeled 'OK'/'确定' or an icon); omit "
    '"risk" or set "safe" for reversible navigation. Always include the visible target text in '
    '"label" for click/double_click.\n'
    "Allowed actions:\n"
    '- {"action":"click","x":500,"y":500,"label":"short target name","risk":"safe"}\n'
    '- {"action":"double_click","x":500,"y":500,"label":"short target name"}\n'
    '- {"action":"right_click","x":500,"y":500}\n'
    '- {"action":"drag","x":100,"y":100,"end_x":400,"end_y":400}\n'
    '- {"action":"scroll","x":500,"y":500,"delta_y":-3} (down) or '
    '{"action":"scroll","x":500,"y":500,"delta_y":3} (up)\n'
    '- {"action":"type_text","text":"...","replace":false}\n'
    '- {"action":"hotkey","keys":["cmd","l"]}\n'
    '- {"action":"open_app","text":"AppName or https://..."} (on macOS prefer canonical English '
    'app names like "Google Chrome", "Notes", "WeChat", or https://... URLs for web services)\n'
    '- {"action":"wait","duration_ms":500}\n'
    '- {"action":"annotate","x":500,"y":500,"label":"..."}\n'
    '- {"action":"ask","reason":"clarifying question"}\n'
    '- {"action":"done","reason":"verified completion summary"}\n'
)

AX_TREE_SYSTEM_ADDENDUM = (
    "Accessibility tree guidance: when a Foreground UI accessibility tree is provided, "
    "prefer its normalized [0, 1000] control centers for clicking or focusing matching UI elements, "
    "and always cross-check them against the screenshot.\n"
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
        ax_tree = sanitize_ax_tree_for_prompt(ctx.frame.ax_tree)
        system_prompt = SYSTEM_PROMPT + AX_TREE_SYSTEM_ADDENDUM if ax_tree else SYSTEM_PROMPT
        user_lines = [
            f"Goal: {ctx.goal}",
            f"Step: {ctx.step}",
            f"Foreground window: {ctx.frame.window_title or 'unknown'}",
        ]
        if ctx.platform_os:
            user_lines.append(f"Target OS: {ctx.platform_os}")
        steering = ctx.steering_text.strip()
        if steering:
            user_lines.append(f"Live user steering: {steering}")
        if ctx.extra_instructions:
            user_lines.append(f"Constraints: {ctx.extra_instructions}")
        if ax_tree:
            user_lines.append(f"{DEFAULT_AX_TREE_HEADER}\n{ax_tree}")
        if ctx.history:
            hist_limit = 4 if ctx.streaming_partial else 6
            compact_hist = json.dumps(list(ctx.history[-hist_limit:]), ensure_ascii=False)
            user_lines.append(f"Recent actions & receipts: {compact_hist}")
        if ctx.streaming_partial:
            user_lines.append(f"[Live streaming speech — user is STILL speaking]: {ctx.goal}")
            user_lines.append(
                "The user has NOT finished speaking yet. If the spoken fragment is still "
                "incomplete, ambiguous, or only a pause/negation without a concrete target, "
                'emit {"action":"wait","duration_ms":500,"reason":"incomplete_speech"} to wait '
                "and keep listening. ONLY if a clear, unambiguous, non-destructive target action "
                "is already named in the partial speech, emit that single JSON action object now."
            )
        user_lines.append("Respond with exactly one JSON action object.")

        body: dict[str, Any] = {
            "model": self.settings.model,
            "temperature": self.settings.temperature,
            "max_tokens": self.settings.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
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

    async def _request_raw_text(
        self, endpoint: str, headers: dict[str, str], body: dict[str, Any]
    ) -> str:
        try:
            resp = await self._client.post(endpoint, headers=headers, json=body)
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
        return str(raw_content or "").strip()

    async def plan(self, ctx: TurnContext) -> PlannerResult:
        t0 = time.perf_counter()
        endpoint = self.settings.base_url.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"

        body = self.build_request_body(ctx)
        max_attempts = 1 + max(0, int(self.settings.max_parse_retries))
        last_exc: ProtocolError | None = None
        raw_text = ""

        for attempt in range(max_attempts):
            raw_text = await self._request_raw_text(endpoint, headers, body)
            try:
                action = parse_action_payload(raw_text)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return PlannerResult(
                    action=action,
                    latency_ms=elapsed_ms,
                    model=self.settings.model,
                    raw_text=raw_text,
                )
            except ProtocolError as exc:
                last_exc = exc
                if attempt + 1 >= max_attempts:
                    break
                # Append bounded neutral schema/range feedback for self-correction.
                body = dict(body)
                messages = list(body["messages"])
                assistant_snippet = raw_text[:400].strip() or "(empty response)"
                messages.append({"role": "assistant", "content": assistant_snippet})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Schema validation error: {exc}. "
                            "Respond with ONLY one valid mysky.v1 JSON action object using "
                            "integer coordinates in [0, 1000] and no surrounding prose."
                        ),
                    }
                )
                body["messages"] = messages

        raise PlannerError(f"Model produced invalid action JSON: {last_exc}") from last_exc
