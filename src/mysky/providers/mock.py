"""Deterministic scripted vision planner for offline E2E verification."""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Sequence

from ..protocol import ActionKind, DesktopAction, NormCoord
from .base import PlannerResult, TurnContext, VisionPlanner


class ScriptedPlanner(VisionPlanner):
    """Returns a deterministic per-step sequence of actions without cross-session state bleed."""

    def __init__(
        self, actions: Sequence[DesktopAction] | None = None, *, max_history: int = 32
    ) -> None:
        self.model_name = "mock-scripted"
        self._actions = list(
            actions
            or [
                DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM"),
                DesktopAction(kind=ActionKind.DONE, reason="Target confirmed"),
            ]
        )
        self.seen_turns: deque[tuple[str, int, int, str]] = deque(maxlen=max(1, max_history))

    async def plan(self, ctx: TurnContext) -> PlannerResult:
        self.seen_turns.append((ctx.session_id, ctx.revision, ctx.step, ctx.goal))
        idx = max(0, ctx.step - 1)
        action = self._actions[min(idx, len(self._actions) - 1)]
        return PlannerResult(
            action=action,
            latency_ms=1.0,
            model=self.model_name,
            raw_text=json.dumps(action.to_dict(), ensure_ascii=False),
        )
