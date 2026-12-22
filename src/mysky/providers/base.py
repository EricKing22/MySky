"""Abstract vision-action planner contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from ..protocol import DesktopAction, FrameRecord, NormCoord


class PlannerError(RuntimeError):
    """Raised when the backing model fails or returns an invalid action."""


@dataclass(frozen=True)
class TurnContext:
    session_id: str
    revision: int
    step: int
    goal: str
    frame: FrameRecord
    history: tuple[dict[str, Any], ...] = ()
    extra_instructions: str = ""
    utterance_id: str = ""
    audio_pcm16: bytes | None = None
    platform_os: str = ""
    duplex_mode: str = ""
    steering_text: str = ""
    passive_frame: bool = False
    last_pointer_coord: NormCoord | None = None
    suppress_unchanged_warning: bool = False


@dataclass(frozen=True)
class PlannerResult:
    action: DesktopAction
    latency_ms: float
    model: str
    raw_text: str = ""


class VisionPlanner(ABC):
    """Extension point for plugging any vision-action or multimodal model into MySky.

    Subclasses only need to implement `plan()`. Stateful planners (e.g. session caches
    or persistent connections) may also override `on_revision_reset()`, `on_session_close()`,
    and `close()`.
    """

    model_name: str = "unknown"

    @abstractmethod
    async def plan(self, ctx: TurnContext) -> PlannerResult:
        """Propose a single canonical `DesktopAction` for the given screen turn."""
        raise NotImplementedError

    def supported_duplex_modes(self) -> tuple[str, ...]:
        """Return dynamically selectable duplex modes supported by this planner (empty if N/A)."""
        return ()

    def default_duplex_mode(self) -> str:
        """Return the default duplex mode when `supported_duplex_modes()` is non-empty."""
        return ""

    def supports_persistent_stream(self) -> bool:
        """Return True when this planner maintains persistent per-session streams."""
        return False

    def supports_native_audio_stream(self) -> bool:
        """Return True when this planner supports native PCM16 audio streaming turns."""
        return False

    async def push_video_frame(self, session_id: str, frame: FrameRecord) -> bool:
        """Feed a live desktop frame into a persistent multimodal session ring buffer."""
        return False

    async def stream_audio_turn(
        self,
        ctx: TurnContext,
        *,
        pcm16: bytes,
        sample_rate_hz: int = 16000,
    ) -> tuple[str, PlannerResult | None]:
        """Stream a spoken PCM16 utterance natively and return `(transcript, result_or_none)`."""
        raise PlannerError("Native audio streaming is not supported by this planner")

    async def cancel_inflight(self, session_id: str) -> None:
        """Best-effort cancellation of any in-flight generation for `session_id`."""
        return None

    def on_revision_reset(self, session_id: str, revision: int) -> None:
        """Hook invoked when a session starts a new goal or cancels an active one."""
        return None

    def on_session_close(self, session_id: str) -> None:
        """Hook invoked when a gateway WebSocket session disconnects."""
        return None

    async def close(self) -> None:
        """Release HTTP clients or background resources during gateway shutdown."""
        return None
