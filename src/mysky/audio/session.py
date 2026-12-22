"""Non-blocking streaming audio transcription coordinator for WebSocket sessions.

Decouples incoming PCM/control ingestion from ASR inference latency:
- `speech_start` and `barge_in` events are emitted immediately without waiting for ASR.
- `utterance_partial` events run asynchronously in latest-only coalesced mode so slow
  or backlogged partial transcriptions never stall audio reception, and stale partials
  for already-finalized or reset utterances are discarded.
- `utterance_end` events run in strict FIFO order on a background worker so finalized
  chunks preserve ordering while keeping WebSocket ingestion responsive.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import WebSocketDisconnect

from .asr import ASRBackend
from .pipeline import AudioEvent, is_stop_phrase, should_suppress_transcript

SendJsonFn = Callable[[dict[str, Any]], Awaitable[None]]


class AudioStreamSession:
    """Coordinates non-blocking partial and FIFO final ASR emissions for one audio WebSocket."""

    def __init__(
        self,
        *,
        send_json: SendJsonFn,
        asr: ASRBackend | None,
        sample_rate: int,
    ) -> None:
        self._send_json = send_json
        self._asr = asr
        self._sample_rate = max(8000, int(sample_rate))
        self._generation: int = 0
        self._closed: bool = False
        self._partial_task: asyncio.Task[None] | None = None
        self._active_partial_key: tuple[int, int] | None = None
        self._pending_partial: tuple[AudioEvent, int] | None = None
        self._finalized_chunks: set[tuple[int, int]] = set()
        self._final_queue: asyncio.Queue[tuple[AudioEvent, bool] | None] = asyncio.Queue()
        self._final_worker: asyncio.Task[None] | None = None
        self._retired_tasks: set[asyncio.Task[None]] = set()

    def _retire_partial_task(self) -> None:
        task = self._partial_task
        self._partial_task = None
        self._active_partial_key = None
        if task is None or task.done():
            return
        self._retired_tasks.add(task)
        task.add_done_callback(self._retired_tasks.discard)
        task.cancel()

    def _ensure_final_worker(self) -> None:
        if self._final_worker is None or self._final_worker.done():
            self._final_worker = asyncio.create_task(self._final_worker_loop())

    def on_reset(self) -> None:
        """Invalidate in-flight and queued partials when the audio pipeline resets."""
        self._generation += 1
        self._pending_partial = None
        self._retire_partial_task()

    async def emit(self, ev: AudioEvent, *, active: bool) -> None:
        if self._closed:
            return
        if ev.kind in {"speech_start", "barge_in"}:
            await self._send_json(
                {
                    "type": ev.kind,
                    "rms": round(ev.rms, 5),
                    "vad_prob": round(ev.vad_prob, 3),
                    "snr_ratio": round(ev.snr_ratio, 2),
                    "utterance_id": ev.utterance_id,
                }
            )
            return

        if ev.kind == "utterance_partial":
            if self._asr is None or not ev.pcm16:
                return
            key = (ev.utterance_id, ev.chunk_index)
            if key in self._finalized_chunks:
                return
            gen = self._generation
            if self._partial_task is not None and not self._partial_task.done():
                # Latest-only coalescing: replace any unstarted older partial window.
                self._pending_partial = (ev, gen)
                return
            self._partial_task = asyncio.create_task(self._run_partial(ev, gen))
            # Brief event-loop ticks let zero-latency in-memory mocks resolve deterministically
            # in synthetic bursts while returning immediately for real HTTP or threaded ONNX I/O.
            for _ in range(3):
                if self._partial_task is None or self._partial_task.done():
                    break
                await asyncio.sleep(0)
            return

        if ev.kind == "utterance_end":
            key = (ev.utterance_id, ev.chunk_index)
            self._finalized_chunks.add(key)
            if len(self._finalized_chunks) > 256:
                cutoff = ev.utterance_id - 128
                self._finalized_chunks = {k for k in self._finalized_chunks if k[0] >= cutoff}
            if self._pending_partial is not None:
                pend_ev, _ = self._pending_partial
                if (
                    (pend_ev.utterance_id, pend_ev.chunk_index) == key
                    or pend_ev.utterance_id < ev.utterance_id
                ):
                    self._pending_partial = None
            if self._active_partial_key == key:
                self._retire_partial_task()
            self._ensure_final_worker()
            await self._final_queue.put((ev, active))
            for _ in range(3):
                if self._final_queue.empty():
                    break
                await asyncio.sleep(0)

    async def _run_partial(self, ev: AudioEvent, gen: int) -> None:
        current_ev: AudioEvent | None = ev
        current_gen = gen
        while current_ev is not None and not self._closed:
            key = (current_ev.utterance_id, current_ev.chunk_index)
            self._active_partial_key = key
            try:
                if (
                    self._asr is not None
                    and current_gen == self._generation
                    and key not in self._finalized_chunks
                ):
                    partial_text = await self._asr.transcribe(
                        current_ev.pcm16, sample_rate=self._sample_rate
                    )
                    if (
                        partial_text
                        and not self._closed
                        and current_gen == self._generation
                        and key not in self._finalized_chunks
                    ):
                        await self._send_json(
                            {
                                "type": "transcript.partial",
                                "text": partial_text,
                                "bytes": len(current_ev.pcm16),
                                "chunk_index": current_ev.chunk_index,
                                "utterance_id": current_ev.utterance_id,
                                "audio_incomplete": bool(getattr(current_ev, "damaged", False)),
                            }
                        )
            except (WebSocketDisconnect, RuntimeError):
                return
            except Exception:
                # Interim partial errors degrade silently without disrupting final transcription.
                pass
            finally:
                if self._active_partial_key == key:
                    self._active_partial_key = None

            pending = self._pending_partial
            self._pending_partial = None
            if pending is None:
                return
            next_ev, next_gen = pending
            next_key = (next_ev.utterance_id, next_ev.chunk_index)
            if next_gen != self._generation or next_key in self._finalized_chunks:
                return
            current_ev = next_ev
            current_gen = next_gen

    async def _final_worker_loop(self) -> None:
        while not self._closed:
            item = await self._final_queue.get()
            if item is None:
                return
            ev, active = item
            try:
                await self._emit_utterance_end(ev, active)
            except (WebSocketDisconnect, RuntimeError):
                return

    async def _emit_utterance_end(self, ev: AudioEvent, active: bool) -> None:
        transcript = ""
        if self._asr is not None and ev.pcm16:
            try:
                transcript = await self._asr.transcribe(ev.pcm16, sample_rate=self._sample_rate)
            except WebSocketDisconnect:
                raise
            except Exception as exc:
                await self._send_json(
                    {
                        "type": "transcript.error",
                        "detail": f"ASR backend failed ({type(exc).__name__})",
                        "bytes": len(ev.pcm16),
                        "utterance_id": ev.utterance_id,
                    }
                )
                return
        suppressed = bool(
            transcript
            and ev.chunk_index == 0
            and not ev.truncated
            and should_suppress_transcript(transcript, active=active)
        )
        if suppressed:
            transcript = ""
        await self._send_json(
            {
                "type": "transcript.final",
                "text": transcript,
                "is_stop": False if suppressed else is_stop_phrase(transcript),
                "suppressed": suppressed,
                "bytes": len(ev.pcm16),
                "reason": ev.reason or "silence",
                "chunk_index": ev.chunk_index,
                "chunk_truncated": bool(ev.truncated),
                "utterance_id": ev.utterance_id,
                "audio_incomplete": bool(getattr(ev, "damaged", False)),
            }
        )

    async def close(self) -> None:
        """Cancel and await all background transcription tasks cleanly on socket teardown."""
        self._closed = True
        self._pending_partial = None
        tasks: list[asyncio.Task[None]] = []
        if self._partial_task is not None and not self._partial_task.done():
            tasks.append(self._partial_task)
        self._partial_task = None
        self._active_partial_key = None
        if self._final_worker is not None and not self._final_worker.done():
            tasks.append(self._final_worker)
        self._final_worker = None
        tasks.extend(t for t in list(self._retired_tasks) if not t.done())
        for task in tasks:
            task.cancel()
        if tasks:
            with contextlib.suppress(BaseException):
                await asyncio.gather(*tasks, return_exceptions=True)
        self._retired_tasks.clear()
