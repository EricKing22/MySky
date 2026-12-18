"""Pluggable ASR backend interfaces (HTTP OpenAI-compatible transcription + Mock)."""

from __future__ import annotations

import io
import wave
from abc import ABC, abstractmethod

import httpx


def pcm16_to_wav_bytes(pcm16: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16)
    return buf.getvalue()


class ASRBackend(ABC):
    @abstractmethod
    async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
        raise NotImplementedError

    async def close(self) -> None:
        return None


class MockASRBackend(ASRBackend):
    def __init__(self, responses: list[str] | None = None) -> None:
        self._responses = list(responses or ["click confirm"])
        self._idx = 0

    async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
        if not pcm16:
            return ""
        text = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return text


class HttpASRBackend(ASRBackend):
    """Calls any OpenAI-compatible `/v1/audio/transcriptions` endpoint configured via env."""

    def __init__(
        self,
        endpoint_url: str,
        *,
        api_key: str = "",
        model: str = "whisper-1",
        timeout_s: float = 15.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.endpoint_url = endpoint_url
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_s)

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
        if not pcm16:
            return ""
        wav_data = pcm16_to_wav_bytes(pcm16, sample_rate=sample_rate)
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        files = {"file": ("utterance.wav", wav_data, "audio/wav")}
        data = {"model": self.model}
        resp = await self._client.post(self.endpoint_url, headers=headers, files=files, data=data)
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, dict):
            raise ValueError("ASR backend returned non-object JSON payload")
        return str(payload.get("text") or "").strip()
