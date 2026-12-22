"""Pluggable ASR backend interfaces (HTTP OpenAI-compatible, local SenseVoice ONNX, Mock)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import importlib.util
import io
import os
import pathlib
import re
import threading
import wave
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import httpx
import numpy as np

_SENSEVOICE_TAG_RE = re.compile(r"<\|[^|>]+\|>")
_NON_SPEECH_EVENTS: frozenset[str] = frozenset(
    {"bgm", "applause", "laughter", "crying", "sneeze", "cough"}
)


def pcm16_to_wav_bytes(pcm16: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16)
    return buf.getvalue()


def strip_sensevoice_tags(text: str) -> str:
    """Remove inline SenseVoice metadata tokens (`<|zh|>`, `<|NEUTRAL|>`, etc.)."""
    return _SENSEVOICE_TAG_RE.sub("", text or "").strip()


def _model_files_in_dir(directory: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path] | None:
    if not directory.is_dir():
        return None
    tokens = directory / "tokens.txt"
    if not tokens.is_file():
        return None
    for candidate in ("model.int8.onnx", "model.onnx"):
        model_path = directory / candidate
        if model_path.is_file():
            return model_path, tokens
    return None


def _default_model_cache_root() -> pathlib.Path:
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = pathlib.Path(xdg).expanduser() if xdg else pathlib.Path.home() / ".cache"
    return base / "mysky" / "models"


def resolve_local_sensevoice_files(model_dir: str = "") -> tuple[pathlib.Path, pathlib.Path] | None:
    """Locate SenseVoice ONNX (`model.int8.onnx` or `model.onnx`) and `tokens.txt` on disk."""
    roots: list[pathlib.Path] = []
    if model_dir.strip():
        roots.append(pathlib.Path(model_dir.strip()).expanduser())
    else:
        roots.append(_default_model_cache_root())

    for root in roots:
        direct = _model_files_in_dir(root)
        if direct is not None:
            return direct
        if not root.is_dir():
            continue
        children = sorted(
            (p for p in root.iterdir() if p.is_dir()),
            key=lambda p: (0 if "sense" in p.name.lower() else 1, p.name),
        )
        for child in children:
            found = _model_files_in_dir(child)
            if found is not None:
                return found
    return None


def probe_local_asr_status(model_dir: str = "") -> tuple[bool, str]:
    """Check whether local `sherpa-onnx` SenseVoice runtime and model weights are installed."""
    if importlib.util.find_spec("sherpa_onnx") is None:
        return (
            False,
            "未安装 sherpa-onnx（运行 pip install 'mysky[local-asr]'，或在设置里切回远端网关识别）",
        )
    if resolve_local_sensevoice_files(model_dir) is None:
        return (
            False,
            "未找到本机 SenseVoice 模型文件（请放到 ~/.cache/mysky/models/ 或设置 MYSKY_LOCAL_ASR_MODEL_DIR）",
        )
    return True, "ready"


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


class SenseVoiceLocalASRBackend(ASRBackend):
    """On-device SenseVoiceSmall INT8 ONNX recognizer powered by optional `sherpa-onnx`.

    Runs model loading and inference on a dedicated single-thread executor so the FastAPI
    event loop stays responsive during real-time streaming audio partials and barge-in.
    """

    def __init__(
        self,
        *,
        model_dir: str = "",
        language: str = "auto",
        num_threads: int = 0,
        use_itn: bool = True,
        allowed_languages: frozenset[str] | None = None,
        recognizer_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.model_dir = model_dir.strip()
        self.language = (language or "auto").strip().lower() or "auto"
        cpu_count = os.cpu_count() or 2
        auto_threads = min(4, max(2, cpu_count // 2)) if cpu_count >= 2 else 1
        self.num_threads = (
            max(1, min(8, int(num_threads))) if int(num_threads) > 0 else auto_threads
        )
        self.use_itn = bool(use_itn)
        self.allowed_languages = allowed_languages
        self._recognizer_factory = recognizer_factory
        self._recognizer: Any | None = None
        self._load_lock = threading.Lock()
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="mysky-local-asr"
        )
        self._closed = False

    def _ensure_loaded_sync(self) -> Any:
        if self._recognizer is not None:
            return self._recognizer
        with self._load_lock:
            if self._recognizer is not None:
                return self._recognizer
            files = resolve_local_sensevoice_files(self.model_dir)
            if files is None:
                raise RuntimeError(
                    "未找到本机 SenseVoice 模型文件（请放到 ~/.cache/mysky/models/ 或设置 MYSKY_LOCAL_ASR_MODEL_DIR）"
                )
            model_path, tokens_path = files
            factory = self._recognizer_factory
            if factory is None:
                try:
                    import sherpa_onnx
                except ImportError as exc:
                    raise RuntimeError(
                        "未安装 sherpa-onnx（运行 pip install 'mysky[local-asr]'，或在设置里切回远端网关识别）"
                    ) from exc
                factory = sherpa_onnx.OfflineRecognizer.from_sense_voice
            lang_arg = "" if self.language == "auto" else self.language
            self._recognizer = factory(
                model=str(model_path),
                tokens=str(tokens_path),
                num_threads=self.num_threads,
                language=lang_arg,
                use_itn=self.use_itn,
            )
            return self._recognizer

    def _decode_sync(self, pcm16: bytes, sample_rate: int) -> str:
        usable = len(pcm16) - (len(pcm16) % 2)
        if usable <= 0:
            return ""
        samples = np.frombuffer(pcm16[:usable], dtype="<i2").astype(np.float32) / 32768.0
        # Guard against dead-silence hallucinations emitted by SenseVoice INT8 on zero/near-zero buffers.
        if samples.size == 0 or float(np.sqrt(np.mean(samples * samples))) < 0.003:
            return ""
        rec = self._ensure_loaded_sync()
        stream = rec.create_stream()
        stream.accept_waveform(sample_rate, samples)
        rec.decode_stream(stream)
        res = stream.result
        raw_lang = strip_sensevoice_tags(str(getattr(res, "lang", "") or "")).lower()
        raw_lang_tag = str(getattr(res, "lang", "") or "").strip().lower()
        raw_event = str(getattr(res, "event", "") or "").strip().lower()
        if "nospeech" in raw_lang_tag:
            return ""
        if any(ev in raw_event for ev in _NON_SPEECH_EVENTS):
            return ""
        if self.allowed_languages is not None:
            detected = raw_lang or raw_lang_tag.strip("<|> ")
            if detected and detected not in self.allowed_languages:
                return ""
        return strip_sensevoice_tags(str(getattr(res, "text", "") or ""))

    async def ensure_ready(self) -> None:
        """Eagerly validate and load the local ONNX recognizer on the worker thread."""
        if self._closed:
            raise RuntimeError("Local ASR backend is closed")
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, self._ensure_loaded_sync)

    async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
        if self._closed or not pcm16:
            return ""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor, self._decode_sync, pcm16, max(8000, int(sample_rate))
        )

    async def close(self) -> None:
        self._closed = True
        self._executor.shutdown(wait=False, cancel_futures=True)
