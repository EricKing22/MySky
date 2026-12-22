"""Pluggable ASR backend interfaces (HTTP OpenAI-compatible, local SenseVoice ONNX, Mock)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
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
_MIN_SENSEVOICE_MODEL_BYTES = 1_000_000
_MIN_SENSEVOICE_TOKEN_LINES = 1000
_MISSING_SHERPA_ONNX_MSG = (
    "未安装 sherpa-onnx（运行 pip install 'mysky[local-asr]'，或在设置里切回远端网关识别）"
)
_INCOMPLETE_SENSEVOICE_MODEL_MSG = "本机 SenseVoice 模型或词表文件不完整（请重新下载完整模型到 ~/.cache/mysky/models/ 或检查 MYSKY_LOCAL_ASR_MODEL_DIR）"
_CLOSED_SENTINEL: Any = object()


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
    try:
        if not directory.is_dir():
            return None
        tokens = directory / "tokens.txt"
        if not tokens.is_file() or tokens.stat().st_size <= 0:
            return None
        for candidate in ("model.int8.onnx", "model.onnx"):
            model_path = directory / candidate
            if model_path.is_file() and model_path.stat().st_size > 0:
                return model_path, tokens
    except OSError:
        return None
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
        try:
            if not root.is_dir():
                continue
            entries = list(root.iterdir())
        except OSError:
            continue
        children: list[pathlib.Path] = []
        for entry in entries:
            with contextlib.suppress(OSError):
                if entry.is_dir():
                    children.append(entry)
        children.sort(key=lambda p: (0 if "sense" in p.name.lower() else 1, p.name))
        for child in children:
            found = _model_files_in_dir(child)
            if found is not None:
                return found
    return None


def _validate_sensevoice_tokens_file(tokens_path: pathlib.Path) -> bool:
    """Verify UTF-8 `tokens.txt` contains contiguous 0..N-1 token IDs without gaps."""
    ids: set[int] = set()
    count = 0
    min_id: int | None = None
    max_id = -1
    try:
        with tokens_path.open("r", encoding="utf-8", errors="strict") as fh:
            for raw_line in fh:
                line = raw_line.rstrip("\r\n")
                if not line.strip():
                    continue
                parts = line.rsplit(maxsplit=1)
                if len(parts) == 1 and " " in line:
                    parts = line.rsplit(" ", 1)
                if len(parts) != 2 or not parts[0]:
                    return False
                token_id = int(parts[1])
                if token_id < 0 or token_id in ids:
                    return False
                ids.add(token_id)
                count += 1
                if min_id is None or token_id < min_id:
                    min_id = token_id
                if token_id > max_id:
                    max_id = token_id
    except (OSError, UnicodeDecodeError, ValueError):
        return False
    return (
        count >= _MIN_SENSEVOICE_TOKEN_LINES
        and len(ids) == count
        and min_id == 0
        and max_id == count - 1
    )


def _has_complete_sensevoice_files(model_path: pathlib.Path, tokens_path: pathlib.Path) -> bool:
    try:
        if model_path.stat().st_size < _MIN_SENSEVOICE_MODEL_BYTES:
            return False
    except OSError:
        return False
    return _validate_sensevoice_tokens_file(tokens_path)


def probe_local_asr_status(model_dir: str = "") -> tuple[bool, str]:
    """Check whether local `sherpa-onnx` SenseVoice runtime and model weights are installed."""
    if importlib.util.find_spec("sherpa_onnx") is None:
        return False, _MISSING_SHERPA_ONNX_MSG
    files = resolve_local_sensevoice_files(model_dir)
    if files is None:
        return (
            False,
            "未找到本机 SenseVoice 模型文件（请放到 ~/.cache/mysky/models/ 或设置 MYSKY_LOCAL_ASR_MODEL_DIR）",
        )
    model_path, tokens_path = files
    if not _has_complete_sensevoice_files(model_path, tokens_path):
        return False, _INCOMPLETE_SENSEVOICE_MODEL_MSG
    return True, "files_present_unverified"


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
        raw_segments = payload.get("segments")
        if isinstance(raw_segments, list) and raw_segments:
            dict_segments = [s for s in raw_segments if isinstance(s, dict)]
            if dict_segments and all(
                (
                    isinstance(s.get("no_speech_prob"), int | float)
                    and not isinstance(s.get("no_speech_prob"), bool)
                    and float(s["no_speech_prob"]) > 0.85
                )
                or (
                    isinstance(s.get("compression_ratio"), int | float)
                    and not isinstance(s.get("compression_ratio"), bool)
                    and float(s["compression_ratio"]) > 2.8
                )
                for s in dict_segments
            ):
                return ""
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
        self._futures_lock = threading.Lock()
        self._pending_futures: set[concurrent.futures.Future[Any]] = set()
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="mysky-local-asr"
        )
        self._closed = False

    def _ensure_loaded_sync(self) -> Any:
        if self._closed:
            raise RuntimeError("Local ASR backend is closed")
        if self._recognizer is not None:
            return self._recognizer
        with self._load_lock:
            if self._closed:
                raise RuntimeError("Local ASR backend is closed")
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
                if not _validate_sensevoice_tokens_file(tokens_path):
                    raise RuntimeError(_INCOMPLETE_SENSEVOICE_MODEL_MSG)
                try:
                    import sherpa_onnx
                except ImportError as exc:
                    raise RuntimeError(_MISSING_SHERPA_ONNX_MSG) from exc
                factory = sherpa_onnx.OfflineRecognizer.from_sense_voice
            lang_arg = "" if self.language == "auto" else self.language
            try:
                rec = factory(
                    model=str(model_path),
                    tokens=str(tokens_path),
                    num_threads=self.num_threads,
                    language=lang_arg,
                    use_itn=self.use_itn,
                )
                if self._recognizer_factory is None:
                    probe_stream = rec.create_stream()
                    probe_stream.accept_waveform(16000, np.zeros(1600, dtype=np.float32))
                    rec.decode_stream(probe_stream)
            except Exception as exc:
                msg = f"本机 SenseVoice 模型加载失败（{type(exc).__name__}）"
                raise RuntimeError(msg) from exc
            if self._closed:
                raise RuntimeError("Local ASR backend is closed")
            self._recognizer = rec
            return self._recognizer

    def _decode_sync(self, pcm16: bytes, sample_rate: int) -> str:
        if self._closed:
            return ""
        usable = len(pcm16) - (len(pcm16) % 2)
        if usable <= 0:
            return ""
        samples = np.frombuffer(pcm16[:usable], dtype="<i2").astype(np.float32) / 32768.0
        if self._closed or samples.size == 0:
            return ""
        max_abs = float(np.max(np.abs(samples)))
        rms = float(np.sqrt(np.mean(samples * samples)))
        # Guard against dead-silence hallucinations emitted by SenseVoice INT8 on zero/near-zero
        # buffers without swallowing short quiet utterances padded with pre-roll and silence.
        if max_abs < 0.003 or (rms < 0.0005 and max_abs < 0.008):
            return ""
        rec = self._ensure_loaded_sync()
        if self._closed:
            return ""
        stream = rec.create_stream()
        stream.accept_waveform(sample_rate, samples)
        rec.decode_stream(stream)
        if self._closed:
            return ""
        res = stream.result
        raw_text = str(getattr(res, "text", "") or "")
        raw_text_lower = raw_text.lower()
        raw_lang = strip_sensevoice_tags(str(getattr(res, "lang", "") or "")).lower()
        raw_lang_tag = str(getattr(res, "lang", "") or "").strip().lower()
        raw_event = str(getattr(res, "event", "") or "").strip().lower()
        if "nospeech" in raw_lang_tag or "<|nospeech|>" in raw_text_lower:
            return ""
        if any(ev in raw_event or f"<|{ev}|>" in raw_text_lower for ev in _NON_SPEECH_EVENTS):
            return ""
        if self.allowed_languages is not None:
            detected = raw_lang or raw_lang_tag.strip("<|> ")
            if detected and detected not in self.allowed_languages:
                return ""
        return strip_sensevoice_tags(raw_text)

    async def _await_executor_future(
        self,
        fut: concurrent.futures.Future[Any],
        *,
        return_empty_on_close: bool,
    ) -> Any:
        loop = asyncio.get_running_loop()
        waiter: asyncio.Future[Any] = loop.create_future()

        def _on_fut_done(done_fut: concurrent.futures.Future[Any]) -> None:
            def _resolve() -> None:
                if waiter.done():
                    return
                if done_fut.cancelled():
                    if self._closed:
                        waiter.set_result(_CLOSED_SENTINEL)
                    else:
                        waiter.cancel()
                    return
                exc = done_fut.exception()
                if exc is not None:
                    waiter.set_exception(exc)
                else:
                    waiter.set_result(done_fut.result())

            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(_resolve)

        with self._futures_lock:
            self._pending_futures.add(fut)
            if self._closed:
                fut.cancel()
        fut.add_done_callback(_on_fut_done)
        try:
            result = await waiter
        except asyncio.CancelledError:
            fut.cancel()
            raise
        except RuntimeError as exc:
            if self._closed:
                if return_empty_on_close:
                    return ""
                raise RuntimeError("Local ASR backend is closed") from exc
            raise
        finally:
            with self._futures_lock:
                self._pending_futures.discard(fut)
        if result is _CLOSED_SENTINEL or self._closed:
            if return_empty_on_close:
                return ""
            raise RuntimeError("Local ASR backend is closed")
        return result

    async def ensure_ready(self) -> None:
        """Eagerly validate and load the local ONNX recognizer on the worker thread."""
        if self._closed:
            raise RuntimeError("Local ASR backend is closed")
        try:
            fut = self._executor.submit(self._ensure_loaded_sync)
        except RuntimeError as exc:
            if self._closed:
                raise RuntimeError("Local ASR backend is closed") from exc
            raise
        await self._await_executor_future(fut, return_empty_on_close=False)

    async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
        if self._closed or not pcm16:
            return ""
        try:
            fut = self._executor.submit(self._decode_sync, pcm16, max(8000, int(sample_rate)))
        except RuntimeError:
            if self._closed:
                return ""
            raise
        result = await self._await_executor_future(fut, return_empty_on_close=True)
        return str(result)

    async def close(self) -> None:
        self._closed = True
        with self._futures_lock:
            for fut in list(self._pending_futures):
                fut.cancel()
        self._executor.shutdown(wait=False, cancel_futures=True)
