"""Local loopback-only UI daemon for the MySky desktop capsule and Preferences window.

Security & lifecycle invariants:
- Strictly loopback-only with non-empty per-process `ui_token`, `Host` validation, exact
  same-origin `(scheme, host, port)` `Origin` checks, `Sec-Fetch-Site` enforcement, strict CSP,
  and zero CORS `*`.
- WebSocket authentication NEVER uses URL query parameters (preventing log leakage): clients
  authenticate via `X-MySky-UI-Token` header or a single-use, scope-bound, 15s-TTL ticket
  minted by `POST /api/ws-ticket` and transmitted in `Sec-WebSocket-Protocol`.
- Gateway URLs reject embedded userinfo and credential query parameters; bearer tokens bind
  strictly to normalized `(is_tls, host, port)` origins, clear on origin change/downgrade,
  reject cross-origin `expected_gateway_url` updates (409), and forbid HTTP/WS redirects.
- Settings persistence uses cross-process `flock` with stat-checked reads, unique `0o600` temp
  files in a `0o700` directory, never writes env-default tokens, persists explicit clears,
  drops orphaned disk tokens if `gateway_url` is corrupt, and persists before mutating memory.
- Task start/stop/supersede/disconnect mutate state strictly on the event loop; worker threads
  never write `_state` directly; confirmations require strict boolean replies, exact non-empty
  `request_id`, and single-shot atomic consumption.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import hmac
import json
import math
import os
import pathlib
import secrets
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

import httpx
import websockets
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import __version__
from .audio import (
    ASRBackend,
    AudioGatePipeline,
    AudioStreamSession,
    SenseVoiceLocalASRBackend,
    is_asr_hallucination,
)
from .audio.pipeline import MIN_PARTIAL_INTERVAL_MS
from .client.controller import MySkyController
from .config import (
    AppSettings,
    AudioSettings,
    SafetySettings,
    gateway_origin_key,
    parse_gateway_url,
)
from .protocol import ActionKind, DesktopAction, ExecutionReceipt, ProtocolError
from .runtime import (
    DesktopRuntime,
    LocalDesktopRuntime,
    VirtualDesktopRuntime,
    register_macos_main_loop,
)
from .skydive_dsl import SkydiveVerb, parse_skydive_line

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

WorkMode = Literal["continuous", "step"]
VoiceChannel = Literal["local", "gateway", "off"]
SafetyMode = Literal["supervised", "guide", "autonomous"]
AuthTokenSource = Literal["none", "env", "user", "cleared"]
WsScope = Literal["hud", "audio"]

UI_TOKEN_HEADER = "x-mysky-ui-token"
WS_SUBPROTOCOL = "mysky.ui.v1"
WS_TICKET_PREFIX = "mysky-ticket."
DEFAULT_UI_PORT = 8765
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_EDITABLE_SETTING_FIELDS: tuple[str, ...] = (
    "work_mode",
    "voice_channel",
    "voice_auto_send",
    "act_while_speaking",
    "voice_tts",
    "safety_mode",
    "takeover_guard",
    "use_ax_tree",
    "record_session",
    "max_fps",
    "max_steps",
    "protected_titles",
)

_CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; "
    "connect-src 'self' ws://127.0.0.1:* ws://localhost:*; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "frame-ancestors 'none'"
)

_DEFAULT_PROTECTED_TITLES: tuple[str, ...] = SafetySettings.protected_titles


def _default_state_dir() -> pathlib.Path:
    env_home = os.environ.get("MYSKY_HOME", "").strip()
    if env_home:
        return pathlib.Path(env_home).expanduser()
    return pathlib.Path.cwd() / ".mysky"


def _default_dist_dir() -> pathlib.Path:
    env_dist = os.environ.get("MYSKY_UI_DIST", "").strip()
    if env_dist:
        return pathlib.Path(env_dist).expanduser()
    return pathlib.Path(__file__).resolve().parents[2] / "desktop" / "dist"


def _chmod_best_effort(path: pathlib.Path, mode: int) -> None:
    with contextlib.suppress(OSError):
        os.chmod(path, mode)


def derive_gateway_endpoints(gateway_url: str) -> tuple[str, str]:
    """Derive `(health_http_url, audio_ws_url)` from a canonical MySky gateway URL."""
    is_tls, _, _, normalized = parse_gateway_url(gateway_url)
    parsed = urlsplit(normalized)
    base_path = parsed.path or ""
    if base_path.endswith("/ws/session"):
        base_path = base_path[: -len("/ws/session")]
    elif base_path.endswith("/healthz"):
        base_path = base_path[: -len("/healthz")]
    base_path = base_path.rstrip("/")

    http_scheme = "https" if is_tls else "http"
    ws_scheme = "wss" if is_tls else "ws"
    health_url = urlunsplit((http_scheme, parsed.netloc, f"{base_path}/healthz", "", ""))
    audio_ws_url = urlunsplit((ws_scheme, parsed.netloc, f"{base_path}/ws/audio", "", ""))
    return health_url, audio_ws_url


def derive_gateway_http_health(gateway_url: str) -> str:
    return derive_gateway_endpoints(gateway_url)[0]


def derive_gateway_audio_ws(gateway_url: str) -> str:
    return derive_gateway_endpoints(gateway_url)[1]


def _normalize_host_header(host_header: str | None) -> tuple[str, int | None] | None:
    raw = (host_header or "").strip()
    if not raw or any(ch.isspace() or ch in "/@\\?" for ch in raw):
        return None
    parsed = urlsplit(f"http://{raw}")
    if parsed.username is not None or parsed.password is not None or not parsed.hostname:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    return parsed.hostname.lower(), port


def _is_trusted_request(
    *,
    req_scheme: str,
    host_header: str | None,
    origin_header: str | None,
    sec_fetch_site: str | None,
    client_host: str | None,
) -> tuple[bool, str]:
    """Enforce loopback-only `Host`, exact same-origin `(scheme, host, port)`, and `Sec-Fetch-Site`."""
    is_testclient = client_host == "testclient"
    parsed_host = _normalize_host_header(host_header)
    if parsed_host is None:
        return False, "Invalid Host header"
    req_host, req_port = parsed_host
    allowed_hosts = _LOOPBACK_HOSTS | ({"testserver"} if is_testclient else set())
    if req_host not in allowed_hosts:
        return False, "Non-loopback Host header rejected"

    if sec_fetch_site:
        sfs = sec_fetch_site.strip().lower()
        if sfs not in {"same-origin", "none"}:
            return False, "Cross-site request rejected"

    expected_scheme = "https" if req_scheme.lower() in {"https", "wss"} else "http"
    if origin_header is not None and origin_header.strip() != "":
        raw_origin = origin_header.strip()
        if raw_origin.lower() == "null":
            return False, "Null Origin rejected"
        parsed_origin = urlsplit(raw_origin)
        if (
            parsed_origin.scheme != expected_scheme
            or not parsed_origin.hostname
            or parsed_origin.username is not None
            or parsed_origin.password is not None
            or parsed_origin.path not in {"", "/"}
            or parsed_origin.query
            or parsed_origin.fragment
        ):
            return False, "Origin scheme or format rejected"
        try:
            origin_port = parsed_origin.port
        except ValueError:
            return False, "Malformed Origin port rejected"
        origin_host = parsed_origin.hostname.lower()
        if origin_host not in allowed_hosts:
            return False, "Untrusted Origin rejected"
        default_port = 443 if expected_scheme == "https" else 80
        eff_req_port = req_port if req_port is not None else default_port
        eff_origin_port = origin_port if origin_port is not None else default_port
        if origin_host != req_host or eff_origin_port != eff_req_port:
            return False, "Cross-origin request rejected"

    return True, "ok"


def _token_matches(expected: str, supplied: str | None) -> bool:
    if not expected or not supplied:
        return False
    return hmac.compare_digest(supplied, expected)


def _clamp_video_stream_fps(raw: Any) -> float:
    if isinstance(raw, bool) or raw is None:
        return 0.0
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(val) or val <= 0.0:
        return 0.0
    return min(4.0, val)


def _normalize_action_format(raw: Any) -> str:
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return "json"


_LOCAL_ASR_SAFE_PREFIXES: tuple[str, ...] = ("未安装", "未找到", "本机")


def _sanitize_local_asr_error(exc: Exception) -> str:
    """Preserve explicit Chinese local-ASR guidance while redacting unexpected internal paths."""
    raw = str(exc).strip()
    if (
        raw
        and raw.startswith(_LOCAL_ASR_SAFE_PREFIXES)
        and "/" not in raw.replace("~/.cache/mysky/models/", "")
        and "\\" not in raw
    ):
        return raw
    return f"本机语音识别未就绪（{type(exc).__name__}）"


def _sanitize_error_detail(exc: Exception) -> str:
    """Return a concise error summary without leaking URLs or credential substrings."""
    if isinstance(exc, httpx.TimeoutException):
        return "gateway probe timed out"
    if isinstance(exc, httpx.ConnectError):
        return "gateway connection refused or unreachable"
    if isinstance(exc, httpx.HTTPError):
        return f"gateway HTTP error ({type(exc).__name__})"
    return f"probe failed ({type(exc).__name__})"


class _WsTicketStore:
    """Single-use, scope-bound, short-TTL WebSocket ticket issuer (avoids URL query tokens)."""

    def __init__(self, ttl_s: float = 15.0, max_active: int = 64) -> None:
        self._ttl_s = ttl_s
        self._max_active = max_active
        self._lock = threading.Lock()
        self._tickets: dict[str, tuple[WsScope, float]] = {}

    def _prune_locked(self, now: float) -> None:
        expired = [tok for tok, (_, exp) in self._tickets.items() if exp <= now]
        for tok in expired:
            self._tickets.pop(tok, None)

    def issue(self, scope: WsScope) -> tuple[str, int]:
        now = time.monotonic()
        ticket = secrets.token_urlsafe(24)
        with self._lock:
            self._prune_locked(now)
            while len(self._tickets) >= self._max_active:
                oldest = next(iter(self._tickets))
                self._tickets.pop(oldest, None)
            self._tickets[ticket] = (scope, now + self._ttl_s)
        return ticket, int(self._ttl_s)

    def consume(self, ticket: str | None, scope: WsScope) -> bool:
        if not ticket:
            return False
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            rec = self._tickets.pop(ticket, None)
        if rec is None:
            return False
        rec_scope, exp = rec
        return rec_scope == scope and exp > now


def _env_voice_channel(default: VoiceChannel = "local") -> VoiceChannel:
    raw = os.environ.get("MYSKY_VOICE_CHANNEL", "").strip().lower()
    if raw == "local":
        return "local"
    if raw == "gateway":
        return "gateway"
    if raw == "off":
        return "off"
    return default


class UiSettings(BaseModel):
    """Unified, validated user-configurable preferences for the MySky desktop UI."""

    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    work_mode: WorkMode = "continuous"
    voice_channel: VoiceChannel = "local"
    voice_auto_send: bool = True
    act_while_speaking: bool = True
    voice_tts: bool = False
    safety_mode: SafetyMode = "supervised"
    takeover_guard: bool = False
    use_ax_tree: bool = False
    record_session: bool = False
    gateway_url: str = "ws://127.0.0.1:8000/ws/session"
    gateway_auth_token: str = ""
    auth_token_source: AuthTokenSource = "none"
    max_fps: float = Field(default=4.0, ge=0.5, le=15.0)
    max_steps: int = Field(default=20, ge=1, le=100)
    protected_titles: list[str] = Field(default_factory=lambda: list(_DEFAULT_PROTECTED_TITLES))
    revision: int = Field(default=1, ge=1)

    @field_validator("gateway_url")
    @classmethod
    def _validate_gateway_url(cls, value: str) -> str:
        _, _, _, normalized = parse_gateway_url(value)
        return normalized

    @field_validator("protected_titles")
    @classmethod
    def _normalize_protected_titles(cls, value: list[str]) -> list[str]:
        cleaned = [str(item).strip().lower() for item in value if str(item).strip()]
        return cleaned or list(_DEFAULT_PROTECTED_TITLES)

    @classmethod
    def from_app_settings(cls, cfg: AppSettings) -> UiSettings:
        token = cfg.gateway.auth_token.strip()
        return cls(
            voice_channel=_env_voice_channel("local"),
            act_while_speaking=cfg.audio.act_while_speaking,
            safety_mode=cfg.safety.mode,
            takeover_guard=cfg.safety.takeover_mouse_threshold_px > 0,
            use_ax_tree=cfg.ax_tree.enabled,
            gateway_url=cfg.gateway_url,
            gateway_auth_token=token,
            auth_token_source="env" if token else "none",
            max_fps=min(15.0, max(0.5, cfg.gateway.max_fps)),
            max_steps=min(100, max(1, cfg.safety.max_steps)),
            protected_titles=list(cfg.safety.protected_titles),
        )

    def public_dict(self) -> dict[str, Any]:
        """Serialize safe settings without exposing secret token values."""
        data = self.model_dump(exclude={"gateway_auth_token", "auth_token_source"})
        data["has_auth_token"] = bool(self.gateway_auth_token)
        return data

    def disk_dict(self) -> dict[str, Any]:
        """Serialize settings for disk persistence without accidentally writing env-default tokens."""
        data = self.model_dump(exclude={"gateway_auth_token", "auth_token_source"})
        if self.auth_token_source == "user" and self.gateway_auth_token:
            data["gateway_auth_token"] = self.gateway_auth_token
            data["auth_token_cleared"] = False
        elif self.auth_token_source == "cleared":
            data["auth_token_cleared"] = True
        else:
            data["auth_token_cleared"] = False
        return data

    def to_app_settings(self, base: AppSettings) -> AppSettings:
        """Merge user preferences into a typed `AppSettings` for controller runs."""
        from dataclasses import replace

        takeover_px = (
            (
                base.safety.takeover_mouse_threshold_px
                if base.safety.takeover_mouse_threshold_px > 0
                else 40
            )
            if self.takeover_guard
            else 0
        )
        return replace(
            base,
            gateway=replace(
                base.gateway,
                auth_token=self.gateway_auth_token,
                max_fps=self.max_fps,
            ),
            safety=replace(
                base.safety,
                mode=self.safety_mode,
                protected_titles=tuple(self.protected_titles),
                takeover_mouse_threshold_px=takeover_px,
                max_steps=self.max_steps,
            ),
            ax_tree=replace(base.ax_tree, enabled=self.use_ax_tree),
            gateway_url=self.gateway_url,
        )


class UiSettingsPatch(BaseModel):
    """Partial settings patch supporting optimistic concurrency and origin-bound token updates."""

    model_config = ConfigDict(extra="ignore")

    expected_revision: int | None = None
    expected_gateway_url: str | None = None
    work_mode: WorkMode | None = None
    voice_channel: VoiceChannel | None = None
    voice_auto_send: bool | None = None
    act_while_speaking: bool | None = None
    voice_tts: bool | None = None
    safety_mode: SafetyMode | None = None
    takeover_guard: bool | None = None
    use_ax_tree: bool | None = None
    record_session: bool | None = None
    gateway_url: str | None = None
    gateway_auth_token: str | None = None
    clear_auth_token: bool = False
    max_fps: float | None = Field(default=None, ge=0.5, le=15.0)
    max_steps: int | None = Field(default=None, ge=1, le=100)
    protected_titles: list[str] | None = None


class GatewayProbeRequest(BaseModel):
    gateway_url: str | None = None
    gateway_auth_token: str | None = None


class WsTicketRequest(BaseModel):
    scope: WsScope


class CaptureExclusionsRequest(BaseModel):
    """Register local overlay windows to exclude from macOS model captures during screen recording."""

    model_config = ConfigDict(extra="forbid")

    window_ids: list[int] = Field(default_factory=list, max_length=32)
    owner_pid: int | None = None

    @field_validator("window_ids", mode="before")
    @classmethod
    def _validate_window_ids(cls, value: Any) -> list[int]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("window_ids must be a list of positive integers")
        if len(value) > 32:
            raise ValueError("window_ids may contain at most 32 entries")
        out: list[int] = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, int) or not (1 <= item <= 0xFFFFFFFF):
                raise ValueError("window_ids entries must be positive 32-bit integers")
            out.append(item)
        return out

    @field_validator("owner_pid", mode="before")
    @classmethod
    def _validate_owner_pid(cls, value: Any) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or not (1 <= value <= 0x7FFFFFFF):
            raise ValueError("owner_pid must be a positive 32-bit integer")
        return value


class UiSettingsStore:
    """Thread-safe, cross-process locked JSON persistence with fresh disk-stat reads."""

    def __init__(self, state_dir: pathlib.Path, defaults: UiSettings) -> None:
        self.state_dir = state_dir
        self.file_path = state_dir / "ui_settings.json"
        self._lock_path = state_dir / ".ui_settings.lock"
        self._defaults = defaults
        self._lock = threading.Lock()
        self._disk_stamp: tuple[int, int, int] | None = None
        self._settings = self._load_from_disk()

    def _stat_stamp(self) -> tuple[int, int, int] | None:
        try:
            st = self.file_path.stat()
            return (st.st_mtime_ns, st.st_size, st.st_ino)
        except OSError:
            return None

    @contextlib.contextmanager
    def _file_lock(self) -> Iterator[None]:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        _chmod_best_effort(self.state_dir, 0o700)
        if fcntl is None:
            yield
            return
        fd = os.open(str(self._lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        _chmod_best_effort(self._lock_path, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def _decode_payload(self, raw: dict[str, Any]) -> UiSettings:
        """Recover safely field-by-field; require an explicit valid disk `gateway_url` to retain a disk token."""
        merged = self._defaults.model_dump()
        url_explicit_valid = False
        url_failed = False
        for key in (*_EDITABLE_SETTING_FIELDS, "gateway_url", "revision"):
            if key not in raw:
                continue
            trial = dict(merged)
            trial[key] = raw[key]
            try:
                validated = UiSettings.model_validate(trial)
                merged[key] = getattr(validated, key)
                if key == "gateway_url":
                    url_explicit_valid = True
            except Exception:
                if key == "gateway_url":
                    url_failed = True
                continue

        env_origin = gateway_origin_key(self._defaults.gateway_url)
        loaded_origin = gateway_origin_key(str(merged["gateway_url"]))
        disk_token = raw.get("gateway_auth_token")
        cleared_flag = bool(raw.get("auth_token_cleared", False))

        if url_explicit_valid and isinstance(disk_token, str) and disk_token.strip():
            merged["gateway_auth_token"] = disk_token.strip()
            merged["auth_token_source"] = "user"
        elif (
            url_failed
            or cleared_flag
            or loaded_origin != env_origin
            or (isinstance(disk_token, str) and disk_token.strip() and not url_explicit_valid)
        ):
            merged["gateway_auth_token"] = ""
            merged["auth_token_source"] = "cleared" if cleared_flag else "none"
        else:
            merged["gateway_auth_token"] = self._defaults.gateway_auth_token
            merged["auth_token_source"] = self._defaults.auth_token_source

        return UiSettings.model_validate(merged)

    def _load_from_disk(self) -> UiSettings:
        self._disk_stamp = self._stat_stamp()
        if self._disk_stamp is None:
            return self._defaults.model_copy(deep=True)
        try:
            raw = json.loads(self.file_path.read_text(encoding="utf-8"))
        except Exception:
            return self._defaults.model_copy(deep=True)
        if not isinstance(raw, dict):
            return self._defaults.model_copy(deep=True)
        try:
            return self._decode_payload(raw)
        except Exception:
            return self._defaults.model_copy(deep=True)

    def _persist_locked(self, settings: UiSettings) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        _chmod_best_effort(self.state_dir, 0o700)
        payload = json.dumps(settings.disk_dict(), indent=2, ensure_ascii=False).encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(
            prefix=".ui_settings.", suffix=".tmp", dir=str(self.state_dir)
        )
        tmp_path = pathlib.Path(tmp_name)
        try:
            with contextlib.suppress(OSError):
                os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            _chmod_best_effort(tmp_path, 0o600)
            os.replace(tmp_path, self.file_path)
            _chmod_best_effort(self.file_path, 0o600)
        except BaseException:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
            raise

    def get(self) -> UiSettings:
        with self._lock:
            current_stamp = self._stat_stamp()
            if current_stamp != self._disk_stamp:
                if current_stamp is None:
                    self._settings = self._defaults.model_copy(deep=True)
                    self._disk_stamp = None
                else:
                    with self._file_lock():
                        self._settings = self._load_from_disk()
            return self._settings.model_copy(deep=True)

    def update(self, patch: UiSettingsPatch) -> UiSettings:
        with self._lock, self._file_lock():
            # Always reload from disk (including when externally deleted) so stale clients cannot
            # bypass revision checks or resurrect a deleted gateway_auth_token.
            self._settings = self._load_from_disk()
            cur = self._settings
            if patch.expected_revision is not None and patch.expected_revision != cur.revision:
                raise ValueError("stale_revision")

            data = cur.model_dump()
            patch_dict = patch.model_dump(exclude_none=True)

            old_origin = gateway_origin_key(cur.gateway_url)
            new_url = patch_dict.get("gateway_url")
            origin_changed = False
            if new_url is not None:
                _, _, _, normalized_url = parse_gateway_url(new_url)
                origin_changed = gateway_origin_key(normalized_url) != old_origin
                data["gateway_url"] = normalized_url

            supplied_token = (
                patch.gateway_auth_token.strip()
                if isinstance(patch.gateway_auth_token, str)
                else None
            )
            if supplied_token:
                origin_ref = patch.expected_gateway_url or new_url
                if not origin_ref:
                    raise ValueError("gateway_origin_required")
                expected_origin = gateway_origin_key(origin_ref)
                target_origin = gateway_origin_key(str(data["gateway_url"]))
                if expected_origin != target_origin:
                    raise ValueError("gateway_origin_mismatch")

            for field_name in _EDITABLE_SETTING_FIELDS:
                if field_name in patch_dict:
                    data[field_name] = patch_dict[field_name]

            if patch.clear_auth_token:
                data["gateway_auth_token"] = ""
                data["auth_token_source"] = "cleared"
            elif supplied_token:
                data["gateway_auth_token"] = supplied_token
                data["auth_token_source"] = "user"
            elif origin_changed:
                data["gateway_auth_token"] = ""
                data["auth_token_source"] = "cleared"

            data["revision"] = cur.revision + 1
            candidate = UiSettings.model_validate(data)
            self._persist_locked(candidate)
            self._settings = candidate
            self._disk_stamp = self._stat_stamp()
            return candidate.model_copy(deep=True)


def _describe_action_concrete(action: DesktopAction) -> str:
    """Always expose the concrete action kind and parameters so labels cannot mask intent."""
    if action.kind is ActionKind.HOTKEY and action.keys:
        return f"hotkey {'+'.join(action.keys)}"
    if action.kind is ActionKind.TYPE_TEXT:
        preview = action.text[:48] + ("..." if len(action.text) > 48 else "")
        mode = "replace " if action.replace else ""
        return f"type_text ({mode}{len(action.text)} chars): {preview!r}"
    if action.kind is ActionKind.OPEN_APP:
        return f"open_app {action.text[:80]!r}"
    if (
        action.kind is ActionKind.DRAG
        and action.target is not None
        and action.end_target is not None
    ):
        return (
            f"drag ({action.target.x}, {action.target.y}) -> "
            f"({action.end_target.x}, {action.end_target.y})"
        )
    if action.target is not None:
        base = f"{action.kind.value} ({action.target.x}, {action.target.y})"
        return f"{base} — {action.label}" if action.label else base
    return action.reason or action.kind.value


@dataclass
class _PendingConfirm:
    request_id: str
    run_id: int
    describe: str
    reason: str
    event: threading.Event = field(default_factory=threading.Event)
    approved: bool = False
    resolved: bool = False
    broadcasted_resolved: bool = False


def _classify_end_reason_code(*, completed: bool, has_ask: bool, raw_reason: str) -> str:
    """Map run outcomes onto a closed enum so session traces never store free-form model text."""
    if completed:
        return "completed"
    if has_ask:
        return "ask"
    low = (raw_reason or "").strip().lower()
    if low == "cancelled":
        return "cancelled"
    if low == "streaming_utterance_discarded":
        return "discarded"
    if low == "max_steps_reached":
        return "max_steps"
    if "takeover" in low:
        return "takeover"
    if "protected" in low:
        return "protected_window"
    if "denied" in low:
        return "denied"
    if "blocked" in low:
        return "blocked"
    if "loop guard" in low:
        return "loop_guard"
    if low in {"duplex_silent_no_progress", "noop_without_progress", "wait_without_progress"}:
        return "no_progress"
    if low.startswith("gateway_error"):
        return "gateway_error"
    return "stopped"


class _SessionRecorder:
    """Minimal structured JSONL session trace writer (0o700 dir, 0o600 file, no raw secrets)."""

    def __init__(self, state_dir: pathlib.Path, run_id: int, goal_len: int) -> None:
        sessions_dir = state_dir / "sessions"
        sessions_dir.mkdir(parents=True, exist_ok=True)
        _chmod_best_effort(state_dir, 0o700)
        _chmod_best_effort(sessions_dir, 0o700)
        ts = int(time.time() * 1000)
        self.path = sessions_dir / f"run-{ts}-{run_id}.jsonl"
        fd = os.open(str(self.path), os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
        os.close(fd)
        _chmod_best_effort(self.path, 0o600)
        self.ended = False
        self.write({"event": "run.start", "ts_ms": ts, "run_id": run_id, "goal_len": goal_len})

    def write(self, entry: dict[str, Any]) -> None:
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line)

    def end(self, *, run_id: int, completed: bool, steps: int, reason_code: str) -> None:
        if self.ended:
            return
        self.ended = True
        self.write(
            {
                "event": "run.end",
                "ts_ms": int(time.time() * 1000),
                "run_id": run_id,
                "completed": completed,
                "steps": steps,
                "reason_code": reason_code[:80],
            }
        )


_SAFE_TRACE_ACTION_KEYS: frozenset[str] = frozenset(
    {
        "action",
        "x",
        "y",
        "end_x",
        "end_y",
        "delta_x",
        "delta_y",
        "keys",
        "duration_ms",
        "replace",
        "risk",
        "enter",
    }
)
_SAFE_TRACE_REASONS: frozenset[str] = frozenset(
    {
        "skydive_stop",
        "duplex_silent_gate",
        "incomplete_speech",
        "unsafe_action",
        "safety_held",
        "duplicate_frame_digest",
        "window_unverified",
        "planner_error",
    }
)
_SAFE_TRACE_KEYS_BASE: frozenset[str] = frozenset(
    {
        "kind",
        "run_id",
        "step",
        "action_id",
        "model",
        "model_latency_ms",
        "work_mode",
        "window_app",
        "ok",
        "blocked",
        "denied",
        "exec_latency_ms",
        "completed",
        "steps",
        "elapsed_ms",
        "speculative",
        "utterance_id",
    }
)


def _trace_verbose_enabled() -> bool:
    return os.environ.get("MYSKY_TRACE_VERBOSE", "").strip().lower() in {"1", "true", "yes", "on"}


def _sanitize_trace_action(raw_action: Any, *, verbose: bool) -> dict[str, Any] | None:
    if not isinstance(raw_action, dict):
        return None
    if verbose:
        return dict(raw_action)
    clean: dict[str, Any] = {
        k: raw_action[k]
        for k in _SAFE_TRACE_ACTION_KEYS
        if k in raw_action and raw_action[k] is not None
    }
    raw_text = raw_action.get("text")
    if isinstance(raw_text, str) and raw_text:
        clean["text_len"] = len(raw_text)
    raw_reason = raw_action.get("reason")
    if isinstance(raw_reason, str) and raw_reason in _SAFE_TRACE_REASONS:
        clean["reason"] = raw_reason
    return clean


def _sanitize_trace_detail(event: dict[str, Any]) -> str | None:
    detail = event.get("detail")
    if not isinstance(detail, str) or not detail:
        return None
    if event.get("kind") == "step.error":
        return "gateway_error"
    if event.get("denied"):
        return "denied"
    if event.get("blocked"):
        return "blocked"
    if event.get("ok") is False:
        return "error"
    if detail in _SAFE_TRACE_REASONS:
        return detail
    return "ok"


def _sanitize_trace_atomic_action(raw_atomic: Any, *, verbose: bool) -> str | None:
    if not isinstance(raw_atomic, str):
        return None
    text = raw_atomic.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return None
    if verbose:
        return text
    out_lines: list[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        lower = stripped.lower()
        if lower in {"<|silent|>", "silent"}:
            out_lines.append("silent")
            continue
        if lower == "text":
            out_lines.append("text")
            continue
        try:
            cmd = parse_skydive_line(stripped)
        except ProtocolError:
            continue
        if cmd.verb is SkydiveVerb.TEXT:
            out_lines.append(f"text <{len(cmd.text)} chars>" if cmd.text else "text")
        elif cmd.verb is SkydiveVerb.CONFIRM:
            out_lines.append(f"confirm {cmd.duration_ms} {cmd.x},{cmd.y}")
        else:
            out_lines.append(cmd.to_line())
    return "\n".join(out_lines) if out_lines else None


def _sanitize_trace_event(event: dict[str, Any], *, verbose: bool) -> dict[str, Any]:
    if verbose:
        clean = {k: v for k, v in event.items() if k != "reason_code"}
        if "action" in clean:
            sanitized_act = _sanitize_trace_action(clean["action"], verbose=True)
            if sanitized_act is not None:
                clean["action"] = sanitized_act
            else:
                clean.pop("action", None)
        if "atomic_action" in clean:
            sanitized_atomic = _sanitize_trace_atomic_action(clean["atomic_action"], verbose=True)
            if sanitized_atomic is not None:
                clean["atomic_action"] = sanitized_atomic
            else:
                clean.pop("atomic_action", None)
        return clean

    clean = {k: event[k] for k in _SAFE_TRACE_KEYS_BASE if k in event and event[k] is not None}
    if "action" in event:
        sanitized_act = _sanitize_trace_action(event["action"], verbose=False)
        if sanitized_act is not None:
            clean["action"] = sanitized_act
    if "atomic_action" in event:
        sanitized_atomic = _sanitize_trace_atomic_action(event["atomic_action"], verbose=False)
        if sanitized_atomic is not None:
            clean["atomic_action"] = sanitized_atomic
    safe_detail = _sanitize_trace_detail(event)
    if safe_detail is not None:
        clean["detail"] = safe_detail
    reason_code = event.get("reason_code")
    if isinstance(reason_code, str) and reason_code:
        clean["reason"] = reason_code
    elif isinstance(event.get("reason"), str) and event["reason"] in _SAFE_TRACE_REASONS:
        clean["reason"] = event["reason"]
    return clean


@dataclass
class _AudioClientState:
    send_lock: asyncio.Lock
    open_native_uids: set[str] = field(default_factory=set)
    submitted_native_uids: set[str] = field(default_factory=set)
    pending_flush_ack: bool = False


class UiControlHub:
    """Coordinates active controller execution, HUD WebSocket clients, and confirmations."""

    def __init__(
        self,
        base_settings: AppSettings,
        store: UiSettingsStore,
        *,
        virtual_runtime: bool = False,
        runtime_factory: Callable[[], DesktopRuntime] | None = None,
        trace_verbose: bool | None = None,
        local_asr: ASRBackend | None = None,
    ) -> None:
        self._base_settings = base_settings
        self._store = store
        self._virtual_runtime = virtual_runtime
        self._runtime_factory = runtime_factory
        self._local_asr_override = local_asr
        self._local_asr: ASRBackend | None = None
        self._local_asr_lock = asyncio.Lock()
        self._closed: bool = False
        self._prewarm_task: asyncio.Task[None] | None = None
        self._trace_verbose = (
            _trace_verbose_enabled() if trace_verbose is None else bool(trace_verbose)
        )
        self._clients: set[Any] = set()
        self._observers: set[Any] = set()
        self._task: asyncio.Task[None] | None = None
        self._draining_tasks: set[asyncio.Task[None]] = set()
        self._ready_event: asyncio.Event | None = None
        self._controller: MySkyController | None = None
        self._active_recorder: tuple[int, _SessionRecorder] | None = None
        self._state: Literal["idle", "running", "waiting_user"] = "idle"
        self._barge_in: bool = False
        self._goal: str = ""
        self._step: int = 0
        self._run_id: int = 0
        self._stop_epoch: int = 0
        self._status_seq: int = 0
        self._active_client_req_id: str | None = None
        self._cancelled_req_ids: collections.deque[str] = collections.deque(maxlen=64)
        self._invalidated_partial_keys: collections.deque[tuple[int, str]] = collections.deque(
            maxlen=128
        )
        self._invalidated_legacy_uids: collections.deque[str] = collections.deque(maxlen=128)
        self._active_partial_keys: set[tuple[int, str, str]] = set()
        self._confirm_lock = threading.Lock()
        self._pending_confirm: _PendingConfirm | None = None
        self._audio_clients: dict[Any, _AudioClientState] = {}
        self._cached_gw_url: str = ""
        self._cached_action_format: str = "json"
        self._cached_native_audio_stream: bool = False
        self._cached_video_stream_fps: float = 0.0
        self._cached_act_while_speaking: bool = False
        self._cached_external_asr_configured: bool | None = None
        self._traces: collections.deque[dict[str, Any]] = collections.deque(maxlen=250)
        self._trace_lock = threading.Lock()
        self._trace_seq: int = 0
        self._latest_trace_run_id: int = 0
        self._latest_trace_owner: str = ""
        self._latest_trace_lines: list[str] = []
        self._latest_trace_path = self._store.state_dir / "latest_trace.jsonl"
        self._latest_trace_lock_path = self._store.state_dir / ".latest_trace.lock"
        self._capture_exclusions_lock = threading.Lock()
        self._excluded_capture_window_ids: frozenset[int] = frozenset()
        raw_env_pid = os.environ.get("MYSKY_CAPTURE_EXCLUDE_PID", "").strip()
        parsed_env_pid = (
            int(raw_env_pid)
            if raw_env_pid and raw_env_pid.isascii() and raw_env_pid.isdigit()
            else 0
        )
        self._excluded_capture_owner_pid: int | None = (
            parsed_env_pid if 1 <= parsed_env_pid <= 0x7FFFFFFF else None
        )

    @property
    def latest_trace_path(self) -> pathlib.Path:
        return self._latest_trace_path

    @property
    def stop_epoch(self) -> int:
        return self._stop_epoch

    @staticmethod
    def _partial_scope_key(uid: str, audio_session_id: str | None) -> str:
        clean_uid = (uid or "").strip()[:64]
        clean_sid = (audio_session_id or "").strip()[:64]
        return f"{clean_sid}:{clean_uid}" if clean_sid else clean_uid

    def _invalidate_partial_key(self, epoch: int, scoped_key: str, *, legacy_uid: str = "") -> None:
        clean_key = (scoped_key or "").strip()[:130]
        if clean_key:
            entry = (epoch, clean_key)
            if entry not in self._invalidated_partial_keys:
                self._invalidated_partial_keys.append(entry)
        clean_legacy = (legacy_uid or "").strip()[:64]
        if clean_legacy and clean_legacy not in self._invalidated_legacy_uids:
            self._invalidated_legacy_uids.append(clean_legacy)

    def _invalidate_active_partials(
        self,
        *,
        epoch: int,
        utterance_id: str | None = None,
        audio_session_id: str | None = None,
        include_legacy_uid: bool = False,
    ) -> None:
        active_keys = set(self._active_partial_keys)
        self._active_partial_keys.clear()
        for key_epoch, skey, raw_uid in active_keys:
            self._invalidate_partial_key(
                key_epoch,
                skey,
                legacy_uid=raw_uid if include_legacy_uid or skey == raw_uid else "",
            )
            if include_legacy_uid and skey != raw_uid:
                self._invalidate_partial_key(epoch, raw_uid)
        ctrl = self._controller
        if ctrl is not None and hasattr(ctrl, "active_partial_utterance_id"):
            ctrl_uid = ctrl.active_partial_utterance_id()
            if ctrl_uid:
                already_scoped = any(
                    existing_skey == ctrl_uid or raw_uid == ctrl_uid
                    for _, existing_skey, raw_uid in active_keys
                )
                if include_legacy_uid or not already_scoped:
                    self._invalidate_partial_key(epoch, ctrl_uid, legacy_uid=ctrl_uid)
        clean_uid = (utterance_id or "").strip()[:64]
        if clean_uid:
            clean_sid = (audio_session_id or "").strip()[:64]
            skey = self._partial_scope_key(clean_uid, clean_sid)
            self._invalidate_partial_key(
                epoch,
                skey,
                legacy_uid=clean_uid if include_legacy_uid or not clean_sid else "",
            )

    def _is_partial_invalidated(
        self,
        uid: str,
        *,
        stop_epoch: int | None,
        audio_session_id: str | None,
    ) -> bool:
        clean_sid = (audio_session_id or "").strip()[:64]
        skey = self._partial_scope_key(uid, clean_sid)
        if stop_epoch is None and not clean_sid:
            return (
                uid in self._invalidated_legacy_uids
                or (self._stop_epoch, uid) in self._invalidated_partial_keys
            )
        if (self._stop_epoch, skey) in self._invalidated_partial_keys:
            return True
        if stop_epoch is None and clean_sid:
            return any(k == skey for _, k in self._invalidated_partial_keys)
        return False

    @contextlib.contextmanager
    def _trace_file_lock(self) -> Iterator[int | None]:
        self._latest_trace_path.parent.mkdir(parents=True, exist_ok=True)
        _chmod_best_effort(self._latest_trace_path.parent, 0o700)
        fd = os.open(str(self._latest_trace_lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        _chmod_best_effort(self._latest_trace_lock_path, 0o600)
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield fd
            finally:
                if fcntl is not None:
                    fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    @staticmethod
    def _read_lock_owner(fd: int | None) -> str:
        if fd is None:
            return ""
        os.lseek(fd, 0, os.SEEK_SET)
        chunks: list[bytes] = []
        while True:
            buf = os.read(fd, 128)
            if not buf:
                break
            chunks.append(buf)
        return b"".join(chunks).decode("ascii", errors="ignore").strip()

    @staticmethod
    def _write_lock_owner(fd: int | None, owner: str) -> None:
        if fd is None:
            return
        os.lseek(fd, 0, os.SEEK_SET)
        os.ftruncate(fd, 0)
        if owner:
            os.write(fd, owner.encode("ascii"))
        os.fsync(fd)

    def _write_latest_trace_atomic(
        self, lines: list[str], *, owner: str, claim_ownership: bool
    ) -> bool:
        payload = "".join(lines)
        tmp_path = self._latest_trace_path.parent / (
            f".latest_trace.{os.getpid()}.{secrets.token_hex(6)}.tmp"
        )
        with self._trace_file_lock() as lock_fd:
            if not claim_ownership and (
                not owner
                or self._read_lock_owner(lock_fd) != owner
                or not self._latest_trace_path.exists()
            ):
                return False
            fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                _chmod_best_effort(tmp_path, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(payload)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_path, self._latest_trace_path)
                _chmod_best_effort(self._latest_trace_path, 0o600)
                if claim_ownership:
                    self._write_lock_owner(lock_fd, owner)
            except BaseException:
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)
                raise
        return True

    def _persist_trace_locked(self, entry: dict[str, Any]) -> None:
        if not self._trace_verbose:
            return
        kind = entry.get("kind")
        run_id = int(entry.get("run_id") or 0)
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        claim = kind == "run.start"
        if claim:
            self._latest_trace_run_id = run_id
            self._latest_trace_owner = secrets.token_hex(12)
            self._latest_trace_lines = [line]
        elif run_id and run_id == self._latest_trace_run_id and self._latest_trace_owner:
            self._latest_trace_lines.append(line)
        else:
            return
        with contextlib.suppress(OSError):
            wrote = self._write_latest_trace_atomic(
                self._latest_trace_lines,
                owner=self._latest_trace_owner,
                claim_ownership=claim,
            )
            if not wrote:
                self._latest_trace_run_id = 0
                self._latest_trace_owner = ""
                self._latest_trace_lines.clear()

    def traces_list(self) -> list[dict[str, Any]]:
        with self._trace_lock:
            return list(self._traces)

    def _append_trace(self, event: dict[str, Any]) -> dict[str, Any]:
        sanitized = _sanitize_trace_event(event, verbose=self._trace_verbose)
        with self._trace_lock:
            self._trace_seq += 1
            entry: dict[str, Any] = {
                "id": self._trace_seq,
                "ts_ms": int(time.time() * 1000),
                **sanitized,
            }
            self._traces.append(entry)
            self._persist_trace_locked(entry)
            return entry

    def record_trace_sync(
        self,
        event: dict[str, Any],
        *,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> dict[str, Any]:
        entry = self._append_trace(event)
        payload = {"type": "trace.event", "event": entry}
        if loop is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                asyncio.run_coroutine_threadsafe(self.broadcast(payload), loop)
        else:
            with contextlib.suppress(RuntimeError):
                asyncio.get_running_loop().create_task(self.broadcast(payload))
        return entry

    async def record_trace_async(self, event: dict[str, Any]) -> dict[str, Any]:
        entry = self._append_trace(event)
        await self.broadcast({"type": "trace.event", "event": entry})
        return entry

    async def clear_traces(self) -> None:
        with self._trace_lock:
            if self._latest_trace_path.exists() or self._latest_trace_lock_path.exists():
                with self._trace_file_lock() as lock_fd:
                    self._latest_trace_path.unlink(missing_ok=True)
                    self._write_lock_owner(lock_fd, "")
            self._traces.clear()
            self._latest_trace_run_id = 0
            self._latest_trace_owner = ""
            self._latest_trace_lines.clear()
        await self.broadcast({"type": "trace.cleared"})

    @property
    def audio_settings(self) -> AudioSettings:
        return self._base_settings.audio

    def prewarm_local_asr_background(self) -> None:
        """Warm up the on-device SenseVoice model in the background without blocking startup."""
        if (
            self._closed
            or self._local_asr_override is not None
            or self._local_asr is not None
            or (self._prewarm_task is not None and not self._prewarm_task.done())
        ):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _prewarm() -> None:
            with contextlib.suppress(Exception):
                await self.get_local_asr()

        task = loop.create_task(_prewarm())
        self._prewarm_task = task

        def _clear_task(done_task: asyncio.Task[None]) -> None:
            if self._prewarm_task is done_task:
                self._prewarm_task = None

        task.add_done_callback(_clear_task)

    async def get_local_asr(self) -> ASRBackend:
        """Return the cached on-device ASR backend, loading SenseVoice on first use."""
        if self._closed:
            raise RuntimeError("UI hub is closed")
        if self._local_asr_override is not None:
            return self._local_asr_override
        async with self._local_asr_lock:
            if self._closed:
                raise RuntimeError("UI hub is closed")
            if self._local_asr is not None:
                return self._local_asr
            cfg = self._base_settings.audio
            backend = SenseVoiceLocalASRBackend(
                model_dir=cfg.local_asr_model_dir,
                language=cfg.local_asr_language,
                num_threads=cfg.local_asr_threads,
            )
            try:
                await backend.ensure_ready()
            except BaseException:
                await backend.close()
                raise
            if self._closed:
                await backend.close()
                raise RuntimeError("UI hub is closed")
            self._local_asr = backend
            return backend

    def active_run_id(self) -> int | None:
        """Return the active run generation when a task is in progress, else `None`."""
        return self._run_id if self._state != "idle" else None

    def native_audio_active(self) -> bool:
        ctrl = self._controller
        return bool(
            self._state in {"running", "waiting_user"}
            and ctrl is not None
            and ctrl.supports_native_audio_stream
        )

    def register_audio_client(
        self, ws: Any, send_lock: asyncio.Lock, state: _AudioClientState | None = None
    ) -> _AudioClientState:
        client_state = state if state is not None else _AudioClientState(send_lock=send_lock)
        self._audio_clients[ws] = client_state
        return client_state

    def get_audio_client_state(self, ws: Any) -> _AudioClientState | None:
        return self._audio_clients.get(ws)

    def unregister_audio_client(self, ws: Any) -> None:
        self._audio_clients.pop(ws, None)

    async def broadcast_audio_transcript(self, msg: dict[str, Any]) -> None:
        is_terminal = msg.get("type") in {"transcript.final", "transcript.error"} and not msg.get(
            "chunk_truncated"
        )
        raw_uid = msg.get("utterance_id")
        uid = str(raw_uid).strip() if raw_uid is not None else ""
        dead: list[Any] = []
        for ws, state in list(self._audio_clients.items()):
            try:
                async with state.send_lock:
                    await asyncio.wait_for(ws.send_json(msg), timeout=5.0)
                    if is_terminal and uid:
                        state.submitted_native_uids.discard(uid)
                    if (
                        state.pending_flush_ack
                        and not state.open_native_uids
                        and not state.submitted_native_uids
                    ):
                        state.pending_flush_ack = False
                        with contextlib.suppress(Exception):
                            await asyncio.wait_for(
                                ws.send_json({"type": "audio.flushed"}), timeout=5.0
                            )
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._audio_clients.pop(ws, None)

    async def submit_native_audio(
        self,
        pcm16: bytes,
        *,
        sample_rate: int = 16000,
        utterance_id: str = "",
        auto_steer: bool | None = None,
    ) -> bool:
        ctrl = self._controller
        if (
            self._state not in {"running", "waiting_user"}
            or ctrl is None
            or not ctrl.supports_native_audio_stream
        ):
            return False
        effective_auto_steer = (
            bool(self._store.get().voice_auto_send) if auto_steer is None else bool(auto_steer)
        )
        return await ctrl.submit_native_audio(
            pcm16,
            sample_rate=sample_rate,
            utterance_id=utterance_id,
            auto_steer=effective_auto_steer,
        )

    def update_gateway_capabilities(
        self,
        gateway_url: str,
        *,
        action_format: Any = None,
        native_audio_stream: Any = None,
        video_stream_fps: Any = None,
        act_while_speaking: Any = None,
        external_asr_configured: Any = None,
    ) -> bool:
        try:
            _, _, _, normalized_url = parse_gateway_url(gateway_url)
        except ValueError:
            normalized_url = (gateway_url or "").strip()
        new_fmt = _normalize_action_format(action_format)
        new_native = native_audio_stream is True
        new_fps = _clamp_video_stream_fps(video_stream_fps)
        new_aws = act_while_speaking is True
        new_ext_asr: bool | None = (
            external_asr_configured
            if isinstance(external_asr_configured, bool)
            else (
                self._cached_external_asr_configured
                if self._cached_gw_url == normalized_url
                else None
            )
        )
        changed = (
            self._cached_gw_url != normalized_url
            or self._cached_action_format != new_fmt
            or self._cached_native_audio_stream != new_native
            or self._cached_video_stream_fps != new_fps
            or self._cached_act_while_speaking != new_aws
            or self._cached_external_asr_configured != new_ext_asr
        )
        self._cached_gw_url = normalized_url
        self._cached_action_format = new_fmt
        self._cached_native_audio_stream = new_native
        self._cached_video_stream_fps = new_fps
        self._cached_act_while_speaking = new_aws
        self._cached_external_asr_configured = new_ext_asr
        return changed

    def _bump_status_seq(self) -> int:
        self._status_seq += 1
        return self._status_seq

    def set_capture_exclusions(
        self,
        *,
        window_ids: Iterable[int] = (),
        owner_pid: int | None = None,
    ) -> tuple[list[int], int | None]:
        clean_wids = frozenset(
            int(wid)
            for wid in window_ids
            if not isinstance(wid, bool) and 1 <= int(wid) <= 0xFFFFFFFF
        )
        clean_pid = (
            int(owner_pid)
            if owner_pid is not None
            and not isinstance(owner_pid, bool)
            and 1 <= int(owner_pid) <= 0x7FFFFFFF
            else None
        )
        with self._capture_exclusions_lock:
            self._excluded_capture_window_ids = clean_wids
            self._excluded_capture_owner_pid = clean_pid
            return sorted(clean_wids), clean_pid

    def capture_exclusions(self) -> tuple[frozenset[int], frozenset[int]]:
        with self._capture_exclusions_lock:
            wids = self._excluded_capture_window_ids
            pid = self._excluded_capture_owner_pid
        if pid is not None and sys.platform != "win32":
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                with self._capture_exclusions_lock:
                    if self._excluded_capture_owner_pid == pid:
                        self._excluded_capture_owner_pid = None
                        self._excluded_capture_window_ids = frozenset()
                return frozenset(), frozenset()
            except PermissionError:
                pass
            except OSError:
                return frozenset(), frozenset()
        return wids, (frozenset({pid}) if pid is not None else frozenset())

    def _make_runtime(self) -> DesktopRuntime:
        if self._runtime_factory is not None:
            return self._runtime_factory()
        return (
            VirtualDesktopRuntime()
            if self._virtual_runtime
            else LocalDesktopRuntime(capture_exclusions_provider=self.capture_exclusions)
        )

    def status_dict(self) -> dict[str, Any]:
        ui_cfg = self._store.get()
        with self._confirm_lock:
            pending = self._pending_confirm
            confirm_payload = (
                {
                    "request_id": pending.request_id,
                    "describe": pending.describe,
                    "reason": pending.reason,
                }
                if pending is not None and not pending.resolved
                else None
            )
        ctrl = self._controller
        if ctrl is not None and ctrl.has_active_session:
            action_format = ctrl.action_format
            native_audio_stream = ctrl.supports_native_audio_stream
            video_stream_fps = ctrl.video_stream_fps
            act_while_speaking = ctrl.supports_act_while_speaking
        elif self._cached_gw_url and self._cached_gw_url == ui_cfg.gateway_url:
            action_format = self._cached_action_format
            native_audio_stream = self._cached_native_audio_stream
            video_stream_fps = self._cached_video_stream_fps
            act_while_speaking = self._cached_act_while_speaking
        else:
            action_format = "json"
            native_audio_stream = False
            video_stream_fps = 0.0
            act_while_speaking = False
        status_payload: dict[str, Any] = {
            "state": self._state,
            "active": self._state in {"running", "waiting_user"},
            "barge_in": self._barge_in,
            "streaming_init": bool(self._state != "idle" and self._barge_in and not self._goal),
            "stop_epoch": self._stop_epoch,
            "goal": self._goal,
            "step": self._step,
            "runtime": "virtual" if self._virtual_runtime else "desktop",
            "gateway_url": ui_cfg.gateway_url,
            "work_mode": ui_cfg.work_mode,
            "action_format": action_format,
            "native_audio_stream": native_audio_stream,
            "video_stream_fps": video_stream_fps,
            "act_while_speaking": act_while_speaking,
            "confirmation": confirm_payload,
            "run_id": self._run_id,
            "status_seq": self._status_seq,
            "client_req_id": self._active_client_req_id,
        }
        if self._cached_gw_url == ui_cfg.gateway_url and isinstance(
            self._cached_external_asr_configured, bool
        ):
            status_payload["external_asr_configured"] = self._cached_external_asr_configured
        return status_payload

    def observer_status_dict(self) -> dict[str, Any]:
        """Minimal redacted status for read-only trace observers (no goal or gateway URL)."""
        return {
            "active": self._state != "idle",
        }

    def observer_settings_dict(self) -> dict[str, Any]:
        """Minimal redacted settings for read-only trace observers."""
        return {}

    def _observer_payload(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        mtype = payload.get("type")
        if mtype in {"trace.event", "trace.cleared"}:
            return payload
        if mtype == "status":
            return {"type": "status", "status": self.observer_status_dict()}
        if mtype == "settings.updated":
            return {"type": "settings.updated", "settings": self.observer_settings_dict()}
        return None

    async def register(self, ws: Any, *, observer: bool = False) -> None:
        if observer:
            self._observers.add(ws)
            await self._send_safe(
                ws,
                {
                    "type": "snapshot",
                    "status": self.observer_status_dict(),
                    "settings": self.observer_settings_dict(),
                },
            )
            return
        self._clients.add(ws)
        await self._send_safe(
            ws,
            {
                "type": "snapshot",
                "status": self.status_dict(),
                "settings": self._store.get().public_dict(),
            },
        )

    def unregister(self, ws: Any) -> None:
        was_control = ws in self._clients
        self._clients.discard(ws)
        self._observers.discard(ws)
        if was_control and not self._clients and (self._task is not None or self._state != "idle"):
            self._invalidate_active_sync()

    async def _send_safe(self, ws: Any, payload: dict[str, Any]) -> bool:
        try:
            await asyncio.wait_for(ws.send_json(payload), timeout=5.0)
            return True
        except Exception:
            return False

    async def broadcast(self, payload: dict[str, Any]) -> None:
        dead: list[Any] = []
        for ws in list(self._clients):
            if not await self._send_safe(ws, payload):
                dead.append(ws)
        obs_payload = self._observer_payload(payload)
        if obs_payload is not None:
            for ws in list(self._observers):
                if not await self._send_safe(ws, obs_payload):
                    dead.append(ws)
        for ws in dead:
            self.unregister(ws)

    def sync_act_while_speaking_policy(self, settings: UiSettings | None = None) -> None:
        """Synchronize live partial-execution authorization onto any active controller."""
        cfg = settings if settings is not None else self._store.get()
        ctrl = self._controller
        if ctrl is not None and hasattr(ctrl, "set_act_while_speaking_enabled"):
            ctrl.set_act_while_speaking_enabled(
                bool(cfg.act_while_speaking and cfg.voice_auto_send)
            )

    def apply_live_settings(self, settings: UiSettings) -> None:
        """Apply hot-switchable settings immediately to any active controller."""
        ctrl = self._controller
        if ctrl is not None:
            ctrl.set_ax_tree_enabled(settings.use_ax_tree)
        self.sync_act_while_speaking_policy(settings)

    async def broadcast_settings(self) -> None:
        await self.broadcast(
            {"type": "settings.updated", "settings": self._store.get().public_dict()}
        )

    def _deny_pending_confirm_sync(self) -> tuple[str, _PendingConfirm] | None:
        with self._confirm_lock:
            pending = self._pending_confirm
            if pending is None or pending.resolved:
                self._pending_confirm = None
                return None
            pending.resolved = True
            pending.approved = False
            pending.broadcasted_resolved = True
            self._pending_confirm = None
            pending.event.set()
            return pending.request_id, pending

    def _invalidate_active_sync(
        self,
    ) -> tuple[asyncio.Task[None] | None, bool, str | None]:
        """Synchronously cancel active controller/task and bump generation on the event loop."""
        had_active = (self._task is not None and not self._task.done()) or self._state != "idle"
        self._run_id += 1
        denied = self._deny_pending_confirm_sync()
        ctrl = self._controller
        task = self._task
        ready = self._ready_event
        active_rec = self._active_recorder
        prev_step = self._step
        self._controller = None
        self._task = None
        self._ready_event = None
        self._active_recorder = None
        self._state = "idle"
        self._barge_in = False
        self._goal = ""
        self._step = 0
        self._active_client_req_id = None
        self._active_partial_keys.clear()
        self._bump_status_seq()
        if active_rec is not None and (task is None or task.done()):
            rec_run_id, rec = active_rec
            with contextlib.suppress(OSError):
                rec.end(
                    run_id=rec_run_id, completed=False, steps=prev_step, reason_code="cancelled"
                )
        if ctrl is not None:
            ctrl.cancel()
        if ready is not None:
            ready.set()
        if task is not None and not task.done():
            self._draining_tasks.add(task)
            task.add_done_callback(self._draining_tasks.discard)
            task.cancel()
        return task, had_active, (denied[0] if denied else None)

    def resolve_confirm(self, request_id: Any, approved: Any) -> bool:
        """Atomically resolve a pending confirmation with strict type & exact-ID validation."""
        if not isinstance(request_id, str) or not request_id.strip():
            return False
        if not isinstance(approved, bool):
            return False
        with self._confirm_lock:
            pending = self._pending_confirm
            if pending is None or pending.resolved:
                return False
            if pending.request_id != request_id or pending.run_id != self._run_id:
                return False
            pending.resolved = True
            pending.approved = approved
            self._pending_confirm = None
            pending.event.set()
            return True

    async def _enter_waiting_confirm(self, run_id: int, pending: _PendingConfirm) -> None:
        """Event-loop-only state transition avoiding worker-thread TOCTOU races."""
        if run_id != self._run_id or pending.resolved:
            return
        self._state = "waiting_user"
        self._bump_status_seq()
        await self.broadcast(
            {
                "type": "confirm.request",
                "request_id": pending.request_id,
                "describe": pending.describe,
                "reason": pending.reason,
                "status": self.status_dict(),
            }
        )

    async def _broadcast_status(self) -> None:
        await self.broadcast({"type": "status", "status": self.status_dict()})

    async def _broadcast_confirm_resolved(self, request_id: str, approved: bool) -> None:
        await self.broadcast(
            {
                "type": "confirm.resolved",
                "request_id": request_id,
                "approved": approved,
                "status": self.status_dict(),
            }
        )

    @staticmethod
    def _normalize_req_id(raw: str | None) -> str | None:
        if isinstance(raw, str) and raw.strip():
            return raw.strip()[:80]
        return None

    async def _leave_waiting_confirm(
        self, run_id: int, pending: _PendingConfirm, approved: bool
    ) -> None:
        if run_id == self._run_id and self._state == "waiting_user":
            self._state = "running"
        with self._confirm_lock:
            if pending.broadcasted_resolved:
                return
            pending.broadcasted_resolved = True
        self._bump_status_seq()
        await self._broadcast_confirm_resolved(pending.request_id, approved)

    def _make_confirm_callback(
        self, loop: asyncio.AbstractEventLoop, run_id: int
    ) -> Callable[[DesktopAction, str], bool]:
        def _confirm(action: DesktopAction, reason: str) -> bool:
            if run_id != self._run_id:
                return False
            req_id = f"cfm-{secrets.token_hex(6)}"
            describe = _describe_action_concrete(action)
            pending = _PendingConfirm(
                request_id=req_id, run_id=run_id, describe=describe, reason=reason
            )
            with self._confirm_lock:
                if run_id != self._run_id:
                    return False
                self._pending_confirm = pending
            asyncio.run_coroutine_threadsafe(self._enter_waiting_confirm(run_id, pending), loop)
            signaled = pending.event.wait(timeout=60.0)
            with self._confirm_lock:
                if not pending.resolved:
                    pending.resolved = True
                    pending.approved = False
                if self._pending_confirm is pending:
                    self._pending_confirm = None
                approved = bool(signaled and pending.approved and run_id == self._run_id)
            asyncio.run_coroutine_threadsafe(
                self._leave_waiting_confirm(run_id, pending, approved), loop
            )
            return approved

        return _confirm

    def _make_session_recorder(
        self, ui_cfg: UiSettings, run_id: int, goal_len: int
    ) -> _SessionRecorder | None:
        if not ui_cfg.record_session:
            return None
        with contextlib.suppress(OSError):
            return _SessionRecorder(self._store.state_dir, run_id, goal_len)
        return None

    def _build_step_callback(
        self,
        loop: asyncio.AbstractEventLoop,
        run_id: int,
        last_ask: list[str],
        recorder: _SessionRecorder | None,
        executed_steps: list[int] | None = None,
        speculative_action_ids: set[str] | None = None,
    ) -> Callable[[int, DesktopAction, ExecutionReceipt], None]:
        def _on_step(step: int, action: DesktopAction, receipt: ExecutionReceipt) -> None:
            if executed_steps is not None:
                executed_steps[0] = max(executed_steps[0], int(step))
            is_speculative = bool(
                speculative_action_ids is not None and receipt.action_id in speculative_action_ids
            )
            if recorder is not None:
                rec_entry: dict[str, Any] = {
                    "event": "step",
                    "ts_ms": int(time.time() * 1000),
                    "run_id": run_id,
                    "step": step,
                    "action_kind": action.kind.value,
                    "target": [action.target.x, action.target.y]
                    if action.target is not None
                    else None,
                    "keys": list(action.keys) if action.keys else None,
                    "ok": receipt.ok,
                    "blocked": receipt.blocked,
                    "denied": receipt.denied,
                    "latency_ms": round(receipt.latency_ms, 2),
                }
                if is_speculative:
                    rec_entry["speculative"] = True
                with contextlib.suppress(OSError):
                    recorder.write(rec_entry)
            if run_id != self._run_id:
                return
            self._step = step
            if action.kind is ActionKind.ASK:
                last_ask.append(action.reason or "需要你补充信息或确认下一步")
            if action.kind in {ActionKind.DONE, ActionKind.ASK, ActionKind.NOOP}:
                return
            desc = _describe_action_concrete(action)
            notice_payload: dict[str, Any] = {
                "type": "notice",
                "kind": "action",
                "step": step,
                "text": f"边说边动 · {desc}" if is_speculative else desc,
                "ok": receipt.ok,
            }
            if is_speculative:
                notice_payload["speculative"] = True
            asyncio.run_coroutine_threadsafe(self.broadcast(notice_payload), loop)

        return _on_step

    async def start_goal(
        self,
        goal: str,
        *,
        client_req_id: str | None = None,
        start_in_barge_in: bool = False,
    ) -> bool:
        clean_goal = (goal or "").strip()
        if not clean_goal and not start_in_barge_in:
            return False
        clean_req_id = self._normalize_req_id(client_req_id)
        if clean_req_id is not None and clean_req_id in self._cancelled_req_ids:
            return False

        if (
            not start_in_barge_in
            and clean_goal
            and self._state != "idle"
            and self._barge_in
            and not self._goal
            and self._controller is not None
        ):
            # Seamless handoff from an idle-started `streaming_init` run when the final
            # transcript arrives via `task.start` before `status(active=True)` reaches HUD.
            if clean_req_id is not None:
                self._active_client_req_id = clean_req_id
            if await self.steer_goal(clean_goal):
                return True

        prev_task, _, denied_req = self._invalidate_active_sync()
        prev_tasks = tuple(
            t for t in ({prev_task} | self._draining_tasks) if t is not None and not t.done()
        )
        run_id = self._run_id
        self._active_client_req_id = clean_req_id
        loop = asyncio.get_running_loop()
        ui_cfg = self._store.get()
        app_cfg = ui_cfg.to_app_settings(self._base_settings)
        last_ask: list[str] = []
        executed_steps: list[int] = [0]
        run_end_emitted: list[bool] = [False]
        speculative_action_ids: set[str] = set()
        t_run_start = time.perf_counter()
        recorder = self._make_session_recorder(ui_cfg, run_id, len(clean_goal))

        def _on_barge_in_change(active: bool) -> None:
            async def _sync() -> None:
                if run_id != self._run_id or self._barge_in == active:
                    return
                self._barge_in = active
                self._bump_status_seq()
                await self._broadcast_status()

            asyncio.run_coroutine_threadsafe(_sync(), loop)

        def _on_capabilities_change(caps: dict[str, Any]) -> None:
            async def _sync_caps() -> None:
                if run_id != self._run_id:
                    return
                self.update_gateway_capabilities(
                    ui_cfg.gateway_url,
                    action_format=caps.get("action_format"),
                    native_audio_stream=caps.get("native_audio_stream"),
                    video_stream_fps=caps.get("video_stream_fps"),
                    act_while_speaking=caps.get("act_while_speaking"),
                )
                self._bump_status_seq()
                await self._broadcast_status()

            asyncio.run_coroutine_threadsafe(_sync_caps(), loop)

        async def _on_transcript(msg: dict[str, Any]) -> None:
            enriched = dict(msg)
            enriched["origin_run_id"] = run_id
            mtype = enriched.get("type")
            raw_text = str(enriched.get("text") or "")
            prompt_hints = self._base_settings.audio.asr_suppress_prompts
            is_stale = run_id != self._run_id or self._state == "idle"
            if (
                mtype == "transcript.partial"
                and raw_text
                and is_asr_hallucination(raw_text, prompt_hints=prompt_hints)
            ):
                return
            if (
                mtype == "transcript.final"
                and not enriched.get("suppressed")
                and raw_text
                and is_asr_hallucination(raw_text, prompt_hints=prompt_hints)
            ):
                enriched["text"] = ""
                enriched["suppressed"] = True
                enriched["is_stop"] = False
                enriched["applied_steer"] = False
            elif is_stale and not enriched.get("is_stop"):
                enriched["text"] = ""
                enriched["suppressed"] = True
                enriched["stale_after_stop"] = True
            await self.broadcast_audio_transcript(enriched)
            if is_stale or enriched.get("suppressed") is True:
                return
            raw_err = msg.get("error")
            has_err = isinstance(raw_err, str) and bool(raw_err.strip())
            if msg.get("applied_steer") is True and not msg.get("is_stop") and not has_err:
                steered_text = str(msg.get("text") or "").strip()
                self._barge_in = False
                denied_native = self._deny_pending_confirm_sync()
                if self._state == "waiting_user":
                    self._state = "running"
                if steered_text:
                    self._goal = steered_text
                self._bump_status_seq()
                if denied_native is not None:
                    await self._broadcast_confirm_resolved(denied_native[0], False)
                await self._broadcast_status()
                if steered_text:
                    await self.broadcast(
                        {
                            "type": "notice",
                            "kind": "action",
                            "step": self._step,
                            "text": f"已按新指令调整：{steered_text}",
                            "ok": True,
                        }
                    )

        def _on_trace(ev: dict[str, Any]) -> None:
            if ev.get("speculative") is True:
                aid = ev.get("action_id")
                if isinstance(aid, str) and aid:
                    speculative_action_ids.add(aid)
            self.record_trace_sync({"run_id": run_id, **ev}, loop=loop)

        self.record_trace_sync(
            {
                "kind": "run.start",
                "run_id": run_id,
                "goal": clean_goal,
                "work_mode": ui_cfg.work_mode,
                "gateway_url": ui_cfg.gateway_url,
            },
            loop=loop,
        )

        controller = MySkyController(
            self._make_runtime(),
            app_cfg,
            confirm_callback=self._make_confirm_callback(loop, run_id),
            on_step=self._build_step_callback(
                loop, run_id, last_ask, recorder, executed_steps, speculative_action_ids
            ),
            on_barge_in_change=_on_barge_in_change,
            on_transcript=_on_transcript,
            on_capabilities_change=_on_capabilities_change,
            on_trace=_on_trace,
        )
        if hasattr(controller, "set_act_while_speaking_enabled"):
            controller.set_act_while_speaking_enabled(
                bool(ui_cfg.act_while_speaking and ui_cfg.voice_auto_send)
            )
        if start_in_barge_in:
            controller.arm_streaming_start()
        ready_event = asyncio.Event()
        task = asyncio.create_task(
            self._run_worker(
                run_id,
                controller,
                clean_goal,
                ui_cfg,
                ready_event,
                prev_tasks,
                last_ask,
                recorder,
                executed_steps,
                run_end_emitted,
                t_run_start,
                start_in_barge_in=start_in_barge_in,
            )
        )
        self._controller = controller
        self._task = task
        self._ready_event = ready_event
        self._active_recorder = (run_id, recorder) if recorder is not None else None

        def _ensure_run_closed(
            _t: asyncio.Task[None],
            rec: _SessionRecorder | None = recorder,
            rid: int = run_id,
            steps_ref: list[int] = executed_steps,
            emitted_ref: list[bool] = run_end_emitted,
            started_at: float = t_run_start,
        ) -> None:
            if rec is not None:
                with contextlib.suppress(OSError):
                    rec.end(
                        run_id=rid,
                        completed=False,
                        steps=steps_ref[0],
                        reason_code="cancelled",
                    )
            if not emitted_ref[0]:
                emitted_ref[0] = True
                with contextlib.suppress(Exception):
                    self.record_trace_sync(
                        {
                            "kind": "run.end",
                            "run_id": rid,
                            "completed": False,
                            "steps": steps_ref[0],
                            "reason": "cancelled",
                            "reason_code": "cancelled",
                            "elapsed_ms": round((time.perf_counter() - started_at) * 1000.0, 1),
                        },
                        loop=loop,
                    )

        task.add_done_callback(_ensure_run_closed)
        self._state = "running"
        self._barge_in = bool(start_in_barge_in)
        self._goal = clean_goal
        self._step = 0
        self._bump_status_seq()

        if denied_req:
            await self._broadcast_confirm_resolved(denied_req, False)
        await self._broadcast_status()
        still_current = self._run_id == run_id and self._ready_event is ready_event
        ready_event.set()
        return still_current

    async def stop_goal(
        self, reason: str = "stopped_by_user", *, cancel_req_id: str | None = None
    ) -> bool:
        clean_cancel_id = self._normalize_req_id(cancel_req_id)
        if clean_cancel_id is not None:
            if clean_cancel_id not in self._cancelled_req_ids:
                self._cancelled_req_ids.append(clean_cancel_id)
            if self._active_client_req_id != clean_cancel_id:
                return False
        old_epoch = self._stop_epoch
        self._stop_epoch += 1
        self._invalidate_active_partials(epoch=old_epoch, include_legacy_uid=True)
        task, had_active, denied_req = self._invalidate_active_sync()
        if task is not None:
            with contextlib.suppress(BaseException):
                await asyncio.wait_for(asyncio.shield(task), timeout=0.20)
        if denied_req:
            await self._broadcast_confirm_resolved(denied_req, False)
        if had_active:
            await self.broadcast(
                {
                    "type": "notice",
                    "kind": "info",
                    "text": f"已停止当前操作（{reason}）",
                    "ok": False,
                }
            )
        await self._broadcast_status()
        return had_active

    async def barge_in(self) -> bool:
        """Pause the active task for live voice interruption without killing the run."""
        ctrl = self._controller
        if ctrl is None or self._state == "idle":
            return False
        if not ctrl.barge_in():
            return False
        self._barge_in = True
        denied = self._deny_pending_confirm_sync()
        if self._state == "waiting_user":
            self._state = "running"
        self._bump_status_seq()
        if denied is not None:
            await self._broadcast_confirm_resolved(denied[0], False)
        await self._broadcast_status()
        return True

    async def hold_barge_in(
        self,
        *,
        run_id: int | None = None,
        reason: str = "error",
        require_run_id: bool = False,
        utterance_id: str | None = None,
        audio_session_id: str | None = None,
    ) -> bool:
        """Pin an active barge-in pause (disabling auto-resume) for the matching run."""
        ctrl = self._controller
        if ctrl is None or self._state == "idle" or not self._barge_in:
            return False
        if require_run_id and run_id is None:
            return False
        if run_id is not None and run_id != self._run_id:
            return False
        clean_reason = (reason or "error").strip().lower() or "error"
        invalidate_partials = clean_reason != "speech"
        if invalidate_partials:
            self._invalidate_active_partials(
                epoch=self._stop_epoch,
                utterance_id=utterance_id,
                audio_session_id=audio_session_id,
            )
        if not self._goal:
            # Never wedge an unpromoted empty `streaming_init` run in held barge-in.
            await self.resume_after_barge_in()
            return False
        if invalidate_partials:
            try:
                return bool(ctrl.hold_barge_in(invalidate_partials=True))
            except TypeError:
                return bool(ctrl.hold_barge_in())
        return bool(ctrl.hold_barge_in())

    async def resume_after_barge_in(self) -> bool:
        """Resume an active task paused by `barge_in()`."""
        ctrl = self._controller
        if ctrl is None or not self._barge_in:
            return False
        resumed = ctrl.resume_after_barge_in()
        self._barge_in = False
        self._bump_status_seq()
        await self._broadcast_status()
        return resumed

    async def partial_steer(
        self,
        text: str,
        *,
        utterance_id: str,
        stop_epoch: int | None = None,
        audio_session_id: str | None = None,
    ) -> bool:
        """Forward a live streaming partial utterance for speculative execution (active or idle)."""
        clean = (text or "").strip()
        uid = (utterance_id or "").strip()[:64]
        clean_sid = (audio_session_id or "").strip()[:64]
        if not clean or not uid:
            return False
        if stop_epoch is not None and stop_epoch != self._stop_epoch:
            return False
        if self._is_partial_invalidated(uid, stop_epoch=stop_epoch, audio_session_id=clean_sid):
            return False
        ui_cfg = self._store.get()
        if not ui_cfg.act_while_speaking or not ui_cfg.voice_auto_send:
            return False
        skey = self._partial_scope_key(uid, clean_sid)
        ctrl = self._controller
        if ctrl is not None and self._state != "idle":
            if not self._barge_in:
                return False
            accepted = ctrl.partial_steer(clean, utterance_id=skey)
            if accepted:
                self._active_partial_keys.add((self._stop_epoch, skey, uid))
            return accepted
        epoch_before = self._stop_epoch
        started = await self.start_goal("", start_in_barge_in=True)
        if (
            not started
            or self._controller is None
            or self._stop_epoch != epoch_before
            or self._is_partial_invalidated(uid, stop_epoch=stop_epoch, audio_session_id=clean_sid)
        ):
            return False
        live_cfg = self._store.get()
        if not live_cfg.act_while_speaking or not live_cfg.voice_auto_send:
            await self.resume_after_barge_in()
            return False
        accepted = self._controller.partial_steer(clean, utterance_id=skey)
        if accepted:
            self._active_partial_keys.add((self._stop_epoch, skey, uid))
        return accepted

    async def steer_goal(self, text: str) -> bool:
        """Live-steer the active task in-place, seamlessly falling back to `start_goal()` if idle."""
        clean = (text or "").strip()
        if not clean:
            return False
        ctrl = self._controller
        if ctrl is None or self._state == "idle" or not ctrl.steer_goal(clean):
            return await self.start_goal(clean)
        was_streaming_init = not self._goal
        self._barge_in = False
        denied = self._deny_pending_confirm_sync()
        if self._state == "waiting_user":
            self._state = "running"
        self._goal = clean
        if was_streaming_init and self._trace_verbose:
            self.record_trace_sync(
                {"kind": "run.goal", "run_id": self._run_id, "goal": clean},
                loop=asyncio.get_running_loop(),
            )
        if self._active_recorder is not None:
            rec_run_id, rec = self._active_recorder
            if rec_run_id == self._run_id:
                with contextlib.suppress(OSError):
                    rec.write(
                        {
                            "event": "goal.steer",
                            "ts_ms": int(time.time() * 1000),
                            "run_id": rec_run_id,
                            "steer_len": len(clean),
                        }
                    )
        self._bump_status_seq()
        if denied is not None:
            await self._broadcast_confirm_resolved(denied[0], False)
        await self._broadcast_status()
        if not was_streaming_init:
            await self.broadcast(
                {
                    "type": "notice",
                    "kind": "action",
                    "step": self._step,
                    "text": f"已按新指令调整：{clean}",
                    "ok": True,
                }
            )
        return True

    async def _broadcast_run_outcome(self, summary: Any, last_ask: list[str]) -> None:
        if summary.completed:
            await self.broadcast(
                {
                    "type": "notice",
                    "kind": "done",
                    "text": summary.reason or "已完成",
                    "ok": True,
                }
            )
        elif last_ask:
            await self.broadcast(
                {"type": "notice", "kind": "ask", "text": last_ask[-1], "ok": True}
            )
        elif summary.reason not in {"cancelled", "streaming_utterance_discarded"}:
            await self.broadcast(
                {"type": "notice", "kind": "error", "text": summary.reason, "ok": False}
            )

    async def _finalize_worker_run(self, run_id: int) -> None:
        if run_id != self._run_id:
            return
        denied = self._deny_pending_confirm_sync()
        self._state = "idle"
        self._barge_in = False
        self._active_client_req_id = None
        self._active_partial_keys.clear()
        self._controller = None
        self._task = None
        self._ready_event = None
        if self._active_recorder is not None and self._active_recorder[0] == run_id:
            self._active_recorder = None
        self._bump_status_seq()
        if denied is not None:
            await self._broadcast_confirm_resolved(denied[0], False)
        await self._broadcast_status()

    async def _run_worker(
        self,
        run_id: int,
        controller: MySkyController,
        goal: str,
        ui_cfg: UiSettings,
        ready_event: asyncio.Event,
        prev_task: asyncio.Task[None] | tuple[asyncio.Task[None], ...] | None,
        last_ask: list[str],
        recorder: _SessionRecorder | None,
        executed_steps: list[int] | None = None,
        run_end_emitted: list[bool] | None = None,
        t_run_start: float | None = None,
        start_in_barge_in: bool = False,
    ) -> None:
        steps_box = executed_steps if executed_steps is not None else [0]
        run_end_box = run_end_emitted if run_end_emitted is not None else [False]
        end_completed = False
        end_steps = 0
        end_reason = "cancelled"
        end_reason_detail = "cancelled"
        outcome_locked = False
        started_at = t_run_start if t_run_start is not None else time.perf_counter()
        prev_tasks: tuple[asyncio.Task[None], ...] = (
            ()
            if prev_task is None
            else (prev_task,)
            if isinstance(prev_task, asyncio.Task)
            else tuple(prev_task)
        )
        try:
            for prev in prev_tasks:
                if prev.done():
                    continue
                try:
                    await asyncio.shield(prev)
                except asyncio.CancelledError:
                    if run_id != self._run_id or self._controller is not controller:
                        raise
                    if not prev.done():
                        raise
                except Exception:
                    pass
            await ready_event.wait()
            if run_id != self._run_id or self._controller is not controller:
                return
            live_cfg = self._store.get()
            if hasattr(controller, "set_act_while_speaking_enabled"):
                controller.set_act_while_speaking_enabled(
                    bool(live_cfg.act_while_speaking and live_cfg.voice_auto_send)
                )
            if start_in_barge_in:
                summary = await controller.run_goal(
                    goal,
                    gateway_url=ui_cfg.gateway_url,
                    start_in_barge_in=True,
                )
            else:
                summary = await controller.run_goal(goal, gateway_url=ui_cfg.gateway_url)
            end_completed = summary.completed
            end_steps = max(int(summary.steps), steps_box[0])
            end_reason_detail = summary.reason or ("done" if summary.completed else "failed")
            end_reason = _classify_end_reason_code(
                completed=summary.completed, has_ask=bool(last_ask), raw_reason=summary.reason
            )
            outcome_locked = True
            if recorder is not None:
                with contextlib.suppress(OSError):
                    recorder.end(
                        run_id=run_id,
                        completed=end_completed,
                        steps=end_steps,
                        reason_code=end_reason,
                    )
            if run_id == self._run_id:
                await self._broadcast_run_outcome(summary, last_ask)
        except asyncio.CancelledError:
            if not outcome_locked:
                controller.cancel()
                end_completed = False
                end_steps = steps_box[0]
                end_reason = "cancelled"
                end_reason_detail = "cancelled"
            raise
        except Exception as exc:
            if not outcome_locked:
                end_completed = False
                end_steps = steps_box[0]
                end_reason = f"error:{type(exc).__name__}"
                end_reason_detail = f"执行连接异常：{type(exc).__name__}: {exc}"
                if run_id == self._run_id:
                    await self.broadcast(
                        {
                            "type": "notice",
                            "kind": "error",
                            "text": f"执行连接异常：{type(exc).__name__}",
                            "ok": False,
                        }
                    )
        finally:
            if not outcome_locked:
                with contextlib.suppress(BaseException):
                    await controller.await_pending_dispatch_reconcile(timeout=5.0)
                end_steps = max(end_steps, steps_box[0])
            if recorder is not None:
                with contextlib.suppress(OSError):
                    recorder.end(
                        run_id=run_id,
                        completed=end_completed,
                        steps=end_steps,
                        reason_code=end_reason,
                    )
            if not run_end_box[0]:
                run_end_box[0] = True
                with contextlib.suppress(Exception):
                    await self.record_trace_async(
                        {
                            "kind": "run.end",
                            "run_id": run_id,
                            "completed": end_completed,
                            "steps": end_steps,
                            "reason": end_reason_detail,
                            "reason_code": end_reason,
                            "elapsed_ms": round((time.perf_counter() - started_at) * 1000.0, 1),
                        }
                    )
            await self._finalize_worker_run(run_id)

    async def close(self) -> None:
        self._closed = True
        prewarm = self._prewarm_task
        self._prewarm_task = None
        if prewarm is not None and not prewarm.done():
            prewarm.cancel()
            with contextlib.suppress(BaseException):
                await prewarm
        await self.stop_goal("shutdown")
        draining = [t for t in self._draining_tasks if not t.done()]
        if draining:
            with contextlib.suppress(BaseException):
                await asyncio.wait_for(
                    asyncio.gather(*(asyncio.shield(t) for t in draining), return_exceptions=True),
                    timeout=2.0,
                )
        async with self._local_asr_lock:
            if self._local_asr is not None:
                asr_to_close = self._local_asr
                self._local_asr = None
                with contextlib.suppress(Exception):
                    await asr_to_close.close()


_SETTINGS_CONFLICT_DETAILS: dict[str, str] = {
    "gateway_origin_mismatch": "Gateway origin changed; re-enter token for the new gateway.",
    "gateway_origin_required": (
        "Submitting gateway_auth_token requires gateway_url or expected_gateway_url."
    ),
    "stale_revision": "Settings were updated elsewhere; please review and retry.",
}

_UNBUILT_FRONTEND_HTML = (
    "<!doctype html><html><body><h3>MySky Desktop Frontend Not Built</h3>"
    "<p>Run <code>cd desktop &amp;&amp; npm install &amp;&amp; npm run build:web</code> "
    "to compile the Liquid Glass HUD and Preferences UI.</p></body></html>"
)


@dataclass(frozen=True)
class _UiAppContext:
    store: UiSettingsStore
    hub: UiControlHub
    tickets: _WsTicketStore
    ui_token: str
    instance_id: str
    virtual_runtime: bool
    dist_dir: pathlib.Path


def _verify_ws_caller(
    ws: WebSocket, scope: WsScope, ctx: _UiAppContext
) -> tuple[bool, int, str | None]:
    client_host = ws.client.host if ws.client else None
    ws_headers = getattr(ws, "headers", {})
    ws_url = getattr(ws, "url", None)
    req_scheme = getattr(ws_url, "scheme", "ws") if ws_url is not None else "ws"
    trusted, _ = _is_trusted_request(
        req_scheme=req_scheme,
        host_header=ws_headers.get("host"),
        origin_header=ws_headers.get("origin"),
        sec_fetch_site=ws_headers.get("sec-fetch-site"),
        client_host=client_host,
    )
    if not trusted:
        return False, 4403, None

    # Never accept URL query tokens; authenticate strictly via header or single-use WS ticket subprotocol.
    raw_proto = str(ws_headers.get("sec-websocket-protocol") or "")
    offered = [p.strip() for p in raw_proto.split(",") if p.strip()]
    chosen_subprotocol = WS_SUBPROTOCOL if WS_SUBPROTOCOL in offered else None

    if _token_matches(ctx.ui_token, ws_headers.get(UI_TOKEN_HEADER)):
        return True, 1000, chosen_subprotocol

    for proto in offered:
        if proto.startswith(WS_TICKET_PREFIX):
            ticket_val = proto[len(WS_TICKET_PREFIX) :]
            if ctx.tickets.consume(ticket_val, scope):
                return True, 1000, chosen_subprotocol

    return False, 4401, None


def _register_security_middleware(app: FastAPI, ui_token: str) -> None:
    @app.middleware("http")
    async def _security_middleware(request: Request, call_next: Any) -> Response:
        client_host = request.client.host if request.client else None
        trusted, reason = _is_trusted_request(
            req_scheme=request.url.scheme,
            host_header=request.headers.get("host"),
            origin_header=request.headers.get("origin"),
            sec_fetch_site=request.headers.get("sec-fetch-site"),
            client_host=client_host,
        )
        if not trusted:
            return JSONResponse({"detail": reason}, status_code=403)

        if request.url.path.startswith("/api/"):
            supplied = request.headers.get(UI_TOKEN_HEADER)
            if not _token_matches(ui_token, supplied):
                return JSONResponse({"detail": "Unauthorized"}, status_code=401)

        response: Response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        content_type = response.headers.get("content-type", "")
        if "text/html" in content_type:
            response.headers["Content-Security-Policy"] = _CSP_POLICY
        return response


async def _update_settings_response(ctx: _UiAppContext, patch: UiSettingsPatch) -> Response:
    if patch.expected_revision is None:
        return JSONResponse(
            status_code=409,
            content={
                "detail": "expected_revision is required for settings updates",
                "current": ctx.store.get().public_dict(),
            },
        )
    try:
        updated = ctx.store.update(patch)
    except ValueError as exc:
        code = str(exc)
        if code in _SETTINGS_CONFLICT_DETAILS:
            return JSONResponse(
                status_code=409,
                content={
                    "detail": _SETTINGS_CONFLICT_DETAILS[code],
                    "code": code,
                    "current": ctx.store.get().public_dict(),
                },
            )
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    ctx.hub.apply_live_settings(updated)
    await ctx.hub.broadcast_settings()
    if updated.voice_channel == "local":
        ctx.hub.prewarm_local_asr_background()
    return JSONResponse(updated.public_dict())


async def _probe_gateway_impl(store: UiSettingsStore, req: GatewayProbeRequest) -> dict[str, Any]:
    current = store.get()
    if (
        req.gateway_auth_token is not None
        and req.gateway_auth_token.strip()
        and not (req.gateway_url or "").strip()
    ):
        raise HTTPException(
            status_code=400,
            detail="gateway_url is required when supplying gateway_auth_token",
        )
    target_ws = (req.gateway_url or current.gateway_url).strip()
    try:
        target_origin = gateway_origin_key(target_ws)
        health_url = derive_gateway_http_health(target_ws)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    headers: dict[str, str] = {}
    if req.gateway_auth_token is not None:
        token_to_send = req.gateway_auth_token.strip()
    elif target_origin == gateway_origin_key(current.gateway_url):
        token_to_send = current.gateway_auth_token
    else:
        token_to_send = ""
    if token_to_send:
        headers["Authorization"] = f"Bearer {token_to_send}"

    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=4.0, follow_redirects=False) as client:
            resp = await client.get(health_url, headers=headers)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if resp.status_code != 200:
            return {"ok": False, "latency_ms": latency_ms, "error": f"HTTP {resp.status_code}"}
        data = resp.json()
        if not isinstance(data, dict):
            return {"ok": False, "latency_ms": latency_ms, "error": "invalid_health_payload"}
        result: dict[str, Any] = {
            "ok": bool(data.get("ok", True)),
            "latency_ms": latency_ms,
            "protocol": str(data.get("protocol", "")),
            "provider": str(data.get("provider", "")),
            "model": str(data.get("model", "")),
            "asr_configured": bool(data.get("asr_configured", False)),
            "duplex_profile": str(data.get("duplex_profile", "")),
        }
        if isinstance(data.get("duplex_streaming"), bool):
            result["duplex_streaming"] = data["duplex_streaming"]
        if isinstance(data.get("live_steering"), bool):
            result["live_steering"] = data["live_steering"]
        if isinstance(data.get("act_while_speaking"), bool):
            result["act_while_speaking"] = data["act_while_speaking"]
        raw_action_fmt = data.get("action_format")
        if isinstance(raw_action_fmt, str) and raw_action_fmt.strip():
            result["action_format"] = raw_action_fmt.strip()
        if isinstance(data.get("native_audio_stream"), bool):
            result["native_audio_stream"] = data["native_audio_stream"]
        if isinstance(data.get("external_asr_configured"), bool):
            result["external_asr_configured"] = data["external_asr_configured"]
        raw_video_fps = data.get("video_stream_fps")
        if not isinstance(raw_video_fps, bool) and isinstance(raw_video_fps, int | float):
            result["video_stream_fps"] = _clamp_video_stream_fps(raw_video_fps)
        return result
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {"ok": False, "latency_ms": latency_ms, "error": _sanitize_error_detail(exc)}


def _register_api_routes(app: FastAPI, ctx: _UiAppContext) -> None:
    @app.get("/api/health")
    async def api_health() -> dict[str, Any]:
        return {
            "ok": True,
            "service": "mysky-ui",
            "instance_id": ctx.instance_id,
            "version": __version__,
            "runtime": "virtual" if ctx.virtual_runtime else "desktop",
        }

    @app.post("/api/ws-ticket")
    async def api_issue_ws_ticket(req: WsTicketRequest) -> dict[str, Any]:
        ticket, ttl_s = ctx.tickets.issue(req.scope)
        return {"ticket": ticket, "scope": req.scope, "expires_in": ttl_s}

    @app.get("/api/status")
    async def api_status() -> dict[str, Any]:
        return ctx.hub.status_dict()

    @app.get("/api/traces")
    async def api_get_traces() -> dict[str, Any]:
        return {"events": ctx.hub.traces_list(), "status": ctx.hub.observer_status_dict()}

    @app.delete("/api/traces")
    async def api_clear_traces() -> Response:
        try:
            await ctx.hub.clear_traces()
        except OSError:
            return JSONResponse(
                {"ok": False, "error": "failed_to_clear_trace_file"}, status_code=500
            )
        return JSONResponse({"ok": True})

    @app.post("/api/stop")
    async def api_stop() -> dict[str, Any]:
        stopped = await ctx.hub.stop_goal("emergency_stop")
        return {"ok": True, "stopped": stopped, "status": ctx.hub.status_dict()}

    @app.post("/api/capture-exclusions")
    async def api_set_capture_exclusions(req: CaptureExclusionsRequest) -> dict[str, Any]:
        wids, pid = ctx.hub.set_capture_exclusions(
            window_ids=req.window_ids,
            owner_pid=req.owner_pid,
        )
        return {"ok": True, "window_ids": wids, "owner_pid": pid}

    @app.get("/api/settings")
    async def api_get_settings() -> dict[str, Any]:
        return ctx.store.get().public_dict()

    @app.put("/api/settings")
    async def api_put_settings(patch: UiSettingsPatch) -> Response:
        return await _update_settings_response(ctx, patch)

    @app.post("/api/gateway/probe")
    async def api_probe_gateway(req: GatewayProbeRequest) -> dict[str, Any]:
        result = await _probe_gateway_impl(ctx.store, req)
        if result.get("ok") is True:
            current_url = ctx.store.get().gateway_url
            target_ws = (req.gateway_url or current_url).strip()
            try:
                _, _, _, normalized_target = parse_gateway_url(target_ws)
            except ValueError:
                normalized_target = ""
            if normalized_target and normalized_target == current_url:
                changed = ctx.hub.update_gateway_capabilities(
                    normalized_target,
                    action_format=result.get("action_format"),
                    native_audio_stream=result.get("native_audio_stream"),
                    video_stream_fps=result.get("video_stream_fps"),
                    act_while_speaking=result.get("act_while_speaking"),
                    external_asr_configured=result.get("external_asr_configured"),
                )
                if changed:
                    ctx.hub._bump_status_seq()
                    await ctx.hub._broadcast_status()
        return result


async def _handle_hud_ws_message(ws: WebSocket, ctx: _UiAppContext, msg: dict[str, Any]) -> None:
    mtype = str(msg.get("type") or "")
    if mtype == "ping":
        await ws.send_json({"type": "pong", "ts_ms": int(time.time() * 1000)})
    elif mtype == "task.start":
        goal = str(msg.get("goal") or "").strip()
        raw_req_id = msg.get("client_req_id")
        client_req_id = raw_req_id if isinstance(raw_req_id, str) else None
        if goal:
            await ctx.hub.start_goal(goal, client_req_id=client_req_id)
    elif mtype == "task.stop":
        reason = str(msg.get("reason") or "stopped_by_user")[:80]
        raw_cancel_id = msg.get("cancel_req_id")
        cancel_req_id = raw_cancel_id if isinstance(raw_cancel_id, str) else None
        await ctx.hub.stop_goal(reason, cancel_req_id=cancel_req_id)
    elif mtype == "task.barge_in":
        await ctx.hub.barge_in()
    elif mtype == "task.barge_in_hold":
        raw_run_id = msg.get("run_id")
        if isinstance(raw_run_id, int) and not isinstance(raw_run_id, bool):
            raw_reason = msg.get("reason")
            reason = raw_reason.strip()[:40] if isinstance(raw_reason, str) else "error"
            await ctx.hub.hold_barge_in(
                run_id=raw_run_id, reason=reason or "error", require_run_id=True
            )
    elif mtype == "task.resume":
        await ctx.hub.resume_after_barge_in()
    elif mtype == "task.steer":
        raw_text = msg.get("text")
        text = raw_text.strip() if isinstance(raw_text, str) else ""
        if text:
            await ctx.hub.steer_goal(text)
    elif mtype == "task.partial_steer":
        raw_text = msg.get("text")
        text = raw_text.strip() if isinstance(raw_text, str) else ""
        raw_uid = msg.get("utterance_id")
        uid = (
            str(raw_uid).strip()[:64]
            if isinstance(raw_uid, str | int) and not isinstance(raw_uid, bool)
            else ""
        )
        raw_stop_epoch = msg.get("stop_epoch")
        stop_epoch = (
            raw_stop_epoch
            if isinstance(raw_stop_epoch, int) and not isinstance(raw_stop_epoch, bool)
            else None
        )
        raw_sid = msg.get("audio_session_id")
        audio_session_id = raw_sid.strip()[:64] if isinstance(raw_sid, str) else None
        if text and uid:
            await ctx.hub.partial_steer(
                text,
                utterance_id=uid,
                stop_epoch=stop_epoch,
                audio_session_id=audio_session_id or None,
            )
    elif mtype == "confirm.reply":
        ctx.hub.resolve_confirm(msg.get("request_id"), msg.get("approved"))
    elif mtype == "recording.set":
        raw_enabled = msg.get("enabled")
        if isinstance(raw_enabled, bool):
            cur = ctx.store.get()
            with contextlib.suppress(ValueError):
                ctx.store.update(
                    UiSettingsPatch(expected_revision=cur.revision, record_session=raw_enabled)
                )
                await ctx.hub.broadcast_settings()


async def _run_ws_hud(ws: WebSocket, ctx: _UiAppContext) -> None:
    ok, code, subprotocol = _verify_ws_caller(ws, "hud", ctx)
    if not ok:
        await ws.close(code=code)
        return
    is_observer = ws.query_params.get("role", "").strip().lower() == "observer"
    await ws.accept(subprotocol=subprotocol)
    await ctx.hub.register(ws, observer=is_observer)
    try:
        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(msg, dict):
                continue
            if is_observer:
                if msg.get("type") == "ping":
                    await ctx.hub._send_safe(ws, {"type": "pong"})
                continue
            await _handle_hud_ws_message(ws, ctx, msg)
    except WebSocketDisconnect:
        pass
    finally:
        ctx.hub.unregister(ws)


async def _send_audio_json(ws: WebSocket, send_lock: asyncio.Lock, payload: dict[str, Any]) -> None:
    async with send_lock:
        await ws.send_json(payload)


def _apply_local_audio_control(gate: AudioGatePipeline, ctrl: dict[str, Any]) -> list[Any]:
    ctype = ctrl.get("type")
    if ctype == "state":
        gate.active = bool(ctrl.get("active", False))
        if "tts_active" in ctrl:
            gate.tts_active = bool(ctrl.get("tts_active"))
        elif not gate.active:
            gate.tts_active = False
        raw_partial = ctrl.get("partial_interval_ms")
        if isinstance(raw_partial, int) and not isinstance(raw_partial, bool):
            gate.partial_interval_ms = (
                0 if raw_partial <= 0 else max(MIN_PARTIAL_INTERVAL_MS, raw_partial)
            )
        return []
    if ctype == "flush":
        return gate.flush()
    if ctype == "reset":
        gate.reset(
            mark_tail_damaged=True,
            force_damaged=bool(ctrl.get("speech_dropped", False)),
        )
    return []


def _build_upstream_audio_conn(ui_cfg: UiSettings) -> Any:
    audio_url = derive_gateway_audio_ws(ui_cfg.gateway_url)
    headers: dict[str, str] = {}
    if ui_cfg.gateway_auth_token:
        headers["Authorization"] = f"Bearer {ui_cfg.gateway_auth_token}"
    ws_conn = websockets.connect(audio_url, additional_headers=headers, open_timeout=5.0)
    if hasattr(ws_conn, "process_redirect"):
        ws_conn.process_redirect = lambda exc: exc  # type: ignore[method-assign]
    return ws_conn


_MAX_AUDIO_ORIGIN_TRACKED = 64


def _merge_audio_state_ctrl(
    prev: dict[str, Any] | None, incoming: dict[str, Any]
) -> dict[str, Any]:
    """Merge an incremental `type=='state'` control packet into effective gate state."""
    merged: dict[str, Any] = dict(prev) if prev is not None else {}
    merged["type"] = "state"
    active = bool(incoming.get("active", False))
    merged["active"] = active
    if "tts_active" in incoming:
        merged["tts_active"] = bool(incoming.get("tts_active"))
    elif not active:
        merged["tts_active"] = False
    raw_partial = incoming.get("partial_interval_ms")
    if isinstance(raw_partial, int) and not isinstance(raw_partial, bool):
        merged["partial_interval_ms"] = raw_partial
    for key, val in incoming.items():
        if key not in {"type", "active", "tts_active", "partial_interval_ms"} and val is not None:
            merged[key] = val
    return merged


def _remember_utt_origin_run(
    origins: dict[str, int | None], utt_id: Any, active_run_id: int | None
) -> None:
    if utt_id is None:
        return
    key = str(utt_id).strip()
    if not key or key in origins:
        return
    origins[key] = active_run_id
    while len(origins) > _MAX_AUDIO_ORIGIN_TRACKED:
        origins.pop(next(iter(origins)))


def _remember_utt_stop_epoch(epochs: dict[str, int], utt_id: Any, stop_epoch: int) -> None:
    if utt_id is None:
        return
    key = str(utt_id).strip()
    if not key or key in epochs:
        return
    epochs[key] = stop_epoch
    while len(epochs) > _MAX_AUDIO_ORIGIN_TRACKED:
        epochs.pop(next(iter(epochs)))


def _is_utt_stale(
    utt_id: Any,
    origins: dict[str, int | None],
    current_active_run_id: int | None,
    *,
    stop_epochs: dict[str, int] | None = None,
    current_stop_epoch: int | None = None,
) -> bool:
    key = str(utt_id).strip() if utt_id is not None else ""
    if not key:
        return False
    origin_run = origins.get(key)
    if origin_run is not None and current_active_run_id != origin_run:
        return True
    if stop_epochs is not None and current_stop_epoch is not None:
        utt_epoch = stop_epochs.get(key)
        if utt_epoch is not None and utt_epoch != current_stop_epoch:
            return True
    return False


def _apply_stale_run_guard(
    payload: dict[str, Any],
    origins: dict[str, int | None],
    current_active_run_id: int | None,
    *,
    stop_epochs: dict[str, int] | None = None,
    current_stop_epoch: int | None = None,
) -> None:
    """Attach `origin_run_id` and suppress stale finals after origin run ends or stop bumps."""
    raw_uid = payload.get("utterance_id")
    key = str(raw_uid).strip() if raw_uid is not None else ""
    if not key:
        return
    chunk_truncated = bool(payload.get("chunk_truncated"))
    origin_run = origins.get(key) if chunk_truncated else origins.pop(key, None)
    utt_epoch = (
        (stop_epochs.get(key) if chunk_truncated else stop_epochs.pop(key, None))
        if stop_epochs is not None
        else None
    )
    if origin_run is not None:
        payload["origin_run_id"] = origin_run
    stale_run = origin_run is not None and current_active_run_id != origin_run
    stale_stop = (
        utt_epoch is not None and current_stop_epoch is not None and utt_epoch != current_stop_epoch
    )
    if not payload.get("is_stop") and (stale_run or stale_stop):
        payload["text"] = ""
        payload["suppressed"] = True
        payload["stale_after_stop"] = True
        payload["stale_from_ended_run"] = True


async def _emit_audio_handover(
    ws: WebSocket,
    client_state: _AudioClientState,
    extra_uids: list[str] | None = None,
    *,
    include_submitted: bool = True,
    defer_flush_ack: bool = False,
) -> None:
    """Atomically retire open/submitted `native-...` utterance IDs under `send_lock`."""
    async with client_state.send_lock:
        handed_off = set(client_state.open_native_uids)
        client_state.open_native_uids.clear()
        if include_submitted:
            handed_off.update(client_state.submitted_native_uids)
            client_state.submitted_native_uids.clear()
        if extra_uids:
            handed_off.update(uid for uid in extra_uids if uid)
        if handed_off:
            await ws.send_json({"type": "audio.handover", "utterance_ids": sorted(handed_off)})
        if defer_flush_ack:
            client_state.pending_flush_ack = False
        elif (
            client_state.pending_flush_ack
            and not client_state.open_native_uids
            and not client_state.submitted_native_uids
        ):
            client_state.pending_flush_ack = False
            await ws.send_json({"type": "audio.flushed"})


async def _maybe_send_audio_flushed(ws: WebSocket, client_state: _AudioClientState) -> bool:
    """Send `audio.flushed` once no native utterance is open/submitted; else arm deferred ack."""
    async with client_state.send_lock:
        if client_state.open_native_uids or client_state.submitted_native_uids:
            client_state.pending_flush_ack = True
            return False
        client_state.pending_flush_ack = False
        await ws.send_json({"type": "audio.flushed"})
        return True


def _build_stale_native_final(ev: Any, utt_id: str, origin_run: int) -> dict[str, Any]:
    return {
        "type": "transcript.final",
        "text": "",
        "is_stop": False,
        "suppressed": True,
        "stale_after_stop": True,
        "origin_run_id": origin_run,
        "native_audio": True,
        "applied_steer": False,
        "bytes": len(ev.pcm16),
        "reason": ev.reason or "silence",
        "chunk_index": ev.chunk_index,
        "chunk_truncated": bool(ev.truncated),
        "utterance_id": utt_id,
        "audio_incomplete": bool(getattr(ev, "damaged", False)),
    }


def _drop_native_origin_keys(origins: dict[str, int | None], prefix: str) -> None:
    if not prefix:
        origins.clear()
        return
    for key in [k for k in origins if k.startswith(prefix)]:
        origins.pop(key, None)


async def _emit_local_audio_events(
    ws: WebSocket,
    client_state: _AudioClientState,
    ctx: _UiAppContext,
    events: list[Any],
    sample_rate: int,
    *,
    native_utt_prefix: str = "",
    utt_origin_run: dict[str, int | None] | None = None,
) -> list[Any]:
    """Process local VAD events for native audio passthrough; return unsubmitted `utterance_end`s."""
    unsubmitted: list[Any] = []
    send_lock = client_state.send_lock
    for ev in events:
        utt_id = f"{native_utt_prefix}{ev.utterance_id}"
        if ev.kind in {"speech_start", "barge_in"}:
            if utt_origin_run is not None:
                _remember_utt_origin_run(utt_origin_run, utt_id, ctx.hub.active_run_id())
            async with send_lock:
                client_state.pending_flush_ack = False
                client_state.open_native_uids.add(utt_id)
                await ws.send_json(
                    {
                        "type": ev.kind,
                        "rms": round(ev.rms, 5),
                        "vad_prob": round(ev.vad_prob, 3),
                        "snr_ratio": round(ev.snr_ratio, 2),
                        "utterance_id": utt_id,
                    }
                )
            await ctx.hub.barge_in()
        elif ev.kind == "utterance_end":
            origin_run = utt_origin_run.get(utt_id) if utt_origin_run is not None else None
            if origin_run is not None and ctx.hub.active_run_id() != origin_run:
                if not ev.truncated and utt_origin_run is not None:
                    utt_origin_run.pop(utt_id, None)
                async with send_lock:
                    if not ev.truncated:
                        client_state.open_native_uids.discard(utt_id)
                        client_state.submitted_native_uids.discard(utt_id)
                    await ws.send_json(_build_stale_native_final(ev, utt_id, origin_run))
                continue
            if ev.pcm16:
                auto_steer = bool(ctx.store.get().voice_auto_send)
                pre_registered = not ev.truncated
                if pre_registered:
                    async with send_lock:
                        client_state.submitted_native_uids.add(utt_id)
                try:
                    submitted = await ctx.hub.submit_native_audio(
                        ev.pcm16,
                        sample_rate=sample_rate,
                        utterance_id=utt_id,
                        auto_steer=auto_steer,
                    )
                except BaseException:
                    if pre_registered:
                        async with send_lock:
                            client_state.submitted_native_uids.discard(utt_id)
                    raise
                if submitted:
                    if not ev.truncated:
                        if utt_origin_run is not None:
                            utt_origin_run.pop(utt_id, None)
                        async with send_lock:
                            client_state.open_native_uids.discard(utt_id)
                else:
                    if pre_registered:
                        async with send_lock:
                            client_state.submitted_native_uids.discard(utt_id)
                    unsubmitted.append(ev)
            elif not ev.truncated:
                if utt_origin_run is not None:
                    utt_origin_run.pop(utt_id, None)
                async with send_lock:
                    client_state.open_native_uids.discard(utt_id)
    return unsubmitted


def _parse_audio_ctrl_json(raw_text: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(raw_text)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


async def _run_native_audio_loop(
    ws: WebSocket,
    send_lock: asyncio.Lock,
    ctx: _UiAppContext,
    *,
    native_utt_prefix: str = "",
    audio_session_id: str = "",
    client_state: _AudioClientState | None = None,
) -> None:
    """Resilient local VAD loop when upstream `/ws/audio` was unavailable at connect time.

    Retries upstream `/ws/audio` on demand if an utterance finishes while idle; if still
    unreachable, reports explicit `error="idle_asr_unavailable"` instead of silent suppression,
    and remains alive so subsequent active native-audio tasks can reuse the same mic stream.
    """
    audio_cfg = ctx.hub.audio_settings
    sample_rate = audio_cfg.sample_rate
    gate = AudioGatePipeline(settings=audio_cfg)
    last_state_ctrl: dict[str, Any] | None = None
    state = (
        client_state
        if client_state is not None
        else (ctx.hub.get_audio_client_state(ws) or _AudioClientState(send_lock=send_lock))
    )
    utt_origin_run: dict[str, int | None] = {}
    native_active_run_id: int | None = ctx.hub.active_run_id()
    await _send_audio_json(
        ws,
        state.send_lock,
        {
            "type": "audio.ready",
            "sample_rate": sample_rate,
            "native_audio": True,
            "audio_session_id": audio_session_id or f"as-{secrets.token_hex(4)}",
        },
    )
    while True:
        pkt = await ws.receive()
        if pkt.get("type") == "websocket.disconnect":
            return
        cur_run_id = ctx.hub.active_run_id()
        if native_active_run_id is not None and cur_run_id != native_active_run_id:
            await _emit_audio_handover(ws, state)
            utt_origin_run.clear()
            gate.reset()
        native_active_run_id = cur_run_id

        events: list[Any] = []
        flush_ack = False
        if pkt.get("text") is not None:
            ctrl = _parse_audio_ctrl_json(pkt["text"])
            if ctrl is not None:
                if ctrl.get("type") == "state":
                    last_state_ctrl = _merge_audio_state_ctrl(last_state_ctrl, ctrl)
                elif ctrl.get("type") == "reset":
                    async with state.send_lock:
                        state.open_native_uids.clear()
                        state.submitted_native_uids.clear()
                        state.pending_flush_ack = False
                    utt_origin_run.clear()
                flush_ack = ctrl.get("type") == "flush" and ctrl.get("ack") is True
                events = _apply_local_audio_control(gate, ctrl)
        elif pkt.get("bytes") is not None:
            events = gate.push_pcm16(pkt["bytes"])
        if not events:
            if flush_ack:
                await _maybe_send_audio_flushed(ws, state)
            continue
        unsubmitted = await _emit_local_audio_events(
            ws,
            state,
            ctx,
            events,
            sample_rate,
            native_utt_prefix=native_utt_prefix,
            utt_origin_run=utt_origin_run,
        )
        if not unsubmitted:
            if flush_ack:
                await _maybe_send_audio_flushed(ws, state)
            continue

        # Filter out any utterance whose origin run ended during `submit_native_audio` before reconnecting.
        pre_live_run_id = ctx.hub.active_run_id()
        pending_reconnect: list[Any] = []
        for ev in unsubmitted:
            utt_id = f"{native_utt_prefix}{ev.utterance_id}"
            origin_run = utt_origin_run.get(utt_id)
            if origin_run is not None and pre_live_run_id != origin_run:
                if not ev.truncated:
                    utt_origin_run.pop(utt_id, None)
                async with state.send_lock:
                    if not ev.truncated:
                        state.open_native_uids.discard(utt_id)
                        state.submitted_native_uids.discard(utt_id)
                    await ws.send_json(_build_stale_native_final(ev, utt_id, origin_run))
            else:
                pending_reconnect.append(ev)
        if not pending_reconnect:
            if flush_ack:
                await _maybe_send_audio_flushed(ws, state)
            continue

        # Attempt one on-demand upstream `/ws/audio` reconnect so genuine idle utterances work.
        reconnected = False
        try:
            fresh_cfg = ctx.store.get()
            ws_conn = _build_upstream_audio_conn(fresh_cfg)
            async with ws_conn as upstream:
                reconnected = True
                fresh_unsubmitted: list[Any] = []
                live_run_id = ctx.hub.active_run_id()
                for ev in pending_reconnect:
                    utt_id = f"{native_utt_prefix}{ev.utterance_id}"
                    origin_run = (
                        utt_origin_run.get(utt_id)
                        if ev.truncated
                        else utt_origin_run.pop(utt_id, None)
                    )
                    if origin_run is not None and live_run_id != origin_run:
                        async with state.send_lock:
                            state.open_native_uids.discard(utt_id)
                            state.submitted_native_uids.discard(utt_id)
                            await ws.send_json(_build_stale_native_final(ev, utt_id, origin_run))
                    else:
                        fresh_unsubmitted.append(ev)
                await _emit_audio_handover(
                    ws,
                    state,
                    [f"{native_utt_prefix}{ev.utterance_id}" for ev in fresh_unsubmitted],
                    defer_flush_ack=bool(fresh_unsubmitted and flush_ack),
                )
                if last_state_ctrl is not None:
                    await upstream.send(json.dumps(last_state_ctrl))
                for idx, ev in enumerate(fresh_unsubmitted):
                    await upstream.send(ev.pcm16)
                    send_ack = flush_ack and idx == len(fresh_unsubmitted) - 1
                    await upstream.send(
                        json.dumps(
                            {"type": "flush", "ack": True} if send_ack else {"type": "flush"}
                        )
                    )
                if not fresh_unsubmitted and flush_ack:
                    await _maybe_send_audio_flushed(ws, state)
                await _relay_audio_streams(
                    ws,
                    upstream,
                    ctx=ctx,
                    send_lock=state.send_lock,
                    native_utt_prefix=native_utt_prefix,
                    initial_state_ctrl=last_state_ctrl,
                    client_state=state,
                )
                return
        except (WebSocketDisconnect, asyncio.CancelledError):
            raise
        except Exception:
            if reconnected:
                return

        live_run_id = ctx.hub.active_run_id()
        for ev in pending_reconnect:
            utt_id = f"{native_utt_prefix}{ev.utterance_id}"
            origin_run = (
                utt_origin_run.get(utt_id) if ev.truncated else utt_origin_run.pop(utt_id, None)
            )
            if origin_run is not None and live_run_id != origin_run:
                async with state.send_lock:
                    state.open_native_uids.discard(utt_id)
                    state.submitted_native_uids.discard(utt_id)
                    await ws.send_json(_build_stale_native_final(ev, utt_id, origin_run))
                continue
            async with state.send_lock:
                state.open_native_uids.discard(utt_id)
                await ws.send_json(
                    {
                        "type": "transcript.final",
                        "text": "",
                        "is_stop": False,
                        "suppressed": False,
                        "native_audio": True,
                        "applied_steer": False,
                        "error": "idle_asr_unavailable",
                        "bytes": len(ev.pcm16),
                        "reason": ev.reason or "silence",
                        "chunk_index": ev.chunk_index,
                        "chunk_truncated": bool(ev.truncated),
                        "utterance_id": utt_id,
                        "audio_incomplete": bool(getattr(ev, "damaged", False)),
                    }
                )
        if flush_ack:
            await _maybe_send_audio_flushed(ws, state)


async def _relay_audio_streams(
    ws: WebSocket,
    upstream: Any,
    *,
    ctx: _UiAppContext,
    send_lock: asyncio.Lock,
    native_utt_prefix: str = "",
    initial_state_ctrl: dict[str, Any] | None = None,
    client_state: _AudioClientState | None = None,
) -> None:
    audio_cfg = ctx.hub.audio_settings
    sample_rate = audio_cfg.sample_rate
    local_gate: AudioGatePipeline | None = None
    upstream_gate: AudioGatePipeline | None = None
    in_native_mode = False
    native_active_run_id: int | None = None
    last_state_ctrl: dict[str, Any] | None = (
        _merge_audio_state_ctrl(None, initial_state_ctrl)
        if initial_state_ctrl is not None
        else None
    )
    upstream_state_synced = True
    state = (
        client_state
        if client_state is not None
        else (ctx.hub.get_audio_client_state(ws) or _AudioClientState(send_lock=send_lock))
    )
    upstream_open_uids: set[str] = set()
    utt_origin_run: dict[str, int | None] = {}
    utt_stop_epoch: dict[str, int] = {}
    upstream_gate_speech_run: int | None = None
    upstream_gate_stop_epoch: int | None = None
    upstream_final_seen_for_gate: bool = False

    def _feed_upstream_gate_pcm(pcm: bytes) -> None:
        nonlocal upstream_gate, upstream_gate_speech_run, upstream_gate_stop_epoch
        nonlocal upstream_final_seen_for_gate
        if upstream_gate is None:
            upstream_gate = AudioGatePipeline(settings=audio_cfg)
            if last_state_ctrl is not None:
                _apply_local_audio_control(upstream_gate, last_state_ctrl)
        for ev in upstream_gate.push_pcm16(pcm):
            if ev.kind in {"speech_start", "barge_in"}:
                upstream_gate_speech_run = ctx.hub.active_run_id()
                upstream_gate_stop_epoch = ctx.hub.stop_epoch
                upstream_final_seen_for_gate = False
            elif (
                ev.kind == "utterance_end"
                and upstream_final_seen_for_gate
                and not upstream_open_uids
            ):
                upstream_gate_speech_run = None
                upstream_gate_stop_epoch = None
                upstream_final_seen_for_gate = False

    def _feed_upstream_gate_ctrl(ctrl: dict[str, Any]) -> None:
        nonlocal upstream_gate_speech_run, upstream_gate_stop_epoch
        nonlocal upstream_final_seen_for_gate
        if ctrl.get("type") == "reset":
            upstream_open_uids.clear()
            utt_stop_epoch.clear()
            upstream_gate_speech_run = None
            upstream_gate_stop_epoch = None
            upstream_final_seen_for_gate = False
        if upstream_gate is not None:
            _apply_local_audio_control(upstream_gate, ctrl)

    async def _client_to_upstream() -> None:
        nonlocal local_gate, in_native_mode, native_active_run_id
        nonlocal last_state_ctrl, upstream_state_synced, upstream_gate_speech_run
        nonlocal upstream_gate_stop_epoch, upstream_final_seen_for_gate
        while True:
            pkt = await ws.receive()
            if pkt.get("type") == "websocket.disconnect":
                return

            want_native = ctx.hub.native_audio_active()
            if (
                want_native
                and not in_native_mode
                and upstream_gate is not None
                and upstream_gate.has_active_speech
            ):
                # Keep an in-flight upstream utterance intact before switching into native mode.
                want_native = False

            if want_native:
                carry_pcm = b""
                if not in_native_mode:
                    in_native_mode = True
                    native_active_run_id = ctx.hub.active_run_id()
                    if local_gate is None:
                        local_gate = AudioGatePipeline(settings=audio_cfg)
                    else:
                        local_gate.reset()
                    if last_state_ctrl is not None:
                        _apply_local_audio_control(local_gate, last_state_ctrl)
                    if not upstream_open_uids:
                        with contextlib.suppress(Exception):
                            await upstream.send(json.dumps({"type": "reset"}))
                        if upstream_gate is not None:
                            carry_pcm = upstream_gate.drain_pre_onset_pcm()
                            upstream_gate.reset()
                            upstream_gate_speech_run = None
                            upstream_gate_stop_epoch = None
                            upstream_final_seen_for_gate = False
                else:
                    cur_run_id = ctx.hub.active_run_id()
                    if native_active_run_id is not None and cur_run_id != native_active_run_id:
                        await _emit_audio_handover(ws, state)
                        _drop_native_origin_keys(utt_origin_run, native_utt_prefix)
                        if local_gate is not None:
                            local_gate.reset()
                        native_active_run_id = cur_run_id
                    elif native_active_run_id is None:
                        native_active_run_id = cur_run_id
                assert local_gate is not None
                events: list[Any] = []
                flush_ack = False
                if pkt.get("text") is not None:
                    ctrl = _parse_audio_ctrl_json(pkt["text"])
                    if ctrl is not None:
                        ctype = ctrl.get("type")
                        flush_ack = ctype == "flush" and ctrl.get("ack") is True
                        if ctype == "state":
                            last_state_ctrl = _merge_audio_state_ctrl(last_state_ctrl, ctrl)
                            upstream_state_synced = False
                            events = _apply_local_audio_control(local_gate, ctrl)
                            if carry_pcm:
                                events.extend(local_gate.push_pcm16(carry_pcm))
                        elif ctype == "reset":
                            async with state.send_lock:
                                state.open_native_uids.clear()
                                state.submitted_native_uids.clear()
                                state.pending_flush_ack = False
                            _drop_native_origin_keys(utt_origin_run, native_utt_prefix)
                            events = _apply_local_audio_control(local_gate, ctrl)
                        else:
                            if carry_pcm:
                                events.extend(local_gate.push_pcm16(carry_pcm))
                            events.extend(_apply_local_audio_control(local_gate, ctrl))
                    elif carry_pcm:
                        events = local_gate.push_pcm16(carry_pcm)
                elif pkt.get("bytes") is not None:
                    pcm_in = carry_pcm + pkt["bytes"] if carry_pcm else pkt["bytes"]
                    events = local_gate.push_pcm16(pcm_in)
                if not events:
                    if flush_ack:
                        await _maybe_send_audio_flushed(ws, state)
                    continue
                unsubmitted = await _emit_local_audio_events(
                    ws,
                    state,
                    ctx,
                    events,
                    sample_rate,
                    native_utt_prefix=native_utt_prefix,
                    utt_origin_run=utt_origin_run,
                )
                if not unsubmitted:
                    if flush_ack:
                        await _maybe_send_audio_flushed(ws, state)
                    continue
                live_run_id = ctx.hub.active_run_id()
                fresh_unsubmitted: list[Any] = []
                for ev in unsubmitted:
                    utt_id = f"{native_utt_prefix}{ev.utterance_id}"
                    origin_run = (
                        utt_origin_run.get(utt_id)
                        if ev.truncated
                        else utt_origin_run.pop(utt_id, None)
                    )
                    if origin_run is not None and live_run_id != origin_run:
                        async with state.send_lock:
                            state.open_native_uids.discard(utt_id)
                            state.submitted_native_uids.discard(utt_id)
                            await ws.send_json(_build_stale_native_final(ev, utt_id, origin_run))
                    else:
                        fresh_unsubmitted.append(ev)
                if not fresh_unsubmitted:
                    if flush_ack:
                        await _maybe_send_audio_flushed(ws, state)
                    continue
                await _emit_audio_handover(
                    ws,
                    state,
                    [f"{native_utt_prefix}{ev.utterance_id}" for ev in fresh_unsubmitted],
                    defer_flush_ack=flush_ack,
                )
                upstream_gate_speech_run = live_run_id
                if last_state_ctrl is not None and not upstream_state_synced:
                    await upstream.send(json.dumps(last_state_ctrl))
                    _feed_upstream_gate_ctrl(last_state_ctrl)
                    upstream_state_synced = True
                for idx, ev in enumerate(fresh_unsubmitted):
                    await upstream.send(ev.pcm16)
                    send_ack = flush_ack and idx == len(fresh_unsubmitted) - 1
                    await upstream.send(
                        json.dumps(
                            {"type": "flush", "ack": True} if send_ack else {"type": "flush"}
                        )
                    )
                if upstream_gate is not None:
                    upstream_gate.reset()
                continue

            arriving_ctrl: dict[str, Any] | None = None
            arriving_state = False
            if pkt.get("text") is not None:
                arriving_ctrl = _parse_audio_ctrl_json(pkt["text"])
                if arriving_ctrl is not None and arriving_ctrl.get("type") == "state":
                    arriving_state = True
                    last_state_ctrl = _merge_audio_state_ctrl(last_state_ctrl, arriving_ctrl)

            if in_native_mode:
                in_native_mode = False
                stopped_native_run = (
                    native_active_run_id is not None
                    and ctx.hub.active_run_id() != native_active_run_id
                )
                native_active_run_id = None
                arriving_flush_ack = (
                    arriving_ctrl is not None
                    and arriving_ctrl.get("type") == "flush"
                    and arriving_ctrl.get("ack") is True
                )
                await _emit_audio_handover(ws, state, defer_flush_ack=arriving_flush_ack)
                _drop_native_origin_keys(utt_origin_run, native_utt_prefix)
                if last_state_ctrl is not None and (arriving_state or not upstream_state_synced):
                    await upstream.send(json.dumps(last_state_ctrl))
                    _feed_upstream_gate_ctrl(last_state_ctrl)
                    upstream_state_synced = True
                if local_gate is not None:
                    if stopped_native_run:
                        local_gate.reset()
                    else:
                        pre_onset = local_gate.drain_pre_onset_pcm()
                        handover_chunks = (
                            [pre_onset]
                            if pre_onset
                            else [
                                ev.pcm16
                                for ev in local_gate.flush()
                                if ev.kind == "utterance_end" and ev.pcm16
                            ]
                        )
                        for chunk in handover_chunks:
                            await upstream.send(chunk)
                            _feed_upstream_gate_pcm(chunk)
                if arriving_state:
                    continue

            if pkt.get("bytes") is not None:
                await upstream.send(pkt["bytes"])
                _feed_upstream_gate_pcm(pkt["bytes"])
            elif pkt.get("text") is not None:
                await upstream.send(pkt["text"])
                if arriving_ctrl is not None:
                    _feed_upstream_gate_ctrl(arriving_ctrl)
                if arriving_state:
                    upstream_state_synced = True

    async def _upstream_to_client() -> None:
        nonlocal upstream_gate_speech_run, upstream_gate_stop_epoch
        nonlocal upstream_final_seen_for_gate
        async for raw_msg in upstream:
            if isinstance(raw_msg, bytes):
                continue
            try:
                parsed = json.loads(raw_msg)
            except ValueError:
                continue
            if not isinstance(parsed, dict):
                continue
            mtype = parsed.get("type")
            raw_uid = parsed.get("utterance_id")
            uid_key = str(raw_uid).strip() if raw_uid is not None else ""
            if mtype in {"speech_start", "barge_in", "transcript.partial"}:
                if uid_key:
                    upstream_open_uids.add(uid_key)
                cur_run = ctx.hub.active_run_id()
                origin = cur_run if cur_run is not None else upstream_gate_speech_run
                _remember_utt_origin_run(utt_origin_run, raw_uid, origin)
                epoch_val = (
                    upstream_gate_stop_epoch
                    if upstream_gate_stop_epoch is not None
                    else ctx.hub.stop_epoch
                )
                _remember_utt_stop_epoch(utt_stop_epoch, raw_uid, epoch_val)
                if mtype == "transcript.partial" and (
                    is_asr_hallucination(
                        str(parsed.get("text") or ""),
                        prompt_hints=audio_cfg.asr_suppress_prompts,
                    )
                    or _is_utt_stale(
                        raw_uid,
                        utt_origin_run,
                        cur_run,
                        stop_epochs=utt_stop_epoch,
                        current_stop_epoch=ctx.hub.stop_epoch,
                    )
                ):
                    continue
            elif mtype == "transcript.final":
                if uid_key and not parsed.get("chunk_truncated"):
                    upstream_open_uids.discard(uid_key)
                    if not upstream_open_uids:
                        if upstream_gate is not None and upstream_gate.has_active_speech:
                            upstream_final_seen_for_gate = True
                        else:
                            upstream_gate_speech_run = None
                            upstream_gate_stop_epoch = None
                            upstream_final_seen_for_gate = False
                if not parsed.get("suppressed") and is_asr_hallucination(
                    str(parsed.get("text") or ""),
                    prompt_hints=audio_cfg.asr_suppress_prompts,
                ):
                    parsed["text"] = ""
                    parsed["suppressed"] = True
                    parsed["is_stop"] = False
                _apply_stale_run_guard(
                    parsed,
                    utt_origin_run,
                    ctx.hub.active_run_id(),
                    stop_epochs=utt_stop_epoch,
                    current_stop_epoch=ctx.hub.stop_epoch,
                )
            elif mtype == "transcript.error":
                if uid_key:
                    upstream_open_uids.discard(uid_key)
                    utt_origin_run.pop(uid_key, None)
                    utt_stop_epoch.pop(uid_key, None)
                if not upstream_open_uids:
                    upstream_gate_speech_run = None
                    upstream_gate_stop_epoch = None
                    upstream_final_seen_for_gate = False
            elif mtype == "audio.flushed":
                upstream_open_uids.clear()
                upstream_gate_speech_run = None
                upstream_gate_stop_epoch = None
                upstream_final_seen_for_gate = False
            await _send_audio_json(ws, send_lock, parsed)

    t_up = asyncio.create_task(_client_to_upstream())
    t_down = asyncio.create_task(_upstream_to_client())
    try:
        await asyncio.wait({t_up, t_down}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in (t_up, t_down):
            if not task.done():
                task.cancel()
        await asyncio.gather(t_up, t_down, return_exceptions=True)


async def _run_local_asr_loop(
    ws: WebSocket,
    send_lock: asyncio.Lock,
    ctx: _UiAppContext,
    *,
    audio_session_id: str = "",
) -> None:
    """Run streaming VAD + on-device SenseVoice ASR completely locally with zero network hop."""
    audio_cfg = ctx.hub.audio_settings
    sample_rate = audio_cfg.sample_rate
    session_tag = audio_session_id or f"as-{secrets.token_hex(4)}"
    try:
        local_asr = await ctx.hub.get_local_asr()
    except Exception as exc:
        detail = _sanitize_local_asr_error(exc)
        await _send_audio_json(ws, send_lock, {"type": "audio.error", "detail": detail})
        return

    gate = AudioGatePipeline(settings=audio_cfg)
    utt_origin_run: dict[str, int | None] = {}
    utt_stop_epoch: dict[str, int] = {}

    async def _send_locked(payload: dict[str, Any]) -> None:
        mtype = payload.get("type")
        if mtype == "transcript.error":
            raw_uid = payload.get("utterance_id")
            uid_clean = str(raw_uid).strip() if raw_uid is not None else ""
            stale_err = _is_utt_stale(
                raw_uid,
                utt_origin_run,
                ctx.hub.active_run_id(),
                stop_epochs=utt_stop_epoch,
                current_stop_epoch=ctx.hub.stop_epoch,
            )
            if uid_clean:
                utt_origin_run.pop(uid_clean, None)
                utt_stop_epoch.pop(uid_clean, None)
            if not stale_err:
                await ctx.hub.hold_barge_in(
                    reason="error",
                    utterance_id=uid_clean or None,
                    audio_session_id=session_tag,
                )
        elif mtype == "transcript.partial":
            if _is_utt_stale(
                payload.get("utterance_id"),
                utt_origin_run,
                ctx.hub.active_run_id(),
                stop_epochs=utt_stop_epoch,
                current_stop_epoch=ctx.hub.stop_epoch,
            ):
                return
        elif mtype == "transcript.final":
            _apply_stale_run_guard(
                payload,
                utt_origin_run,
                ctx.hub.active_run_id(),
                stop_epochs=utt_stop_epoch,
                current_stop_epoch=ctx.hub.stop_epoch,
            )
        await _send_audio_json(ws, send_lock, payload)

    runner = AudioStreamSession(
        send_json=_send_locked,
        asr=local_asr,
        sample_rate=sample_rate,
        prompt_hints=audio_cfg.asr_suppress_prompts,
    )
    await _send_audio_json(
        ws,
        send_lock,
        {
            "type": "audio.ready",
            "sample_rate": sample_rate,
            "native_audio": False,
            "asr_mode": "local",
            "flush_ack": True,
            "audio_session_id": session_tag,
        },
    )
    try:
        while True:
            pkt = await ws.receive()
            if pkt.get("type") == "websocket.disconnect":
                return
            events: list[Any] = []
            flush_ack = False
            if pkt.get("text") is not None:
                try:
                    ctrl = json.loads(pkt["text"])
                except ValueError:
                    ctrl = {}
                if isinstance(ctrl, dict):
                    if ctrl.get("type") == "reset":
                        runner.on_reset()
                        utt_origin_run.clear()
                        utt_stop_epoch.clear()
                    flush_ack = ctrl.get("type") == "flush" and ctrl.get("ack") is True
                    events = _apply_local_audio_control(gate, ctrl)
            elif pkt.get("bytes") is not None:
                events = gate.push_pcm16(pkt["bytes"])
            for ev in events:
                if ev.kind in {"speech_start", "barge_in", "utterance_partial", "utterance_end"}:
                    _remember_utt_origin_run(
                        utt_origin_run, ev.utterance_id, ctx.hub.active_run_id()
                    )
                    _remember_utt_stop_epoch(utt_stop_epoch, ev.utterance_id, ctx.hub.stop_epoch)
                await runner.emit(ev, active=gate.active)
            if flush_ack:
                await runner.emit_flushed()
    except WebSocketDisconnect:
        return
    finally:
        await runner.close()


async def _run_ws_hud_audio(ws: WebSocket, ctx: _UiAppContext) -> None:
    """Authenticated bidirectional proxy between HUD microphone PCM and local/native/gateway audio."""
    ok, code, subprotocol = _verify_ws_caller(ws, "audio", ctx)
    if not ok:
        await ws.close(code=code)
        return
    await ws.accept(subprotocol=subprotocol)
    ui_cfg = ctx.store.get()
    if ui_cfg.voice_channel == "off":
        await ws.send_json({"type": "audio.error", "detail": "voice_channel is disabled"})
        await ws.close(code=1008)
        return

    send_lock = asyncio.Lock()
    audio_session_id = f"as-{secrets.token_hex(4)}"
    native_utt_prefix = f"native-{secrets.token_hex(4)}-"
    client_state = ctx.hub.register_audio_client(ws, send_lock)
    try:
        if ui_cfg.voice_channel == "local":
            await _run_local_asr_loop(ws, send_lock, ctx, audio_session_id=audio_session_id)
            return
        upstream_connected = False
        try:
            ws_conn = _build_upstream_audio_conn(ui_cfg)
            async with ws_conn as upstream:
                upstream_connected = True
                await _send_audio_json(
                    ws,
                    send_lock,
                    {
                        "type": "audio.ready",
                        "sample_rate": ctx.hub.audio_settings.sample_rate,
                        "native_audio": ctx.hub.native_audio_active(),
                        "audio_session_id": audio_session_id,
                    },
                )
                await _relay_audio_streams(
                    ws,
                    upstream,
                    ctx=ctx,
                    send_lock=send_lock,
                    native_utt_prefix=native_utt_prefix,
                    client_state=client_state,
                )
                return
        except (WebSocketDisconnect, asyncio.CancelledError):
            raise
        except Exception as exc:
            if upstream_connected or not ctx.hub.native_audio_active():
                with contextlib.suppress(Exception):
                    await _send_audio_json(
                        ws,
                        send_lock,
                        {
                            "type": "audio.error",
                            "detail": f"语音通道连接失败：{type(exc).__name__}",
                        },
                    )
                return
        await _run_native_audio_loop(
            ws,
            send_lock,
            ctx,
            native_utt_prefix=native_utt_prefix,
            audio_session_id=audio_session_id,
            client_state=client_state,
        )
    except WebSocketDisconnect:
        return
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        with contextlib.suppress(Exception):
            await _send_audio_json(
                ws,
                send_lock,
                {"type": "audio.error", "detail": f"语音通道连接失败：{type(exc).__name__}"},
            )
    finally:
        ctx.hub.unregister_audio_client(ws)
        with contextlib.suppress(Exception):
            await ws.close(code=1000)


def _register_ws_routes(app: FastAPI, ctx: _UiAppContext) -> None:
    @app.websocket("/ws/hud")
    async def ws_hud(ws: WebSocket) -> None:
        await _run_ws_hud(ws, ctx)

    @app.websocket("/ws/hud-audio")
    async def ws_hud_audio(ws: WebSocket) -> None:
        await _run_ws_hud_audio(ws, ctx)


def _safe_dist_file(dist_dir: pathlib.Path, rel_path: str) -> pathlib.Path | None:
    if not dist_dir.is_dir():
        return None
    candidate = (dist_dir / rel_path.lstrip("/")).resolve()
    try:
        if not candidate.is_relative_to(dist_dir):
            return None
    except ValueError:
        return None
    if not candidate.is_file():
        return None
    return candidate


def _serve_page(dist_dir: pathlib.Path, page_name: str) -> Response:
    page = _safe_dist_file(dist_dir, page_name)
    if page is not None:
        return FileResponse(page, media_type="text/html; charset=utf-8")
    return HTMLResponse(_UNBUILT_FRONTEND_HTML, status_code=200)


def _register_static_routes(app: FastAPI, dist_dir: pathlib.Path) -> None:
    @app.get("/", response_class=HTMLResponse)
    async def ui_root() -> Response:
        return _serve_page(dist_dir, "hud.html")

    @app.get("/hud.html", response_class=HTMLResponse)
    async def ui_hud_page() -> Response:
        return _serve_page(dist_dir, "hud.html")

    @app.get("/settings.html", response_class=HTMLResponse)
    async def ui_settings_page() -> Response:
        return _serve_page(dist_dir, "settings.html")

    @app.get("/trace.html", response_class=HTMLResponse)
    async def ui_trace_page() -> Response:
        return _serve_page(dist_dir, "trace.html")

    @app.get("/overlay.html", response_class=HTMLResponse)
    async def ui_overlay_page() -> Response:
        return _serve_page(dist_dir, "overlay.html")

    @app.get("/assets/{asset_path:path}")
    async def ui_assets(asset_path: str) -> Response:
        target = _safe_dist_file(dist_dir, f"assets/{asset_path}")
        if target is None:
            raise HTTPException(status_code=404, detail="Asset not found")
        return FileResponse(target)


def create_ui_app(
    settings: AppSettings | None = None,
    *,
    virtual_runtime: bool = False,
    runtime_factory: Callable[[], DesktopRuntime] | None = None,
    state_dir: pathlib.Path | None = None,
    dist_dir: pathlib.Path | None = None,
    ui_token: str | None = None,
    trace_verbose: bool | None = None,
    local_asr: ASRBackend | None = None,
) -> FastAPI:
    """Create the local FastAPI + WebSocket UI daemon app for the MySky desktop shell."""
    base_cfg = settings or AppSettings.from_env()
    resolved_state_dir = state_dir or _default_state_dir()
    resolved_dist_dir = (dist_dir or _default_dist_dir()).resolve()
    if ui_token is not None:
        resolved_token = ui_token.strip()
        if not resolved_token:
            raise ValueError("ui_token must be non-empty when explicitly supplied")
    else:
        resolved_token = os.environ.get("MYSKY_UI_TOKEN", "").strip() or secrets.token_urlsafe(32)

    store = UiSettingsStore(resolved_state_dir, UiSettings.from_app_settings(base_cfg))
    hub = UiControlHub(
        base_cfg,
        store,
        virtual_runtime=virtual_runtime,
        runtime_factory=runtime_factory,
        trace_verbose=trace_verbose,
        local_asr=local_asr,
    )
    ctx = _UiAppContext(
        store=store,
        hub=hub,
        tickets=_WsTicketStore(),
        ui_token=resolved_token,
        instance_id=secrets.token_hex(8),
        virtual_runtime=virtual_runtime,
        dist_dir=resolved_dist_dir,
    )

    @contextlib.asynccontextmanager
    async def _lifespan(_app: FastAPI) -> Any:
        register_macos_main_loop()
        if store.get().voice_channel == "local":
            hub.prewarm_local_asr_background()
        try:
            yield
        finally:
            await hub.close()

    app = FastAPI(title="MySky Local UI Daemon", version=__version__, lifespan=_lifespan)
    app.state.mysky_ui_store = store
    app.state.mysky_ui_hub = hub
    app.state.mysky_ui_token = resolved_token
    app.state.mysky_ui_instance_id = ctx.instance_id

    _register_security_middleware(app, resolved_token)
    _register_api_routes(app, ctx)
    _register_ws_routes(app, ctx)
    _register_static_routes(app, resolved_dist_dir)
    return app
