"""Typed environment-driven settings for MySky (zero hardcoded infrastructure)."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Literal, cast
from urllib.parse import parse_qsl, urlsplit, urlunsplit

from .protocol import DEFAULT_AX_MAX_DEPTH, MAX_AX_MAX_DEPTH

SafetyMode = Literal["supervised", "guide", "autonomous"]
ProviderKind = Literal["openai_compat", "mock", "duplex"]
DuplexProfile = Literal["aura_silent", "minicpm_tdm"]
ActionFormat = Literal["skydive_17", "json"]

_SENSITIVE_QUERY_KEYS = frozenset(
    {
        "token",
        "accesstoken",
        "refreshtoken",
        "authtoken",
        "sessiontoken",
        "auth",
        "authorization",
        "apikey",
        "key",
        "secret",
        "password",
        "passwd",
        "pwd",
        "bearer",
        "sig",
        "signature",
        "credential",
        "credentials",
    }
)
_QUERY_KEY_SEP_RE = re.compile(r"[\s_\-.]+")


def parse_gateway_url(raw_url: str) -> tuple[bool, str, int, str]:
    """Validate and normalize a gateway URL, rejecting userinfo, credential queries, and bad schemes.

    Returns `(is_tls, hostname_lower, effective_port, normalized_url)`.
    """
    cleaned = (raw_url or "").strip()
    if not cleaned or any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        raise ValueError("Gateway URL must be a non-empty URL without whitespace or control chars")
    try:
        parsed = urlsplit(cleaned)
    except ValueError as exc:
        raise ValueError("Gateway URL is malformed") from exc
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"ws", "wss", "http", "https"}:
        raise ValueError(f"Unsupported gateway URL scheme: {scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Gateway URL must not contain embedded credentials")
    if parsed.query:
        for key, _ in parse_qsl(parsed.query, keep_blank_values=True):
            norm = _QUERY_KEY_SEP_RE.sub("", key.strip().lower())
            if norm in _SENSITIVE_QUERY_KEYS or any(
                part in norm for part in ("token", "secret", "password", "apikey", "credential")
            ):
                raise ValueError("Gateway URL query must not contain credential parameters")
    if not parsed.hostname:
        raise ValueError("Gateway URL must include a hostname")
    try:
        explicit_port = parsed.port
    except ValueError as exc:
        raise ValueError("Gateway URL contains an invalid port") from exc
    is_tls = scheme in {"wss", "https"}
    port = explicit_port if explicit_port is not None else (443 if is_tls else 80)
    if not (1 <= port <= 65535):
        raise ValueError("Gateway URL port out of range")
    host = parsed.hostname.lower()
    netloc_host = f"[{host}]" if ":" in host else host
    netloc = f"{netloc_host}:{explicit_port}" if explicit_port is not None else netloc_host
    normalized = urlunsplit((scheme, netloc, parsed.path or "", parsed.query or "", ""))
    return is_tls, host, port, normalized


def gateway_origin_key(raw_url: str) -> tuple[bool, str, int]:
    """Return normalized `(is_tls, host, port)` used to bind gateway bearer tokens."""
    is_tls, host, port, _ = parse_gateway_url(raw_url)
    return (is_tls, host, port)


def same_gateway_origin(url_a: str, url_b: str) -> bool:
    """Return True iff both URLs are valid and resolve to the exact same `(is_tls, host, port)`."""
    try:
        return gateway_origin_key(url_a) == gateway_origin_key(url_b)
    except ValueError:
        return False


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    low = raw.strip().lower()
    if low in {"1", "true", "yes", "on"}:
        return True
    if low in {"0", "false", "no", "off"}:
        return False
    return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


def _env_str(name: str, default: str = "") -> str:
    raw = os.environ.get(name)
    return default if raw is None else raw.strip()


def _env_choice(name: str, choices: tuple[str, ...], default: str) -> str:
    raw = _env_str(name, "").lower()
    if not raw:
        return default
    if raw not in choices:
        raise ValueError(f"Invalid {name}={raw!r}; expected one of {', '.join(choices)}")
    return raw


def _env_json_object(name: str) -> dict[str, Any]:
    raw = _env_str(name, "")
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {name}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{name} must decode to a JSON object")
    return parsed


@dataclass(frozen=True)
class GatewaySettings:
    host: str = "127.0.0.1"
    port: int = 8000
    auth_token: str = ""
    max_frame_width: int = 1280
    jpeg_quality: int = 80
    max_fps: float = 4.0

    @classmethod
    def from_env(cls) -> GatewaySettings:
        return cls(
            host=_env_str("MYSKY_GATEWAY_HOST", "127.0.0.1"),
            port=_env_int("MYSKY_GATEWAY_PORT", 8000),
            auth_token=_env_str("MYSKY_GATEWAY_AUTH_TOKEN", ""),
            max_frame_width=max(320, _env_int("MYSKY_MAX_FRAME_WIDTH", 1280)),
            jpeg_quality=min(95, max(30, _env_int("MYSKY_JPEG_QUALITY", 80))),
            max_fps=min(15.0, max(0.5, _env_float("MYSKY_MAX_FPS", 4.0))),
        )


@dataclass(frozen=True)
class ModelSettings:
    provider: ProviderKind = "duplex"
    base_url: str = "http://127.0.0.1:8000/v1"
    model: str = "your-vision-model"
    api_key: str = ""
    temperature: float = 0.0
    max_tokens: int = 256
    timeout_s: float = 30.0
    max_parse_retries: int = 1
    # Optional backend-specific request fields (e.g. `{"chat_template_kwargs":{"enable_thinking":false}}`).
    extra_body: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> ModelSettings:
        provider = cast(
            ProviderKind,
            _env_choice("MYSKY_MODEL_PROVIDER", ("duplex", "openai_compat", "mock"), "duplex"),
        )
        return cls(
            provider=provider,
            base_url=_env_str("MYSKY_MODEL_BASE_URL", "http://127.0.0.1:8000/v1"),
            model=_env_str("MYSKY_MODEL_NAME", "your-vision-model"),
            api_key=_env_str("MYSKY_MODEL_API_KEY", ""),
            temperature=_env_float("MYSKY_MODEL_TEMPERATURE", 0.0),
            max_tokens=max(32, _env_int("MYSKY_MODEL_MAX_TOKENS", 256)),
            timeout_s=max(2.0, _env_float("MYSKY_MODEL_TIMEOUT_S", 30.0)),
            max_parse_retries=min(3, max(0, _env_int("MYSKY_MODEL_MAX_PARSE_RETRIES", 1))),
            extra_body=_env_json_object("MYSKY_MODEL_EXTRA_BODY"),
        )


@dataclass(frozen=True)
class AudioSettings:
    sample_rate: int = 16000
    frame_ms: int = 32
    highpass_hz: float = 80.0
    vad_threshold: float = 0.58
    min_speech_rms: float = 0.012
    active_rms_multiplier: float = 1.35
    min_snr_ratio: float = 2.6
    noise_floor_cap: float = 0.010
    pre_roll_frames: int = 6
    onset_frames_idle: int = 3
    onset_frames_active: int = 4
    silence_release_frames: int = 22
    max_utterance_ms: int = 15000
    partial_interval_ms: int = 0
    asr_url: str = ""
    asr_api_key: str = ""
    asr_model: str = "whisper-1"
    asr_suppress_prompts: tuple[str, ...] = ()
    local_asr_model_dir: str = ""
    local_asr_language: str = "auto"
    local_asr_threads: int = 0

    @property
    def frame_samples(self) -> int:
        return int(self.sample_rate * self.frame_ms / 1000)

    @classmethod
    def from_env(cls) -> AudioSettings:
        return cls(
            sample_rate=max(8000, _env_int("MYSKY_AUDIO_SAMPLE_RATE", 16000)),
            frame_ms=max(10, _env_int("MYSKY_AUDIO_FRAME_MS", 32)),
            highpass_hz=_env_float("MYSKY_HIGHPASS_HZ", 80.0),
            vad_threshold=_env_float("MYSKY_VAD_THRESHOLD", 0.58),
            min_speech_rms=_env_float("MYSKY_MIN_SPEECH_RMS", 0.012),
            active_rms_multiplier=_env_float("MYSKY_ACTIVE_RMS_MULTIPLIER", 1.35),
            min_snr_ratio=_env_float("MYSKY_MIN_SNR_RATIO", 2.6),
            noise_floor_cap=_env_float("MYSKY_NOISE_FLOOR_CAP", 0.010),
            pre_roll_frames=max(0, _env_int("MYSKY_PRE_ROLL_FRAMES", 6)),
            onset_frames_idle=max(1, _env_int("MYSKY_ONSET_FRAMES_IDLE", 3)),
            onset_frames_active=max(1, _env_int("MYSKY_ONSET_FRAMES_ACTIVE", 4)),
            silence_release_frames=max(2, _env_int("MYSKY_SILENCE_RELEASE_FRAMES", 22)),
            max_utterance_ms=max(1000, _env_int("MYSKY_MAX_UTTERANCE_MS", 15000)),
            partial_interval_ms=max(0, _env_int("MYSKY_AUDIO_PARTIAL_INTERVAL_MS", 0)),
            asr_url=_env_str("MYSKY_ASR_URL", ""),
            asr_api_key=_env_str("MYSKY_ASR_API_KEY", ""),
            asr_model=_env_str("MYSKY_ASR_MODEL", "whisper-1") or "whisper-1",
            asr_suppress_prompts=tuple(
                part.strip()
                for part in re.split(r"[\r\n]+", _env_str("MYSKY_ASR_SUPPRESS_PROMPTS", ""))
                if part.strip()
            ),
            local_asr_model_dir=_env_str("MYSKY_LOCAL_ASR_MODEL_DIR", ""),
            local_asr_language=_env_choice(
                "MYSKY_LOCAL_ASR_LANGUAGE",
                ("auto", "zh", "en", "ja", "ko", "yue"),
                "auto",
            ),
            local_asr_threads=max(0, min(8, _env_int("MYSKY_LOCAL_ASR_THREADS", 0))),
        )


@dataclass(frozen=True)
class SafetySettings:
    mode: SafetyMode = "supervised"
    protected_titles: tuple[str, ...] = (
        "1password",
        "bitwarden",
        "keychain",
        "password",
        "system settings",
        "system preferences",
        "系统设置",
        "系统偏好设置",
        "钥匙串",
        "密码",
    )
    protected_bundle_ids: tuple[str, ...] = (
        "com.apple.systempreferences",
        "com.apple.passwords",
        "com.apple.keychainaccess",
        "com.1password.",
        "com.agilebits.onepassword",
        "com.agilebits.onepassword7",
        "com.bitwarden.",
        "systemsettings.exe",
        "1password.exe",
        "bitwarden.exe",
        "keepass.exe",
        "keepassxc.exe",
        "credentialuibroker.exe",
        "consent.exe",
    )
    loop_repeat_limit: int = 3
    takeover_mouse_threshold_px: int = 0
    max_steps: int = 20
    noop_settle_limit: int = 2

    @classmethod
    def from_env(cls) -> SafetySettings:
        mode = cast(
            SafetyMode,
            _env_choice("MYSKY_SAFETY_MODE", ("supervised", "guide", "autonomous"), "supervised"),
        )
        extra = _env_str("MYSKY_PROTECTED_TITLES", "")
        titles = cls.protected_titles
        if extra:
            parsed = tuple(t.strip().lower() for t in extra.split(",") if t.strip())
            if parsed:
                titles = parsed
        extra_bids = _env_str("MYSKY_PROTECTED_BUNDLE_IDS", "")
        bundle_ids = cls.protected_bundle_ids
        if extra_bids:
            parsed_bids = tuple(b.strip().lower() for b in extra_bids.split(",") if b.strip())
            if parsed_bids:
                bundle_ids = parsed_bids
        raw_takeover_px = _env_int("MYSKY_TAKEOVER_PX", 0)
        takeover_px = 0 if raw_takeover_px <= 0 else max(10, raw_takeover_px)
        return cls(
            mode=mode,
            protected_titles=titles,
            protected_bundle_ids=bundle_ids,
            loop_repeat_limit=max(2, _env_int("MYSKY_LOOP_REPEAT_LIMIT", 3)),
            takeover_mouse_threshold_px=takeover_px,
            max_steps=max(1, _env_int("MYSKY_MAX_STEPS", 20)),
            noop_settle_limit=max(1, _env_int("MYSKY_NOOP_SETTLE_LIMIT", 2)),
        )


@dataclass(frozen=True)
class AxTreeSettings:
    enabled: bool = False
    gateway_accept: bool = True
    max_nodes: int = 120
    max_depth: int = DEFAULT_AX_MAX_DEPTH
    timeout_ms: int = 80
    max_chars: int = 3200

    @classmethod
    def from_env(cls) -> AxTreeSettings:
        return cls(
            enabled=_env_bool("MYSKY_AX_TREE_ENABLED", False),
            gateway_accept=_env_bool("MYSKY_GATEWAY_ACCEPT_AX_TREE", True),
            max_nodes=min(500, max(1, _env_int("MYSKY_AX_TREE_MAX_NODES", 120))),
            max_depth=min(
                MAX_AX_MAX_DEPTH,
                max(1, _env_int("MYSKY_AX_TREE_MAX_DEPTH", DEFAULT_AX_MAX_DEPTH)),
            ),
            timeout_ms=min(2000, max(10, _env_int("MYSKY_AX_TREE_TIMEOUT_MS", 80))),
            max_chars=min(16_000, max(256, _env_int("MYSKY_AX_TREE_MAX_CHARS", 3200))),
        )


@dataclass(frozen=True)
class DuplexSettings:
    """Environment-driven settings for an external Realtime full-duplex Omni server."""

    ws_url: str = "ws://your-realtime-backend:8000/v1/realtime?duplex=1"
    model: str = "your-duplex-omni-model"
    profile: DuplexProfile = "aura_silent"
    api_key: str = ""
    temperature: float = 0.0
    max_tokens: int = 160
    force_respond: bool = True
    connect_timeout_s: float = 10.0
    turn_timeout_s: float = 15.0
    max_parse_retries: int = 0
    persistent_session: bool = True
    max_session_turns: int = 20
    action_format: ActionFormat = "skydive_17"
    native_audio_input: bool = True
    video_stream_fps: float = 1.5

    @classmethod
    def from_env(cls) -> DuplexSettings:
        profile = cast(
            DuplexProfile,
            _env_choice("MYSKY_DUPLEX_PROFILE", ("aura_silent", "minicpm_tdm"), "aura_silent"),
        )
        action_format = cast(
            ActionFormat,
            _env_choice("MYSKY_DUPLEX_ACTION_FORMAT", ("skydive_17", "json"), "skydive_17"),
        )
        raw_video_fps = _env_float("MYSKY_VIDEO_STREAM_FPS", 1.5)
        if not math.isfinite(raw_video_fps):
            raise ValueError(f"Invalid MYSKY_VIDEO_STREAM_FPS={raw_video_fps!r}; must be finite")
        video_stream_fps = max(0.0, min(4.0, raw_video_fps))
        return cls(
            ws_url=_env_str(
                "MYSKY_DUPLEX_WS_URL", "ws://your-realtime-backend:8000/v1/realtime?duplex=1"
            ),
            model=_env_str("MYSKY_DUPLEX_MODEL", "your-duplex-omni-model"),
            profile=profile,
            api_key=_env_str("MYSKY_DUPLEX_API_KEY", ""),
            temperature=_env_float("MYSKY_DUPLEX_TEMPERATURE", 0.0),
            max_tokens=max(32, _env_int("MYSKY_DUPLEX_MAX_TOKENS", 160)),
            force_respond=_env_bool("MYSKY_DUPLEX_FORCE_RESPOND", True),
            connect_timeout_s=max(2.0, _env_float("MYSKY_DUPLEX_CONNECT_TIMEOUT_S", 10.0)),
            turn_timeout_s=max(2.0, _env_float("MYSKY_DUPLEX_TURN_TIMEOUT_S", 15.0)),
            max_parse_retries=max(0, min(3, _env_int("MYSKY_DUPLEX_MAX_PARSE_RETRIES", 0))),
            persistent_session=_env_bool("MYSKY_DUPLEX_PERSISTENT_SESSION", True),
            max_session_turns=max(1, _env_int("MYSKY_DUPLEX_MAX_SESSION_TURNS", 20)),
            action_format=action_format,
            native_audio_input=_env_bool("MYSKY_DUPLEX_NATIVE_AUDIO", True),
            video_stream_fps=video_stream_fps,
        )


@dataclass(frozen=True)
class AppSettings:
    gateway: GatewaySettings = field(default_factory=GatewaySettings)
    model: ModelSettings = field(default_factory=ModelSettings)
    audio: AudioSettings = field(default_factory=AudioSettings)
    safety: SafetySettings = field(default_factory=SafetySettings)
    ax_tree: AxTreeSettings = field(default_factory=AxTreeSettings)
    duplex: DuplexSettings = field(default_factory=DuplexSettings)
    gateway_url: str = "ws://127.0.0.1:8000/ws/session"

    @classmethod
    def from_env(cls) -> AppSettings:
        gw = GatewaySettings.from_env()
        default_url = f"ws://{gw.host}:{gw.port}/ws/session"
        return cls(
            gateway=gw,
            model=ModelSettings.from_env(),
            audio=AudioSettings.from_env(),
            safety=SafetySettings.from_env(),
            ax_tree=AxTreeSettings.from_env(),
            duplex=DuplexSettings.from_env(),
            gateway_url=_env_str("MYSKY_GATEWAY_URL", default_url),
        )
