# MySky

**MySky** is a clean-room, modular framework for real-time full-screen monitoring, anti-noise streaming audio gating, and low-latency vision-action desktop control (Computer-Use Agent).

## Design Principles

- **Decoupled Client–Gateway Architecture**: Lightweight desktop client handles pure-vision screen observation, safety enforcement, and physical input dispatch; a session-aware Python gateway defaults to the single-brain full-duplex Realtime Omni backend (`provider=duplex`, `profile=aura_silent`, `action_format=skydive_17`) while also supporting explicit `openai_compat` HTTP VLM and offline `mock` providers (`MYSKY_MODEL_PROVIDER=duplex|openai_compat|mock`).
- **Client-Side Safety & Human Takeover**: Protected window masking/blocking, read-only Guide mode, destructive-action confirmation, repeated-click loop protection, and physical pointer takeover always run locally on the client.
- **5-Layer Streaming Audio Gate**: 80 Hz high-pass filtering, optional programmatic `DenoiserHook` injection, sample-rate-aware VAD threshold gating, adaptive near-field RMS/SNR gating (tighter while active to reject background noise and keyboard taps), and fixed-frame onset pre-roll + instant stop-word barge-in detection.
- **Zero Hardcoded Infrastructure**: Every endpoint, port, model identifier, and optional weight path is configured via `MYSKY_*` environment variables or CLI flags.

## Quick Start

```bash
# Install in editable mode
pip install -e ".[dev]"

# Run the full test suite
pytest

# Run a zero-dependency virtual desktop end-to-end demo
mysky demo

# Run full engineering checks (ruff, mypy, hygiene, pytest, demo)
make setup-hooks
make check

# Run the offline full-duplex Realtime Omni benchmark (Skydive-17 default & JSON)
mysky duplex-bench --profile aura_silent --action-format skydive_17
mysky duplex-bench --profile aura_silent --action-format json

# Start the gateway (defaults to MYSKY_MODEL_PROVIDER=duplex; override with --provider mock|openai_compat)
cp .env.example .env
mysky gateway --host 127.0.0.1 --port 8000 --provider mock

# Start the Electron Liquid Glass HUD against the virtual desktop (safe sandbox; spawns UI daemon on a free loopback port)
cd desktop && npm install && MYSKY_VIRTUAL=1 npm start
# (Omit MYSKY_VIRTUAL=1 ONLY when you explicitly intend to control your real desktop!)

# Or start the standalone local UI daemon directly (default port 8765, avoiding gateway port 8000)
mysky ui --host 127.0.0.1 --port 8765 --virtual

# Inspect local desktop runtime capabilities
mysky doctor
```

## Providers & Runtime Modes

- **`duplex` (default on `main`)**: Pure-vision single-brain full-duplex Realtime Omni WebSocket adapter (`profile=aura_silent`, `action_format=skydive_17` by default, with `minicpm_tdm` and `json` also supported), featuring persistent per-session KV caching, native audio/video streaming, live voice barge-in & steering, cognitive silent gating, and strict `response.status` enforcement.
- **`openai_compat` (`MYSKY_MODEL_PROVIDER=openai_compat`)**: Generic OpenAI-compatible `/chat/completions` HTTP vision-action planner emitting `mysky.v1` JSON actions.
- **`mock` (`MYSKY_MODEL_PROVIDER=mock`)**: Deterministic scripted planner for offline demos and automated tests.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the module map, [docs/FULL_DUPLEX.md](docs/FULL_DUPLEX.md) for the full-duplex Realtime Omni protocol and configuration reference, and [CONTRIBUTING.md](CONTRIBUTING.md) for extension points, linting, and pre-commit hook setup.
