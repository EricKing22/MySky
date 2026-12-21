# MySky

**MySky** is a clean-room, modular framework for real-time full-screen monitoring, anti-noise streaming audio gating, and low-latency vision-action desktop control (Computer-Use Agent).

## Design Principles

- **Decoupled Client–Gateway Architecture**: Lightweight desktop client handles screen observation, safety enforcement, and physical input dispatch; a stateless or session-aware Python gateway connects to any OpenAI-compatible vision-action model backend.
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

# Start the gateway (default port 8000; configure backend via .env or CLI flags)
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

## Branches

- `main`: Stable, verified generic core (desktop runtime, safety guard, 5-layer audio gate, WebSocket gateway, OpenAI-compatible VLM planner, virtual desktop E2E tests).
- `exp/full-duplex-omni`: Experimental per-turn Realtime Omni WebSocket adapter (`aura_silent` & `minicpm_tdm` profiles, strict `response.status` enforcement, cognitive silent gating, continuous utterance ASR caching, and `single` / `dual` grounding modes).

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the core module map, [docs/FULL_DUPLEX.md](docs/FULL_DUPLEX.md) for the full-duplex experimental adapter scope, and [CONTRIBUTING.md](CONTRIBUTING.md) for extension points, linting, and pre-commit hook setup.
