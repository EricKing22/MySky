# Contributing & Secondary Development Guide

MySky is structured so every major subsystem can be extended cleanly without modifying core orchestration loops.

## Development Setup

```bash
pip install -e ".[dev]"

# Install standard pre-commit hooks (YAML/TOML/private-key/ruff/mypy/hygiene)
make setup-hooks

# Note for older clones that previously set `core.hooksPath=.githooks`:
# unset ONLY that legacy repo-local setting (`git config --unset core.hooksPath`)
# before running `make setup-hooks`; preserve any custom hooksPath configuration.

# Run the complete local verification suite
make check
```

## Extension Points for Secondary Development

1. **Custom Vision-Action Model (`src/mysky/providers/base.py`)**:
   - Subclass `VisionPlanner` and implement `async def plan(self, ctx: TurnContext) -> PlannerResult`.
   - Override `on_revision_reset(session_id, revision)` and `on_session_close(session_id)` if your planner maintains per-session state.
   - Register the new provider in `src/mysky/gateway/server.py:_build_default_planner`.
   - For OpenAI-compatible servers that accept vendor-specific request fields (e.g., disabling reasoning tokens), pass a JSON object via `MYSKY_MODEL_EXTRA_BODY` rather than hardcoding non-standard fields.
2. **Custom Desktop / Simulator Runtime (`src/mysky/runtime/base.py`)**:
   - Subclass `DesktopRuntime` and implement `screen_size()`, `capture_image()`, `foreground_window()`, `pointer_position()`, and `dispatch(action, action_id)`.
   - `capture_if_changed()` automatically computes a fast thumbnail digest before JPEG encoding so static screens skip redundant encoding.
   - Use `VirtualDesktopRuntime` as the deterministic reference for unit and CI testing.
3. **Custom Audio Denoiser or VAD (`src/mysky/audio/pipeline.py`)**:
   - Implement `DenoiserHook.enhance(frame_f32)` or `VadHook.probability(frame_f32)` and pass them into `AudioGatePipeline(settings, denoiser=..., vad=...)`.
   - Track B always preserves undistorted high-pass audio for downstream ASR regardless of Track A denoising.
4. **Custom Safety Rules (`src/mysky/safety.py`)**:
   - Extend `SafetyGuard.check_action()` or supply a `confirm_callback` to `MySkyController`.
   - Always normalize hotkey names through `mysky.protocol.normalize_key_name` so policy evaluation and OS dispatch stay consistent.

## Commit Hygiene Rules

- Keep `main` strictly limited to stable, portable, generic code; put experimental architectures on `exp/*` or `feat/*` branches.
- Never commit `.env`, machine paths, private/public IPs, custom internal ports, API keys, proxy configs, audio/video samples, or weights.
- All commits must pass `make check` (`ruff`, `mypy`, `scripts/check_hygiene.py --all`, `pytest`, and `mysky demo`).
