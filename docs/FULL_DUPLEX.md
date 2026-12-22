# Full-Duplex Streaming Omni Adapter

`MySky` defaults on `main` (`MYSKY_MODEL_PROVIDER=duplex`) to a pure-vision **persistent Realtime WebSocket adapter** (`src/mysky/duplex/`) targeting an external OpenAI-Realtime / `vLLM-Omni` server (`/v1/realtime?duplex=1`), with `MYSKY_DUPLEX_PROFILE=aura_silent` and `MYSKY_DUPLEX_ACTION_FORMAT=skydive_17`. Non-duplex providers (`MYSKY_MODEL_PROVIDER=openai_compat` and `MYSKY_MODEL_PROVIDER=mock`) remain supported as explicit options.

> **Deployment boundary**: `mysky gateway` connects to an external Omni Realtime server configured via `MYSKY_DUPLEX_WS_URL`; it does not host `/v1/realtime` itself. Stateless `POST /v1/plan` requests and `MYSKY_DUPLEX_PERSISTENT_SESSION=false` use short-lived per-turn WebSockets.

## Supported Realtime Profiles

| Profile | Streaming Pattern | Cognitive Gate |
| :--- | :--- | :--- |
| `aura_silent` (default) | Asynchronous Realtime Omni (`vLLM-Omni` / AURA) with persistent KV cache, `modalities=["text"]`, `disable_tts=True`, and incremental Turn 2+ updates | Native `response.listen` / `<|silent|>` gating or explicit `aura_force_respond` |
| `minicpm_tdm` | Time-division multiplexed (TDM) frame/audio slices over a persistent WebSocket | Native `<|listen|>` / `<|silent|>` mapped to `ActionKind.NOOP` |

## Session Lifecycle, Silent Gating & Preemption

- **Persistent session pool**: Reuses one WebSocket per stateful `session_id` while `revision` matches and `turns_used < MYSKY_DUPLEX_MAX_SESSION_TURNS` (default `20`), automatically rebasing when `revision` changes or the turn cap is reached.
- **Incremental delta turns**: Turn 2+ sends only the active `Goal` anchor, current `Step`, `Foreground window`, optional `[Live user steering]`, and the most recent execution receipt alongside up to 2 deduplicated visual frames (`push_video_frame`).
- **Passive silent gating**: Passive monitoring frames set `aura_force_respond=False` so unchanged or loading screens short-circuit to `ActionKind.NOOP(reason="duplex_silent_gate")`.
- **Live voice steering & `response.cancel`**: Explicit spoken/text redirects are injected as `[Live user steering]` and issue best-effort `response.cancel` to preempt in-flight generation immediately.
- **Native audio turns**: When `MYSKY_DUPLEX_NATIVE_AUDIO=true`, spoken PCM16 chunks stream directly over the active Realtime WebSocket alongside current frames; spoken stop phrases short-circuit immediately without executing actions.
- **Fail-closed response validation**: Requires explicit `response.status == "completed"` (except during client-initiated cancel drain) and rejects unexpected audio output chunks or replayed response IDs cleanly.

## Action Formats (`skydive_17` Default vs `json`)

- **`skydive_17` (default)**: Compact line-oriented desktop DSL (`move X,Y`, `click [left|right]`, `drag`, `scroll DY[,DX]`, `press`, `hold`, `release`, `text`, `hotkey`, `sleep`, `wait`, `confirm`, `confirm cancel`, `inspect`, `stop`, `hangup`, `<|silent|>`) parsed strictly in `src/mysky/skydive_dsl.py`.
- **`json`**: Canonical `mysky.v1` JSON desktop action objects (`MYSKY_DUPLEX_ACTION_FORMAT=json`).

## Quick Verification (Zero External Infrastructure)

```bash
# Self-contained offline duplex benchmarks
mysky duplex-bench --profile aura_silent --action-format skydive_17
mysky duplex-bench --profile aura_silent --action-format json
mysky duplex-bench --profile minicpm_tdm --action-format skydive_17

# Launch gateway targeting an external Realtime Omni backend
export MYSKY_MODEL_PROVIDER=duplex
export MYSKY_DUPLEX_WS_URL="ws://your-realtime-backend:8000/v1/realtime?duplex=1"
export MYSKY_DUPLEX_MODEL="syding9/MySky-9B-v1"
export MYSKY_DUPLEX_PROFILE=aura_silent
export MYSKY_DUPLEX_ACTION_FORMAT=skydive_17
mysky gateway --host 127.0.0.1 --port 8000
```
