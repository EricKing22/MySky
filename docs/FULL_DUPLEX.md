# Full-Duplex Streaming Omni Adapter (`exp/full-duplex-omni`)

This experimental branch extends `MySky`'s stable core with a generic **per-turn Realtime WebSocket adapter** (`src/mysky/duplex/`) targeting an **external** OpenAI-Realtime / `vLLM-Omni` server (`/v1/realtime?duplex=1`).

> **Current experimental scope**: `RealtimeDuplexPlanner` currently adapts each gateway planning turn to a single external Realtime WebSocket exchange (single latest frame + optional PCM16 utterance clip + text-only silent response). `mysky gateway` itself does **not** host `/v1/realtime`; you point `MYSKY_DUPLEX_WS_URL` at a separate external Omni backend. Persistent per-session WebSocket reuse and bidirectional streaming directly from `MySkyController` are planned as the next experimental iteration on this branch.

## Supported Realtime Profiles

| Profile | Streaming Pattern | Cognitive Gate | Key Protocol Parameters |
| :--- | :--- | :--- | :--- |
| `aura_silent` | Multi-stage asynchronous backend (e.g., AURA-style servers) | Silent / listen token suppression or explicit opt-in force-respond | `modalities=["text"]` (silent CUA without TTS audio), single latest frame (`1f`), `temperature=0.0`, plus AURA/vLLM-Omni server extensions `aura_force_respond` & `aura_user_text` |
| `minicpm_tdm` | Time-division multiplexed (TDM) frame/audio slices | Native `<|listen|>` / `<|silent|>` tokens mapped to `ActionKind.NOOP` | Standard `conversation.item.create` + `input_video_frame.append` + `input_audio_buffer.append` + `modalities=["text"]` |

## Response Status Safety

On `response.done`, the adapter strictly requires an explicit `response.status == "completed"` string. Missing `response`, missing/null/empty/boolean `status`, or any non-`completed` status (`cancelled`, `failed`, `incomplete`) closes the WebSocket cleanly (`1000`), discards partial text, and raises `PlannerError`.

## Single vs Dual Execution Modes

- **`single` mode**: The external Omni backend emits canonical `mysky.v1` JSON actions directly (`click`, `type_text`, `hotkey`, `done`, `noop`).
- **`dual` mode**: The external Omni backend filters silent screens or extracts spoken intent; whenever a turn passes the silent gate, precision `0..1000` coordinate grounding is delegated to any configured `VisionPlanner`.

## Continuous-Mode Utterance ASR Caching

When a multi-step desktop goal carries an `utterance_id` and PCM16 audio clip:

1. **Step 1** uploads the audio chunk once and stores any server-returned transcript in `UtteranceCache[(session_id, revision, utterance_id)]`.
2. **Step 2+** visual follow-up turns reuse the cached task text without re-uploading the original audio clip.
3. Any `goal.set`, `goal.cancel` (including same-revision cancel), or WebSocket session disconnect immediately purges all cached utterances for that session.

## Quick Verification (Zero External Infrastructure)

```bash
# Run the self-contained offline benchmark (in-process mock Realtime WS + VirtualDesktopRuntime)
mysky duplex-bench --profile aura_silent --mode single
mysky duplex-bench --profile minicpm_tdm --mode dual

# Launch gateway targeting a separate external Realtime Omni backend via env or CLI flags
export MYSKY_MODEL_PROVIDER=duplex
export MYSKY_DUPLEX_WS_URL="ws://your-realtime-backend:8000/v1/realtime?duplex=1"
export MYSKY_DUPLEX_MODEL="your-duplex-omni-model"
export MYSKY_DUPLEX_PROFILE=aura_silent
export MYSKY_DUPLEX_MODE=single
mysky gateway --host 127.0.0.1 --port 8000
```
