# Full-Duplex Streaming Omni Adapter (`exp/full-duplex-omni`)

This experimental branch extends `MySky`'s stable core with a generic **per-turn Realtime WebSocket adapter** (`src/mysky/duplex/`) targeting an **external** OpenAI-Realtime / `vLLM-Omni` server (`/v1/realtime?duplex=1`).

> **Current experimental scope**: `RealtimeDuplexPlanner` currently adapts each gateway planning turn to a single external Realtime WebSocket exchange (single latest frame + optional PCM16 utterance clip + text-only silent response). `mysky gateway` itself does **not** host `/v1/realtime`; you point `MYSKY_DUPLEX_WS_URL` at a separate external Omni backend. Persistent per-session WebSocket reuse and bidirectional streaming directly from `MySkyController` are planned as the next experimental iteration on this branch.

## Supported Realtime Profiles

| Profile | Streaming Pattern | Cognitive Gate | Key Protocol Parameters |
| :--- | :--- | :--- | :--- |
| `aura_silent` | Multi-stage asynchronous backend (AURA / `vLLM-Omni` Realtime) | Native `response.listen` / `response.model_listen`, `<|silent|>` tokens, or explicit opt-in force-respond | `session.update` sends `modalities=["text"]` and `session.extra_body` (`auto_response`, `aura_system_prompt`, `disable_tts=True`, `aura_force_respond`, `aura_user_text`, `aura_temperature`) and verifies returned `session.modalities == ["text"]`; frame + speech PCM16 (or 120 ms silent PCM16 pad) submitted via `input_audio_buffer.append` (`video_frames`, `is_speech`) + `input_audio_buffer.commit(create_response=True)`; streams `response.output_audio_transcript.delta` / `response.audio_transcript.delta` / `response.output_text.delta`, strips outer `<|respond|>` tags, and rejects unexpected `response.output_audio.delta` |
| `minicpm_tdm` | Time-division multiplexed (TDM) frame/audio slices | Native `<|listen|>` / `<|silent|>` tokens mapped to `ActionKind.NOOP` | Standard `conversation.item.create` + `input_video_frame.append` + `input_audio_buffer.append` + `response.create` with `modalities=["text"]` |

## Response Status Safety

On `response.done` / `response.completed`, the adapter strictly requires an explicit `response.status == "completed"` string. Missing `response`, missing/null/empty/boolean `status`, any non-`completed` status (`cancelled`, `failed`, `incomplete`), malformed non-string deltas, `response.listen` after partial text, or unexpected audio chunks (`response.output_audio.delta`) close the WebSocket cleanly (`1000`), discard partial text, and raise `PlannerError`.

## Single vs Dual Execution Modes (Dynamic Client Switching)

A single `mysky gateway --provider duplex` instance supports dynamic per-goal/per-turn switching between **`single` (default)** and **`dual`** whenever a grounding vision model is configured (`MYSKY_MODEL_BASE_URL` + `MYSKY_MODEL_NAME`):

- **`single` mode (default)**: The external Omni backend emits canonical `mysky.v1` JSON actions directly (`click`, `type_text`, `hotkey`, `done`, `noop`).
- **`dual` mode**: The external Omni backend filters silent screens or extracts spoken/visual intent; whenever a turn passes the silent gate, precision `0..1000` coordinate grounding is delegated to the configured `VisionPlanner`.
- **Capability discovery & selection**: `/healthz` and `/ws/session` `welcome` advertise `duplex_mode` (default) and `duplex_modes` (`["single"]` or `["single", "dual"]`). Clients select the mode via `goal.set` / `turn.request` / `POST /v1/plan` (`duplex_mode`), `mysky run --duplex-mode single|dual`, or the desktop HUD / Preferences switcher. Requesting `dual` on a gateway without a configured grounding backend fails closed with a clear error.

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
