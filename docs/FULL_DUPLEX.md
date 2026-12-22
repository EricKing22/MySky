# Full-Duplex Streaming Omni Adapter (`exp/full-duplex-omni`)

This experimental branch extends `MySky`'s stable core with a generic **persistent Realtime WebSocket adapter** (`src/mysky/duplex/`) targeting an **external** OpenAI-Realtime / `vLLM-Omni` server (`/v1/realtime?duplex=1`).

> **Experimental scope**: `RealtimeDuplexPlanner` maintains a **persistent per-session WebSocket pool** by default (`MYSKY_DUPLEX_PERSISTENT_SESSION=true`), keeping backend `SessionHistory` and prefix KV caching warm across turns of the same task while supporting incremental prompts, native passive `<|silent|>` gating, live user steering, and in-flight `response.cancel` interruption. `mysky gateway` itself does **not** host `/v1/realtime`; you point `MYSKY_DUPLEX_WS_URL` at a separate external Omni backend. Stateless `POST /v1/plan` requests and `MYSKY_DUPLEX_PERSISTENT_SESSION=false` continue to use short-lived per-turn WebSockets.

## Supported Realtime Profiles

| Profile | Streaming Pattern | Cognitive Gate | Key Protocol Parameters |
| :--- | :--- | :--- | :--- |
| `aura_silent` | Multi-stage asynchronous backend (AURA / `vLLM-Omni` Realtime) | Native `response.listen` / `response.model_listen`, `<|silent|>` tokens, or explicit opt-in force-respond | Turn 1 sends full `session.update` with `modalities=["text"]` and `session.extra_body` (`auto_response`, `aura_system_prompt`, `disable_tts=True`, `aura_force_respond`, `aura_user_text`, `aura_temperature`); Turn 2+ sends lightweight incremental `session.update` (`modalities=["text"]`, `extra_body={"aura_user_text", "aura_force_respond"}`) without resetting backend `SessionHistory`. On every `session.updated` (skipping benign notices such as `rate_limits.updated`), validates that `session.modalities` is a duplicate-free list of 1–2 strings containing `"text"` within `{"text", "audio"}` (compatible with backends that always echo static pipeline capabilities `["text", "audio"]` while suppressing TTS via `disable_tts=True`) and fails fast on invalid modalities or explicit `extra_body.disable_tts=False`. Submits frame + speech PCM16 (or 120 ms silent PCM16 pad) via `input_audio_buffer.append` + `input_audio_buffer.commit(create_response=True)`, streams `response.output_audio_transcript.delta` / `response.audio_transcript.delta` / `response.output_text.delta`, strips outer `<|respond|>` tags, and strictly rejects any runtime `response.output_audio.delta` / `response.audio.delta` |
| `minicpm_tdm` | Time-division multiplexed (TDM) frame/audio slices | Native `<|listen|>` / `<|silent|>` tokens mapped to `ActionKind.NOOP` | Turn 1 establishes `session.update` with `modalities=["text"]`; Turn 2+ reuses the open WebSocket directly with `input_video_frame.append` + optional `input_audio_buffer.append`/`commit` + `conversation.item.create` + `response.create` |

## Persistent Session Pool & Automatic Rebase

`RealtimeDuplexPlanner` pools one WebSocket connection per stateful `session_id`:

- **Reuse conditions**: A pooled socket is reused iff `MYSKY_DUPLEX_PERSISTENT_SESSION=true`, `session_id` is non-empty and stateful (not `POST /v1/plan`), the connection is open, `(revision, duplex_mode)` match, `turns_used < MYSKY_DUPLEX_MAX_SESSION_TURNS` (default `20`, minimum `1`), and fewer than `4` AX-tree-bearing turns have been appended on that socket (`ax_tree_turns < 4`).
- **Incremental Turn 2+ prompts**: Reused turns avoid resending the full system prompt and historical receipts; they transmit only the current `Step`, `Foreground window`, optional `[Live user steering]`, latest constraints, an optional updated accessibility tree (omitted whenever `(window_title, ax_tree)` is unchanged from the previous turn on the same socket), and at most the **single most recent** receipt (plus `Goal` only if it changed, e.g. once ASR resolves a spoken turn).
- **Automatic Rebase**: When `revision` or `duplex_mode` changes, when `max_session_turns` is reached, or after `4` AX-tree-bearing turns on the same socket, the adapter closes the previous WebSocket cleanly (`1000`) and opens a fresh connection with the full initial context so long tasks avoid visual or AX-tree KV cache bloat and backend history truncation. Pure-vision sessions (`ax_tree_turns == 0`) continue to reuse the full `max_session_turns` budget.
- **Immediate cleanup**: `on_revision_reset()`, `on_session_close()`, and `close()` immediately evict the session and close its WebSocket cleanly (`1000`).
- **Transparent reconnect vs fail-closed**: If a previously used pooled socket disconnects (`ConnectionClosed` / `OSError`) before any response event arrives for the current turn, the adapter transparently discards it and rebuilds once with full initial context. Protocol errors (invalid `session.updated` modalities or `disable_tts=False`, premature output, unexpected runtime audio chunks, malformed JSON/deltas, failed/incomplete responses, or `response.listen` after partial text) **never** retry silently: they close cleanly (`1000`), evict the socket, and raise `PlannerError`.

## Passive Frame Gating & Live Steering

- **Passive monitoring (`passive_frame=True` without `steering_text`)**: Sends `aura_force_respond=False` (and empty delta text on reused connections when no speech is present) so the backend's native `<|silent|>` / `response.listen` gate can short-circuit unchanged/loading screens to `ActionKind.NOOP(reason="duplex_silent_gate")` without triggering `silent_retry`.
- **Live user steering (`steering_text`)**: Treated as an explicit active user directive—injected prominently as `[Live user steering]: ...`, never swallowed by passive silence, and forwarded into the `dual`-mode `grounding_planner` context. External `/ws/session` clients should push a fresh `trigger="active"` frame immediately before issuing `turn.request` or `goal.steer(auto_plan=True)` so active planning binds to the current window and optional accessibility tree (newer `trigger="stream"` frames supersede stale active frames on voice retries).

## In-Flight Interruption (`response.cancel`)

- `cancel_inflight(session_id)` issues a best-effort `{"type": "response.cancel"}` whenever a pooled session is actively generating a response.
- If a planning turn is cancelled via `asyncio.CancelledError` during generation on a persistent connection, the adapter sends `response.cancel` and drains briefly (up to 0.5 s) until `response.done` (`cancelled`/`completed`), `response.cancelled`, or `response.listen`. Only when draining succeeds cleanly and the session was not closed or reset is the WebSocket retained in the pool for an immediate steered follow-up; otherwise it is closed (`1000`) and evicted before re-raising `CancelledError`.

## Response Status Safety

On `response.done` / `response.completed`, the adapter strictly requires an explicit `response.status == "completed"` string (except when draining an explicit client-initiated `response.cancel`). On persistent connections, each turn also binds any `response.created` ID and tracks retired response IDs across completed and cancelled turns (rebasing automatically if retired IDs exceed 256): any replayed retired ID or conflicting ID immediately fails closed (`close(1000)` + eviction + `PlannerError`), while legitimate ID-less servers continue to work seamlessly. Missing `response`, missing/null/empty/boolean `status`, any unsolicited non-`completed` status (`cancelled`, `failed`, `incomplete`), malformed non-string deltas or cancel-drain payloads, `response.listen` after partial text, or unexpected audio chunks (`response.output_audio.delta`) close the WebSocket cleanly (`1000`), evict any pooled session, discard partial text, and raise `PlannerError`.

## Single vs Dual Execution Modes (Dynamic Client Switching)

A single `mysky gateway --provider duplex` instance supports dynamic per-goal/per-turn switching between **`single` (default)** and **`dual`** whenever a grounding vision model is configured (`MYSKY_MODEL_BASE_URL` + `MYSKY_MODEL_NAME`):

- **`single` mode (default, `MYSKY_DUPLEX_ACTION_FORMAT=skydive_17`)**: Emits compact, zero-JSON line-oriented **Skydive-17** desktop commands (`move X,Y`, `click [left|right]`, `drag`, `scroll DY[,DX]`, `press`, `hold`, `release`, `text`, `hotkey`, `sleep`, `wait`, `confirm`, `confirm cancel`, `inspect`, `stop`, `hangup`, plus `<|silent|>`) decoded losslessly into canonical `DesktopAction`s (`src/mysky/skydive_dsl.py`). Numeric fields tolerate finite float outputs (e.g. `move 498.0,731.0`, `scroll -3.0`, `sleep 500.0`) rounded to integers while strictly rejecting `NaN`/`Inf`/overflows, out-of-range coordinates, bare `click` without a preceding `move X,Y`, unsupported mouse buttons (`click middle`, `drag right`/`middle`), invalid multi-click merges, illegal trailing/out-of-order sequences, and unbalanced `hold`/`drag` blocks. Pass `MYSKY_DUPLEX_ACTION_FORMAT=json` (or `--duplex-action-format json`) to retain legacy `mysky.v1` JSON single-brain mode.
- **`dual` mode**: The external Omni backend filters silent screens or extracts spoken/visual intent; whenever a turn passes the silent gate, precision `0..1000` coordinate grounding is delegated to the configured `VisionPlanner`.
- **Capability discovery & selection**: `/healthz` and `/ws/session` `welcome` advertise `duplex_mode` (default) and `duplex_modes` (`["single"]` or `["single", "dual"]`). Clients select the mode via `goal.set` / `turn.request` / `POST /v1/plan` (`duplex_mode`), `mysky run --duplex-mode single|dual`, or the desktop HUD / Preferences switcher. Requesting `dual` on a gateway without a configured grounding backend fails closed with a clear error.

## Native Audio & Video Streaming (`aura_silent`)

When `profile="aura_silent"`, `persistent_session=True`, and `MYSKY_DUPLEX_NATIVE_AUDIO=true` (default):

- **Bounded 2-frame visual sliding window (`push_video_frame`)**: Each persistent session keeps a deduplicated 2-frame `deque(maxlen=2)` of JPEG base64 frames (plus a bounded 16-session LRU pre-session buffer before Turn 1). Subsequent planning or audio turns attach up to 2 distinct frames in `video_frames` so the multimodal backend observes real inter-frame changes.
- **Native PCM16 audio turns (`stream_audio_turn`)**: Streams spoken PCM16 audio in ~400 ms chunks (`12800` bytes at 16 kHz) via `input_audio_buffer.append`, attaching non-empty `video_frames` (failing fast if no valid JPEG frame is available), `format="pcm16"`, `sample_rate_hz`, and `is_speech=True` on **every** chunk, followed by `{"type": "input_audio_buffer.commit", "is_speech": True}`. Collects Stage-0 ASR transcript and Stage-1 response under strict `response_id` isolation and zero-audio-output enforcement (`disable_tts=True`). Deterministic stop phrases (`is_stop_phrase`) short-circuit immediately to `(transcript, None)` without triggering a retry; otherwise, if Stage-1 replies with non-command prose for a non-empty transcript, the adapter runs one automatic format-correction retry on the same persistent WebSocket.

## Continuous-Mode Utterance ASR Caching

When a multi-step desktop goal carries an `utterance_id` and PCM16 audio clip:

1. **Step 1** uploads the audio chunk once and stores any server-returned transcript in `UtteranceCache[(session_id, revision, utterance_id)]`.
2. **Step 2+** visual follow-up turns reuse the cached task text without re-uploading the original audio clip.
3. Any `goal.set`, `goal.cancel` (including same-revision cancel), or WebSocket session disconnect immediately purges all cached utterances and closes any pooled Realtime WebSocket for that session.

## Quick Verification (Zero External Infrastructure)

```bash
# Run the self-contained offline benchmark (verifies 3 turns reuse ws_connections=1)
mysky duplex-bench --profile aura_silent --mode single
mysky duplex-bench --profile aura_silent --mode single --duplex-action-format json
mysky duplex-bench --profile minicpm_tdm --mode dual

# Launch gateway targeting a separate external Realtime Omni backend via env or CLI flags
export MYSKY_MODEL_PROVIDER=duplex
export MYSKY_DUPLEX_WS_URL="ws://your-realtime-backend:8000/v1/realtime?duplex=1"
export MYSKY_DUPLEX_MODEL="your-duplex-omni-model"
export MYSKY_DUPLEX_PROFILE=aura_silent
export MYSKY_DUPLEX_MODE=single
export MYSKY_DUPLEX_ACTION_FORMAT=skydive_17
export MYSKY_DUPLEX_NATIVE_AUDIO=true
export MYSKY_VIDEO_STREAM_FPS=1.5
export MYSKY_DUPLEX_PERSISTENT_SESSION=true
export MYSKY_DUPLEX_MAX_SESSION_TURNS=20
mysky gateway --host 127.0.0.1 --port 8000 --duplex-action-format skydive_17 --duplex-native-audio --duplex-video-stream-fps 1.5
```
