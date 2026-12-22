<div align="center">

<h1>MySky</h1>

<h3>An adapted 9B local full-duplex desktop model.<br>Not a cloud API wrapper. Not trained from scratch.</h3>

<p>
  <a href="https://ericking22.github.io/MySky/">
    <img src="https://img.shields.io/badge/Project_Page-MySky-059669?style=for-the-badge" alt="Project Page">
  </a>
  <a href="https://huggingface.co/collections/syding9/mysky-6b2a9ead38ca2fa26bff670f">
    <img src="https://img.shields.io/badge/Hugging_Face-MySky_Collection-FFD21E?style=for-the-badge&logo=huggingface&logoColor=111827" alt="Hugging Face MySky Collection">
  </a>
  <a href="#model-adaptation">
    <img src="https://img.shields.io/badge/arXiv-Coming_Soon-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv Coming Soon">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-111827?style=for-the-badge" alt="MIT License">
  </a>
</p>

<p>
  <strong>English</strong> | <a href="README_CN.md">简体中文</a>
</p>

</div>

---

**MySky** adapts an open-source 9B vision backbone into a locally deployable full-duplex desktop agent over one persistent WebSocket.

- **9B Local Full-Duplex VLM**: Self-hosted via `vLLM-Omni`, keeping desktop screenshots on your own machine (`0 B` public cloud upload).
- **~350 ms / Step**: Measured across 9 continuous steps and 8 Apple Silicon macOS runs, driven by compact 1-line atomic actions instead of verbose JSON.
- **28K+ Quality-Gated Trajectories**: Post-trained (including 1,600+ 6-46 step tasks) for native `<|silent|>` / `<|respond|>` timing without destroying base GUI perception.
- **Always-Local SafetyGuard**: Protected apps auto-pause, destructive steps require `Y / N`, and `Cmd+Shift+Esc` stops execution at any millisecond.

---

## Model Adaptation

Most open desktop agents wrap stateless cloud APIs with polling loops and external VAD hacks (22 of top 25 desktop repos we audited). Training a full-duplex model from scratch degrades complex GUI perception and resists local deployment.

MySky takes a third path:

1. **Preserve the 9B Vision Backbone**: Keep OCR, dense UI grounding, and multi-app comprehension intact at a locally deployable 9B scale.
2. **Post-Train Native Full-Duplex**: Learn `<|silent|>` vs `<|respond|>` gating and mid-action preemption over a persistent WebSocket KV cache.
3. **Align to 1-Line Atomic Actions**: Replace 80+ token JSON tool calls with compact `skydive_17` lines (`src/mysky/skydive_dsl.py`):

```text
move 482,310
click
text Jay Chou
scroll -3
hotkey cmd+l
stop
```

---

## Comparison

| Dimension | Cloud API Wrappers | From-Scratch Models | MySky (Adapted 9B) |
| :--- | :--- | :--- | :--- |
| **Streaming** | Stateless HTTP polling | Heavy custom stack | **Local 9B + persistent WebSocket** |
| **Vision Backbone** | Turn-locked cloud VLM | GUI grounding degrades | **Intact 9B backbone + post-trained gating** |
| **Action Format** | Verbose JSON tool calls | Coarse desktop control | **1-line atomic actions (~350 ms/step)** |
| **Interruption** | External VAD & polling hacks | Weak recovery mid-task | **Local voice + instant `response.cancel`** |
| **Privacy & Safety** | Cloud uploads, prompt-only safety | No OS-level guardrails | **0 B upload + local `SafetyGuard`** |

---

## System Architecture

One local closed loop over a single persistent WebSocket (`mysky.v1`):

```text
  01 INPUT (Local)             02 9B MODEL (WebSocket)           03 ACTION (Guarded)
+------------------+  Screen  +------------------------+ Action +--------------------+
| Live Screen      | -------> | Native Full-Duplex     | -----> | Local SafetyGuard  |
| Local Voice      | -------> | 1-Line Atomic Actions  | <----- | Desktop Control    |
+------------------+  Voice/  +------------------------+ Pause/ +--------------------+
         ^             Stop                              Sync             |
         |                                                                |
         +---------- Screen updates stream straight back locally ---------+
```

- **Input**: Pure-vision screen capture (changed frames only) + default on-device SenseVoice INT8 (`voice_channel=local`) with 5-layer noise gating (`src/mysky/audio/pipeline.py`).
- **Model**: Persistent WebSocket (`src/mysky/duplex/realtime_adapter.py`) to local `vLLM-Omni` with warm KV cache, native `<|silent|>` / `<|respond|>`, and `response.cancel`.
- **Action**: Deterministic `SafetyGuard` (`src/mysky/safety.py`) runs locally before macOS Quartz, Linux X11, or virtual sandbox execution.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/FULL_DUPLEX.md](docs/FULL_DUPLEX.md) for protocol and module references.

---

## Quick Start

Requires Python 3.10+ and Node.js 20+ (macOS primary; Linux X11 and headless sandbox supported).

### 1. Install

```bash
git clone https://github.com/EricKing22/MySky.git
cd MySky
pip install -e ".[dev]"
cp .env.example .env
```

### 2. Try the Zero-Dependency Virtual Sandbox

```bash
mysky demo
mysky duplex-bench --profile aura_silent --action-format skydive_17
mysky doctor
```

Launch the gateway and desktop client safely in virtual mode (`MYSKY_VIRTUAL=1` never touches your real mouse):

```bash
# Terminal 1
mysky gateway --host 127.0.0.1 --port 8000 --provider mock

# Terminal 2
cd desktop && npm install && MYSKY_VIRTUAL=1 npm start
```

### 3. Connect Your Local 9B Full-Duplex Server (or OpenAI-Compatible VLM)

All endpoints and credentials are configured via `MYSKY_*` environment variables.

```bash
# Local 9B vLLM-Omni (default provider=duplex)
export MYSKY_MODEL_PROVIDER=duplex
export MYSKY_DUPLEX_WS_URL="ws://your-realtime-backend:8000/v1/realtime?duplex=1"
export MYSKY_DUPLEX_MODEL="syding9/MySky-9B-v1"
mysky gateway --host 127.0.0.1 --port 8000
```

```bash
# Optional: any OpenAI-compatible vision API
export MYSKY_MODEL_PROVIDER=openai_compat
export MYSKY_MODEL_BASE_URL="https://api.your-provider.com/v1"
export MYSKY_MODEL_NAME="your-vision-model"
export MYSKY_MODEL_API_KEY=""  # set your provider API key
mysky gateway --host 127.0.0.1 --port 8000 --provider openai_compat
```

> Remove `MYSKY_VIRTUAL=1` only when you intend to control your real desktop. On macOS, grant **Screen Recording**, **Accessibility**, and **Microphone** permissions.

---

## Controls & Safety

| Trigger / Setting | Default | Local Behavior |
| :--- | :--- | :--- |
| `Cmd+Shift+Esc` (`Ctrl+Shift+Esc`) | Always on | Global emergency stop |
| `Cmd+Shift+M` (`Ctrl+Shift+M`) | Always on | Mute or unmute microphone |
| `Esc` | Always on | Stop active run or collapse panel |
| `Y` / `N` | `supervised` | Confirm or deny destructive actions locally |
| `"stop"` / `「停一下」` | Always on | Spoken stop or mid-task redirect |
| Protected Windows | Settings, Keychain, 1Password, Bitwarden | Auto-pauses by bundle ID and window title |
| `MYSKY_TAKEOVER_PX` | `0` (off) | Optional mouse-movement pause threshold |

---

## Development

```bash
make setup-hooks
make check
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for engineering standards.

---

## License

Released under the [MIT License](LICENSE).
