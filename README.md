<div align="center">

<a href="https://ericking22.github.io/MySky/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.svg">
    <img src="docs/assets/banner-light.svg" alt="MySky: An adapted 9B local full-duplex desktop model. Not a cloud API wrapper. Not trained from scratch." width="100%">
  </picture>
</a>

<br>

<p>
  <a href="https://ericking22.github.io/MySky/"><img src="https://img.shields.io/badge/Project%20Page-MySky-059669?style=flat-square" alt="Project Page"></a>
  <a href="https://huggingface.co/collections/syding9/mysky-6b2a9ead38ca2fa26bff670f"><img src="https://img.shields.io/badge/Hugging%20Face-MySky%20Collection-FFD21E?style=flat-square&logo=huggingface&logoColor=111827" alt="Hugging Face MySky Collection"></a>
  <a href="https://huggingface.co/syding9/MySky-9B-v2"><img src="https://img.shields.io/badge/Model-MySky--9B--v2-0ea5e9?style=flat-square&logo=huggingface&logoColor=white" alt="MySky-9B-v2"></a>
  <a href="#models"><img src="https://img.shields.io/badge/arXiv-Coming%20Soon-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="Technical Report Coming Soon"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-334155?style=flat-square" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/Platform-macOS%20%7C%20Linux-475569?style=flat-square&logo=apple&logoColor=white" alt="macOS and Linux">
</p>

<p>
  <strong>English</strong> &nbsp;|&nbsp; <a href="README_CN.md">简体中文</a>
</p>

<p>
  <sub>
    <a href="#demos">Demos</a> &nbsp;·&nbsp;
    <a href="#models">Models</a> &nbsp;·&nbsp;
    <a href="#why-mysky">Why MySky</a> &nbsp;·&nbsp;
    <a href="#architecture">Architecture</a> &nbsp;·&nbsp;
    <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
    <a href="#controls--safety">Controls &amp; Safety</a>
  </sub>
</p>

</div>

<br>

**MySky** adapts an open-source 9B vision backbone into a locally deployable full-duplex desktop agent over one persistent WebSocket. Speak while it works, redirect mid-action, and keep every pixel on your own machine.

<div align="center">
<table>
  <tr>
    <td align="center" width="25%"><strong>9B Local VLM</strong><br><sub>Self-hosted via vLLM-Omni</sub></td>
    <td align="center" width="25%"><strong>~350 ms / Step</strong><br><sub>9-step Apple Silicon runs</sub></td>
    <td align="center" width="25%"><strong>28K+ Trajectories</strong><br><sub>1,600+ long-horizon tasks</sub></td>
    <td align="center" width="25%"><strong>0 B Cloud Upload</strong><br><sub>Always-local SafetyGuard</sub></td>
  </tr>
</table>
</div>

## News

- **`[2026-12]`** Shipped **Act-While-Speaking** speculative execution: MySky acts on streaming on-device SenseVoice partials **before you finish speaking** (**+3.92 s** head start on mid-task barge-in, **+1.91 s** from idle, **0 duplicate clicks**).
- **`[2026-12]`** Released merged full weights for **[`MySky-9B-v2`](https://huggingface.co/syding9/MySky-9B-v2)** (upgraded Chinese GUI grounding, zero-`<think>` low-latency execution, and stronger multi-step autonomy) alongside **[`MySky-9B-v1`](https://huggingface.co/syding9/MySky-9B-v1)** in the [Hugging Face MySky Collection](https://huggingface.co/collections/syding9/mysky-6b2a9ead38ca2fa26bff670f).
- **`[2026-12]`** Open-sourced the MySky Electron desktop client, persistent WebSocket gateway (`mysky.v1`), on-device SenseVoice ASR, and local `SafetyGuard` under MIT.
- **`[Upcoming]`** Technical Report (arXiv) is coming soon.

## Demos

Real-device **1× Apple Silicon macOS** recordings showing the floating HUD capsule, centered live voice subtitle, emerald cursor, and native `skydive_17` atomic action trace side by side (on-device SenseVoice ASR, 0 cloud audio upload). Demos **01–02** feature live phase-timeline callouts highlighting **Act-While-Speaking** — clicking **before** the user finishes speaking:

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://ericking22.github.io/MySky/#demo-aws-bargein">
        <img src="https://raw.githubusercontent.com/EricKing22/MySky/gh-pages/assets/demo-act-while-speaking-bargein-card.jpg" alt="Demo 01: Act-While-Speaking Mid-Task Barge-In (+3.92s before speech ends)" width="100%">
      </a>
      <br>
      <strong>01 · Act-While-Speaking: Mid-Task Barge-In (<code>+3.92 s</code> Early · 1×)</strong><br>
      <sub>Interrupts an active Issues run and clicks <code>#6 audio</code> <strong>3.92 s BEFORE speech finishes</strong> (<code>+5.82 s</code> click vs <code>+9.74 s</code> <code>transcript.final</code>), then scrolls down seamlessly with <strong>0 duplicate clicks</strong>.</sub><br>
      <sub><a href="https://ericking22.github.io/MySky/#demo-aws-bargein">▶ Watch on Project Page</a> &nbsp;·&nbsp; <a href="https://raw.githubusercontent.com/EricKing22/MySky/gh-pages/assets/demo-act-while-speaking-bargein.mp4">Direct 1× MP4</a></sub>
    </td>
    <td width="50%" valign="top">
      <a href="https://ericking22.github.io/MySky/#demo-aws-idle">
        <img src="https://raw.githubusercontent.com/EricKing22/MySky/gh-pages/assets/demo-act-while-speaking-idle-card.jpg" alt="Demo 02: Act-While-Speaking Idle Start (+1.91s before speech ends)" width="100%">
      </a>
      <br>
      <strong>02 · Act-While-Speaking: Idle Start (<code>+1.91 s</code> Early · 1×)</strong><br>
      <sub>Starting completely idle, clicks <code>#6 audio</code> <strong>1.91 s BEFORE speech finishes</strong> (<code>+6.11 s</code> click vs <code>+8.02 s</code> <code>transcript.final</code>), promotes the full compound goal with <strong>0 duplicate clicks</strong>, and scrolls down.</sub><br>
      <sub><a href="https://ericking22.github.io/MySky/#demo-aws-idle">▶ Watch on Project Page</a> &nbsp;·&nbsp; <a href="https://raw.githubusercontent.com/EricKing22/MySky/gh-pages/assets/demo-act-while-speaking-idle.mp4">Direct 1× MP4</a></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://ericking22.github.io/MySky/#demo-github">
        <img src="https://raw.githubusercontent.com/EricKing22/MySky/gh-pages/assets/demo-github-issue-steer-card.jpg" alt="Demo 03: GitHub Issue Mid-Task Voice Redirect (MySky-9B-v2)" width="100%">
      </a>
      <br>
      <strong>03 · GitHub Issue Voice Redirect (<code>MySky-9B-v2</code> · 1×)</strong><br>
      <sub>Enters repository Issues, pauses on voice barge-in before clicking <code>#18</code>, and pivots directly to <code>#6 audio</code> with clean <code>stop</code> (<strong>4 steps · p50 369.8 ms</strong>).</sub><br>
      <sub><a href="https://ericking22.github.io/MySky/#demo-github">▶ Watch on Project Page</a> &nbsp;·&nbsp; <a href="https://ericking22.github.io/MySky/assets/demo-github-issue-steer.mp4">Direct 1× MP4</a></sub>
    </td>
    <td width="50%" valign="top">
      <a href="https://ericking22.github.io/MySky/#demo-interrupt">
        <img src="https://raw.githubusercontent.com/EricKing22/MySky/gh-pages/assets/demo-voice-interrupt-card.jpg" alt="Demo 04: Bilibili Mid-Scroll Voice Interruption" width="100%">
      </a>
      <br>
      <strong>04 · Mid-Scroll Voice Interruption (1× Unedited)</strong><br>
      <sub>Searches Bilibili for <em>"具身智能"</em>, scrolls the feed, and pivots mid-scroll via on-device SenseVoice with instant <code>response.cancel</code> (<strong>9 steps · p50 315.8 ms</strong>).</sub><br>
      <sub><a href="https://ericking22.github.io/MySky/#demo-interrupt">▶ Watch on Project Page</a> &nbsp;·&nbsp; <a href="https://ericking22.github.io/MySky/assets/demo-voice-interrupt.mp4">Direct 1× MP4</a></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://ericking22.github.io/MySky/#demo-pivot">
        <img src="https://raw.githubusercontent.com/EricKing22/MySky/gh-pages/assets/demo-bilibili-pivot-card.jpg" alt="Demo 05: Mid-Search Topic and Sort Pivot (MySky-9B-v2)" width="100%">
      </a>
      <br>
      <strong>05 · Mid-Search Topic &amp; Sort Pivot (<code>MySky-9B-v2</code> · 1×)</strong><br>
      <sub>Interrupts a <em>"具身智能"</em> search mid-scroll, clears the query cleanly, switches to <em>"人形机器人"</em>, and sorts by Most Played (<strong>11 steps · p50 431.3 ms</strong>).</sub><br>
      <sub><a href="https://ericking22.github.io/MySky/#demo-pivot">▶ Watch on Project Page</a> &nbsp;·&nbsp; <a href="https://ericking22.github.io/MySky/assets/demo-bilibili-pivot.mp4">Direct 1× MP4</a></sub>
    </td>
    <td width="50%" valign="top">
      <a href="https://ericking22.github.io/MySky/#demo-long-horizon">
        <img src="https://raw.githubusercontent.com/EricKing22/MySky/gh-pages/assets/demo-long-horizon-steer-card.jpg" alt="Demo 06: 100-Char Long-Horizon Prompt + Mid-Run Redirect (MySky-9B-v2)" width="100%">
      </a>
      <br>
      <strong>06 · Long-Horizon Prompt + Mid-Run Redirect (<code>MySky-9B-v2</code> · 1×)</strong><br>
      <sub>Runs 6 autonomous steps from a 100-char multi-stage prompt, then catches voice steer at Step 6 to sort by Latest and open video #1 (<strong>11 steps · p50 424.7 ms</strong>).</sub><br>
      <sub><a href="https://ericking22.github.io/MySky/#demo-long-horizon">▶ Watch on Project Page</a> &nbsp;·&nbsp; <a href="https://ericking22.github.io/MySky/assets/demo-long-horizon-steer.mp4">Direct 1× MP4</a></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://ericking22.github.io/MySky/#demo-actions">
        <img src="https://raw.githubusercontent.com/EricKing22/MySky/gh-pages/assets/demo-atomic-actions-card.jpg" alt="Demo 07: Autonomous Multi-Step Atomic Actions" width="100%">
      </a>
      <br>
      <strong>07 · Autonomous Atomic Actions (1× Unedited)</strong><br>
      <sub>End-to-end pure-vision run searching Bilibili for <em>"具身智能机器人"</em>, opening the top video, and finishing with clean <code>stop</code> (<strong>7 steps · p50 313.7 ms</strong>).</sub><br>
      <sub><a href="https://ericking22.github.io/MySky/#demo-actions">▶ Watch on Project Page</a> &nbsp;·&nbsp; <a href="https://ericking22.github.io/MySky/assets/demo-atomic-actions.mp4">Direct 1× MP4</a></sub>
    </td>
    <td width="50%" valign="top">
      <a href="https://ericking22.github.io/MySky/#demo-safety">
        <img src="https://raw.githubusercontent.com/EricKing22/MySky/gh-pages/assets/demo-safety-guard-card.jpg" alt="Demo 08: Local SafetyGuard Risk Confirmation Gate (MySky-9B-v2)" width="100%">
      </a>
      <br>
      <strong>08 · Local <code>SafetyGuard</code> Confirmation Gate (<code>MySky-9B-v2</code> · 1×)</strong><br>
      <sub>Intercepts risky <code>cmd+w</code> locally before OS dispatch with an inline <code>Reject (N) / Allow (Y)</code> card; tab stays 100% intact on deny (<strong>2 steps · p50 351.2 ms</strong>).</sub><br>
      <sub><a href="https://ericking22.github.io/MySky/#demo-safety">▶ Watch on Project Page</a> &nbsp;·&nbsp; <a href="https://ericking22.github.io/MySky/assets/demo-safety-guard.mp4">Direct 1× MP4</a></sub>
    </td>
  </tr>
</table>

## Models

| Model | Status | Highlights | Weights |
| :--- | :---: | :--- | :---: |
| <strong><code>MySky&#8209;9B&#8209;v2</code></strong> | Available&nbsp;(Recommended) | Merged 9B full-duplex weights (`skydive_17`), stronger Chinese GUI grounding, zero-`<think>` low latency, and reliable multi-step autonomy | [Hugging&nbsp;Face](https://huggingface.co/syding9/MySky-9B-v2) |
| <strong><code>MySky&#8209;9B&#8209;v1</code></strong> | Available | Baseline merged 9B full-duplex checkpoint (`skydive_17`), suitable for everyday desktop tasks and custom fine-tuning | [Hugging&nbsp;Face](https://huggingface.co/syding9/MySky-9B-v1) |

## Why MySky

Most open desktop agents wrap stateless cloud APIs with polling loops and external VAD hacks (22 of the top 25 desktop repos we audited). Training from scratch degrades GUI grounding and blocks local deployment. MySky adapts a 9B vision backbone directly for native full-duplex streaming and 1-line atomic actions.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/method-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/method-light.svg">
    <img src="docs/assets/method-light.svg" alt="MySky 3-stage 9B model adaptation pipeline and verbose JSON vs 1-line atomic action comparison" width="100%">
  </picture>
</p>

| Dimension | Cloud API Wrappers | From-Scratch Models | MySky (Adapted 9B) |
| :--- | :--- | :--- | :--- |
| **Streaming** | Stateless HTTP polling | Heavy custom stack | **Local 9B + persistent WebSocket** |
| **Vision Backbone** | Turn-locked cloud VLM | GUI grounding degrades | **Intact 9B backbone + post-trained gating** |
| **Action Format** | Verbose JSON (~81 tok/step) | Coarse desktop control | **1-line atomic actions (~350 ms/step)** |
| **Interruption** | External VAD & polling hacks | Weak mid-task recovery | **On-device voice + instant `response.cancel`** |
| **Privacy & Safety** | Cloud uploads, prompt rules | No OS-level guardrails | **0 B upload + local `SafetyGuard`** |

## Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg">
    <img src="docs/assets/architecture-light.svg" alt="MySky single persistent WebSocket closed-loop local architecture" width="100%">
  </picture>
</p>

- **01 · Local Input**: Changed-frame vision capture (`Quartz` / `X11`) paired with default on-device SenseVoice INT8 (`voice_channel=local`) and 5-layer anti-noise gating (`src/mysky/audio/pipeline.py`).
- **02 · Local 9B Model**: Persistent WebSocket (`src/mysky/duplex/realtime_adapter.py`) to self-hosted `vLLM-Omni` with warm KV cache, native `<|silent|>` / `<|respond|>`, and `response.cancel` preemption.
- **03 · Guarded Action**: Deterministic local `SafetyGuard` (`src/mysky/safety.py`) verifies every `skydive_17` action before OS execution.

Deep dive: [Architecture Overview](docs/ARCHITECTURE.md) · [Full-Duplex Wire Protocol](docs/FULL_DUPLEX.md)

## Quick Start

Requires **Python 3.10+** and **Node.js 20+** (macOS Apple Silicon primary; Linux X11 and virtual sandbox supported).

### 1. Install

```bash
git clone https://github.com/EricKing22/MySky.git
cd MySky
pip install -e ".[dev]"
cp .env.example .env
```

### 2. Connect Your Local `MySky-9B-v2` Server

Point the gateway at your local `vLLM-Omni` realtime server (all endpoints are injected via `MYSKY_*` environment variables):

```bash
# Terminal 1: start local gateway (default provider=duplex)
export MYSKY_MODEL_PROVIDER=duplex
export MYSKY_DUPLEX_WS_URL="ws://your-realtime-backend:8000/v1/realtime?duplex=1"
export MYSKY_DUPLEX_MODEL="syding9/MySky-9B-v2"
mysky gateway --host 127.0.0.1 --port 8000

# Terminal 2: launch desktop client (keep MYSKY_VIRTUAL=1 first for safe sandbox dry-run)
cd desktop && npm install && MYSKY_VIRTUAL=1 npm start
```

> Remove `MYSKY_VIRTUAL=1` only when you are ready to drive your real desktop. On macOS, grant **Screen Recording**, **Accessibility**, and **Microphone** permissions and run `mysky doctor`.

<details>
<summary><strong>Zero-Dependency Virtual Sandbox (no model server required)</strong></summary>

```bash
# Offline scripted demo, duplex benchmark, and permission check
mysky demo
mysky duplex-bench --profile aura_silent --action-format skydive_17
mysky doctor

# Launch mock gateway + virtual desktop HUD
mysky gateway --host 127.0.0.1 --port 8000 --provider mock
cd desktop && npm install && MYSKY_VIRTUAL=1 npm start
```

</details>

<details>
<summary><strong>Optional: Any OpenAI-Compatible Vision API</strong></summary>

```bash
export MYSKY_MODEL_PROVIDER=openai_compat
export MYSKY_MODEL_BASE_URL="https://api.your-provider.com/v1"
export MYSKY_MODEL_NAME="your-vision-model"
export MYSKY_MODEL_API_KEY=""  # set your provider API key
mysky gateway --host 127.0.0.1 --port 8000 --provider openai_compat
```

</details>

## Controls & Safety

| Trigger / Setting | Default | Local Behavior |
| :--- | :--- | :--- |
| `Cmd+Shift+Esc` (`Ctrl+Shift+Esc`) | Always on | Global emergency kill switch |
| `Cmd+Shift+M` (`Ctrl+Shift+M`) | Always on | Mute or unmute microphone |
| `Esc` | Always on | Stop active run or collapse panel |
| `Y` / `N` | `supervised` | Confirm or deny destructive actions locally |
| `"stop"` / `「停一下」` | Always on | Spoken stop or immediate mid-task redirect |
| Protected Windows | Settings, Keychain, 1Password, Bitwarden | Auto-pauses by bundle ID and window title |
| `MYSKY_TAKEOVER_PX` | `0` (off) | Optional pointer-movement pause threshold |

## Development & License

```bash
make setup-hooks && make check
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for extension points and engineering standards. Released under the [MIT License](LICENSE).
