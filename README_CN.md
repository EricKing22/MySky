<div align="center">

<h1>MySky</h1>

<h3>把开源 9B 视觉基模改造成本地真全双工<br>不套云端 API，也不从头硬训。</h3>

<p>
  <a href="https://ericking22.github.io/MySky/">
    <img src="https://img.shields.io/badge/Project_Page-MySky-059669?style=for-the-badge" alt="Project Page">
  </a>
  <a href="https://huggingface.co/collections/syding9/mysky-6b2a9ead38ca2fa26bff670f">
    <img src="https://img.shields.io/badge/Hugging_Face-MySky_Collection-FFD21E?style=for-the-badge&logo=huggingface&logoColor=111827" alt="Hugging Face MySky Collection">
  </a>
  <a href="#模型改造">
    <img src="https://img.shields.io/badge/arXiv-Coming_Soon-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv Coming Soon">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-111827?style=for-the-badge" alt="MIT License">
  </a>
</p>

<p>
  <a href="README.md">English</a> | <strong>简体中文</strong>
</p>

</div>

---

**MySky** 基于开源 9B 视觉基模做专项后训练，通过一条本地持久化 WebSocket 实现原生全双工桌面操控。

- **本地 9B 全双工视觉模型**：支持 `vLLM-Omni` 本地部署，桌面画面始终不出本机（`0 B` 公网上传）。
- **单步约 ~350 ms**：Apple Silicon 真机 8 轮实测（连续 9 步稳定），以单行原子指令替代冗长 JSON。
- **28K+ 质检交互轨迹**：6 道自动质检（含 1,600+ 条 6-46 步长程任务），完整保留强视觉底座并学会原生 `<|silent|>` / `<|respond|>` 门控。
- **始终在本地的安全护栏**：密码与系统设置自动停手，高危操作弹 `Y / N` 确认，`Cmd+Shift+Esc` 毫秒级急停。

---

## 模型改造

我们在调研的前 25 个开源桌面仓中发现 22 个（88%）都在套无状态云端 API 轮询；而抛开成熟底座从头硬训，又极易把复杂界面理解能力训丢。

MySky 走的是第三条路：

1. **保留 9B 视觉底座**：不改视觉主干结构，保留文字识别与复杂界面定位能力，9B 体量直接本地运行。
2. **后训练原生全双工**：依托持久化 WebSocket 与前缀 KV cache，让模型自主决定 `<|silent|>` 观望或 `<|respond|>` 动手，并即时响应打断。
3. **对齐单行原子动作**：跳过动辄 80+ token 的嵌套 JSON 工具调用，直接输出紧凑的 `skydive_17` 行式指令（`src/mysky/skydive_dsl.py`）：

```text
move 482,310
click
text 周杰伦
scroll -3
hotkey cmd+l
stop
```

---

## 核心对比

| 维度 | 云端 API 套壳 | 从头训模型 | MySky（9B 改造） |
| :--- | :--- | :--- | :--- |
| **流式传输** | 无状态 HTTP 轮询 | 定制体量重，难本地跑 | **本地 9B + 持久化 WebSocket** |
| **视觉底座** | 回合锁死，无法真打断 | 复杂界面理解易退化 | **完整保留 9B 底座 + 后训练门控** |
| **动作输出** | 冗长 JSON，解码慢 | 桌面控制粒度粗 | **单行原子指令（单步 ~350 ms）** |
| **实时打断** | 外挂 VAD 与轮询硬凑 | 执行中途恢复弱 | **本机语音 + 毫秒级 `response.cancel`** |
| **隐私安全** | 截图上传公网，靠提示词约束 | 缺少系统级护栏 | **0 B 公网上传 + 本地 `SafetyGuard`** |

---

## 系统架构

看屏、听音、推理与安全拦截全部运行在本机，由一条持久化 WebSocket（`mysky.v1`）实时打通：

```text
  01 看屏听音（本机）          02 9B 模型（长连接）              03 安全执行（本机）
+------------------+  画面    +------------------------+ 动作   +--------------------+
| 实时看屏          | -------> | 原生全双工决策          | -----> | 本地安全护栏        |
| 本机听音          | -------> | 单行原子动作直出        | <----- | 桌面键鼠执行        |
+------------------+ 语音/急刹 +------------------------+ 拦截/  +--------------------+
         ^                                               同步             |
         |                                                                |
         +--------------- 每步新画面沿同一条本地长连接实时回传 --------------+
```

- **看屏与听音**：纯视觉增量抓屏 + 默认本机离线 SenseVoice INT8（`voice_channel=local`）与 5 层抗噪门控（`src/mysky/audio/pipeline.py`）。
- **本地 9B 模型**：持久化 WebSocket 直连本地 `vLLM-Omni`（`src/mysky/duplex/realtime_adapter.py`），复用前缀缓存并支持毫秒级 `response.cancel`。
- **本地安全执行**：确定性 `SafetyGuard`（`src/mysky/safety.py`）在 macOS Quartz、Linux X11 或虚拟沙盒执行前硬拦截。

完整模块与协议说明见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) 与 [docs/FULL_DUPLEX.md](docs/FULL_DUPLEX.md)。

---

## 快速上手

需 Python 3.10+ 与 Node.js 20+（主支持 macOS；兼容 Linux X11 与无头虚拟沙盒）。

### 1. 安装

```bash
git clone https://github.com/EricKing22/MySky.git
cd MySky
pip install -e ".[dev]"
cp .env.example .env
```

### 2. 零依赖虚拟沙盒试跑（不碰真机鼠标）

```bash
mysky demo
mysky duplex-bench --profile aura_silent --action-format skydive_17
mysky doctor
```

安全启动本地网关与桌面端虚拟沙盒：

```bash
# 终端 1
mysky gateway --host 127.0.0.1 --port 8000 --provider mock

# 终端 2
cd desktop && npm install && MYSKY_VIRTUAL=1 npm start
```

### 3. 对接本地 9B 全双工服务（或 OpenAI 兼容视觉接口）

所有地址与密钥均通过 `MYSKY_*` 环境变量配置，零硬编码。

```bash
# 本地 9B vLLM-Omni（默认 provider=duplex）
export MYSKY_MODEL_PROVIDER=duplex
export MYSKY_DUPLEX_WS_URL="ws://your-realtime-backend:8000/v1/realtime?duplex=1"
export MYSKY_DUPLEX_MODEL="syding9/MySky-9B-v1"
mysky gateway --host 127.0.0.1 --port 8000
```

```bash
# 可选：对接任意 OpenAI 兼容视觉接口
export MYSKY_MODEL_PROVIDER=openai_compat
export MYSKY_MODEL_BASE_URL="https://api.your-provider.com/v1"
export MYSKY_MODEL_NAME="your-vision-model"
export MYSKY_MODEL_API_KEY=""  # 填写服务商 API Key
mysky gateway --host 127.0.0.1 --port 8000 --provider openai_compat
```

> 确认需要操作真实桌面时再去掉 `MYSKY_VIRTUAL=1`。在 macOS 上需授予「屏幕录制」「辅助功能」「麦克风」权限。

---

## 快捷键与安全

| 触发方式 / 配置 | 默认态 | 本地行为 |
| :--- | :--- | :--- |
| `Cmd+Shift+Esc`（Linux `Ctrl+Shift+Esc`） | 始终生效 | 全局急停，立刻终止任务 |
| `Cmd+Shift+M`（Linux `Ctrl+Shift+M`） | 始终生效 | 一键静音或恢复麦克风 |
| `Esc` | 始终生效 | 运行中立即停手，空闲时收起面板 |
| `Y` / `N` | `supervised` | 删除与高危操作本地二次确认 |
| `「停一下」` / `"stop"` | 始终生效 | 口头喊停或中途改向立即生效 |
| 受保护窗口 | 系统设置、钥匙串、1Password、Bitwarden | 按 Bundle ID 与窗口标题自动停手 |
| `MYSKY_TAKEOVER_PX` | `0`（默认关闭） | 可选鼠标移动接管阈值，默认关防误触 |

---

## 开发与校验

```bash
make setup-hooks
make check
```

工程与提交流程规范见 [CONTRIBUTING.md](CONTRIBUTING.md)。

---

## 开源协议

基于 [MIT License](LICENSE) 开源。
