<div align="center">

<a href="https://ericking22.github.io/MySky/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.svg">
    <img src="docs/assets/banner-light.svg" alt="MySky：基于 9B 视觉底座改造的本地全双工桌面模型，不套云端 API，不从头硬训。" width="100%">
  </picture>
</a>

<br>

<p>
  <a href="https://ericking22.github.io/MySky/"><img src="https://img.shields.io/badge/Project%20Page-MySky-059669?style=flat-square" alt="项目主页"></a>
  <a href="https://huggingface.co/collections/syding9/mysky-6b2a9ead38ca2fa26bff670f"><img src="https://img.shields.io/badge/Hugging%20Face-MySky%20Collection-FFD21E?style=flat-square&logo=huggingface&logoColor=111827" alt="Hugging Face MySky 合集"></a>
  <a href="https://huggingface.co/syding9/MySky-9B-v2"><img src="https://img.shields.io/badge/Model-MySky--9B--v2-0ea5e9?style=flat-square&logo=huggingface&logoColor=white" alt="MySky-9B-v2"></a>
  <a href="#开源模型"><img src="https://img.shields.io/badge/arXiv-Coming%20Soon-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="技术报告即将发布"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-334155?style=flat-square" alt="MIT 协议"></a>
  <img src="https://img.shields.io/badge/Platform-macOS%20%7C%20Linux-475569?style=flat-square&logo=apple&logoColor=white" alt="支持 macOS 与 Linux">
</p>

<p>
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>简体中文</strong>
</p>

<p>
  <sub>
    <a href="#真机演示">真机演示</a> &nbsp;·&nbsp;
    <a href="#开源模型">开源模型</a> &nbsp;·&nbsp;
    <a href="#为什么是-mysky">为什么是 MySky</a> &nbsp;·&nbsp;
    <a href="#系统架构">系统架构</a> &nbsp;·&nbsp;
    <a href="#快速开始">快速开始</a> &nbsp;·&nbsp;
    <a href="#快捷键与安全">快捷键与安全</a>
  </sub>
</p>

</div>

<br>

**MySky** 将开源 9B 视觉底座改造为可本地部署的全双工桌面操控模型，通过单条持久化 WebSocket 实时看屏、听音并动手操作。执行中途随时开口打断改向，屏幕画面与个人文件全程不出本机。

<div align="center">
<table>
  <tr>
    <td align="center" width="25%"><strong>9B 本地部署</strong><br><sub>vLLM-Omni 私有推理</sub></td>
    <td align="center" width="25%"><strong>约 350 ms / 步</strong><br><sub>Apple Silicon 连续 9 步实测</sub></td>
    <td align="center" width="25%"><strong>2.8 万+ 轨迹微调</strong><br><sub>含 1,600+ 条长程任务</sub></td>
    <td align="center" width="25%"><strong>0 B 上传公网</strong><br><sub>本地 SafetyGuard 护栏</sub></td>
  </tr>
</table>
</div>

## 最新动态

- **`[2026-12]`** 重磅上线 **「边说边动」（Act-While-Speaking）** 抢先执行：依托本机 SenseVoice 实时流式字幕，MySky 在你**话还没说完前**即可抢先点击执行（中途打断提前 **+3.92 s**，空闲态起手提前 **+1.91 s**，话毕 **0 重复点击**无缝衔接）。
- **`[2026-12]`** 在 [Hugging Face MySky 项目合集](https://huggingface.co/collections/syding9/mysky-6b2a9ead38ca2fa26bff670f) 正式公开 **[`MySky-9B-v2`](https://huggingface.co/syding9/MySky-9B-v2)**（中文界面理解、零冗余思考低延迟与多步自主执行全面升级）及 **[`MySky-9B-v1`](https://huggingface.co/syding9/MySky-9B-v1)** 已合并完整权重。
- **`[2026-12]`** 以 MIT 协议开源 MySky Electron 桌面客户端、持久化 WebSocket 网关（`mysky.v1`）、本机 SenseVoice 语音识别与本地 `SafetyGuard` 安全层。
- **`[即将发布]`** 技术报告（arXiv）正在推进，敬请期待。

## 真机演示

以下为 **Apple Silicon macOS 1× 原速真机实录**，同屏展示悬浮胶囊、居中实时语音字幕、翡翠绿跟随光标与原生 `skydive_17` 原子动作日志窗（100% 本机 SenseVoice 语音识别，音频零上传公网）。其中 **01–02** 带有实时阶段时间轴与标注，直观呈现 **「边说边动」**——**话还没说完，MySky 已经先出手点击了**：

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://ericking22.github.io/MySky/#demo-aws-bargein">
        <img src="https://raw.githubusercontent.com/EricKing22/MySky/gh-pages/assets/demo-act-while-speaking-bargein-card.jpg" alt="Demo 01：边说边动 · 任务中途打断提前 3.92s 抢先点击" width="100%">
      </a>
      <br>
      <strong>01 · 边说边动：任务中途打断（提前 <code>+3.92 s</code> · 1×）</strong><br>
      <sub>执行中途语音打断，<strong>在话还没说完前提前 3.92 s 抢先点击 <code>#6 audio</code></strong>（<code>+5.82 s</code> 点击 vs <code>+9.74 s</code> 话毕），话音落定后 <strong>0 重复点击</strong>并无缝向下翻页。</sub><br>
      <sub><a href="https://ericking22.github.io/MySky/#demo-aws-bargein">▶ 前往项目主页播放</a> &nbsp;·&nbsp; <a href="https://raw.githubusercontent.com/EricKing22/MySky/gh-pages/assets/demo-act-while-speaking-bargein.mp4">直链 1× MP4</a></sub>
    </td>
    <td width="50%" valign="top">
      <a href="https://ericking22.github.io/MySky/#demo-aws-idle">
        <img src="https://raw.githubusercontent.com/EricKing22/MySky/gh-pages/assets/demo-act-while-speaking-idle-card.jpg" alt="Demo 02：边说边动 · 空闲态起手提前 1.91s 抢先点击" width="100%">
      </a>
      <br>
      <strong>02 · 边说边动：空闲态直接起手（提前 <code>+1.91 s</code> · 1×）</strong><br>
      <sub>从完全空闲桌面直接开口下达复合指令，<strong>提前 1.91 s 抢先点击 <code>#6 audio</code></strong>（<code>+6.11 s</code> 点击 vs <code>+8.02 s</code> 话毕），话毕 <strong>0 重复点击</strong>自动升格全目标并翻页。</sub><br>
      <sub><a href="https://ericking22.github.io/MySky/#demo-aws-idle">▶ 前往项目主页播放</a> &nbsp;·&nbsp; <a href="https://raw.githubusercontent.com/EricKing22/MySky/gh-pages/assets/demo-act-while-speaking-idle.mp4">直链 1× MP4</a></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://ericking22.github.io/MySky/#demo-github">
        <img src="https://raw.githubusercontent.com/EricKing22/MySky/gh-pages/assets/demo-github-issue-steer-card.jpg" alt="Demo 03：GitHub Issue 中途语音打断换目标（MySky-9B-v2）" width="100%">
      </a>
      <br>
      <strong>03 · GitHub Issue 中途语音换目标（<code>MySky-9B-v2</code> · 1×）</strong><br>
      <sub>进入公开仓库 Issues 列表后语音瞬间打断，跳过 <code>#18</code> 直接点开 <code>#6 audio</code> 详情页并干净 <code>stop</code>（<strong>4 步 · p50 369.8 ms</strong>）。</sub><br>
      <sub><a href="https://ericking22.github.io/MySky/#demo-github">▶ 前往项目主页播放</a> &nbsp;·&nbsp; <a href="https://ericking22.github.io/MySky/assets/demo-github-issue-steer.mp4">直链 1× MP4</a></sub>
    </td>
    <td width="50%" valign="top">
      <a href="https://ericking22.github.io/MySky/#demo-interrupt">
        <img src="https://raw.githubusercontent.com/EricKing22/MySky/gh-pages/assets/demo-voice-interrupt-card.jpg" alt="Demo 04：B 站搜索滚页中途本机语音实时打断改向" width="100%">
      </a>
      <br>
      <strong>04 · B 站滚页实时打断改向（1× 原速实录）</strong><br>
      <sub>搜索「具身智能」向下滚页中途，本机 SenseVoice 毫秒级 <code>response.cancel</code> 急刹并直接点开首条视频（<strong>9 步 · p50 315.8 ms</strong>）。</sub><br>
      <sub><a href="https://ericking22.github.io/MySky/#demo-interrupt">▶ 前往项目主页播放</a> &nbsp;·&nbsp; <a href="https://ericking22.github.io/MySky/assets/demo-voice-interrupt.mp4">直链 1× MP4</a></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://ericking22.github.io/MySky/#demo-pivot">
        <img src="https://raw.githubusercontent.com/EricKing22/MySky/gh-pages/assets/demo-bilibili-pivot-card.jpg" alt="Demo 05：B 站检索中途语音清空改搜新主题并重排（MySky-9B-v2）" width="100%">
      </a>
      <br>
      <strong>05 · 检索中途彻底换词换排序（<code>MySky-9B-v2</code> · 1×）</strong><br>
      <sub>浏览「具身智能」中途语音换轨：回到搜索框清空旧词改搜「人形机器人」，并切换「最多播放」排序（<strong>11 步 · p50 431.3 ms</strong>）。</sub><br>
      <sub><a href="https://ericking22.github.io/MySky/#demo-pivot">▶ 前往项目主页播放</a> &nbsp;·&nbsp; <a href="https://ericking22.github.io/MySky/assets/demo-bilibili-pivot.mp4">直链 1× MP4</a></sub>
    </td>
    <td width="50%" valign="top">
      <a href="https://ericking22.github.io/MySky/#demo-long-horizon">
        <img src="https://raw.githubusercontent.com/EricKing22/MySky/gh-pages/assets/demo-long-horizon-steer-card.jpg" alt="Demo 06：100 字超长程任务第 6 步语音打断改轨（MySky-9B-v2）" width="100%">
      </a>
      <br>
      <strong>06 · 100 字超长程任务 + 中途语音改轨（<code>MySky-9B-v2</code> · 1×）</strong><br>
      <sub>按 100 字多阶段长提示词自主连跑 6 步后，中途语音接管成功改切「最新发布」并打开首条视频（<strong>11 步 · p50 424.7 ms</strong>）。</sub><br>
      <sub><a href="https://ericking22.github.io/MySky/#demo-long-horizon">▶ 前往项目主页播放</a> &nbsp;·&nbsp; <a href="https://ericking22.github.io/MySky/assets/demo-long-horizon-steer.mp4">直链 1× MP4</a></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://ericking22.github.io/MySky/#demo-actions">
        <img src="https://raw.githubusercontent.com/EricKing22/MySky/gh-pages/assets/demo-atomic-actions-card.jpg" alt="Demo 07：B 站纯视觉多步自主执行与原子动作日志" width="100%">
      </a>
      <br>
      <strong>07 · 纯自主多步原子动作（1× 原速实录）</strong><br>
      <sub>纯视觉一镜到底在 B 站搜索「具身智能机器人」、精准点开首条视频播放并以 <code>stop</code> 干净收尾（<strong>7 步 · p50 313.7 ms</strong>）。</sub><br>
      <sub><a href="https://ericking22.github.io/MySky/#demo-actions">▶ 前往项目主页播放</a> &nbsp;·&nbsp; <a href="https://ericking22.github.io/MySky/assets/demo-atomic-actions.mp4">直链 1× MP4</a></sub>
    </td>
    <td width="50%" valign="top">
      <a href="https://ericking22.github.io/MySky/#demo-safety">
        <img src="https://raw.githubusercontent.com/EricKing22/MySky/gh-pages/assets/demo-safety-guard-card.jpg" alt="Demo 08：本地 SafetyGuard 高危快捷键 Y/N 确认拦截（MySky-9B-v2）" width="100%">
      </a>
      <br>
      <strong>08 · 本地 <code>SafetyGuard</code> 高危确认拦截（<code>MySky-9B-v2</code> · 1×）</strong><br>
      <sub>模型尝试 <code>cmd+w</code> 关标签时本地毫秒拦下弹出 <code>拒绝 (N) / 允许 (Y)</code> 确认卡，拒绝后标签页 100% 完好（<strong>2 步 · p50 351.2 ms</strong>）。</sub><br>
      <sub><a href="https://ericking22.github.io/MySky/#demo-safety">▶ 前往项目主页播放</a> &nbsp;·&nbsp; <a href="https://ericking22.github.io/MySky/assets/demo-safety-guard.mp4">直链 1× MP4</a></sub>
    </td>
  </tr>
</table>

## 开源模型

| 模型 | 状态 | 定位与特点 | 权重地址 |
| :--- | :---: | :--- | :---: |
| <strong><code>MySky&#8209;9B&#8209;v2</code></strong> | 已上线（推荐） | 已合并 9B 全双工完整权重（`skydive_17`），中文界面理解、零冗余思考低延迟与多步自主执行全面增强 | [Hugging&nbsp;Face](https://huggingface.co/syding9/MySky-9B-v2) |
| <strong><code>MySky&#8209;9B&#8209;v1</code></strong> | 已上线 | 基础版已合并 9B 全双工权重（`skydive_17`），适合日常桌面任务与基于自有数据的继续微调 | [Hugging&nbsp;Face](https://huggingface.co/syding9/MySky-9B-v1) |

## 为什么是 MySky

目前绝大多数开源桌面助手都在套无状态云端 API，靠轮询与外部音量阈值硬凑打断（我们调研的 Top 25 桌面仓中占 22 个）；而从头硬训又极易丢掉原本看懂界面的视觉能力。MySky 选择在 9B 强视觉底座上直接后训练原生全双工与单行原子动作。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/method-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/method-light.svg">
    <img src="docs/assets/method-light.svg" alt="MySky 三阶段 9B 基模改造流程与冗长 JSON 对比单行原子动作" width="100%">
  </picture>
</p>

| 对比维度 | 云端 API 套壳 | 从头训练全双工 | MySky（9B 基模改造） |
| :--- | :--- | :--- | :--- |
| **传输协议** | 无状态 HTTP 轮询 | 重型自研推理栈 | **本地 9B + 持久化 WebSocket** |
| **视觉能力** | 回合制云端模型 | 界面理解容易退化 | **完整保留 9B 底座 + 后训练门控** |
| **动作格式** | 冗长 JSON（约 81 tok/步） | 粗糙桌面控制 | **单行原子动作（约 350 ms/步）** |
| **中途打断** | 外部 VAD 与轮询拼接 | 中途恢复较弱 | **本机语音 + 秒级 `response.cancel`** |
| **隐私与安全** | 截屏上传公网、提示词约束 | 缺乏系统级护栏 | **0 B 公网上传 + 本地 `SafetyGuard`** |

## 系统架构

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg">
    <img src="docs/assets/architecture-light.svg" alt="MySky 单条持久化 WebSocket 本地闭环系统架构图" width="100%">
  </picture>
</p>

- **01 · 本地输入**：仅推变化帧的纯视觉抓屏（`Quartz` / `X11`）+ 默认本机 SenseVoice INT8 语音识别（`voice_channel=local`）与 5 层抗噪门控（`src/mysky/audio/pipeline.py`）。
- **02 · 本地 9B 模型**：单条持久化 WebSocket（`src/mysky/duplex/realtime_adapter.py`）直连本地 `vLLM-Omni`，保持热 KV 缓存、原生 `<|silent|>` / `<|respond|>` 门控与在途 `response.cancel` 抢占。
- **03 · 安全执行**：确定性本地 `SafetyGuard`（`src/mysky/safety.py`）在真正触发系统键鼠前完成受保护窗口屏蔽、防死循环与高危确认。

深入阅读：[架构说明](docs/ARCHITECTURE.md) · [全双工协议详解](docs/FULL_DUPLEX.md)

## 快速开始

环境要求：**Python 3.10+** 与 **Node.js 20+**（优先支持 macOS Apple Silicon，同时支持 Linux X11 与虚拟沙盒）。

### 1. 安装依赖

```bash
git clone https://github.com/EricKing22/MySky.git
cd MySky
pip install -e ".[dev]"
cp .env.example .env
```

### 2. 对接本地 `MySky-9B-v2` 全双工服务

所有地址与凭据均通过 `MYSKY_*` 环境变量注入，零硬编码：

```bash
# 终端 1：启动本地网关（默认 provider=duplex）
export MYSKY_MODEL_PROVIDER=duplex
export MYSKY_DUPLEX_WS_URL="ws://your-realtime-backend:8000/v1/realtime?duplex=1"
export MYSKY_DUPLEX_MODEL="syding9/MySky-9B-v2"
mysky gateway --host 127.0.0.1 --port 8000

# 终端 2：启动桌面客户端（先保留 MYSKY_VIRTUAL=1 在安全虚拟沙盒中试跑）
cd desktop && npm install && MYSKY_VIRTUAL=1 npm start
```

> 确认需要操控真实桌面时再去掉 `MYSKY_VIRTUAL=1`。在 macOS 上请授予「屏幕录制」「辅助功能」「麦克风」权限并运行 `mysky doctor` 校验。

<details>
<summary><strong>零外部依赖虚拟沙盒（无需模型即可试跑）</strong></summary>

```bash
# 离线演示、全双工协议自检与权限诊断
mysky demo
mysky duplex-bench --profile aura_silent --action-format skydive_17
mysky doctor

# 启动 Mock 网关与虚拟沙盒桌面端
mysky gateway --host 127.0.0.1 --port 8000 --provider mock
cd desktop && npm install && MYSKY_VIRTUAL=1 npm start
```

</details>

<details>
<summary><strong>可选：对接任意 OpenAI 兼容视觉接口</strong></summary>

```bash
export MYSKY_MODEL_PROVIDER=openai_compat
export MYSKY_MODEL_BASE_URL="https://api.your-provider.com/v1"
export MYSKY_MODEL_NAME="your-vision-model"
export MYSKY_MODEL_API_KEY=""  # 填入你的视觉接口密钥
mysky gateway --host 127.0.0.1 --port 8000 --provider openai_compat
```

</details>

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

## 开发与开源协议

```bash
make setup-hooks && make check
```

扩展开发与工程规范见 [CONTRIBUTING.md](CONTRIBUTING.md)。本项目基于 [MIT License](LICENSE) 开源。
