/* ==========================================================================
   MySky GitHub Pages · Clean Documentation & Real-Video Runtime
   Zero external dependencies · Zero simulated demo toys
   ========================================================================== */
(function () {
  'use strict';

  /* ------------------------------------------------------------------------
     1. BILINGUAL I18N DICTIONARY (EN / ZH)
     Aligned with MINT-SJTU/MySky repository
     ------------------------------------------------------------------------ */
  const I18N = {
    en: {
      pageTitle: 'MySky | Adapted 9B Local Full-Duplex Desktop AI Agent',
      'nav.demo': 'Demo',
      'nav.model': 'Model',
      'nav.arch': 'Architecture',
      'nav.controls': 'Controls',
      'nav.setup': 'Quick Start',
      'nav.github': 'GitHub',

      'hero.eyebrow': 'ADAPTED 9B VISION BACKBONE · LOCAL FULL-DUPLEX · MIT OPEN SOURCE',
      'hero.taglineLead': 'An adapted 9B local full-duplex desktop model.',
      'hero.taglineAccent': 'Not a cloud API wrapper. Not trained from scratch.',
      'hero.desc': 'Post-trained 9B vision model with native full-duplex over a persistent local WebSocket.',
      'hero.ctaDemo': 'Watch Demo',
      'hero.ctaGithub': 'GitHub',
      'hero.ctaHf': 'Hugging Face',
      'hero.ctaArxiv': 'Technical Report',
      'hero.soon': 'Coming Soon',

      'video.heroChrome': '1x Real-Device Recording · Apple Silicon macOS',
      'video.badge1x': '1x ORIGINAL SPEED',
      'video.heroCaption': 'Unedited 1x Apple Silicon macOS · 9 steps · p50 315.8 ms · on-device SenseVoice',
      'video.pendingSlot': 'Recording pending upload',

      'metrics.m1Label': 'Local Full-Duplex VLM',
      'metrics.m1Sub': 'Self-hosted via vLLM-Omni',
      'metrics.m2Label': 'Single-Step Latency',
      'metrics.m2Sub': '8 Apple Silicon rounds',
      'metrics.m3Label': 'Quality-Gated Trajectories',
      'metrics.m3Sub': '1,600+ long-horizon tasks',
      'metrics.m4Label': 'Cloud Screen Upload',
      'metrics.m4Sub': 'Frames stay on your host',
      'metrics.thesisLead': 'Adapted 9B backbone, not an API wrapper.',
      'metrics.thesisBody': '88% of top 25 open desktop repos wrap cloud APIs — MySky runs native full-duplex locally.',

      'demo.kicker': 'REAL-DEVICE DEMOS',
      'demo.title': 'Unedited 1x desktop recordings.',
      'demo.sub': 'Eight 1x Apple Silicon macOS runs with on-device SenseVoice, emerald cursor, and atomic trace — led by Act-While-Speaking.',
      'demo.filterAll': 'All (8)',
      'demo.filterAws': 'Act-While-Speaking (2)',
      'demo.filterSteer': 'Voice Steering (4)',
      'demo.filterCore': 'Autonomous & Safety (2)',
      'demo.awsPill': 'NEW · ACT-WHILE-SPEAKING',
      'demo.awsTitle': 'Clicks before you even finish speaking.',
      'demo.awsDesc': 'Streaming on-device SenseVoice partials trigger speculative clicks mid-utterance, then seamlessly promote the full goal on final transcript with 0 duplicate clicks.',
      'demo.awsM1': 'Mid-task head start',
      'demo.awsM2': 'Idle-start head start',
      'demo.awsM3': 'Duplicate clicks',
      'demo.kVoice': 'Voice',
      'demo.kLead': 'Lead',
      'demo.a1Tag': 'ACT-WHILE-SPEAKING · BARGE-IN',
      'demo.a1Stat': '1x · +3.92s early · 0 dup',
      'demo.a1Title': 'Mid-Task Barge-In: Clicks 3.92s Before Speech Ends',
      'demo.a1Desc': 'Interrupts an active GitHub Issues run and clicks #6 audio while the user is still speaking (+5.82s click vs +9.74s final transcript), then scrolls down with 0 duplicate clicks.',
      'demo.a1Voice': '"Wait, skip the top one — open the audio issue below, then scroll down to read details."',
      'demo.a1Lead': 'Clicked #6 audio 3.92s early (even loads Issue #6 before speech ends) → 0 duplicate clicks',
      'demo.a2Tag': 'ACT-WHILE-SPEAKING · IDLE',
      'demo.a2Stat': '1x · +1.91s early · 0 dup',
      'demo.a2Title': 'From Idle: Clicks 1.91s Before Speech Ends',
      'demo.a2Desc': 'Starting completely idle, MySky clicks #6 audio mid-sentence (+6.11s click vs +8.02s final transcript), promotes the full compound goal on speech end, and scrolls cleanly.',
      'demo.a2Voice': '"Open the audio issue below, and after opening it scroll down a page to view details."',
      'demo.a2Lead': 'Idle → clicked #6 audio 1.91s before speech ended → seamless scroll, 0 duplicate clicks',
      'demo.kGoal': 'Goal',
      'demo.kSteer': 'Steer',
      'demo.kTrace': 'Trace',
      'demo.kTrigger': 'Trigger',
      'demo.kGuard': 'Guard',
      'demo.c1Tag': 'GITHUB ISSUE · STEER',
      'demo.c1Stat': 'v2 · 4 steps · 370 ms',
      'demo.c1Title': 'GitHub Issue Mid-Task Voice Redirect',
      'demo.c1Desc': 'Opens repository Issues, pauses instantly on voice barge-in before clicking #18, and redirects straight to #6 audio.',
      'demo.c1Goal': 'Open MySky GitHub Issues and view the first Linux X11 issue',
      'demo.c1Steer': '"Skip the Linux one — open the audio issue below instead."',
      'demo.c2Tag': 'VOICE BARGE-IN',
      'demo.c2Stat': '1x · 9 steps · 316 ms',
      'demo.c2Title': 'Interrupt Mid-Scroll, Pivot on the Spot',
      'demo.c2Desc': 'On-device SenseVoice sends response.cancel mid-scroll, drops stale frames, and clicks straight into the top video.',
      'demo.c2Goal': 'Search "Embodied AI" on Bilibili and keep scrolling the feed',
      'demo.c2Steer': '"Hold on, stop scrolling — click and open the first video."',
      'demo.c3Tag': 'FULL TOPIC PIVOT',
      'demo.c3Stat': 'v2 · 11 steps · 431 ms',
      'demo.c3Title': 'Mid-Search Keyword & Sort Switch',
      'demo.c3Desc': 'Intercepts an active search, clears the query cleanly, switches to "Humanoid Robots", and sorts by Most Played.',
      'demo.c3Goal': 'Search "Embodied AI" on Bilibili and scroll through results',
      'demo.c3Steer': '"Switch to Humanoid Robots and sort by Most Played."',
      'demo.c4Tag': 'LONG-HORIZON · STEER',
      'demo.c4Stat': 'v2 · 11 steps · 425 ms',
      'demo.c4Title': 'Long-Horizon Prompt + Mid-Run Redirect',
      'demo.c4Desc': 'Runs 6 autonomous steps from a 100-char prompt, then catches voice steer to sort by Latest and open video #1.',
      'demo.c4Goal': 'Search → Most Played → scroll → open top video → browse comments',
      'demo.c4Steer': '"Skip comments — switch to Latest and open the first video."',
      'demo.c5Tag': 'ATOMIC ACTIONS',
      'demo.c5Stat': '1x · 7 steps · 314 ms',
      'demo.c5Title': 'Autonomous 1-Line Atomic Execution',
      'demo.c5Desc': 'Pure-vision multi-step run emitting compact skydive_17 line primitives instead of verbose JSON tool-call schemas.',
      'demo.c5Goal': 'Search "Embodied AI Robot" on Bilibili and open the first video',
      'demo.c5Trace': 'move 536,104 · click · text · press enter · click · stop',
      'demo.c6Tag': 'LOCAL SAFETYGUARD',
      'demo.c6Stat': 'v2 · 2 steps · 351 ms',
      'demo.c6Title': 'Local Y/N Gate Blocks Risky Hotkeys',
      'demo.c6Desc': 'Intercepts cmd+w locally before OS dispatch, prompts Reject (N) / Allow (Y), and keeps the browser tab 100% intact.',
      'demo.c6Trigger': 'Open GitHub Issues, then press Command+W to close the tab',
      'demo.c6Guard': 'SafetyGuard pauses → user denies (N) → 0 destructive OS events',

      'model.kicker': 'MODEL ADAPTATION & TRUE FULL-DUPLEX',
      'model.title': 'Adapting a 9B vision backbone into native full-duplex.',
      'model.sub': 'No cloud polling hacks. No from-scratch GUI degradation. Native full-duplex on a 9B backbone.',
      'model.c1Tag': '88% OF OPEN REPOS',
      'model.c1Title': 'Cloud API Wrappers',
      'model.c1Desc': 'Stateless remote APIs patched with polling loops.',
      'model.c1P1': '~2 s latency & verbose JSON',
      'model.c1P2': 'Cannot cancel mid-generation',
      'model.c1P3': 'Screenshots uploaded to cloud',
      'model.c2Tag': 'HIGH COST',
      'model.c2Title': 'Trained From Scratch',
      'model.c2Desc': 'Rebuilding backbones loses general GUI perception.',
      'model.c2P1': 'Weaker OCR & layout grounding',
      'model.c2P2': 'Too heavy for local deployment',
      'model.c2P3': 'Costly to upgrade backbones',
      'model.c3Tag': 'MYSKY-9B-V1 & V2 · OPEN WEIGHTS',
      'model.c3Title': 'Adapted 9B + True Full-Duplex',
      'model.c3Desc': 'Keep the strong 9B backbone; post-train full-duplex.',
      'model.c3P1': 'Sharp GUI perception at 9B scale',
      'model.c3P2': 'Native <|silent|> / <|respond|> gating',
      'model.c3P3': '~350 ms/step · 0 B cloud upload',
      'model.pipeTitle': 'How we adapt the 9B base model',
      'model.s1Title': 'Preserve 9B Vision',
      'model.s1Desc': 'Keep the base backbone intact for sharp OCR and dense UI grounding while staying compact for local serving.',
      'model.s1Pill': 'Intact backbone · Local 9B',
      'model.s2Title': 'Post-Train Full-Duplex',
      'model.s2Desc': '`28K+` quality-gated trajectories teach native `<|silent|>` vs `<|respond|>` over persistent KV cache.',
      'model.s2Pill': '28K+ trajectories · Persistent KV',
      'model.s3Title': 'Align Atomic Output',
      'model.s3Desc': 'Compact 1-line `skydive_17` actions replace bulky JSON, cutting latency to `~350 ms/step`.',
      'model.s3Pill': '1-line actions · ~350 ms / step',
      'model.fcJsonTitle': 'Typical Tool-Call JSON (1 Click)',
      'model.fcJsonBadge': '81 tokens',
      'model.fcDslTitle': 'MySky Atomic Output (6 Steps)',
      'model.fcDslBadge': '1 line / step',
      'model.fcDslFoot': 'Validated locally before OS dispatch.',

      'arch.kicker': 'SYSTEM ARCHITECTURE',
      'arch.title': 'One local loop. Instant action.',
      'arch.sub': 'Screen, voice, and 9B model run locally over one persistent WebSocket.',
      'arch.stat1': '100% Local · 0 B Upload',
      'arch.stat2': '1 Persistent WebSocket',
      'arch.stat3': '~350 ms / Step',
      'arch.col1': '01 · INPUT',
      'arch.col1Tag': 'Local',
      'arch.col2': '02 · 9B MODEL',
      'arch.col2Tag': 'WebSocket',
      'arch.col3': '03 · ACTION',
      'arch.col3Tag': 'Guarded',
      'arch.n1Title': 'Live Screen',
      'arch.n1Desc': 'Changed frames only.',
      'arch.n2Title': 'Local Voice',
      'arch.n2Desc': 'Speak anytime to stop or steer.',
      'arch.n3Title': 'Native Full-Duplex',
      'arch.n3Desc': 'Decides `<|silent|>` or `<|respond|>`.',
      'arch.n4Title': '1-Line Actions',
      'arch.n4Desc': 'Direct click, type & scroll.',
      'arch.n5Title': 'SafetyGuard',
      'arch.n5Desc': 'Auto-pauses sensitive apps.',
      'arch.n6Title': 'Desktop Control',
      'arch.n6Desc': 'Native input, 0 B upload.',
      'arch.conn1Top': 'Screen',
      'arch.conn1Bot': 'Voice / Stop',
      'arch.conn2Top': '1-Line Action',
      'arch.conn2Bot': 'Pause / Sync',
      'arch.loopCaption': 'Continuous local loop over one WebSocket. Speak anytime to interrupt.',
      'arch.inspLabel': 'SOURCE',

      'compare.title': 'Architectural comparison',
      'compare.sub': 'Five key differences at a glance.',
      'compare.thDim': 'Dimension',
      'compare.thCloud': 'Cloud API Wrappers',
      'compare.thScratch': 'From-Scratch Models',
      'compare.thMysky': 'MySky (Adapted 9B)',
      'compare.r1Dim': 'Streaming',
      'compare.r1Cloud': 'Stateless HTTP polling',
      'compare.r1Scratch': 'Heavy custom stack',
      'compare.r1Mysky': 'Local 9B + persistent WebSocket',
      'compare.r2Dim': 'Vision Backbone',
      'compare.r2Cloud': 'Turn-locked cloud VLM',
      'compare.r2Scratch': 'GUI grounding degrades',
      'compare.r2Mysky': 'Intact 9B backbone + post-trained gating',
      'compare.r3Dim': 'Action Format',
      'compare.r3Cloud': 'Verbose JSON tool calls',
      'compare.r3Scratch': 'Coarse desktop control',
      'compare.r3Mysky': '1-line atomic actions (~350 ms/step)',
      'compare.r4Dim': 'Interruption',
      'compare.r4Cloud': 'External VAD & polling hacks',
      'compare.r4Scratch': 'Weak recovery mid-task',
      'compare.r4Mysky': 'Local voice + instant response.cancel',
      'compare.r5Dim': 'Privacy & Safety',
      'compare.r5Cloud': 'Cloud uploads, prompt-only safety',
      'compare.r5Scratch': 'No OS-level guardrails',
      'compare.r5Mysky': '0 B upload + local SafetyGuard',

      'controls.kicker': 'CONTROLS & SAFETY',
      'controls.title': 'Interrupt at any millisecond.',
      'controls.sub': 'All shortcuts, voice stops, and privacy checks run locally before OS dispatch.',
      'controls.colTrigger': 'Trigger',
      'controls.colBehavior': 'Local Behavior',
      'controls.r1Desc': 'Global emergency stop. Immediately halts active runs.',
      'controls.r2Desc': 'Mute or unmute microphone listening.',
      'controls.r3Desc': 'Stop active run, or collapse panel when idle.',
      'controls.r4Desc': 'Confirm or deny destructive actions locally.',
      'controls.r5Key': '"stop" / 「停一下」',
      'controls.r5Desc': 'Spoken stop or correction takes effect immediately.',
      'controls.r6Key': 'Protected Windows',
      'controls.r6Desc': 'Auto-pauses on password and system settings apps.',
      'controls.r7Alt': 'Default off',
      'controls.r7Desc': 'Mouse takeover defaults to 0 to avoid accidental pauses.',

      'setup.kicker': 'QUICK START · MIT OPEN SOURCE',
      'setup.title': 'Run locally in minutes.',
      'setup.sub': 'Try the zero-dependency sandbox first, then connect your local 9B server.',
      'setup.req1': 'Python 3.10+ & Node.js 20+ (macOS / Linux)',
      'setup.req2': 'Safe virtual sandbox enabled by default (`MYSKY_VIRTUAL=1`)',
      'setup.req3': 'Grant Screen Recording, Accessibility, and Mic permissions on macOS',
      'setup.sourceLink': 'Browse source code on GitHub',
      'setup.tabSandbox': 'Sandbox Demo',
      'setup.tabDuplex': 'Local 9B Duplex',
      'setup.tabOpenai': 'OpenAI-Compat VLM',
      'setup.copy': 'Copy',
      'setup.copied': 'Copied',
      'setup.hintSandbox': 'Zero external API keys required. Runs end-to-end on a deterministic virtual desktop.',
      'setup.hintDuplex': 'Default provider=duplex connects to your local vLLM-Omni Realtime WebSocket server.',
      'setup.hintOpenai': 'Works with any OpenAI-compatible vision API endpoint strictly via MYSKY_* env vars.',

      'footer.license': 'MIT License · Open-Source Local Full-Duplex Desktop Agent',
      'footer.top': 'Top ↑'
    },

    zh: {
      pageTitle: 'MySky | 基于 9B 视觉基模改造的本地真全双工开源桌面 AI',
      'nav.demo': '演示',
      'nav.model': '模型改造',
      'nav.arch': '系统架构',
      'nav.controls': '快捷键与安全',
      'nav.setup': '快速上手',
      'nav.github': 'GitHub',

      'hero.eyebrow': '9B 视觉基模改造 · 本地真全双工 · MIT 开源',
      'hero.taglineLead': '把开源 9B 视觉基模改造成本地真全双工',
      'hero.taglineAccent': '不套云端 API，也不从头硬训。',
      'hero.desc': '基于 9B 视觉基模后训练，通过本地持久化 WebSocket 实现原生全双工。',
      'hero.ctaDemo': '查看真机演示',
      'hero.ctaGithub': 'GitHub 源码',
      'hero.ctaHf': 'Hugging Face',
      'hero.ctaArxiv': '技术报告',
      'hero.soon': 'Coming Soon',

      'video.heroChrome': '1x 真机原速实录 · Apple Silicon macOS',
      'video.badge1x': '1x 原速实录',
      'video.heroCaption': 'Apple Silicon macOS 1x 原速实录 · 9 步 · p50 315.8 ms · 本机 SenseVoice 语音',
      'video.pendingSlot': '真机录屏待上传',

      'metrics.m1Label': '本地全双工视觉模型',
      'metrics.m1Sub': '支持 vLLM-Omni 本地运行',
      'metrics.m2Label': '单步实测延迟',
      'metrics.m2Sub': '真机 8 轮实测',
      'metrics.m3Label': '质检交互轨迹',
      'metrics.m3Sub': '含 1,600+ 长程任务',
      'metrics.m4Label': '画面公网上传',
      'metrics.m4Sub': '截图始终不出本机',
      'metrics.thesisLead': '原生改造 9B 基模，告别 API 套壳。',
      'metrics.thesisBody': 'Top 25 开源桌面项目中 88% 仍依赖云端 API，MySky 本地直出真全双工。',

      'demo.kicker': '真机实录演示',
      'demo.title': '1x 原速真机演示矩阵。',
      'demo.sub': '8 段 Apple Silicon macOS 1x 原速实录：同屏呈现本机 SenseVoice 实时字幕、翡翠绿光标与原生原子动作日志，重磅上线「边说边动」。',
      'demo.filterAll': '全部实录 (8)',
      'demo.filterAws': '边说边动 (2)',
      'demo.filterSteer': '打断换指令 (4)',
      'demo.filterCore': '自主执行与安全 (2)',
      'demo.awsPill': '重磅上线 · 边说边动',
      'demo.awsTitle': '话还没说完，MySky 已经先点击执行了。',
      'demo.awsDesc': '依托本机 SenseVoice 实时流式字幕，在语句尚未讲完前抢先执行首个确定动作；话音落定后零重复点击，无缝承接后续滚页等复合指令。',
      'demo.awsM1': '中途打断提前量',
      'demo.awsM2': '空闲起手提前量',
      'demo.awsM3': '话毕重复点击',
      'demo.kVoice': '实时语音',
      'demo.kLead': '提前执行',
      'demo.a1Tag': '边说边动 · 中途打断',
      'demo.a1Stat': '1x · 提前 3.92s · 0 重复',
      'demo.a1Title': '任务中途打断：话还没说完，已提前 3.92s 抢先点击 #6',
      'demo.a1Desc': '运行中途语音打断，在话音结束前 3.92 秒抢先点开 #6 audio（+5.82s 点击 vs +9.74s 话毕，甚至话未说完页面已加载），话毕零重复点击并无缝滚页。',
      'demo.a1Voice': '「先停一下，别看最上面那条，帮我点开下面关于 audio 的那条，然后打开之后，帮我往下翻一页，看看详细内容。」',
      'demo.a1Lead': '比话音落定早 3.92s 抢先点击 #6 audio → 0 重复点击，无缝衔接向下翻页',
      'demo.a2Tag': '边说边动 · 空闲起手',
      'demo.a2Stat': '1x · 提前 1.91s · 0 重复',
      'demo.a2Title': '空闲态直接开口：话还没说完，已提前 1.91s 抢先点击 #6',
      'demo.a2Desc': '从完全空闲桌面直接开口下达复合指令，在话音结束前 1.91 秒抢先点击 #6 audio（+6.11s 点击 vs +8.02s 话毕），话毕平滑升格全目标并继续翻页。',
      'demo.a2Voice': '「帮我点开下面关于 audio 的那条，然后打开之后，帮我往下翻一页，看看详细内容。」',
      'demo.a2Lead': '空闲态提前 1.91s 抢先点击 #6 audio → 0 重复点击，自动承接全目标滚页',
      'demo.kGoal': '初始指令',
      'demo.kSteer': '语音打断',
      'demo.kTrace': '原子动作',
      'demo.kTrigger': '触发场景',
      'demo.kGuard': '护栏结果',
      'demo.c1Tag': 'GITHUB ISSUE · 改向',
      'demo.c1Stat': 'v2 · 4 步 · 370 ms',
      'demo.c1Title': 'GitHub Issue 中途语音换目标',
      'demo.c1Desc': '进入仓库 Issues 列表后语音瞬间打断，跳过 #18 直接精准点开 #6 audio 问题详情页并干净收尾。',
      'demo.c1Goal': '打开 MySky GitHub Issues，点开第一条 Linux X11 Issue',
      'demo.c1Steer': '「先停一下，别看那条 linux，帮我点开下面关于 audio 的那条。」',
      'demo.c2Tag': '滚页实时打断',
      'demo.c2Stat': '1x · 9 步 · 316 ms',
      'demo.c2Title': 'B 站滚页中途开口，瞬间刹停改点',
      'demo.c2Desc': '本机 SenseVoice 开口即发 response.cancel 急刹，丢弃过时点击并直接打开首条目标视频播放。',
      'demo.c2Goal': '在 B 站搜索「具身智能」并持续向下滚动浏览结果',
      'demo.c2Steer': '「停一下，别往下滚了，点击打开第一个视频。」',
      'demo.c3Tag': '检索彻底换词换排序',
      'demo.c3Stat': 'v2 · 11 步 · 431 ms',
      'demo.c3Title': '搜索中途清空旧词，改搜新主题并重排',
      'demo.c3Desc': '浏览中途语音彻底换轨：回到搜索框清空旧词，改搜「人形机器人」并一键切换「最多播放」排序。',
      'demo.c3Goal': '在 B 站搜索「具身智能」并向下滚动浏览列表',
      'demo.c3Steer': '「先停一下，别看具身智能了，改成搜索人形机器人并切到最多播放。」',
      'demo.c4Tag': '超长程 · 中途改向',
      'demo.c4Stat': 'v2 · 11 步 · 425 ms',
      'demo.c4Title': '100 字超长程任务第 6 步丝滑打断改轨',
      'demo.c4Desc': '按 100 字多阶段长提示词自主连跑 6 步后，中途语音接管成功改切「最新发布」并点开最新首条视频。',
      'demo.c4Goal': '搜具身智能 → 最多播放 → 滚页 → 打开最高播视频 → 翻看评论区',
      'demo.c4Steer': '「先停一下，不用看评论区了，直接切到最新发布排序并打开第一条。」',
      'demo.c5Tag': '自主多步原子动作',
      'demo.c5Stat': '1x · 7 步 · 314 ms',
      'demo.c5Title': '纯视觉一镜到底，直出单行原子指令',
      'demo.c5Desc': '无需冗余 JSON 工具封装，纯视觉连续输出紧凑 skydive_17 单行动作完成搜索并点播首条视频。',
      'demo.c5Goal': '在 B 站搜索「具身智能机器人」并点击打开第一个视频',
      'demo.c5Trace': 'move 536,104 · click · text · press enter · click · stop',
      'demo.c6Tag': '本地安全护栏',
      'demo.c6Stat': 'v2 · 2 步 · 351 ms',
      'demo.c6Title': '高危快捷键本地拦截与 Y/N 二次确认',
      'demo.c6Desc': '模型尝试 cmd+w 关标签时本地 SafetyGuard 毫秒弹出红点确认卡，点击拒绝 (N) 后页面 100% 完好。',
      'demo.c6Trigger': '进入 GitHub Issues 列表后尝试按下 Command+W 关闭标签页',
      'demo.c6Guard': '本地拦截弹确认卡 → 点击拒绝 (N) → 零破坏副作用，标签页完好',

      'model.kicker': '模型改造与真全双工',
      'model.title': '为什么改造 9B 基模，而不是套 API 或从头训？',
      'model.sub': '不套云端轮询，也不从头硬训丢看屏能力，直接把 9B 视觉基模改造成本地真全双工。',
      'model.c1Tag': '88% 开源项目',
      'model.c1Title': '云端 API 套壳',
      'model.c1Desc': '无状态云端接口拼轮询与外挂截断。',
      'model.c1P1': '延迟高，冗长 JSON 生成慢',
      'model.c1P2': '喊停停不住，易原地乱点',
      'model.c1P3': '桌面截图持续上传公网',
      'model.c2Tag': '成本高 · 易掉点',
      'model.c2Title': '从头硬训模型',
      'model.c2Desc': '抛开成熟视觉底座，易把看屏能力训丢。',
      'model.c2P1': '复杂界面与小字定位退化',
      'model.c2P2': '体量笨重，难以本地部署',
      'model.c2P3': '底座迭代成本高',
      'model.c3Tag': 'MySky-9B v1 & v2 · 已开源',
      'model.c3Title': '9B 基模改造 + 真全双工',
      'model.c3Desc': '保留强视觉底座，专项后训练原生全双工。',
      'model.c3P1': '保留强看屏能力，9B 本地可跑',
      'model.c3P2': '原生 <|silent|> / <|respond|> 门控',
      'model.c3P3': '单步 ~350 ms · 画面零上传',
      'model.pipeTitle': '9B 视觉基模三步改造',
      'model.s1Title': '保留 9B 视觉底座',
      'model.s1Desc': '不改原有视觉主干，保留复杂界面与文字定位能力，9B 体量直接本地运行。',
      'model.s1Pill': '底座完整 · 本地 9B',
      'model.s2Title': '后训练原生全双工',
      'model.s2Desc': '`28K+` 质检轨迹后训练，自主决定 `<|silent|>` 观望或 `<|respond|>` 动手。',
      'model.s2Pill': '28K+ 轨迹 · 持久 KV',
      'model.s3Title': '对齐单行原子动作',
      'model.s3Desc': '单行 `skydive_17` 指令替代冗长 JSON，真机连续单步压至 `~350 ms`。',
      'model.s3Pill': '单行直出 · ~350 ms',
      'model.fcJsonTitle': '套壳方案：单次点击 JSON',
      'model.fcJsonBadge': '81 tokens',
      'model.fcDslTitle': 'MySky 改造后：6 步完整任务',
      'model.fcDslBadge': '每步 1 行',
      'model.fcDslFoot': '本地校验放行后直接执行。',

      'arch.kicker': '系统架构',
      'arch.title': '一条本地闭环，实时出手。',
      'arch.sub': '看屏、听音与 9B 模型全程运行在本机，由一条长连接实时打通。',
      'arch.stat1': '100% 本地 · 画面零上传',
      'arch.stat2': '1 条持久化 WebSocket',
      'arch.stat3': '单步 ~350 ms',
      'arch.col1': '01 · 看屏听音',
      'arch.col1Tag': '本机',
      'arch.col2': '02 · 9B 模型',
      'arch.col2Tag': '长连接',
      'arch.col3': '03 · 安全执行',
      'arch.col3Tag': '本机',
      'arch.n1Title': '实时看屏',
      'arch.n1Desc': '只传变化画面。',
      'arch.n2Title': '本机听音',
      'arch.n2Desc': '随时开口喊停改向。',
      'arch.n3Title': '原生全双工',
      'arch.n3Desc': '自主决定 `<|silent|>` 或 `<|respond|>`。',
      'arch.n4Title': '单行原子动作',
      'arch.n4Desc': '直出点击、打字、滚页。',
      'arch.n5Title': '本地安全护栏',
      'arch.n5Desc': '敏感窗口自动停手。',
      'arch.n6Title': '桌面执行',
      'arch.n6Desc': '原生键鼠，零云端上传。',
      'arch.conn1Top': '画面',
      'arch.conn1Bot': '语音 / 急刹',
      'arch.conn2Top': '单行动作',
      'arch.conn2Bot': '拦截 / 同步',
      'arch.loopCaption': '单条本地长连接实时闭环，随时开口打断改向。',
      'arch.inspLabel': '对应源码',

      'compare.title': '核心架构对比',
      'compare.sub': '五个维度一眼看清区别。',
      'compare.thDim': '维度',
      'compare.thCloud': '云端 API 套壳',
      'compare.thScratch': '从头训模型',
      'compare.thMysky': 'MySky（9B 改造）',
      'compare.r1Dim': '流式传输',
      'compare.r1Cloud': '无状态 HTTP 轮询',
      'compare.r1Scratch': '定制体量重，难本地跑',
      'compare.r1Mysky': '本地 9B + 持久化 WebSocket',
      'compare.r2Dim': '视觉底座',
      'compare.r2Cloud': '回合锁死，无法真打断',
      'compare.r2Scratch': '复杂界面理解易退化',
      'compare.r2Mysky': '完整保留 9B 底座 + 后训练门控',
      'compare.r3Dim': '动作输出',
      'compare.r3Cloud': '冗长 JSON，解码慢',
      'compare.r3Scratch': '桌面控制粒度粗',
      'compare.r3Mysky': '单行原子指令（单步 ~350 ms）',
      'compare.r4Dim': '实时打断',
      'compare.r4Cloud': '外挂 VAD 与轮询硬凑',
      'compare.r4Scratch': '执行中途恢复弱',
      'compare.r4Mysky': '本机语音 + 毫秒级 response.cancel',
      'compare.r5Dim': '隐私安全',
      'compare.r5Cloud': '截图上传公网，靠提示词约束',
      'compare.r5Scratch': '缺少系统级护栏',
      'compare.r5Mysky': '0 B 公网上传 + 本地 SafetyGuard',

      'controls.kicker': '快捷键与安全',
      'controls.title': '任意毫秒，控制权在你手里。',
      'controls.sub': '所有快捷键、口头急停与隐私拦截都在本机生效。',
      'controls.colTrigger': '触发方式',
      'controls.colBehavior': '本地行为',
      'controls.r1Desc': '全局急停，立刻终止当前任务。',
      'controls.r2Desc': '一键静音或恢复麦克风监听。',
      'controls.r3Desc': '运行中立刻停手，空闲时收起面板。',
      'controls.r4Desc': '删除与高危操作本地二次确认。',
      'controls.r5Key': '「停一下」 / "stop"',
      'controls.r5Desc': '口头喊停或改向立即生效。',
      'controls.r6Key': '受保护窗口',
      'controls.r6Desc': '密码与系统设置窗口自动停手。',
      'controls.r7Alt': '默认关闭',
      'controls.r7Desc': '默认关闭鼠标微动停手，防止误触打断。',

      'setup.kicker': '快速上手 · MIT 开源',
      'setup.title': '几分钟本地跑起来。',
      'setup.sub': '先在零依赖虚拟沙盒里试跑，再接入本地 9B 服务。',
      'setup.req1': 'Python 3.10+ 与 Node.js 20+（macOS / Linux）',
      'setup.req2': '默认开启 `MYSKY_VIRTUAL=1` 安全虚拟沙盒',
      'setup.req3': 'macOS 真机运行需授权录屏、辅助功能与麦克风',
      'setup.sourceLink': '前往 GitHub 查看完整源码',
      'setup.tabSandbox': '沙盒体验',
      'setup.tabDuplex': '本地 9B 全双工',
      'setup.tabOpenai': 'OpenAI 兼容接口',
      'setup.copy': '复制命令',
      'setup.copied': '已复制',
      'setup.hintSandbox': '无需任何外部 API 密钥，在确定性虚拟桌面上跑通完整端到端流程。',
      'setup.hintDuplex': '默认 provider=duplex，直连你本地部署的 vLLM-Omni Realtime WebSocket 服务。',
      'setup.hintOpenai': '也支持对接任意兼容 OpenAI 接口的视觉模型，所有配置均通过 MYSKY_* 环境变量注入。',

      'footer.license': 'MIT 开源协议 · 可本地部署的 9B 全双工桌面操作 AI',
      'footer.top': '回到顶部 ↑'
    }
  };

  /* ------------------------------------------------------------------------
     2. REPOSITORY MODULE INSPECTOR DATA (100% Grounded in Real Repo)
     ------------------------------------------------------------------------ */
  const ARCH_NODES = {
    screen: {
      path: 'src/mysky/client/controller.py',
      en: 'Pure-vision capture; streams changed frames only.',
      zh: '纯视觉抓屏，仅推送变化画面。'
    },
    voice: {
      path: 'src/mysky/audio/pipeline.py',
      en: 'On-device SenseVoice + 5-layer noise gate.',
      zh: '本机离线 SenseVoice + 5 层抗噪门控。'
    },
    core9b: {
      path: 'src/mysky/duplex/realtime_adapter.py',
      en: 'Persistent WebSocket to local vLLM-Omni with warm KV cache.',
      zh: '持久化 WebSocket 直连本地 vLLM-Omni，复用前缀缓存。'
    },
    dsl: {
      path: 'src/mysky/skydive_dsl.py',
      en: 'Strict 1-line atomic action parser (~350 ms/step).',
      zh: '单行原子动作严格解析（单步 ~350 ms）。'
    },
    safety: {
      path: 'src/mysky/safety.py',
      en: 'Protected apps, Y/N risk gate, loop guard, global stop.',
      zh: '敏感窗口停手、Y/N 确认、防循环与全局急停。'
    },
    runtime: {
      path: 'src/mysky/runtime/desktop.py',
      en: 'Native macOS Quartz / Linux X11 + virtual sandbox.',
      zh: '原生 macOS Quartz / Linux X11 与虚拟桌面沙盒。'
    }
  };

  /* ------------------------------------------------------------------------
     3. QUICK START CODE SNIPPETS (Exact README.md & docs/FULL_DUPLEX.md)
     ------------------------------------------------------------------------ */
  const QS_SNIPPETS = {
    sandbox: {
      en: [
        { type: 'comment', text: '# 1. Clone and install (Python 3.10+ & Node.js 20+)' },
        { type: 'cmd', text: 'git clone https://github.com/MINT-SJTU/MySky.git' },
        { type: 'cmd', text: 'cd MySky && pip install -e ".[dev]" && cp .env.example .env' },
        { type: 'blank', text: '' },
        { type: 'comment', text: '# 2. Zero-dependency virtual desktop demo & duplex bench' },
        { type: 'cmd', text: 'mysky demo' },
        { type: 'cmd', text: 'mysky duplex-bench --profile aura_silent --action-format skydive_17' },
        { type: 'blank', text: '' },
        { type: 'comment', text: '# 3. Launch gateway + Electron client in safe virtual sandbox' },
        { type: 'cmd', text: 'mysky gateway --host 127.0.0.1 --port 8000 --provider mock' },
        { type: 'cmd', text: 'cd desktop && npm install && MYSKY_VIRTUAL=1 npm start' }
      ],
      zh: [
        { type: 'comment', text: '# 1. 拉取仓库并安装依赖（需 Python 3.10+ 与 Node.js 20+）' },
        { type: 'cmd', text: 'git clone https://github.com/MINT-SJTU/MySky.git' },
        { type: 'cmd', text: 'cd MySky && pip install -e ".[dev]" && cp .env.example .env' },
        { type: 'blank', text: '' },
        { type: 'comment', text: '# 2. 运行离线虚拟桌面演示与全双工基准自检（不碰真机鼠标）' },
        { type: 'cmd', text: 'mysky demo' },
        { type: 'cmd', text: 'mysky duplex-bench --profile aura_silent --action-format skydive_17' },
        { type: 'blank', text: '' },
        { type: 'comment', text: '# 3. 启动本地网关与虚拟沙盒桌面客户端' },
        { type: 'cmd', text: 'mysky gateway --host 127.0.0.1 --port 8000 --provider mock' },
        { type: 'cmd', text: 'cd desktop && npm install && MYSKY_VIRTUAL=1 npm start' }
      ],
      hintKey: 'setup.hintSandbox'
    },
    duplex: {
      en: [
        { type: 'comment', text: '# Connect gateway to your local / self-hosted 9B vLLM-Omni server' },
        { type: 'env', text: 'export MYSKY_MODEL_PROVIDER=duplex' },
        { type: 'env', text: 'export MYSKY_DUPLEX_WS_URL="ws://your-realtime-backend:8000/v1/realtime?duplex=1"' },
        { type: 'env', text: 'export MYSKY_DUPLEX_MODEL="syding9/MySky-9B-v2"' },
        { type: 'blank', text: '' },
        { type: 'comment', text: '# Start MySky gateway (defaults to provider=duplex)' },
        { type: 'cmd', text: 'mysky gateway --host 127.0.0.1 --port 8000' },
        { type: 'blank', text: '' },
        { type: 'comment', text: '# Check OS permissions, then launch desktop client' },
        { type: 'cmd', text: 'mysky doctor' },
        { type: 'cmd', text: 'cd desktop && MYSKY_VIRTUAL=1 npm start' }
      ],
      zh: [
        { type: 'comment', text: '# 对接本地或自建的 9B vLLM-Omni 实时全双工服务（默认 provider=duplex）' },
        { type: 'env', text: 'export MYSKY_MODEL_PROVIDER=duplex' },
        { type: 'env', text: 'export MYSKY_DUPLEX_WS_URL="ws://your-realtime-backend:8000/v1/realtime?duplex=1"' },
        { type: 'env', text: 'export MYSKY_DUPLEX_MODEL="syding9/MySky-9B-v2"' },
        { type: 'blank', text: '' },
        { type: 'comment', text: '# 启动 MySky 本地网关' },
        { type: 'cmd', text: 'mysky gateway --host 127.0.0.1 --port 8000' },
        { type: 'blank', text: '' },
        { type: 'comment', text: '# 检查系统权限，并启动桌面客户端（确认操作真机时再去掉 MYSKY_VIRTUAL=1）' },
        { type: 'cmd', text: 'mysky doctor' },
        { type: 'cmd', text: 'cd desktop && MYSKY_VIRTUAL=1 npm start' }
      ],
      hintKey: 'setup.hintDuplex'
    },
    openai: {
      en: [
        { type: 'comment', text: '# Connect any OpenAI-compatible vision model via MYSKY_* env vars' },
        { type: 'env', text: 'export MYSKY_MODEL_PROVIDER=openai_compat' },
        { type: 'env', text: 'export MYSKY_MODEL_BASE_URL="https://api.your-provider.com/v1"' },
        { type: 'env', text: 'export MYSKY_MODEL_NAME="your-vision-model"' },
        { type: 'env', text: 'export MYSKY_MODEL_API_KEY=""  # set your provider API key' },
        { type: 'blank', text: '' },
        { type: 'comment', text: '# Launch gateway with openai_compat backend' },
        { type: 'cmd', text: 'mysky gateway --host 127.0.0.1 --port 8000 --provider openai_compat' }
      ],
      zh: [
        { type: 'comment', text: '# 对接任意兼容 OpenAI 接口的视觉模型（全环境变量注入，零硬编码）' },
        { type: 'env', text: 'export MYSKY_MODEL_PROVIDER=openai_compat' },
        { type: 'env', text: 'export MYSKY_MODEL_BASE_URL="https://api.your-provider.com/v1"' },
        { type: 'env', text: 'export MYSKY_MODEL_NAME="your-vision-model"' },
        { type: 'env', text: 'export MYSKY_MODEL_API_KEY=""  # 填入你的视觉接口密钥' },
        { type: 'blank', text: '' },
        { type: 'comment', text: '# 以 openai_compat 模式启动网关' },
        { type: 'cmd', text: 'mysky gateway --host 127.0.0.1 --port 8000 --provider openai_compat' }
      ],
      hintKey: 'setup.hintOpenai'
    }
  };

  /* ------------------------------------------------------------------------
     4. STATE & I18N ENGINE
     ------------------------------------------------------------------------ */
  const prefersReducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let currentLang = detectInitialLang();
  let activeArchNode = 'screen';
  let activeQsMode = 'sandbox';

  function detectInitialLang() {
    try {
      const params = new URLSearchParams(window.location.search);
      const q = params.get('lang');
      if (q === 'zh' || q === 'en') return q;
      const saved = window.localStorage.getItem('mysky_lang');
      if (saved === 'zh' || saved === 'en') return saved;
    } catch (_) {
      // Ignore storage restrictions
    }
    return 'en';
  }

  function t(key) {
    const dict = I18N[currentLang] || I18N.en;
    return dict[key] !== undefined ? dict[key] : (I18N.en[key] || '');
  }

  function renderInlineCode(el, rawText) {
    if (!el) return;
    if (rawText.indexOf('`') === -1) {
      el.textContent = rawText;
      return;
    }
    el.textContent = '';
    const parts = rawText.split('`');
    parts.forEach(function (part, idx) {
      if (idx % 2 === 1) {
        const code = document.createElement('code');
        code.textContent = part;
        el.appendChild(code);
      } else if (part) {
        el.appendChild(document.createTextNode(part));
      }
    });
  }

  function applyLanguage(lang) {
    currentLang = lang === 'zh' ? 'zh' : 'en';
    document.documentElement.lang = currentLang === 'zh' ? 'zh-CN' : 'en';
    document.title = t('pageTitle');
    try {
      window.localStorage.setItem('mysky_lang', currentLang);
    } catch (_) {
      // Ignore storage restrictions
    }

    document.querySelectorAll('[data-lang-pill]').forEach(function (pill) {
      pill.classList.toggle('active', pill.getAttribute('data-lang-pill') === currentLang);
    });

    document.querySelectorAll('[data-i18n]').forEach(function (el) {
      const key = el.getAttribute('data-i18n');
      const val = t(key);
      if (val) renderInlineCode(el, val);
    });

    updateArchInspector(activeArchNode);
    renderQuickStart(activeQsMode);
  }

  /* ------------------------------------------------------------------------
     5. SUBTLE HERO DUPLEX FLOW CANVAS (Pure Ambient Visual)
     ------------------------------------------------------------------------ */
  function initHeroCanvas() {
    const canvas = document.getElementById('duplex-canvas');
    if (!canvas || !canvas.getContext) return;
    const ctx = canvas.getContext('2d');
    let width = 0;
    let height = 0;
    let dpr = 1;
    let rafId = null;

    const strands = [
      { yRatio: 0.24, amp: 20, freq: 0.0024, speed: 0.0005, color: 'rgba(6, 182, 212, 0.20)', dot: '#06b6d4', dir: 1 },
      { yRatio: 0.34, amp: 15, freq: 0.0030, speed: 0.00065, color: 'rgba(16, 185, 129, 0.22)', dot: '#10b981', dir: -1 },
      { yRatio: 0.45, amp: 24, freq: 0.0021, speed: 0.00045, color: 'rgba(14, 116, 144, 0.16)', dot: '#0e7490', dir: 1 },
      { yRatio: 0.56, amp: 16, freq: 0.0028, speed: 0.0006, color: 'rgba(5, 150, 105, 0.18)', dot: '#059669', dir: -1 }
    ];

    function resize() {
      const rect = canvas.parentElement.getBoundingClientRect();
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = Math.max(320, Math.floor(rect.width));
      height = Math.max(320, Math.floor(rect.height));
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    function drawFrame(now) {
      ctx.clearRect(0, 0, width, height);
      strands.forEach(function (s, idx) {
        const baseY = height * s.yRatio;
        const phase = now * s.speed * s.dir + idx * 1.4;
        ctx.beginPath();
        for (let x = 0; x <= width; x += 18) {
          const y = baseY + Math.sin(x * s.freq + phase) * s.amp + Math.cos(x * s.freq * 0.45 - phase * 0.6) * (s.amp * 0.35);
          if (x === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = s.color;
        ctx.lineWidth = 1.25;
        ctx.stroke();

        const pNorm = ((now * 0.00008 * (idx % 2 === 0 ? 1 : 0.85) + idx * 0.27) % 1);
        const px = s.dir > 0 ? pNorm * width : (1 - pNorm) * width;
        const py = baseY + Math.sin(px * s.freq + phase) * s.amp + Math.cos(px * s.freq * 0.45 - phase * 0.6) * (s.amp * 0.35);
        ctx.beginPath();
        ctx.arc(px, py, 2.4, 0, Math.PI * 2);
        ctx.fillStyle = s.dot;
        ctx.globalAlpha = 0.55;
        ctx.fill();
        ctx.globalAlpha = 1;
      });
    }

    function loop(now) {
      drawFrame(now);
      if (!prefersReducedMotion) {
        rafId = window.requestAnimationFrame(loop);
      }
    }

    resize();
    if (prefersReducedMotion) {
      drawFrame(1800);
    } else {
      rafId = window.requestAnimationFrame(loop);
    }
    window.addEventListener('resize', function () {
      resize();
      if (prefersReducedMotion) drawFrame(1800);
    });
    document.addEventListener('visibilitychange', function () {
      if (document.hidden && rafId) {
        window.cancelAnimationFrame(rafId);
        rafId = null;
      } else if (!document.hidden && !prefersReducedMotion && !rafId) {
        rafId = window.requestAnimationFrame(loop);
      }
    });
  }

  /* ------------------------------------------------------------------------
     6. REAL VIDEO SLOT AUTO-MOUNT (Activates native <video> when MP4 exists)
     ------------------------------------------------------------------------ */
  function initVideoSlots() {
    if (window.location.protocol !== 'http:' && window.location.protocol !== 'https:') {
      return;
    }
    document.querySelectorAll('[data-video-src]').forEach(function (stage) {
      const src = stage.getAttribute('data-video-src');
      if (!src) return;
      fetch(src, { method: 'HEAD' }).then(function (resp) {
        if (!resp.ok) return;
        const ct = (resp.headers.get('content-type') || '').toLowerCase();
        if (ct && !ct.includes('video') && !ct.includes('octet-stream')) return;
        const video = document.createElement('video');
        video.src = src;
        video.controls = true;
        video.playsInline = true;
        video.preload = 'metadata';
        stage.innerHTML = '';
        stage.appendChild(video);
      }).catch(function () {
        // Keep clean editorial poster slate when recording is not yet uploaded
      });
    });
  }

  /* ------------------------------------------------------------------------
     7. DEMO GALLERY FILTERS, SINGLE-PLAYBACK MUTEX & HASH HIGHLIGHT
     ------------------------------------------------------------------------ */
  function initDemoTabs() {
    const filterBtns = document.querySelectorAll('[data-demo-filter]');
    const cards = document.querySelectorAll('.demo-card');
    const allVideos = document.querySelectorAll('video.real-demo-video');

    allVideos.forEach(function (vid) {
      vid.addEventListener('play', function () {
        allVideos.forEach(function (other) {
          if (other !== vid && !other.paused) {
            other.pause();
          }
        });
      });
    });

    function applyFilter(cat) {
      filterBtns.forEach(function (btn) {
        const on = btn.getAttribute('data-demo-filter') === cat;
        btn.classList.toggle('active', on);
        btn.setAttribute('aria-selected', on ? 'true' : 'false');
      });
      cards.forEach(function (card) {
        const match = cat === 'all' || card.getAttribute('data-demo-cat') === cat;
        card.classList.toggle('is-hidden', !match);
        if (!match) {
          const vid = card.querySelector('video');
          if (vid && !vid.paused) vid.pause();
        }
      });
    }

    filterBtns.forEach(function (btn) {
      btn.addEventListener('click', function () {
        applyFilter(btn.getAttribute('data-demo-filter') || 'all');
      });
    });

    let highlightTimer = null;
    function syncCardFromHash() {
      const hash = (window.location.hash || '').replace(/^#/, '');
      if (!hash) return;
      const targetCard = document.getElementById(hash);
      if (!targetCard || !targetCard.classList.contains('demo-card')) return;
      applyFilter('all');
      cards.forEach(function (c) { c.classList.remove('is-target'); });
      targetCard.classList.add('is-target');
      targetCard.scrollIntoView({ behavior: prefersReducedMotion ? 'auto' : 'smooth', block: 'center' });
      if (highlightTimer) clearTimeout(highlightTimer);
      highlightTimer = setTimeout(function () {
        targetCard.classList.remove('is-target');
      }, 2400);
    }

    window.addEventListener('hashchange', syncCardFromHash);
    syncCardFromHash();
  }

  /* ------------------------------------------------------------------------
     8. ARCHITECTURE MODULE INSPECTOR
     ------------------------------------------------------------------------ */
  function updateArchInspector(nodeKey) {
    activeArchNode = ARCH_NODES[nodeKey] ? nodeKey : 'screen';
    const data = ARCH_NODES[activeArchNode];
    const pathEl = document.getElementById('insp-path');
    const bodyEl = document.getElementById('insp-body');
    if (pathEl) pathEl.textContent = data.path;
    if (bodyEl) bodyEl.textContent = currentLang === 'zh' ? data.zh : data.en;

    document.querySelectorAll('.arch-node').forEach(function (btn) {
      btn.classList.toggle('active', btn.getAttribute('data-node') === activeArchNode);
    });
  }

  function initArchitecture() {
    document.querySelectorAll('.arch-node').forEach(function (btn) {
      btn.addEventListener('click', function () {
        updateArchInspector(btn.getAttribute('data-node'));
      });
    });
    updateArchInspector(activeArchNode);
  }

  /* ------------------------------------------------------------------------
     9. QUICK START TERMINAL & COPY BUTTON
     ------------------------------------------------------------------------ */
  function getPlainSnippetText(mode) {
    const block = QS_SNIPPETS[mode] || QS_SNIPPETS.sandbox;
    const lines = block[currentLang] || block.en;
    return lines.map(function (l) { return l.text; }).join('\n');
  }

  function renderQuickStart(mode) {
    activeQsMode = QS_SNIPPETS[mode] ? mode : 'sandbox';
    const block = QS_SNIPPETS[activeQsMode];
    const lines = block[currentLang] || block.en;
    const codeEl = document.getElementById('qs-code');
    const hintEl = document.getElementById('qs-hint');

    if (codeEl) {
      codeEl.textContent = '';
      lines.forEach(function (line, idx) {
        if (line.type !== 'blank') {
          const span = document.createElement('span');
          span.className = 'tok-' + line.type;
          span.textContent = line.text;
          codeEl.appendChild(span);
        }
        if (idx < lines.length - 1) {
          codeEl.appendChild(document.createTextNode('\n'));
        }
      });
    }

    if (hintEl) hintEl.textContent = t(block.hintKey);

    document.querySelectorAll('[data-qs-mode]').forEach(function (tab) {
      const on = tab.getAttribute('data-qs-mode') === activeQsMode;
      tab.classList.toggle('active', on);
      tab.setAttribute('aria-selected', on ? 'true' : 'false');
    });
  }

  function initQuickStart() {
    document.querySelectorAll('[data-qs-mode]').forEach(function (tab) {
      tab.addEventListener('click', function () {
        renderQuickStart(tab.getAttribute('data-qs-mode'));
      });
    });

    const copyBtn = document.getElementById('qs-copy-btn');
    const copyLabel = document.getElementById('qs-copy-label');
    let copyTimer = null;

    if (copyBtn) {
      copyBtn.addEventListener('click', function () {
        const text = getPlainSnippetText(activeQsMode);
        const onCopied = function () {
          copyBtn.classList.add('copied');
          if (copyLabel) copyLabel.textContent = t('setup.copied');
          if (copyTimer) clearTimeout(copyTimer);
          copyTimer = setTimeout(function () {
            copyBtn.classList.remove('copied');
            if (copyLabel) copyLabel.textContent = t('setup.copy');
          }, 1800);
        };

        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(text).then(onCopied).catch(function () {
            fallbackCopy(text);
            onCopied();
          });
        } else {
          fallbackCopy(text);
          onCopied();
        }
      });
    }
  }

  function fallbackCopy(text) {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand('copy'); } catch (_) { /* ignore */ }
    document.body.removeChild(ta);
  }

  /* ------------------------------------------------------------------------
     10. STICKY NAV SCROLLSPY
     ------------------------------------------------------------------------ */
  function initScrollSpy() {
    const sections = ['demo', 'model', 'architecture', 'controls', 'setup']
      .map(function (id) { return document.getElementById(id); })
      .filter(Boolean);
    const links = Array.prototype.slice.call(document.querySelectorAll('.nav-links a'));
    if (!sections.length || !links.length) return;

    function updateActive() {
      const y = window.scrollY + 140;
      let currentId = '';
      sections.forEach(function (sec) {
        if (sec.offsetTop <= y) currentId = sec.id;
      });
      links.forEach(function (a) {
        a.classList.toggle('active', a.getAttribute('href') === '#' + currentId);
      });
    }
    window.addEventListener('scroll', updateActive, { passive: true });
    updateActive();
  }

  /* ------------------------------------------------------------------------
     BOOT
     ------------------------------------------------------------------------ */
  document.addEventListener('DOMContentLoaded', function () {
    const langBtn = document.getElementById('lang-toggle');
    if (langBtn) {
      langBtn.addEventListener('click', function () {
        applyLanguage(currentLang === 'en' ? 'zh' : 'en');
      });
    }

    initHeroCanvas();
    initDemoTabs();
    initArchitecture();
    initQuickStart();
    initScrollSpy();
    initVideoSlots();
    applyLanguage(currentLang);
  });
})();
