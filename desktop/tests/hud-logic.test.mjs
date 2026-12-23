import test from "node:test";
import assert from "node:assert/strict";

import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

import {
  BARGE_IN_DRAFT_HINT,
  BARGE_IN_VOICE_HINT,
  humanizeNoticeText,
  humanizeProbeError,
  isEmergencyStopUtterance,
  isIdleVoiceNoise,
  STEER_APPLIED_TOAST,
  STEER_SENT_TOAST,
} from "../src/shared/copy.ts";
import {
  AudioStreamHandle,
  buildUiAuthHeaders,
  buildWsProtocols,
  DEFAULT_AUDIO_PARTIAL_INTERVAL_MS,
  LOCAL_AUDIO_PARTIAL_INTERVAL_MS,
  MySkyHudClient,
  UI_TOKEN_HEADER,
  WS_SUBPROTOCOL,
  WS_TICKET_PREFIX,
} from "../src/shared/client.ts";
import {
  formatActionAsAtomicDsl,
  formatRunsAsAtomicLog,
  formatStepAtomicOutput,
} from "../src/trace/traceHelpers.ts";
import {
  classifyHudKeyAction,
  computeHudLayout,
  computeLevelBarScales,
  decideSpeechStartAction,
  decideTextSubmitRoute,
  decideVoiceFinalRoute,
  decideVoiceSettingsChangeAction,
  deriveBriefText,
  deriveHudMood,
  deriveHudVisualTone,
  deriveVoiceActivityPhase,
  formatAudioFinalErrorToast,
  formatNativeAvCapability,
  HUD_MOTION_TIMINGS,
  isConflictingStopPreviewFinal,
  isPointInHudRegions,
  isUnpromotedStreamingInitStatus,
  joinUtteranceParts,
  mergeUtteranceChunk,
  MIN_PARTIAL_STEER_CHARS,
  MIN_PARTIAL_STEER_DELTA_CHARS,
  quantizeAudioLevel,
  rememberBoundedId,
  sanitizeHudNoticeText,
  shouldClearLocalBargeInOnStatus,
  shouldDispatchPartialSteer,
  shouldResumeBargeInOnTeardown,
  smoothAudioLevel,
  updateUtteranceStopPreview,
} from "../src/hud/hudHelpers.ts";
import {
  buildSparsePatch,
  rebaseDraftOnRemote,
  toDraft,
} from "../src/settings/settingsHelpers.ts";
import {
  deriveOverlayCaption,
  extractOverlayActionFromTrace,
  formatOverlayActionLabel,
  inferScrollDirection,
  normToViewportPoint,
  overlayCaptionsEqual,
} from "../src/overlay/overlayHelpers.ts";

test("isEmergencyStopUtterance distinguishes standalone stops from normal commands", () => {
  assert.equal(isEmergencyStopUtterance("停下"), true);
  assert.equal(isEmergencyStopUtterance("快停下来！"), true);
  assert.equal(isEmergencyStopUtterance("别操作了，停一下"), true);
  assert.equal(isEmergencyStopUtterance("stop"), true);
  assert.equal(isEmergencyStopUtterance("STOP now!"), true);
  assert.equal(isEmergencyStopUtterance("取消"), true);

  // Mid-speech partial mode must not false-trigger on ambiguous words or Chinese steering openers
  assert.equal(isEmergencyStopUtterance("取消", { partial: true }), false);
  assert.equal(isEmergencyStopUtterance("暂停", { partial: true }), false);
  assert.equal(isEmergencyStopUtterance("停一下", { partial: true }), false);
  assert.equal(isEmergencyStopUtterance("停一下。", { partial: true }), false);
  assert.equal(isEmergencyStopUtterance("停下", { partial: true }), false);
  assert.equal(isEmergencyStopUtterance("停住", { partial: true }), false);
  assert.equal(isEmergencyStopUtterance("先停一下", { partial: true }), false);
  assert.equal(isEmergencyStopUtterance("停下来", { partial: true }), true);
  assert.equal(isEmergencyStopUtterance("stop now", { partial: true }), true);

  // Standalone final steering openers still stop cleanly, while full steering sentences steer
  assert.equal(isEmergencyStopUtterance("停一下。"), true);
  assert.equal(isEmergencyStopUtterance("停住！"), true);
  assert.equal(isEmergencyStopUtterance("停一下，别往下滚了，点击打开第一个视频。"), false);
  assert.equal(isEmergencyStopUtterance("停下，帮我换成另一个关键词"), false);

  // Normal desktop commands containing stop words must not be hijacked
  assert.equal(isEmergencyStopUtterance("帮我取消这个订单"), false);
  assert.equal(isEmergencyStopUtterance("暂停一下视频"), false);
  assert.equal(isEmergencyStopUtterance("打开设置"), false);
});

test("isIdleVoiceNoise filters single filler syllables while preserving directions", () => {
  assert.equal(isIdleVoiceNoise(""), true);
  assert.equal(isIdleVoiceNoise("嗯"), true);
  assert.equal(isIdleVoiceNoise("哈哈哈"), true);
  assert.equal(isIdleVoiceNoise("下"), false);
  assert.equal(isIdleVoiceNoise("打开微信"), false);
});

test("humanizeNoticeText converts technical protocol phrases and preserves coordinates", () => {
  assert.equal(
    humanizeNoticeText("Human pointer takeover detected; yielding control"),
    "检测到你移动了鼠标，已自动暂停并交还控制权。",
  );
  assert.equal(humanizeNoticeText("wait_settled"), "画面已稳定，操作完成");
  assert.equal(humanizeNoticeText("wait_without_progress"), "画面持续无变化，已自动停止等待。");
  assert.equal(
    humanizeNoticeText("Foreground window '1Password' is protected"),
    "前台窗口「1Password」受保护，已暂停操作。",
  );
  assert.equal(humanizeNoticeText("click (500, 500) — CONFIRM"), "点击「CONFIRM」(500, 500)");
  assert.equal(humanizeNoticeText("hotkey cmd+q"), "按键 cmd+q");
  assert.equal(humanizeNoticeText("risky hotkey cmd+q"), "检测到高风险快捷键（cmd+q），需要确认后执行。");
  assert.equal(
    humanizeNoticeText("type_text (replace 5 chars): 'hello'"),
    "替换输入（5 字符）：'hello'",
  );
  assert.equal(
    humanizeNoticeText("blocked: unable to verify foreground window"),
    "无法确认当前前台窗口，请先切回目标应用后重试。",
  );
  assert.equal(
    humanizeNoticeText("blocked: protected foreground window"),
    "当前前台窗口受保护，已暂停操作。",
  );
  assert.equal(
    humanizeNoticeText("blocked: foreground window changed during pre-dispatch check"),
    "检测到前台窗口已切换，已暂停本次操作。",
  );
  assert.equal(
    humanizeNoticeText("blocked: foreground window outside target display"),
    "当前前台窗口不在目标屏幕内，已暂停本次操作。",
  );
  assert.equal(
    humanizeNoticeText("blocked: pointer moved 45px during pre-dispatch check"),
    "检测到鼠标移动（45px），已自动暂停并交还控制权。",
  );
  assert.equal(
    humanizeNoticeText("blocked: stale pre-dispatch desktop sample (280ms)"),
    "桌面状态采样超时，已暂停本次操作，请重试。",
  );
  assert.equal(
    humanizeNoticeText("blocked: clipboard changed before paste"),
    "剪贴板在粘贴前发生变化或状态不可确认，已取消本次粘贴以防误输。",
  );
  assert.equal(
    humanizeNoticeText("blocked: clipboard modified by overlapping task"),
    "剪贴板在粘贴前发生变化或状态不可确认，已取消本次粘贴以防误输。",
  );
  assert.equal(
    humanizeNoticeText("blocked: clipboard ownership unverified"),
    "剪贴板在粘贴前发生变化或状态不可确认，已取消本次粘贴以防误输。",
  );
  // Issue #16: zero-progress silent-gate or error notices must never claim completion.
  assert.equal(
    humanizeNoticeText("duplex_silent_no_progress"),
    "模型未返回可执行操作，任务未完成，请重试或换种说法。",
  );
  assert.equal(
    humanizeNoticeText("noop_without_progress"),
    "模型未返回可执行操作，任务未完成，请重试或换种说法。",
  );
  assert.equal(
    humanizeNoticeText("duplex_silent_gate", { ok: false, kind: "error" }),
    "模型未返回可执行操作，任务未完成，请重试或换种说法。",
  );
  assert.equal(
    humanizeNoticeText("duplex_silent_gate", { ok: true, kind: "done" }),
    "画面已稳定，操作完成",
  );
  // Issue #15 & #14 distinct Chinese copy for type_text/scroll loop guards and missing app.
  assert.equal(
    humanizeNoticeText("Loop guard triggered: repeated type_text payload"),
    "检测到连续重复输入相同内容，已自动停止。",
  );
  assert.equal(
    humanizeNoticeText("Loop guard triggered: repeated scroll (dx=0, dy=-3) on unchanged screen"),
    "画面未变化，已自动停止重复滚动。",
  );
  // Repeated scroll no-progress circuit breaker copy (concise Chinese, <= 40 chars).
  const scrollNoProgressCopy = humanizeNoticeText("repeated_scroll_no_progress");
  assert.equal(scrollNoProgressCopy, "页面已滚动到底或顶部，画面无变化。");
  assert.ok(scrollNoProgressCopy.length <= 40);
  assert.equal(
    humanizeNoticeText("Loop guard triggered: repeated_scroll_no_progress"),
    "页面已滚动到底或顶部，画面无变化。",
  );
  assert.equal(
    humanizeNoticeText("Loop guard triggered: repeated annotate without progress"),
    "画面未变化，已自动停止重复标注。",
  );
  assert.equal(
    humanizeNoticeText("Loop guard triggered: repeated hotkey (cmd+t) on unchanged screen"),
    "画面未变化，已自动停止重复快捷键。",
  );
  assert.equal(
    humanizeNoticeText("app_not_found:try_canonical_name_or_https_url"),
    "未找到对应桌面应用，请确认应用已安装或改用网页地址。",
  );
  // macOS Quartz Unicode unavailable copy (distinct from legacy clipboard paste block copy).
  assert.equal(
    humanizeNoticeText("blocked: macOS Quartz Unicode input unavailable"),
    "当前环境不支持 macOS 原生文字输入，已暂停本次操作。",
  );
  assert.equal(
    humanizeNoticeText("blocked: macOS Quartz Unicode input unavailable (CGEvent)"),
    "当前环境不支持 macOS 原生文字输入，已暂停本次操作。",
  );
  // Error notices with raw "done"/"completed" must never be humanized into success copy.
  assert.equal(humanizeNoticeText("done"), "已完成");
  assert.equal(humanizeNoticeText("completed"), "已完成");
  assert.equal(humanizeNoticeText("done", { ok: true, kind: "done" }), "已完成");
  assert.equal(humanizeNoticeText("completed", { ok: true, kind: "done" }), "已完成");
  assert.equal(
    humanizeNoticeText("done", { ok: false }),
    "任务未完成，请调整指令或画面后重试。",
  );
  assert.equal(
    humanizeNoticeText("completed", { ok: false }),
    "任务未完成，请调整指令或画面后重试。",
  );
  assert.equal(
    humanizeNoticeText("done", { kind: "error" }),
    "任务未完成，请调整指令或画面后重试。",
  );
  assert.equal(
    humanizeNoticeText("completed", { ok: false, kind: "error" }),
    "任务未完成，请调整指令或画面后重试。",
  );
});

test("hudHelpers pure helpers handle utterance reassembly, bounded IDs, and key classification", () => {
  assert.equal(joinUtteranceParts(["打开", "Chrome", "browser"]), "打开Chrome browser");

  const ids = new Set();
  for (let i = 0; i < 70; i += 1) {
    rememberBoundedId(ids, `u-${i}`);
  }
  assert.equal(ids.size, 64);
  assert.equal(ids.has("u-0"), false);
  assert.equal(ids.has("u-69"), true);

  const m1 = mergeUtteranceChunk(null, { utteranceId: "u1", chunkIndex: 0, text: "hello" });
  assert.equal(m1.ok, true);
  if (m1.ok) {
    const m2 = mergeUtteranceChunk(
      { key: m1.uttKey, parts: m1.parts, lastIndex: m1.chunkIdx },
      { utteranceId: "u1", chunkIndex: 1, text: "world" },
    );
    assert.equal(m2.ok, true);
    if (m2.ok) assert.equal(m2.joined, "hello world");

    const gap = mergeUtteranceChunk(
      { key: m1.uttKey, parts: m1.parts, lastIndex: m1.chunkIdx },
      { utteranceId: "u1", chunkIndex: 3, text: "skipped" },
    );
    assert.equal(gap.ok, false);
    if (!gap.ok) assert.equal(gap.reason, "missing_chunk");
  }

  const baseEv = {
    repeat: false,
    isComposing: false,
    ctrlKey: false,
    metaKey: false,
    altKey: false,
  };
  assert.equal(
    classifyHudKeyAction(
      { ...baseEv, key: "n", code: "KeyY" },
      { hasConfirm: true, hasActiveTask: true, isExpanded: true, inputFocused: false },
    ),
    "confirm_reject",
  );
  assert.equal(
    classifyHudKeyAction(
      { ...baseEv, key: "y", code: "KeyY" },
      { hasConfirm: true, hasActiveTask: true, isExpanded: true, inputFocused: false },
    ),
    "confirm_approve",
  );
  assert.equal(
    classifyHudKeyAction(
      { ...baseEv, key: "Escape", code: "Escape" },
      { hasConfirm: false, hasActiveTask: false, isExpanded: true, inputFocused: false },
    ),
    "collapse",
  );
});

test("UI auth helpers use headers and Sec-WebSocket-Protocol tickets without query tokens", () => {
  const hdrs = buildUiAuthHeaders("tok-abc", { "Content-Type": "application/json" });
  assert.equal(hdrs[UI_TOKEN_HEADER], "tok-abc");
  assert.equal(hdrs["Content-Type"], "application/json");
  assert.equal(buildUiAuthHeaders("")[UI_TOKEN_HEADER], undefined);

  assert.deepEqual(buildWsProtocols("ticket-123"), [WS_SUBPROTOCOL, `${WS_TICKET_PREFIX}ticket-123`]);
  assert.deepEqual(buildWsProtocols(""), [WS_SUBPROTOCOL]);
  assert.deepEqual(buildWsProtocols(undefined), [WS_SUBPROTOCOL]);
});

test("humanizeProbeError localizes backend probe failure strings into Chinese", () => {
  assert.equal(
    humanizeProbeError("gateway connection refused or unreachable"),
    "无法连接到网关服务，请确认网关已启动且地址正确。",
  );
  assert.equal(
    humanizeProbeError("gateway probe timed out"),
    "网关探测超时，请检查服务状态或网络连接。",
  );
  assert.equal(
    humanizeProbeError("gateway HTTP error (ConnectError)"),
    "网关请求异常（ConnectError），请检查服务配置。",
  );
  assert.equal(
    humanizeProbeError("HTTP 502"),
    "网关返回 HTTP 502，请检查地址与鉴权配置。",
  );
  assert.equal(
    humanizeProbeError("gateway returned HTTP 502"),
    "网关返回 HTTP 502，请检查地址与鉴权配置。",
  );
  assert.equal(
    humanizeProbeError("invalid_health_payload"),
    "网关健康检查响应格式无效，请确认地址指向 MySky 网关。",
  );
  assert.equal(
    humanizeProbeError("Failed to fetch"),
    "无法连接本地控制服务或网关，请检查服务是否已启动。",
  );
  assert.match(humanizeProbeError("Unsupported gateway URL scheme: 'ftp'"), /协议不受支持/);
  assert.match(humanizeProbeError("Gateway URL must include a hostname"), /缺少主机名/);
  assert.match(humanizeProbeError("Gateway URL contains an invalid port"), /端口号无效/);
  assert.match(humanizeProbeError("Gateway URL port out of range"), /端口号无效/);
  assert.match(
    humanizeProbeError("Gateway URL must be a non-empty URL without whitespace or control chars"),
    /不能为空/,
  );
  assert.match(humanizeProbeError("Gateway URL is malformed"), /格式无效/);
  assert.match(humanizeProbeError("Invalid IPv6 URL"), /格式无效/);
  assert.equal(
    humanizeNoticeText("model-flagged destructive click"),
    "模型判定该操作存在破坏性风险，需要确认后执行。",
  );
  assert.equal(
    humanizeNoticeText("drag (100, 120) -> (420, 480)"),
    "拖动 (100, 120) → (420, 480)",
  );
});

test("Electron main shell steals/yields macOS HUD focus and honors MYSKY_ELECTRON_DATA", async () => {
  const source = fs.readFileSync(new URL("../electron/main.cjs", import.meta.url), "utf8");
  const trace = [];
  const paths = {};
  const handlers = {};
  let boot;
  let hudWin = null;
  const electron = {
    app: {
      setPath(k, v) {
        paths[k] = v;
      },
      focus(opts) {
        trace.push(["app.focus", opts]);
      },
      hide() {
        trace.push(["app.hide"]);
      },
      whenReady() {
        return {
          then(fn) {
            return {
              catch(err) {
                boot = fn().catch(err);
              },
            };
          },
        };
      },
      on() {},
      quit() {},
    },
    screen: { getPrimaryDisplay: () => ({ workArea: { width: 1280, height: 720, x: 0, y: 0 } }) },
    dialog: { showErrorBox() {} },
    globalShortcut: { register: () => true },
    Menu: {
      buildFromTemplate(items) {
        trace.push(["menu.build", items.map((it) => it.label || it.type)]);
        return {
          popup() {},
        };
      },
    },
    ipcMain: {
      handle(k, fn) {
        handlers[k] = fn;
      },
      on(k, fn) {
        handlers[k] = fn;
      },
    },
    BrowserWindow: class {
      constructor() {
        hudWin = this;
        this.webContents = {
          mainFrame: {},
          send(ch, payload) {
            trace.push(["wc.send", ch, payload]);
          },
          focus() {
            trace.push(["wc.focus"]);
          },
          setWindowOpenHandler() {},
          on() {},
        };
      }
      isDestroyed() {
        return false;
      }
      setFocusable(v) {
        trace.push(["hud.setFocusable", v]);
      }
      show() {
        trace.push(["hud.show"]);
      }
      showInactive() {
        trace.push(["hud.showInactive"]);
      }
      focus() {
        trace.push(["hud.focus"]);
      }
      blur() {
        trace.push(["hud.blur"]);
      }
      setAlwaysOnTop() {}
      setVisibleOnAllWorkspaces() {}
      setContentProtection(v) {
        this.contentProtection = v;
        trace.push(["hud.setContentProtection", v]);
      }
      loadURL(u) {
        this.webContents.mainFrame.url = u;
      }
      once() {}
      on() {}
    },
  };
  const modules = {
    electron,
    "node:path": path,
    "node:crypto": { randomBytes: () => Buffer.from("0123456789abcdef0123456789abcdef") },
    "node:child_process": { spawn: () => ({ once() {}, kill() {} }) },
    "node:net": {
      createServer: () => ({
        unref() {},
        on() {},
        listen(_p, _h, cb) {
          cb();
        },
        address: () => ({ port: 8000 }),
        close: (cb) => cb?.(),
      }),
    },
    "node:fs": { mkdirSync() {}, existsSync: () => false },
    "node:http": {
      request: () => ({ on() {}, end() {} }),
      get(_u, _o, cb) {
        const obj = { ok: true, service: "mysky-ui", runtime: "virtual" };
        cb({
          statusCode: 200,
          on(k, fn) {
            if (k === "data") fn(Buffer.from(JSON.stringify(obj)));
            if (k === "end") fn();
          },
        });
        return { on() {} };
      },
    },
  };
  vm.runInNewContext(source, {
    require: (k) => modules[k],
    process: {
      env: {
        MYSKY_VIRTUAL: "1",
        MYSKY_UI_HTTP: "http://127.0.0.1:8000",
        MYSKY_UI_TOKEN: "tok",
        MYSKY_ELECTRON_DATA: "/tmp/mysky-isolated-data",
      },
      platform: "darwin",
    },
    console: { log() {}, error() {} },
    __dirname: "/fixture/desktop/electron",
    URL,
    Buffer,
    setTimeout,
  });
  await boot;
  assert.equal(paths.userData, path.resolve("/tmp/mysky-isolated-data"));
  assert.equal(paths.sessionData, path.resolve("/tmp/mysky-isolated-data"));
  // HUD overlay excludes itself from OS screen captures so its spinner never pollutes frame_digest.
  assert.equal(hudWin.contentProtection, true);
  assert.deepEqual(JSON.parse(JSON.stringify(trace)), [["hud.setContentProtection", true]]);
  trace.length = 0;
  const ev = { sender: hudWin.webContents, senderFrame: hudWin.webContents.mainFrame };
  handlers["hud:focus"](ev);
  assert.deepEqual(JSON.parse(JSON.stringify(trace.slice(0, 5))), [
    ["hud.setFocusable", true],
    ["app.focus", { steal: true }],
    ["hud.show"],
    ["hud.focus"],
    ["wc.focus"],
  ]);
  trace.length = 0;
  handlers["hud:focus"](ev, { epoch: 2 });
  trace.length = 0;
  // Stale epoch or ifCollapsed while expanded must not clobber active HUD focus.
  handlers["hud:release-focus"](ev, { epoch: 1 });
  handlers["hud:release-focus"](ev, { ifCollapsed: true, epoch: 2 });
  assert.deepEqual(trace, []);
  // Immediate release with current/newer epoch yields macOS app focus cleanly
  // without calling hud.blur() (which triggers macOS AppKit shrink/fade twitch).
  handlers["hud:release-focus"](ev, { epoch: 3 });
  assert.deepEqual(trace, [
    ["hud.setFocusable", false],
    ["app.hide"],
    ["hud.showInactive"],
  ]);
  // HUD menu contains only the core controls (no reasoning-mode switcher items).
  trace.length = 0;
  handlers["hud:show-menu"](ev, { recording: false, active: false });
  const built = trace.find((item) => item[0] === "menu.build");
  assert.ok(built && Array.isArray(built[1]));
  assert.deepEqual(Array.from(built[1]), [
    "✓ 置顶悬浮",
    "✓ 屏幕跟随动效与字幕",
    "开始录制本次会话",
    "separator",
    "模型返回日志…",
    "偏好设置…",
    "separator",
    "退出 MySky",
  ]);
});

test("duplex HUD voice & text routing: idle start, active barge-in/steer/stop/resume", () => {
  // 1. Idle state: voice and manual text route to `start`, noise/empty ignored.
  assert.equal(
    decideSpeechStartAction({ statusActive: false, bargeInActive: false }),
    "listen",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "打开设置",
      statusActive: false,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: isEmergencyStopUtterance("打开设置"),
      isNoise: isIdleVoiceNoise("打开设置"),
    }),
    "start",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "嗯",
      statusActive: false,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: false,
      isNoise: isIdleVoiceNoise("嗯"),
    }),
    "ignore",
  );
  assert.equal(decideTextSubmitRoute({ text: "打开终端", statusActive: false }), "start");
  assert.equal(decideTextSubmitRoute({ text: "   ", statusActive: false }), "ignore");

  // 2. Active state speech onset: first onset sends `barge_in`, repeated onset stays `listen`.
  assert.equal(
    decideSpeechStartAction({ statusActive: true, bargeInActive: false }),
    "barge_in",
  );
  assert.equal(
    decideSpeechStartAction({ statusActive: true, bargeInActive: true }),
    "listen",
  );

  // 3. Active state non-stop voice final: ALWAYS routes to `steer` (never `start`),
  //    whether it looks like a tweak or a full pivot (no keyword-list guessing).
  for (const utterance of ["点下面那个", "帮我改查明天天气", "不要点这个，点左边", "下"]) {
    assert.equal(
      decideVoiceFinalRoute({
        text: utterance,
        statusActive: true,
        bargeInActive: true,
        voiceAutoSend: true,
        isStop: isEmergencyStopUtterance(utterance),
        isNoise: isIdleVoiceNoise(utterance),
      }),
      "steer",
    );
  }

  // 4. Active state emergency stop: `stop` ALWAYS outranks `steer` and `resume`.
  for (const stopPhrase of ["停下", "停止", "stop", "别操作了"]) {
    assert.equal(
      decideVoiceFinalRoute({
        text: stopPhrase,
        statusActive: true,
        bargeInActive: true,
        voiceAutoSend: true,
        isStop: isEmergencyStopUtterance(stopPhrase),
        isNoise: isIdleVoiceNoise(stopPhrase),
      }),
      "stop",
    );
  }
  assert.equal(
    decideVoiceFinalRoute({
      text: "",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: true,
      audioIncomplete: true,
    }),
    "stop",
  );

  // 5. Active state empty / noise / audioIncomplete / discarded after barge-in -> `resume`.
  assert.equal(
    decideVoiceFinalRoute({
      text: "",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      isNoise: isIdleVoiceNoise(""),
    }),
    "resume",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "嗯",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      isNoise: isIdleVoiceNoise("嗯"),
    }),
    "resume",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "点下面那个",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      audioIncomplete: true,
    }),
    "resume",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "被丢弃的片段",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      discarded: true,
    }),
    "resume",
  );
  // If a newer speech utterance is already active, an earlier empty final must NOT prematurely resume.
  assert.equal(
    decideVoiceFinalRoute({
      text: "",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      hasNewerActiveSpeech: true,
    }),
    "ignore",
  );
  // Without prior barge-in, empty/noise must NOT emit spurious `resume`.
  assert.equal(
    decideVoiceFinalRoute({
      text: "",
      statusActive: true,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: false,
    }),
    "ignore",
  );

  // 6. Active state manual confirm mode (`voice_auto_send === false`) drafts to input,
  //    then manual Enter while active routes to `steer`.
  assert.equal(
    decideVoiceFinalRoute({
      text: "改成发给张三",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: false,
      isStop: false,
      isNoise: false,
    }),
    "draft",
  );
  assert.equal(decideTextSubmitRoute({ text: "改成发给张三", statusActive: true }), "steer");
  assert.equal(decideTextSubmitRoute({ text: "   ", statusActive: true }), "ignore");

  // 7. Active state teardown / mic-off / disconnect fallback -> `resume` (unless stopping task).
  assert.equal(
    shouldResumeBargeInOnTeardown({ statusActive: true, bargeInActive: true }),
    true,
  );
  assert.equal(
    shouldResumeBargeInOnTeardown({ statusActive: true, bargeInActive: true, stoppingTask: true }),
    false,
  );
  assert.equal(
    shouldResumeBargeInOnTeardown({ statusActive: false, bargeInActive: true }),
    false,
  );
  assert.equal(
    shouldResumeBargeInOnTeardown({ statusActive: true, bargeInActive: false }),
    false,
  );
});

test("HUD mood and brief text surface barge-in cleanly without regressing existing states", () => {
  const baseStatus = {
    state: "running",
    active: true,
    goal: "测试任务",
    step: 2,
    runtime: "virtual",
    gateway_url: "http://127.0.0.1:8000",
    work_mode: "continuous",
    confirmation: null,
  };

  // Existing moods unchanged when barge_in is absent/false
  assert.equal(
    deriveHudMood({
      connected: true,
      confirmReq: null,
      voiceActive: false,
      engineState: "running",
      status: baseStatus,
      hasPendingStart: false,
    }),
    "running",
  );
  assert.equal(
    deriveHudMood({
      connected: true,
      confirmReq: null,
      voiceActive: true,
      engineState: "running",
      status: baseStatus,
      hasPendingStart: false,
    }),
    "listening",
  );

  // Active barge-in (from backend status or local VAD onset) shifts mood to `waiting`
  assert.equal(
    deriveHudMood({
      connected: true,
      confirmReq: null,
      voiceActive: true,
      engineState: "running",
      status: { ...baseStatus, barge_in: true },
      hasPendingStart: false,
    }),
    "waiting",
  );
  assert.equal(
    deriveHudMood({
      connected: true,
      confirmReq: null,
      voiceActive: true,
      engineState: "running",
      status: baseStatus,
      hasPendingStart: false,
      bargeInActive: true,
    }),
    "waiting",
  );
  // Stale barge_in while idle must never override idle mood
  assert.equal(
    deriveHudMood({
      connected: true,
      confirmReq: null,
      voiceActive: false,
      engineState: "idle",
      status: { ...baseStatus, state: "idle", active: false, barge_in: true },
      hasPendingStart: false,
      bargeInActive: true,
    }),
    "idle",
  );

  // Brief text shows barge-in prompt while active, but live partial & toast still win
  assert.equal(
    deriveBriefText({
      livePartial: "",
      toastText: "",
      lastRecognized: "",
      engineState: "running",
      statusActive: true,
      statusBargeIn: true,
      bargeInText: BARGE_IN_VOICE_HINT,
      noticeText: "点击「按钮」",
      hasPendingStart: false,
      voiceActive: true,
      voiceHint: BARGE_IN_VOICE_HINT,
    }),
    "已暂停，请直接说要改什么…",
  );
  assert.equal(
    deriveBriefText({
      livePartial: "点下面…",
      toastText: "",
      lastRecognized: "",
      engineState: "running",
      statusActive: true,
      statusBargeIn: true,
      bargeInText: BARGE_IN_VOICE_HINT,
      noticeText: "点击「按钮」",
      hasPendingStart: false,
      voiceActive: true,
      voiceHint: BARGE_IN_VOICE_HINT,
    }),
    "点下面…",
  );
  assert.equal(BARGE_IN_DRAFT_HINT, "已暂停，改好后按回车发送");
  assert.equal(STEER_SENT_TOAST, "已发送新指令");
});

test("MySkyHudClient sends exact duplex steer/barge_in/resume wire payloads", () => {
  const sent = [];
  const origWs = globalThis.WebSocket;
  const origWin = globalThis.window;

  class FakeWebSocket {
    static OPEN = 1;
    static CLOSED = 3;
    constructor(url, protocols) {
      this.url = url;
      this.protocols = protocols;
      this.readyState = FakeWebSocket.OPEN;
    }
    send(raw) {
      sent.push(JSON.parse(raw));
    }
    close() {
      this.readyState = FakeWebSocket.CLOSED;
    }
  }

  globalThis.WebSocket = FakeWebSocket;
  globalThis.window = {
    setTimeout,
    clearTimeout,
    setInterval: () => 0,
    clearInterval: () => {},
  };

  try {
    const client = new MySkyHudClient(
      "http://127.0.0.1:8000",
      "ws://127.0.0.1:8000/ws/hud",
      {
        onConnectionChange() {},
        onSnapshot() {},
        onStatus() {},
        onSettings() {},
        onConfirmRequest() {},
        onConfirmResolved() {},
        onNotice() {},
      },
      "",
    );

    // Before connect, all sends fail safely
    assert.equal(client.bargeIn(), false);
    assert.equal(client.steerGoal("纠偏"), false);
    assert.equal(client.resumeAfterBargeIn(), false);
    assert.deepEqual(sent, []);

    client.connect();
    assert.equal(client.bargeIn(), true);
    assert.equal(client.holdBargeIn(7, "speech"), true);
    assert.equal(client.holdBargeIn(7, "error"), true);
    assert.equal(client.holdBargeIn(null, "error"), false);
    assert.equal(client.holdBargeIn(undefined, "draft"), false);
    assert.equal(client.holdBargeIn(1.5, "error"), false);
    assert.equal(client.steerGoal("  点下面那个按钮  "), true);
    assert.equal(client.steerGoal("   "), false);
    assert.equal(client.resumeAfterBargeIn(), true);

    assert.deepEqual(sent, [
      { type: "task.barge_in" },
      { type: "task.barge_in_hold", reason: "speech", run_id: 7 },
      { type: "task.barge_in_hold", reason: "error", run_id: 7 },
      { type: "task.steer", text: "点下面那个按钮" },
      { type: "task.resume" },
    ]);

    client.disconnect();
    assert.equal(client.bargeIn(), false);
    assert.equal(client.steerGoal("断连测试"), false);
    assert.equal(client.resumeAfterBargeIn(), false);
  } finally {
    globalThis.WebSocket = origWs;
    globalThis.window = origWin;
  }
});

test("graceful mic-off drain defers resume, guards run_id cross-talk, and syncs backend barge_in reset", async () => {
  // 1. Graceful mic-off with an open draining stream must NEVER prematurely resume before tail final.
  assert.equal(
    shouldResumeBargeInOnTeardown({
      statusActive: true,
      bargeInActive: true,
      gracefulDrainActive: true,
      bargeInRunId: 5,
      currentRunId: 5,
    }),
    false,
  );
  // Non-graceful disconnect/teardown on the same active run_id DOES resume immediately.
  assert.equal(
    shouldResumeBargeInOnTeardown({
      statusActive: true,
      bargeInActive: true,
      gracefulDrainActive: false,
      bargeInRunId: 5,
      currentRunId: 5,
    }),
    true,
  );
  // Cross-run protection: switched run_id or inactive task must NEVER receive a stale resume.
  assert.equal(
    shouldResumeBargeInOnTeardown({
      statusActive: true,
      bargeInActive: true,
      gracefulDrainActive: false,
      bargeInRunId: 5,
      currentRunId: 6,
    }),
    false,
  );
  assert.equal(
    shouldResumeBargeInOnTeardown({
      statusActive: false,
      bargeInActive: true,
      gracefulDrainActive: false,
      bargeInRunId: 5,
      currentRunId: 5,
    }),
    false,
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      bargeInRunId: 5,
      currentRunId: 6,
    }),
    "ignore",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      bargeInRunId: 5,
      currentRunId: 5,
    }),
    "resume",
  );

  // 2. Backend status sync (`shouldClearLocalBargeInOnStatus`):
  //    - `false -> false` right after local barge-in before backend ack must NOT clear early.
  assert.equal(
    shouldClearLocalBargeInOnStatus({
      bargeInActive: true,
      statusActive: true,
      prevBackendBargeIn: false,
      backendBargeIn: false,
      bargeInRunId: 5,
      currentRunId: 5,
    }),
    false,
  );
  //    - `false -> true` backend ack keeps local bargeInActive true.
  assert.equal(
    shouldClearLocalBargeInOnStatus({
      bargeInActive: true,
      statusActive: true,
      prevBackendBargeIn: false,
      backendBargeIn: true,
      bargeInRunId: 5,
      currentRunId: 5,
    }),
    false,
  );
  //    - `true -> false` backend auto-resume / external resume clears local bargeInActive immediately,
  //      re-arming subsequent speech onset to emit `"barge_in"` again!
  const clearedOnAutoResume = shouldClearLocalBargeInOnStatus({
    bargeInActive: true,
    statusActive: true,
    prevBackendBargeIn: true,
    backendBargeIn: false,
    bargeInRunId: 5,
    currentRunId: 5,
  });
  assert.equal(clearedOnAutoResume, true);
  assert.equal(
    decideSpeechStartAction({ statusActive: true, bargeInActive: !clearedOnAutoResume }),
    "barge_in",
  );
  //    - `run_id` change or `active=false` always clears local bargeInActive.
  assert.equal(
    shouldClearLocalBargeInOnStatus({
      bargeInActive: true,
      statusActive: true,
      prevBackendBargeIn: false,
      backendBargeIn: false,
      bargeInRunId: 5,
      currentRunId: 6,
    }),
    true,
  );
  assert.equal(
    shouldClearLocalBargeInOnStatus({
      bargeInActive: true,
      statusActive: false,
      prevBackendBargeIn: false,
      backendBargeIn: false,
      bargeInRunId: 5,
      currentRunId: 5,
    }),
    true,
  );

  // 3. AudioStreamHandle graceful close: fires onFinal (suppressing onClose) when final arrives
  //    within drain window, and fires onClose when the drain timeout expires with no final.
  const origWs = globalThis.WebSocket;
  const origWin = globalThis.window;
  let lastSocket = null;
  class FakeAudioSocket {
    static OPEN = 1;
    static CLOSED = 3;
    constructor() {
      this.readyState = FakeAudioSocket.OPEN;
      this.sent = [];
      lastSocket = this;
    }
    send(data) {
      this.sent.push(data);
    }
    close() {
      this.readyState = FakeAudioSocket.CLOSED;
      this.onclose?.();
    }
  }
  globalThis.WebSocket = FakeAudioSocket;
  globalThis.window = { setTimeout, clearTimeout };

  try {
    // Case A: drain timeout expires with no final -> onClose fires so draining barge-in resumes.
    let closeCount = 0;
    const hTimeout = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal() {},
      onUnavailable() {},
      onClose() {
        closeCount += 1;
      },
    });
    assert.equal(hTimeout.close({ graceful: true, drainTimeoutMs: 15 }), true);
    assert.equal(closeCount, 0);
    await new Promise((r) => setTimeout(r, 40));
    assert.equal(closeCount, 1);

    // Case B: trailing transcript.final arrives during drain -> onFinal runs, onClose does NOT fire.
    let finalText = "";
    let closeCountB = 0;
    const hFinal = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal(payload) {
        finalText = payload.text;
      },
      onUnavailable() {},
      onClose() {
        closeCountB += 1;
      },
    });
    assert.equal(hFinal.close({ graceful: true, drainTimeoutMs: 50 }), true);
    lastSocket.onmessage?.({
      data: JSON.stringify({ type: "transcript.final", text: "停止", is_stop: true }),
    });
    await new Promise((r) => setTimeout(r, 70));
    assert.equal(finalText, "停止");
    assert.equal(closeCountB, 0);

    // Case C: already-closed socket returns false from graceful close (no drain window entered).
    assert.equal(hFinal.close({ graceful: true, drainTimeoutMs: 50 }), false);
  } finally {
    globalThis.WebSocket = origWs;
    globalThis.window = origWin;
  }
});

test("native audio applied_steer deduplicates steer/resume, respects stop/suppressed priority, and drains cleanly", async () => {
  // 1. Active run with `appliedSteer: true` returns `ack_applied` (never duplicate `steer` or `resume`),
  //    whether `bargeInActive` is true/false, `voiceAutoSend` is true/false, or ASR text is empty.
  assert.equal(
    decideVoiceFinalRoute({
      text: "改点左边那个按钮",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      suppressed: false,
      appliedSteer: true,
      bargeInRunId: 9,
      currentRunId: 9,
    }),
    "ack_applied",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "改点左边那个按钮",
      statusActive: true,
      bargeInActive: false,
      voiceAutoSend: false,
      isStop: false,
      suppressed: false,
      appliedSteer: true,
    }),
    "ack_applied",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      suppressed: false,
      appliedSteer: true,
    }),
    "ack_applied",
  );
  // If the task already became inactive before an `applied_steer` final arrived, NEVER start a new run.
  assert.equal(
    decideVoiceFinalRoute({
      text: "改点左边那个按钮",
      statusActive: false,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: false,
      suppressed: false,
      appliedSteer: true,
    }),
    "ignore",
  );

  // 2. Priority: `isStop: true` ALWAYS beats `appliedSteer: true` and `suppressed: true`.
  assert.equal(
    decideVoiceFinalRoute({
      text: "停止",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: true,
      suppressed: false,
      appliedSteer: true,
    }),
    "stop",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "停止",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: true,
      suppressed: true,
      appliedSteer: true,
    }),
    "stop",
  );

  // 3. Priority: `suppressed: true` ALWAYS beats `appliedSteer: true` (resumes active barge-in on same run).
  assert.equal(
    decideVoiceFinalRoute({
      text: "嗯",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      suppressed: true,
      appliedSteer: true,
      bargeInRunId: 9,
      currentRunId: 9,
    }),
    "resume",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      suppressed: true,
      appliedSteer: true,
      bargeInRunId: 9,
      currentRunId: 10,
    }),
    "ignore",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "",
      statusActive: true,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: false,
      suppressed: true,
    }),
    "ignore",
  );

  // 4. Legacy / fallback (`appliedSteer` false or omitted) keeps 100% original `steer` / `draft` behavior.
  assert.equal(
    decideVoiceFinalRoute({
      text: "点下面那个",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      appliedSteer: false,
    }),
    "steer",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "点下面那个",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
    }),
    "steer",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "点下面那个",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: false,
      isStop: false,
      appliedSteer: false,
    }),
    "draft",
  );
  assert.equal(STEER_APPLIED_TOAST, "已按新指令调整");

  // 5. Graceful mic-off drain window + AudioStreamHandle wire parsing for `applied_steer: true` / `native_audio: true`:
  //    receives final, clears local bargeInActive, sends ZERO `task.steer` and ZERO `task.resume`.
  const origWs = globalThis.WebSocket;
  const origWin = globalThis.window;
  let lastSocket = null;
  class FakeAudioSocket {
    static OPEN = 1;
    static CLOSED = 3;
    constructor() {
      this.readyState = FakeAudioSocket.OPEN;
      this.sent = [];
      lastSocket = this;
    }
    send(data) {
      this.sent.push(data);
    }
    close() {
      this.readyState = FakeAudioSocket.CLOSED;
      this.onclose?.();
    }
  }
  globalThis.WebSocket = FakeAudioSocket;
  globalThis.window = { setTimeout, clearTimeout };

  try {
    let bargeInActive = true;
    let bargeInRunId = 12;
    const currentRunId = 12;
    let steerSent = 0;
    let resumeSent = 0;
    let closeCount = 0;
    let receivedPayload = null;
    let recognizedCopy = "";

    const handle = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal(payload) {
        receivedPayload = payload;
        const route = decideVoiceFinalRoute({
          text: payload.text,
          statusActive: true,
          bargeInActive,
          voiceAutoSend: true,
          isStop: payload.isStop,
          suppressed: payload.suppressed,
          appliedSteer: payload.appliedSteer,
          bargeInRunId,
          currentRunId,
        });
        if (route === "ack_applied") {
          bargeInActive = false;
          bargeInRunId = null;
          recognizedCopy = payload.text || STEER_APPLIED_TOAST;
        } else if (route === "steer") {
          steerSent += 1;
        } else if (route === "resume") {
          bargeInActive = false;
          bargeInRunId = null;
          resumeSent += 1;
        }
      },
      onUnavailable() {},
      onClose() {
        closeCount += 1;
        if (
          shouldResumeBargeInOnTeardown({
            statusActive: true,
            bargeInActive,
            gracefulDrainActive: false,
            bargeInRunId,
            currentRunId,
          })
        ) {
          resumeSent += 1;
        }
      },
    });

    // Enter graceful mic-off drain window: must defer resume.
    const draining = handle.close({ graceful: true, drainTimeoutMs: 40 });
    assert.equal(draining, true);
    assert.equal(
      shouldResumeBargeInOnTeardown({
        statusActive: true,
        bargeInActive,
        gracefulDrainActive: draining,
        bargeInRunId,
        currentRunId,
      }),
      false,
    );

    // Gateway emits native-audio applied_steer final during drain.
    lastSocket.onmessage?.({
      data: JSON.stringify({
        type: "transcript.final",
        text: "点右边那个",
        is_stop: false,
        suppressed: false,
        native_audio: true,
        applied_steer: true,
        utterance_id: "u-native-1",
      }),
    });

    await new Promise((r) => setTimeout(r, 60));
    assert.equal(receivedPayload?.nativeAudio, true);
    assert.equal(receivedPayload?.appliedSteer, true);
    assert.equal(receivedPayload?.suppressed, false);
    assert.equal(recognizedCopy, "点右边那个");
    assert.equal(bargeInActive, false);
    assert.equal(steerSent, 0);
    assert.equal(resumeSent, 0);
    assert.equal(closeCount, 0);
    // Re-armed for subsequent speech onset and safe against any late teardown.
    assert.equal(decideSpeechStartAction({ statusActive: true, bargeInActive }), "barge_in");
    assert.equal(
      shouldResumeBargeInOnTeardown({
        statusActive: true,
        bargeInActive,
        gracefulDrainActive: false,
        bargeInRunId,
        currentRunId,
      }),
      false,
    );
  } finally {
    globalThis.WebSocket = origWs;
    globalThis.window = origWin;
  }
});

test("formatNativeAvCapability returns compact read-only summary only for Skydive-17 / native AV", () => {
  assert.equal(formatNativeAvCapability(null), null);
  assert.equal(formatNativeAvCapability(undefined), null);
  assert.equal(
    formatNativeAvCapability({
      action_format: "json",
      native_audio_stream: false,
      video_stream_fps: 0,
    }),
    null,
  );

  const full = formatNativeAvCapability({
    action_format: "skydive_17",
    native_audio_stream: true,
    video_stream_fps: 2,
  });
  assert.deepEqual(full, {
    label: "Skydive-17 · 原生音频 · 2fps",
    title: "全双工能力：Skydive-17 原生动作协议 · 原生全双工音频直通 · 视频流 2 FPS",
  });

  const audioOnly = formatNativeAvCapability({
    native_audio_stream: true,
  });
  assert.deepEqual(audioOnly, {
    label: "原生音频",
    title: "全双工能力：原生全双工音频直通",
  });
});

test("audioError never auto-resumes active barge-in, yields to isStop, and draft mode stays editable for native audio", async () => {
  // 1. `audioError: true` ALWAYS returns `ignore` (never `resume`, `steer`, `start`, `draft`, or `ack_applied`),
  //    even when `statusActive && bargeInActive`, `suppressed: true`, or `appliedSteer: true`.
  assert.equal(
    decideVoiceFinalRoute({
      text: "",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      audioError: true,
      suppressed: false,
      appliedSteer: false,
      bargeInRunId: 4,
      currentRunId: 4,
    }),
    "ignore",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "点左边",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      audioError: true,
      suppressed: true,
      appliedSteer: true,
      bargeInRunId: 4,
      currentRunId: 4,
    }),
    "ignore",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "打开设置",
      statusActive: false,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: false,
      audioError: true,
    }),
    "ignore",
  );
  // 2. `isStop: true` ALWAYS outranks `audioError: true`.
  assert.equal(
    decideVoiceFinalRoute({
      text: "停止",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: true,
      audioError: true,
    }),
    "stop",
  );

  // 3. Error copy distinguishes paused barge-in, idle_asr_unavailable, and generic failures.
  assert.equal(
    formatAudioFinalErrorToast("audio_chunk_rejected", {
      statusActive: true,
      bargeInActive: true,
    }),
    "语音传输异常，任务已保持暂停，请重试或改用文字",
  );
  assert.equal(
    formatAudioFinalErrorToast("idle_asr_unavailable", {
      statusActive: false,
      bargeInActive: false,
    }),
    "当前仅支持任务中语音打断，请先文字输入目标",
  );
  assert.equal(
    formatAudioFinalErrorToast("no_valid_video_frame", {
      statusActive: true,
      bargeInActive: false,
    }),
    "语音识别异常，请重试",
  );

  // 4. Draft mode (`voice_auto_send === false`) + `native_audio: true` + `applied_steer: false`
  //    routes strictly to `draft` (never auto-dispatches `task.steer` or `task.resume`).
  assert.equal(
    decideVoiceFinalRoute({
      text: "改点右侧按钮",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: false,
      isStop: false,
      suppressed: false,
      appliedSteer: false,
      bargeInRunId: 8,
      currentRunId: 8,
    }),
    "draft",
  );

  // 5. AudioStreamHandle parses `error` cleanly and keeps active barge-in paused on error finals
  //    (even during graceful mic-off drain), and routes non-applied native-audio finals to `draft`.
  const origWs = globalThis.WebSocket;
  const origWin = globalThis.window;
  let lastSocket = null;
  class FakeAudioSocket {
    static OPEN = 1;
    static CLOSED = 3;
    constructor() {
      this.readyState = FakeAudioSocket.OPEN;
      this.sent = [];
      lastSocket = this;
    }
    send(data) {
      this.sent.push(data);
    }
    close() {
      this.readyState = FakeAudioSocket.CLOSED;
      this.onclose?.();
    }
  }
  globalThis.WebSocket = FakeAudioSocket;
  globalThis.window = { setTimeout, clearTimeout };

  try {
    // Case A: error final during active barge-in drain -> zero resume, zero steer, bargeIn stays true.
    let bargeInActive = true;
    let resumeSent = 0;
    let steerSent = 0;
    let closeCount = 0;
    let receivedErr = null;
    const hErr = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal(payload) {
        receivedErr = payload;
        const route = decideVoiceFinalRoute({
          text: payload.text,
          statusActive: true,
          bargeInActive,
          voiceAutoSend: true,
          isStop: payload.isStop,
          audioError: Boolean(payload.error),
          suppressed: payload.suppressed,
          appliedSteer: payload.appliedSteer,
        });
        if (route === "resume") {
          bargeInActive = false;
          resumeSent += 1;
        } else if (route === "steer") {
          steerSent += 1;
        }
      },
      onUnavailable() {},
      onClose() {
        closeCount += 1;
        resumeSent += 1;
      },
    });
    assert.equal(hErr.close({ graceful: true, drainTimeoutMs: 40 }), true);
    lastSocket.onmessage?.({
      data: JSON.stringify({
        type: "transcript.final",
        text: "",
        is_stop: false,
        suppressed: false,
        error: "  audio_chunk_rejected  ",
        utterance_id: "u-err-1",
      }),
    });
    await new Promise((r) => setTimeout(r, 60));
    assert.equal(receivedErr?.error, "audio_chunk_rejected");
    assert.equal(bargeInActive, true);
    assert.equal(resumeSent, 0);
    assert.equal(steerSent, 0);
    assert.equal(closeCount, 0);

    // Case B: draft mode receives native_audio=true, applied_steer=false, empty error -> `draft`, zero auto-dispatch.
    let draftText = "";
    let autoDispatchCount = 0;
    let draftPayload = null;
    new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal(payload) {
        draftPayload = payload;
        const route = decideVoiceFinalRoute({
          text: payload.text,
          statusActive: true,
          bargeInActive: true,
          voiceAutoSend: false,
          isStop: payload.isStop,
          audioError: Boolean(payload.error),
          suppressed: payload.suppressed,
          appliedSteer: payload.appliedSteer,
        });
        if (route === "draft") {
          draftText = payload.text;
        } else if (route === "steer" || route === "resume" || route === "start") {
          autoDispatchCount += 1;
        }
      },
      onUnavailable() {},
      onClose() {},
    });
    lastSocket.onmessage?.({
      data: JSON.stringify({
        type: "transcript.final",
        text: "改点右侧按钮",
        is_stop: false,
        suppressed: false,
        applied_steer: false,
        native_audio: true,
        error: "   ",
        utterance_id: "u-draft-1",
      }),
    });
    assert.equal(draftPayload?.nativeAudio, true);
    assert.equal(draftPayload?.appliedSteer, false);
    assert.equal(draftPayload?.error, undefined);
    assert.equal(draftText, "改点右侧按钮");
    assert.equal(autoDispatchCount, 0);
  } finally {
    globalThis.WebSocket = origWs;
    globalThis.window = origWin;
  }
});

test("barge-in holdReason blocks teardown/noise resume for draft & error and isolates native utteranceId namespace", () => {
  // 1. Both `draft` and `error` hold reasons forbid automatic `task.resume` on mic-off / disconnect / drain end.
  for (const holdReason of ["draft", "error"]) {
    assert.equal(
      shouldResumeBargeInOnTeardown({
        statusActive: true,
        bargeInActive: true,
        gracefulDrainActive: false,
        holdReason,
        bargeInRunId: 15,
        currentRunId: 15,
      }),
      false,
    );
    // Subsequent ambient noise (`suppressed: true` / `discarded: true` / empty) must NOT trigger `resume`.
    assert.equal(
      decideVoiceFinalRoute({
        text: "",
        statusActive: true,
        bargeInActive: true,
        voiceAutoSend: true,
        isStop: false,
        suppressed: true,
        holdReason,
        bargeInRunId: 15,
        currentRunId: 15,
      }),
      "ignore",
    );
    assert.equal(
      decideVoiceFinalRoute({
        text: "",
        statusActive: true,
        bargeInActive: true,
        voiceAutoSend: true,
        isStop: false,
        discarded: true,
        holdReason,
        bargeInRunId: 15,
        currentRunId: 15,
      }),
      "ignore",
    );
    // Emergency stop ALWAYS outranks any hold reason.
    assert.equal(
      decideVoiceFinalRoute({
        text: "停止",
        statusActive: true,
        bargeInActive: true,
        voiceAutoSend: false,
        isStop: true,
        holdReason,
        bargeInRunId: 15,
        currentRunId: 15,
      }),
      "stop",
    );
  }

  // Once holdReason is cleared (`null`), normal teardown resume works again.
  assert.equal(
    shouldResumeBargeInOnTeardown({
      statusActive: true,
      bargeInActive: true,
      gracefulDrainActive: false,
      holdReason: null,
      bargeInRunId: 15,
      currentRunId: 15,
    }),
    true,
  );

  // 2. Native-audio `utterance_id="1"` is namespaced as `native:1` and never collides with external `/ws/audio` id `1`,
  //    while already-prefixed `native-<hex>-1` / `native:2` IDs are preserved verbatim.
  const origWs = globalThis.WebSocket;
  const origWin = globalThis.window;
  let lastSocket = null;
  class FakeAudioSocket {
    static OPEN = 1;
    static CLOSED = 3;
    constructor() {
      this.readyState = FakeAudioSocket.OPEN;
      lastSocket = this;
    }
    send() {}
    close() {
      this.readyState = FakeAudioSocket.CLOSED;
    }
  }
  globalThis.WebSocket = FakeAudioSocket;
  globalThis.window = { setTimeout, clearTimeout };

  try {
    const receivedIds = [];
    new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal(payload) {
        receivedIds.push(payload.utteranceId);
      },
      onUnavailable() {},
      onClose() {},
    });

    lastSocket.onmessage?.({
      data: JSON.stringify({ type: "transcript.final", text: "外部语音", utterance_id: 1 }),
    });
    lastSocket.onmessage?.({
      data: JSON.stringify({
        type: "transcript.final",
        text: "原生语音",
        utterance_id: "1",
        native_audio: true,
      }),
    });
    lastSocket.onmessage?.({
      data: JSON.stringify({
        type: "transcript.final",
        text: "已带横杠前缀",
        utterance_id: "native-abc123-1",
        native_audio: true,
      }),
    });
    lastSocket.onmessage?.({
      data: JSON.stringify({
        type: "transcript.final",
        text: "已带冒号前缀",
        utterance_id: "native:2",
        native_audio: true,
      }),
    });

    assert.deepEqual(receivedIds, ["1", "native:1", "native-abc123-1", "native:2"]);
    const settled = new Set();
    rememberBoundedId(settled, receivedIds[0]);
    assert.equal(settled.has(receivedIds[1]), false);
    rememberBoundedId(settled, receivedIds[1]);
    assert.equal(settled.size, 2);
  } finally {
    globalThis.WebSocket = origWs;
    globalThis.window = origWin;
  }
});

test("computeHudLayout pre-accounts for capability badge height and hud:set-layout-async resizes before focusing", async () => {
  assert.deepEqual(
    computeHudLayout({ isOpen: false, isCollapsedActive: false, measuredHeight: 38 }),
    { expanded: false, width: 96, height: 50 },
  );
  assert.deepEqual(
    computeHudLayout({ isOpen: false, isCollapsedActive: true, measuredHeight: 38 }),
    { expanded: false, width: 284, height: 50 },
  );
  assert.deepEqual(
    computeHudLayout({
      isOpen: true,
      isCollapsedActive: false,
      measuredHeight: 44,
      hasCapabilityBadge: true,
    }),
    { expanded: true, width: 392, height: 90 },
  );

  const source = fs.readFileSync(new URL("../electron/main.cjs", import.meta.url), "utf8");
  const trace = [];
  const handlers = {};
  let boot;
  let hudWin = null;
  let bounds = { x: 1164, y: 650, width: 96, height: 50 };
  const electron = {
    app: {
      setPath() {},
      focus(opts) {
        trace.push(["app.focus", opts]);
      },
      hide() {
        trace.push(["app.hide"]);
      },
      whenReady() {
        return {
          then(fn) {
            return {
              catch(err) {
                boot = fn().catch(err);
              },
            };
          },
        };
      },
      on() {},
      quit() {},
    },
    screen: {
      getPrimaryDisplay: () => ({ workArea: { width: 1280, height: 720, x: 0, y: 0 } }),
      getDisplayMatching: () => ({ workArea: { width: 1280, height: 720, x: 0, y: 0 } }),
    },
    dialog: { showErrorBox() {} },
    globalShortcut: { register: () => true },
    Menu: { buildFromTemplate: () => ({ popup() {} }) },
    ipcMain: {
      handle(k, fn) {
        handlers[k] = fn;
      },
      on(k, fn) {
        handlers[k] = fn;
      },
    },
    BrowserWindow: class {
      constructor() {
        hudWin = this;
        this.webContents = {
          mainFrame: {},
          send() {},
          focus() {
            trace.push(["wc.focus"]);
          },
          setWindowOpenHandler() {},
          on() {},
        };
      }
      isDestroyed() {
        return false;
      }
      getBounds() {
        return { ...bounds };
      }
      setBounds(next) {
        bounds = { ...next };
        trace.push(["hud.setBounds", next.width, next.height]);
      }
      setFocusable(v) {
        trace.push(["hud.setFocusable", v]);
      }
      show() {
        trace.push(["hud.show"]);
      }
      showInactive() {
        trace.push(["hud.showInactive"]);
      }
      focus() {
        trace.push(["hud.focus"]);
      }
      blur() {
        trace.push(["hud.blur"]);
      }
      setAlwaysOnTop() {}
      setVisibleOnAllWorkspaces() {}
      setContentProtection() {}
      loadURL(u) {
        this.webContents.mainFrame.url = u;
      }
      once() {}
      on() {}
    },
  };
  const modules = {
    electron,
    "node:path": path,
    "node:crypto": { randomBytes: () => Buffer.from("0123456789abcdef0123456789abcdef") },
    "node:child_process": { spawn: () => ({ once() {}, kill() {} }) },
    "node:net": {
      createServer: () => ({
        unref() {},
        on() {},
        listen(_p, _h, cb) {
          cb();
        },
        address: () => ({ port: 8000 }),
        close: (cb) => cb?.(),
      }),
    },
    "node:fs": { mkdirSync() {}, existsSync: () => false },
    "node:http": {
      request: () => ({ on() {}, end() {} }),
      get(_u, _o, cb) {
        const obj = { ok: true, service: "mysky-ui", runtime: "virtual" };
        cb({
          statusCode: 200,
          on(k, fn) {
            if (k === "data") fn(Buffer.from(JSON.stringify(obj)));
            if (k === "end") fn();
          },
        });
        return { on() {} };
      },
    },
  };
  vm.runInNewContext(source, {
    require: (k) => modules[k],
    process: {
      env: {
        MYSKY_VIRTUAL: "1",
        MYSKY_UI_HTTP: "http://127.0.0.1:8000",
        MYSKY_UI_TOKEN: "tok",
        MYSKY_ELECTRON_DATA: "/tmp/mysky-isolated-data",
      },
      platform: "darwin",
    },
    console: { log() {}, error() {} },
    __dirname: "/fixture/desktop/electron",
    URL,
    Buffer,
    setTimeout,
  });
  await boot;

  const ev = { sender: hudWin.webContents, senderFrame: hudWin.webContents.mainFrame };
  trace.length = 0;

  // Expanding resizes bounds FIRST, then steals focus atomically.
  const okExpand = handlers["hud:set-layout-async"](ev, {
    expanded: true,
    width: 392,
    height: 90,
    focus: true,
    epoch: 2,
  });
  assert.equal(okExpand, true);
  const setBoundsIdx = trace.findIndex((t) => t[0] === "hud.setBounds");
  const focusIdx = trace.findIndex((t) => t[0] === "app.focus");
  assert.ok(setBoundsIdx >= 0 && focusIdx > setBoundsIdx);

  // Identical bounds are deduplicated (zero redundant setBounds).
  trace.length = 0;
  handlers["hud:set-layout-async"](ev, {
    expanded: true,
    width: 392,
    height: 90,
    epoch: 2,
  });
  assert.equal(trace.some((t) => t[0] === "hud.setBounds"), false);

  // Stale epoch collapse is ignored.
  trace.length = 0;
  const stale = handlers["hud:set-layout-async"](ev, {
    expanded: false,
    width: 96,
    height: 50,
    releaseFocus: true,
    epoch: 1,
  });
  assert.equal(stale, false);
  assert.deepEqual(trace, []);

  // Current epoch collapse shrinks bounds and yields macOS focus without hud.blur() twitch.
  trace.length = 0;
  const okCollapse = handlers["hud:set-layout-async"](ev, {
    expanded: false,
    width: 96,
    height: 50,
    releaseFocus: true,
    epoch: 3,
  });
  assert.equal(okCollapse, true);
  assert.deepEqual(trace, [
    ["hud.setBounds", 96, 50],
    ["hud.setFocusable", false],
    ["app.hide"],
    ["hud.showInactive"],
  ]);
});

test("deriveHudVisualTone covers all HUD atmosphere states with strict priority and no stale error/done bleed", () => {
  const activeStatus = {
    state: "running",
    active: true,
    goal: "打开浏览器",
    step: 2,
    runtime: "desktop",
    gateway_url: "http://127.0.0.1:8000",
    work_mode: "continuous",
    confirmation: null,
  };
  const idleStatus = { ...activeStatus, state: "idle", active: false };
  const confirmReq = { request_id: "req-1", describe: "click", reason: "risky" };

  assert.equal(
    deriveHudVisualTone({
      connected: false,
      confirmReq,
      voiceActive: true,
      engineState: "running",
      status: activeStatus,
      hasPendingStart: true,
    }),
    "offline",
  );
  assert.equal(
    deriveHudVisualTone({
      connected: true,
      confirmReq,
      voiceActive: true,
      engineState: "running",
      status: { ...activeStatus, barge_in: true },
      hasPendingStart: false,
    }),
    "confirm",
  );
  assert.equal(
    deriveHudVisualTone({
      connected: true,
      confirmReq: null,
      voiceActive: true,
      engineState: "running",
      status: { ...activeStatus, barge_in: true },
      hasPendingStart: false,
    }),
    "barge_in",
  );
  assert.equal(
    deriveHudVisualTone({
      connected: true,
      confirmReq: null,
      voiceActive: true,
      engineState: "running",
      status: activeStatus,
      hasPendingStart: false,
    }),
    "listening",
  );
  assert.equal(
    deriveHudVisualTone({
      connected: true,
      confirmReq: null,
      voiceActive: false,
      engineState: "waiting_user",
      status: { ...activeStatus, state: "waiting_user" },
      hasPendingStart: false,
    }),
    "waiting",
  );
  assert.equal(
    deriveHudVisualTone({
      connected: true,
      confirmReq: null,
      voiceActive: false,
      engineState: "running",
      status: activeStatus,
      hasPendingStart: false,
      noticeKind: "error",
      toastText: "上一次错误",
      toastTone: "error",
    }),
    "running",
  );
  // Idle error cues surface `error`; stale toastTone="error" with empty toastText must NOT stick.
  assert.equal(
    deriveHudVisualTone({
      connected: true,
      confirmReq: null,
      voiceActive: false,
      engineState: "idle",
      status: idleStatus,
      hasPendingStart: false,
      dispatchError: "连接已断开",
    }),
    "error",
  );
  assert.equal(
    deriveHudVisualTone({
      connected: true,
      confirmReq: null,
      voiceActive: false,
      engineState: "idle",
      status: idleStatus,
      hasPendingStart: false,
      toastText: "",
      toastTone: "error",
    }),
    "idle",
  );
  // Fresh completion with active info toast surfaces `done`, then returns to `idle` once cleared.
  assert.equal(
    deriveHudVisualTone({
      connected: true,
      confirmReq: null,
      voiceActive: false,
      engineState: "idle",
      status: idleStatus,
      hasPendingStart: false,
      noticeKind: "done",
      toastText: "已完成",
      toastTone: "info",
    }),
    "done",
  );
  assert.equal(
    deriveHudVisualTone({
      connected: true,
      confirmReq: null,
      voiceActive: false,
      engineState: "idle",
      status: idleStatus,
      hasPendingStart: false,
      noticeKind: "done",
      toastText: "",
      toastTone: "info",
    }),
    "idle",
  );
});

test("audio level damping uses fast attack / exponential decay and bounded 5-bar scales", () => {
  // Fast attack vs slower exponential decay over equal magnitude jumps
  const afterAttack = smoothAudioLevel(0, 0.2);
  const afterDecay = smoothAudioLevel(1, 0);
  assert.ok(afterAttack > 0.5, `expected fast attack > 0.5, got ${afterAttack}`);
  assert.ok(afterDecay > 0.7 && afterDecay < 0.85, `expected smooth decay in (0.7,0.85), got ${afterDecay}`);

  // Repeated silence converges cleanly to exact 0 without subnormal drift
  let level = 0.9;
  for (let i = 0; i < 40; i += 1) {
    level = smoothAudioLevel(level, 0);
  }
  assert.equal(level, 0);

  // Non-finite or out-of-range values clamp safely
  assert.equal(smoothAudioLevel(Number.NaN, Number.POSITIVE_INFINITY), 0);
  assert.ok(smoothAudioLevel(0.5, 10) <= 1);

  const liveScales = computeLevelBarScales(0.85, false);
  assert.equal(liveScales.length, 5);
  for (const s of liveScales) {
    assert.ok(Number.isFinite(s) && s >= 0.24 && s <= 1, `scale out of bounds: ${s}`);
  }
  assert.ok(liveScales[2] > liveScales[0] && liveScales[2] > liveScales[4]);

  const connScales = computeLevelBarScales(0, true);
  assert.equal(connScales.length, 5);
  assert.ok(connScales[2] > connScales[0]);
});

test("desktop motion tokens, timing invariants, reduced-motion guards, and wave-bar wiring hold", () => {
  // Collapse transition must finish before Electron window bounds shrink timer fires.
  assert.ok(HUD_MOTION_TIMINGS.collapseMs < HUD_MOTION_TIMINGS.windowShrinkDelayMs);
  assert.ok(HUD_MOTION_TIMINGS.bodyRevealDelayMs < HUD_MOTION_TIMINGS.expandMs);

  const readSrc = (rel) => fs.readFileSync(new URL(rel, import.meta.url), "utf8");
  const motionCss = readSrc("../src/shared/motion.css");
  const hudCss = readSrc("../src/hud/styles.css");
  const overlayCss = readSrc("../src/overlay/styles.css");
  const traceCss = readSrc("../src/trace/styles.css");
  const settingsCss = readSrc("../src/settings/styles.css");
  const glyphsTsx = readSrc("../src/hud/Glyphs.tsx");

  for (const token of [
    "--ms-ease-quart",
    "--ms-ease-out",
    "--ms-ease-glide",
    "--ms-ease-spring",
    "--ms-dur-morph",
    "--ms-dur-collapse",
    "--ms-dur-pulse",
  ]) {
    assert.ok(motionCss.includes(token), `missing shared motion token: ${token}`);
  }

  for (const [name, css] of [
    ["motion.css", motionCss],
    ["hud/styles.css", hudCss],
    ["overlay/styles.css", overlayCss],
    ["trace/styles.css", traceCss],
    ["settings/styles.css", settingsCss],
  ]) {
    assert.ok(
      css.includes("@media (prefers-reduced-motion: reduce)"),
      `${name} must declare prefers-reduced-motion fallback`,
    );
  }

  for (const entry of [
    "../src/hud/main.tsx",
    "../src/overlay/main.tsx",
    "../src/trace/main.tsx",
    "../src/settings/main.tsx",
  ]) {
    assert.ok(readSrc(entry).includes('../shared/motion.css'), `${entry} must import shared/motion.css`);
  }

  // Regression guard: overlay keyframes must remain compositor-only (no layout reflow properties).
  const overlayKeyframes = overlayCss.match(/@keyframes\s+[^{]+\{[\s\S]*?\n\}/g) ?? [];
  assert.ok(overlayKeyframes.length >= 4);
  assert.equal(/height|margin|padding/.test(overlayKeyframes.join("\n")), false);

  // Regression guard: LevelBars must apply `.ms-wave-bar` so CSS styles & connecting waves take effect.
  assert.ok(glyphsTsx.includes('className="ms-wave-bar"'));

  // Regression guard: trace fresh-item keyframes must stay compositor-only (no height/max-height animation).
  const cardKf = traceCss.match(/@keyframes traceCardEnter\s*\{[\s\S]*?\n\}/)?.[0] ?? "";
  const rowKf = traceCss.match(/@keyframes traceRowEnter\s*\{[\s\S]*?\n\}/)?.[0] ?? "";
  assert.ok(cardKf.length > 0 && rowKf.length > 0);
  assert.equal(/height|margin|padding/.test(cardKf + rowKf), false);

  // Regression guard: TraceApp connects as a read-only observer and checks disposed after fetch.
  const traceTsx = readSrc("../src/trace/TraceApp.tsx");
  assert.ok(traceTsx.includes("{ observer: true }"));
  assert.ok(traceTsx.includes("await syncTracesSnapshot(httpBase, uiToken);\n      if (disposed) return;"));

  // Regression guard: createHudWindow resets clientFocusEpoch so recreated HUD accepts epoch 1.
  const mainCjs = readSrc("../electron/main.cjs");
  assert.ok(mainCjs.includes("shell.clientFocusEpoch = 0;"));
});

test("macOS fixed HUD canvas avoids setBounds jitter on expand/collapse and toggles click-through safely", async () => {
  // 1) Pure pointer hit-test helper for interactive HUD regions.
  const regions = [
    { left: 310, top: 256, right: 386, bottom: 294 }, // compact pill
    { left: 10, top: 180, right: 386, bottom: 248 }, // sheet
    { left: 0, top: 0, right: 0, bottom: 0 }, // hidden empty rect
  ];
  assert.equal(isPointInHudRegions(350, 275, regions), true);
  assert.equal(isPointInHudRegions(306, 275, regions), true); // inside 4px entry halo
  assert.equal(isPointInHudRegions(305, 275, regions), false); // transparent canvas
  assert.equal(isPointInHudRegions(120, 40, regions), false);
  assert.equal(isPointInHudRegions(200, 210, regions), true); // inside sheet
  assert.equal(isPointInHudRegions(Number.NaN, 275, regions), false);

  // 2) Electron main.cjs on darwin with setIgnoreMouseEvents keeps fixed 392x300 canvas.
  const source = fs.readFileSync(new URL("../electron/main.cjs", import.meta.url), "utf8");
  const trace = [];
  const handlers = {};
  const winEvents = {};
  let boot;
  let hudWin = null;
  let bounds = null;
  let cursorPoint = { x: 100, y: 100 };
  let menuCallback = null;
  const sentMessages = [];
  const displays = [
    { workArea: { width: 1470, height: 855, x: 0, y: 25 } },
    { workArea: { width: 1920, height: 1055, x: 1470, y: 25 } },
  ];

  const electron = {
    app: {
      setPath() {},
      focus(opts) {
        trace.push(["app.focus", opts]);
      },
      hide() {
        trace.push(["app.hide"]);
      },
      whenReady() {
        return {
          then(fn) {
            return {
              catch(err) {
                boot = fn().catch(err);
              },
            };
          },
        };
      },
      on() {},
      quit() {},
    },
    screen: {
      getPrimaryDisplay: () => displays[0],
      getAllDisplays: () => displays,
      getDisplayMatching: (rect) => {
        const cx = rect.x + rect.width / 2;
        const cy = rect.y + rect.height / 2;
        let best = displays[0];
        let bestDist = Infinity;
        for (const d of displays) {
          const wa = d.workArea;
          const dx = cx < wa.x ? wa.x - cx : cx > wa.x + wa.width ? cx - (wa.x + wa.width) : 0;
          const dy = cy < wa.y ? wa.y - cy : cy > wa.y + wa.height ? cy - (wa.y + wa.height) : 0;
          const dist = dx * dx + dy * dy;
          if (dist < bestDist) {
            bestDist = dist;
            best = d;
          }
        }
        return best;
      },
      getDisplayNearestPoint: (pt) => {
        let best = displays[0];
        let bestDist = Infinity;
        for (const d of displays) {
          const wa = d.workArea;
          const dx = pt.x < wa.x ? wa.x - pt.x : pt.x > wa.x + wa.width ? pt.x - (wa.x + wa.width) : 0;
          const dy = pt.y < wa.y ? wa.y - pt.y : pt.y > wa.y + wa.height ? pt.y - (wa.y + wa.height) : 0;
          const dist = dx * dx + dy * dy;
          if (dist < bestDist) {
            bestDist = dist;
            best = d;
          }
        }
        return best;
      },
      getCursorScreenPoint: () => ({ ...cursorPoint }),
    },
    dialog: { showErrorBox() {} },
    globalShortcut: { register: () => true },
    Menu: {
      buildFromTemplate: () => ({
        popup(opts) {
          menuCallback = opts?.callback ?? null;
        },
      }),
    },
    ipcMain: {
      handle(k, fn) {
        handlers[k] = fn;
      },
      on(k, fn) {
        handlers[k] = fn;
      },
    },
    BrowserWindow: class {
      constructor(opts) {
        hudWin = this;
        bounds = { x: opts.x, y: opts.y, width: opts.width, height: opts.height };
        this.webContents = {
          mainFrame: {},
          send(channel, payload) {
            sentMessages.push([channel, payload]);
          },
          focus() {
            trace.push(["wc.focus"]);
          },
          setWindowOpenHandler() {},
          on() {},
        };
      }
      isDestroyed() {
        return false;
      }
      getBounds() {
        return { ...bounds };
      }
      setBounds(next) {
        bounds = { ...next };
        trace.push(["hud.setBounds", next.x, next.y, next.width, next.height]);
      }
      setPosition(x, y) {
        bounds = { ...bounds, x, y };
        trace.push(["hud.setPosition", x, y]);
      }
      setIgnoreMouseEvents(ignore, opts) {
        trace.push(["hud.setIgnoreMouseEvents", ignore, Boolean(opts?.forward)]);
      }
      setFocusable(v) {
        trace.push(["hud.setFocusable", v]);
      }
      show() {
        trace.push(["hud.show"]);
      }
      showInactive() {
        trace.push(["hud.showInactive"]);
      }
      focus() {
        trace.push(["hud.focus"]);
      }
      blur() {
        trace.push(["hud.blur"]);
      }
      setAlwaysOnTop() {}
      setVisibleOnAllWorkspaces() {}
      setContentProtection() {}
      loadURL(u) {
        this.webContents.mainFrame.url = u;
      }
      once(evName, fn) {
        winEvents[evName] = fn;
      }
      on() {}
    },
  };
  const modules = {
    electron,
    "node:path": path,
    "node:crypto": { randomBytes: () => Buffer.from("0123456789abcdef0123456789abcdef") },
    "node:child_process": { spawn: () => ({ once() {}, kill() {} }) },
    "node:net": {
      createServer: () => ({
        unref() {},
        on() {},
        listen(_p, _h, cb) {
          cb();
        },
        address: () => ({ port: 8000 }),
        close: (cb) => cb?.(),
      }),
    },
    "node:fs": { mkdirSync() {}, existsSync: () => false },
    "node:http": {
      request: () => ({ on() {}, end() {} }),
      get(_u, _o, cb) {
        const obj = { ok: true, service: "mysky-ui", runtime: "virtual" };
        cb({
          statusCode: 200,
          on(k, fn) {
            if (k === "data") fn(Buffer.from(JSON.stringify(obj)));
            if (k === "end") fn();
          },
        });
        return { on() {} };
      },
    },
  };
  vm.runInNewContext(source, {
    require: (k) => modules[k],
    process: {
      env: {
        MYSKY_VIRTUAL: "1",
        MYSKY_UI_HTTP: "http://127.0.0.1:8000",
        MYSKY_UI_TOKEN: "tok",
        MYSKY_ELECTRON_DATA: "/tmp/mysky-isolated-data",
      },
      platform: "darwin",
    },
    console: { log() {}, error() {} },
    __dirname: "/fixture/desktop/electron",
    URL,
    Buffer,
    setTimeout,
  });
  await boot;

  // Initial fixed canvas is anchored bottom-right at 392x300 with click-through enabled.
  assert.deepEqual(bounds, { x: 1058, y: 560, width: 392, height: 300 });
  assert.deepEqual(trace, [["hud.setIgnoreMouseEvents", true, true]]);

  // ready-to-show shows inactive and re-asserts click-through.
  trace.length = 0;
  winEvents["ready-to-show"]?.();
  assert.deepEqual(trace, [
    ["hud.showInactive"],
    ["hud.setIgnoreMouseEvents", true, true],
  ]);

  const ev = { sender: hudWin.webContents, senderFrame: hudWin.webContents.mainFrame };
  const badEv = { sender: {}, senderFrame: hudWin.webContents.mainFrame };

  // Unauthorized sender cannot toggle click-through.
  trace.length = 0;
  handlers["hud:set-ignore-mouse"](badEv, false);
  assert.deepEqual(trace, []);

  // Hovering pill disables click-through (deduplicated).
  handlers["hud:set-ignore-mouse"](ev, false);
  handlers["hud:set-ignore-mouse"](ev, false);
  assert.deepEqual(trace, [["hud.setIgnoreMouseEvents", false, false]]);

  // Expanding makes ZERO setBounds calls while stealing focus cleanly.
  trace.length = 0;
  assert.equal(
    handlers["hud:set-layout-async"](ev, {
      expanded: true,
      width: 392,
      height: 90,
      focus: true,
      epoch: 1,
    }),
    true,
  );
  assert.equal(trace.some((t) => t[0] === "hud.setBounds"), false);
  assert.ok(trace.some((t) => t[0] === "app.focus"));

  // Collapsing back to compact makes ZERO setBounds/blur calls and re-applies click-through after showInactive.
  handlers["hud:set-ignore-mouse"](ev, true);
  trace.length = 0;
  assert.equal(
    handlers["hud:set-layout-async"](ev, {
      expanded: false,
      width: 96,
      height: 50,
      releaseFocus: true,
      epoch: 2,
    }),
    true,
  );
  assert.equal(trace.some((t) => t[0] === "hud.setBounds"), false);
  assert.deepEqual(trace, [
    ["hud.setFocusable", false],
    ["app.hide"],
    ["hud.showInactive"],
    ["hud.setIgnoreMouseEvents", true, true],
  ]);

  // Redundant release while unfocused on darwin also avoids hud.blur() shrink/fade twitch.
  trace.length = 0;
  handlers["hud:release-focus"](ev, { epoch: 2 });
  assert.deepEqual(trace, [["hud.setFocusable", false]]);

  // Native context menu dismissal restores click-through if cursor moved outside HUD bounds
  // AND notifies renderer with live cursor coordinates (covering transparent-area dismissal too).
  handlers["hud:set-ignore-mouse"](ev, false);
  trace.length = 0;
  sentMessages.length = 0;
  handlers["hud:show-menu"](ev, { recording: false, active: false });
  cursorPoint = { x: 100, y: 100 };
  menuCallback?.();
  assert.deepEqual(trace, [["hud.setIgnoreMouseEvents", true, true]]);
  assert.deepEqual(JSON.parse(JSON.stringify(sentMessages)), [
    ["hud:sync-mouse-passthrough", { inside: false, clientX: -958, clientY: -460 }],
  ]);

  // Menu dismissed over transparent area inside HUD bounds forwards local coords to renderer for re-hit-test.
  handlers["hud:set-ignore-mouse"](ev, false);
  trace.length = 0;
  sentMessages.length = 0;
  handlers["hud:show-menu"](ev, { recording: false, active: false });
  cursorPoint = { x: bounds.x + 120, y: bounds.y + 40 };
  menuCallback?.();
  assert.deepEqual(JSON.parse(JSON.stringify(sentMessages)), [
    ["hud:sync-mouse-passthrough", { inside: true, clientX: 120, clientY: 40 }],
  ]);

  // Dragging collapsed pill can reach top-left visible edge (x=8, y=33) instead of canvas-edge (318, 264).
  handlers["hud:move-by"](ev, { dx: -2000, dy: -2000 });
  assert.equal(bounds.x + bounds.width, 8 + 96);
  assert.equal(bounds.y + bounds.height, 25 + 8 + 50);

  // Expanding while parked at top-left clamps visible 392x90 panel completely inside workArea.
  handlers["hud:set-layout-async"](ev, {
    expanded: true,
    width: 392,
    height: 90,
    focus: true,
    epoch: 3,
  });
  assert.equal(bounds.x, 8);
  assert.equal(bounds.y + bounds.height, 25 + 8 + 90);

  // Collapsing returns to top-left parking spot cleanly, and dragging right crosses into Display 2.
  handlers["hud:set-layout-async"](ev, {
    expanded: false,
    width: 96,
    height: 50,
    releaseFocus: true,
    epoch: 4,
  });
  assert.equal(bounds.x + bounds.width, 8 + 96);
  handlers["hud:move-by"](ev, { dx: 1360, dy: 200 }); // near Display 1 right seam (1464)
  handlers["hud:move-by"](ev, { dx: 20, dy: 0 }); // crosses seam into Display 2 smoothly
  assert.ok(bounds.x + bounds.width > 1470, `expected anchorRight > 1470, got ${bounds.x + bounds.width}`);

  // Regression: dragging down into taller Display 2's overhang below Display 1 and back left
  // must stay inside Display 2 (never escape into off-screen dead zone under shorter Display 1).
  const stepDrag = (targetRight, targetBottom) => {
    for (let i = 0; i < 600; i += 1) {
      const curR = bounds.x + bounds.width;
      const curB = bounds.y + bounds.height;
      const dx = Math.max(-8, Math.min(8, targetRight - curR));
      const dy = Math.max(-8, Math.min(8, targetBottom - curB));
      if (dx === 0 && dy === 0) break;
      handlers["hud:move-by"](ev, { dx, dy });
    }
  };
  stepDrag(1850, 835);
  stepDrag(3382, 1040);
  stepDrag(1470, 1040);
  const visLeft = bounds.x + bounds.width - 96;
  const visRight = bounds.x + bounds.width;
  const visTop = bounds.y + bounds.height - 50;
  const visBottom = bounds.y + bounds.height;
  assert.ok(visLeft >= 1470 + 8 && visRight <= 3390 - 8, `expected x inside Display 2, got [${visLeft}..${visRight}]`);
  assert.ok(visTop >= 25 + 8 && visBottom <= 1080 - 8, `expected y inside Display 2, got [${visTop}..${visBottom}]`);
});

test("macOS HUD release with Settings visible focuses Settings on ordinary collapse but yields to external target on task handoff", async () => {
  const source = fs.readFileSync(new URL("../electron/main.cjs", import.meta.url), "utf8");
  const trace = [];
  const handlers = {};
  let boot;
  let hudWin = null;
  let settingsWin = null;
  let lastMenuItems = [];

  const electron = {
    app: {
      setPath() {},
      focus(opts) {
        trace.push(["app.focus", opts]);
      },
      hide() {
        trace.push(["app.hide"]);
      },
      whenReady() {
        return {
          then(fn) {
            return {
              catch(err) {
                boot = fn().catch(err);
              },
            };
          },
        };
      },
      on() {},
      quit() {},
    },
    screen: {
      getPrimaryDisplay: () => ({ workArea: { width: 1470, height: 855, x: 0, y: 25 } }),
      getDisplayMatching: () => ({ workArea: { width: 1470, height: 855, x: 0, y: 25 } }),
      getAllDisplays: () => [{ workArea: { width: 1470, height: 855, x: 0, y: 25 } }],
      getDisplayNearestPoint: () => ({ workArea: { width: 1470, height: 855, x: 0, y: 25 } }),
    },
    dialog: { showErrorBox() {} },
    globalShortcut: { register: () => true },
    Menu: {
      buildFromTemplate(items) {
        lastMenuItems = items;
        return { popup() {} };
      },
    },
    ipcMain: {
      handle(k, fn) {
        handlers[k] = fn;
      },
      on(k, fn) {
        handlers[k] = fn;
      },
    },
    BrowserWindow: class {
      constructor(opts) {
        this._kind = !hudWin ? "hud" : "settings";
        if (this._kind === "hud") hudWin = this;
        else settingsWin = this;
        this._visible = true;
        this._bounds = { x: opts.x || 0, y: opts.y || 0, width: opts.width, height: opts.height };
        this.webContents = {
          mainFrame: {},
          send() {},
          focus() {
            trace.push([`${this._kind}.wc.focus`]);
          },
          setWindowOpenHandler() {},
          on() {},
        };
      }
      isDestroyed() {
        return false;
      }
      isVisible() {
        return this._visible;
      }
      isMinimized() {
        return false;
      }
      getBounds() {
        return { ...this._bounds };
      }
      setBounds(next) {
        this._bounds = { ...next };
      }
      setIgnoreMouseEvents(ignore, opts) {
        trace.push([`${this._kind}.setIgnoreMouseEvents`, ignore, Boolean(opts?.forward)]);
      }
      setFocusable(v) {
        trace.push([`${this._kind}.setFocusable`, v]);
      }
      show() {
        this._visible = true;
        trace.push([`${this._kind}.show`]);
      }
      showInactive() {
        this._visible = true;
        trace.push([`${this._kind}.showInactive`]);
      }
      focus() {
        trace.push([`${this._kind}.focus`]);
      }
      blur() {
        trace.push([`${this._kind}.blur`]);
      }
      setAlwaysOnTop() {}
      setVisibleOnAllWorkspaces() {}
      setContentProtection() {}
      loadURL(u) {
        this.webContents.mainFrame.url = u;
      }
      once() {}
      on() {}
    },
  };
  const modules = {
    electron,
    "node:path": path,
    "node:crypto": { randomBytes: () => Buffer.from("0123456789abcdef0123456789abcdef") },
    "node:child_process": { spawn: () => ({ once() {}, kill() {} }) },
    "node:net": {
      createServer: () => ({
        unref() {},
        on() {},
        listen(_p, _h, cb) {
          cb();
        },
        address: () => ({ port: 8000 }),
        close: (cb) => cb?.(),
      }),
    },
    "node:fs": { mkdirSync() {}, existsSync: () => false },
    "node:http": {
      request: () => ({ on() {}, end() {} }),
      get(_u, _o, cb) {
        const obj = { ok: true, service: "mysky-ui", runtime: "virtual" };
        cb({
          statusCode: 200,
          on(k, fn) {
            if (k === "data") fn(Buffer.from(JSON.stringify(obj)));
            if (k === "end") fn();
          },
        });
        return { on() {} };
      },
    },
  };
  vm.runInNewContext(source, {
    require: (k) => modules[k],
    process: {
      env: {
        MYSKY_VIRTUAL: "1",
        MYSKY_UI_HTTP: "http://127.0.0.1:8000",
        MYSKY_UI_TOKEN: "tok",
        MYSKY_ELECTRON_DATA: "/tmp/mysky-isolated-data",
      },
      platform: "darwin",
    },
    console: { log() {}, error() {} },
    __dirname: "/fixture/desktop/electron",
    URL,
    Buffer,
    setTimeout,
  });
  await boot;

  const ev = { sender: hudWin.webContents, senderFrame: hudWin.webContents.mainFrame };
  // Open Preferences window via HUD menu so settingsVisible === true.
  handlers["hud:show-menu"](ev, { recording: false, active: false });
  const prefItem = lastMenuItems.find((i) => i.label && i.label.includes("偏好设置"));
  assert.ok(prefItem, "expected Preferences menu item");
  prefItem.click();
  assert.ok(settingsWin && settingsWin.isVisible());

  // 1) Ordinary collapse (yieldToExternal omitted/false): keeps Settings open, focuses Settings, no app.hide(), no hud.blur().
  handlers["hud:focus"](ev, { epoch: 1 });
  trace.length = 0;
  handlers["hud:set-layout-async"](ev, {
    expanded: false,
    width: 96,
    height: 50,
    releaseFocus: true,
    epoch: 2,
  });
  assert.deepEqual(trace, [
    ["hud.setFocusable", false],
    ["settings.focus"],
  ]);

  // 2) Task handoff (yieldToExternal: true, e.g. startGoal / steerGoal / confirm approval):
  // MUST NOT focus Settings; MUST hide app and restore external target focus cleanly without hud.blur().
  handlers["hud:focus"](ev, { epoch: 3 });
  trace.length = 0;
  const syncEv = { ...ev, returnValue: undefined };
  handlers["hud:set-layout"](syncEv, {
    expanded: false,
    width: 96,
    height: 50,
    releaseFocus: true,
    yieldToExternal: true,
    epoch: 4,
  });
  assert.equal(syncEv.returnValue, true);
  assert.equal(trace.some((t) => t[0] === "settings.focus"), false);
  assert.equal(trace.some((t) => t[0] === "hud.blur"), false);
  assert.deepEqual(trace, [
    ["hud.setFocusable", false],
    ["app.hide"],
    ["hud.showInactive"],
    ["hud.setIgnoreMouseEvents", true, true],
  ]);
});

test("voice activity phase, quantization, and screen overlay helpers handle coordinates, traces, and captions cleanly", () => {
  assert.equal(quantizeAudioLevel(-0.2), 0);
  assert.equal(quantizeAudioLevel(Number.NaN), 0);
  assert.equal(quantizeAudioLevel(0.126), 0.13);
  assert.equal(quantizeAudioLevel(1.4), 1);

  assert.equal(
    deriveVoiceActivityPhase({
      micOn: false,
      micStarting: false,
      isBargeIn: false,
      userSpeaking: false,
      hasLivePartial: false,
    }),
    "off",
  );
  assert.equal(
    deriveVoiceActivityPhase({
      micOn: false,
      micStarting: true,
      isBargeIn: false,
      userSpeaking: false,
      hasLivePartial: false,
    }),
    "connecting",
  );
  assert.equal(
    deriveVoiceActivityPhase({
      micOn: true,
      micStarting: false,
      isBargeIn: false,
      userSpeaking: false,
      hasLivePartial: false,
    }),
    "listening",
  );
  assert.equal(
    deriveVoiceActivityPhase({
      micOn: true,
      micStarting: false,
      isBargeIn: false,
      userSpeaking: true,
      hasLivePartial: false,
    }),
    "speaking",
  );
  assert.equal(
    deriveVoiceActivityPhase({
      micOn: true,
      micStarting: false,
      isBargeIn: false,
      userSpeaking: false,
      hasLivePartial: true,
    }),
    "speaking",
  );
  assert.equal(
    deriveVoiceActivityPhase({
      micOn: true,
      micStarting: false,
      isBargeIn: true,
      userSpeaking: true,
      hasLivePartial: true,
    }),
    "barge_in",
  );

  // Coordinate projection mirrors NormCoord.to_display_xy.
  assert.deepEqual(normToViewportPoint(0, 0, 1280, 720), { x: 0, y: 0 });
  assert.deepEqual(normToViewportPoint(1000, 1000, 1280, 720), { x: 1279, y: 719 });
  assert.deepEqual(normToViewportPoint(500, 500, 1280, 720), { x: 640, y: 360 });
  assert.deepEqual(normToViewportPoint(-50, 1200, 1000, 500), { x: 0, y: 499 });
  assert.equal(normToViewportPoint(Number.NaN, 500, 1280, 720), null);
  assert.equal(normToViewportPoint(500, 500, 0, 720), null);

  assert.equal(inferScrollDirection(0, 120), "down");
  assert.equal(inferScrollDirection(0, -80), "up");
  assert.equal(inferScrollDirection(50, 10), "right");
  assert.equal(inferScrollDirection(-50, 10), "left");
  assert.equal(inferScrollDirection(0, 0), undefined);
  assert.equal(formatOverlayActionLabel("hotkey", { keys: ["cmd", "l"] }), "快捷键 cmd+l");
  assert.equal(formatOverlayActionLabel("scroll", { scrollDir: "up" }), "向上滚动");

  // TraceEvent -> OverlayEvent translation
  assert.deepEqual(
    extractOverlayActionFromTrace({
      id: 1,
      ts: 1,
      run_id: 1,
      kind: "step.proposal",
      step: 2,
      action: { action: "click", x: 320, y: 480 },
    }),
    {
      type: "pointer.action",
      action: "click",
      label: "点击",
      x: 320,
      y: 480,
      endX: undefined,
      endY: undefined,
      scrollDir: undefined,
      step: 2,
    },
  );
  assert.deepEqual(
    extractOverlayActionFromTrace({
      id: 2,
      ts: 2,
      run_id: 1,
      kind: "step.proposal",
      step: 3,
      action: { action: "drag", x: 100, y: 200, end_x: 600, end_y: 700 },
    }),
    {
      type: "pointer.action",
      action: "drag",
      label: "拖拽",
      x: 100,
      y: 200,
      endX: 600,
      endY: 700,
      scrollDir: undefined,
      step: 3,
    },
  );
  assert.deepEqual(
    extractOverlayActionFromTrace({
      id: 3,
      ts: 3,
      run_id: 1,
      kind: "step.proposal",
      step: 4,
      action: { action: "hotkey", keys: ["cmd", "k"] },
    }),
    {
      type: "pointer.action",
      action: "hotkey",
      label: "快捷键 cmd+k",
      step: 4,
    },
  );
  assert.equal(
    extractOverlayActionFromTrace({
      id: 4,
      ts: 4,
      run_id: 1,
      kind: "step.proposal",
      step: 5,
      action: { action: "wait", duration_ms: 500 },
    }),
    null,
  );
  assert.equal(
    extractOverlayActionFromTrace({
      id: 5,
      ts: 5,
      run_id: 1,
      kind: "step.result",
      step: 2,
      ok: true,
    }),
    null,
  );
  assert.deepEqual(
    extractOverlayActionFromTrace({
      id: 6,
      ts: 6,
      run_id: 1,
      kind: "step.result",
      step: 2,
      ok: false,
      blocked: true,
    }),
    {
      type: "pointer.result",
      ok: false,
      blocked: true,
      denied: false,
      step: 2,
    },
  );
  assert.deepEqual(
    extractOverlayActionFromTrace({
      id: 7,
      ts: 7,
      run_id: 1,
      kind: "run.end",
      completed: true,
    }),
    {
      type: "pointer.hide",
      delayMs: 1100,
    },
  );

  // AudioStreamHandle.setActive sends default streaming partial_interval_ms so live ASR partials work out of the box.
  assert.equal(DEFAULT_AUDIO_PARTIAL_INTERVAL_MS, 450);
  assert.equal(LOCAL_AUDIO_PARTIAL_INTERVAL_MS, 250);
  const OrigWS = globalThis.WebSocket;
  const sentAudioFrames = [];
  class FakeAudioWS {
    static OPEN = 1;
    constructor() {
      this.readyState = 1;
      this.bufferedAmount = 0;
    }
    send(data) {
      sentAudioFrames.push(data);
    }
    close() {}
  }
  globalThis.WebSocket = FakeAudioWS;
  try {
    const stream = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal() {},
      onUnavailable() {},
      onClose() {},
    });
    stream.setActive(false, false);
    stream.setActive(true, false, 0);
    stream.closeImmediate();
  } finally {
    globalThis.WebSocket = OrigWS;
  }
  assert.deepEqual(
    sentAudioFrames.map((raw) => JSON.parse(raw)),
    [
      { type: "state", active: false, tts_active: false, partial_interval_ms: 450 },
      { type: "state", active: true, tts_active: false, partial_interval_ms: 0 },
    ],
  );

  // Caption derivation priorities & equality check
  const idleCaption = deriveOverlayCaption({
    voiceActive: false,
    voicePhase: "off",
    isBargeIn: false,
    audioLevel: 0,
    livePartial: "",
    lastRecognized: "",
    voiceHint: "",
    notice: null,
    noticeText: "",
    confirmOpen: false,
  });
  assert.equal(idleCaption, null);

  const partialCaption = deriveOverlayCaption({
    voiceActive: true,
    voicePhase: "speaking",
    isBargeIn: false,
    audioLevel: 0.42,
    livePartial: "打开日历",
    lastRecognized: "",
    voiceHint: "",
    notice: null,
    noticeText: "",
    confirmOpen: false,
  });
  assert.deepEqual(partialCaption, {
    tone: "speaking",
    tag: "语音输入",
    text: "打开日历",
    showWave: true,
    audioLevel: 0.42,
    connecting: false,
  });
  assert.equal(
    overlayCaptionsEqual(partialCaption, { ...partialCaption, audioLevel: 0.428 }),
    true,
  );
  assert.equal(
    overlayCaptionsEqual(partialCaption, { ...partialCaption, audioLevel: 0.48 }),
    false,
  );

  // Confirm dialog suppresses bottom subtitle platter.
  assert.equal(
    deriveOverlayCaption({
      voiceActive: true,
      voicePhase: "speaking",
      isBargeIn: true,
      audioLevel: 0.5,
      livePartial: "停一下",
      lastRecognized: "",
      voiceHint: "",
      notice: null,
      noticeText: "",
      confirmOpen: true,
    }),
    null,
  );

  const askCaption = deriveOverlayCaption({
    voiceActive: false,
    voicePhase: "off",
    isBargeIn: false,
    audioLevel: 0,
    livePartial: "",
    lastRecognized: "",
    voiceHint: "",
    notice: { id: 1, kind: "ask", text: "请确认收件人邮箱", ok: true },
    noticeText: "请确认收件人邮箱",
    confirmOpen: false,
  });
  assert.equal(askCaption?.tone, "ask");
  assert.equal(askCaption?.tag, "AI 提问");
});

test("Electron main shell lazily creates click-through overlay window, toggles via menu, and binds voice hotkey", async () => {
  const source = fs.readFileSync(new URL("../electron/main.cjs", import.meta.url), "utf8");
  const handlers = {};
  const shortcuts = {};
  const screenHandlers = {};
  const windows = [];
  let lastMenuItems = [];
  let primaryDisplay = {
    bounds: { x: 0, y: 0, width: 1440, height: 900 },
    workArea: { x: 0, y: 25, width: 1440, height: 855 },
  };
  let boot;

  const electron = {
    app: {
      setPath() {},
      focus() {},
      hide() {},
      whenReady() {
        return {
          then(fn) {
            return {
              catch(err) {
                boot = fn().catch(err);
              },
            };
          },
        };
      },
      on() {},
      quit() {},
    },
    screen: {
      getPrimaryDisplay: () => primaryDisplay,
      on(evName, fn) {
        screenHandlers[evName] = fn;
      },
    },
    dialog: { showErrorBox() {} },
    globalShortcut: {
      register(accel, cb) {
        shortcuts[accel] = cb;
        return true;
      },
      unregisterAll() {},
    },
    Menu: {
      buildFromTemplate(items) {
        lastMenuItems = items;
        return { popup() {} };
      },
    },
    ipcMain: {
      handle(k, fn) {
        handlers[k] = fn;
      },
      on(k, fn) {
        handlers[k] = fn;
      },
    },
    BrowserWindow: class {
      constructor(opts) {
        this.opts = opts;
        this.bounds = { x: opts.x, y: opts.y, width: opts.width, height: opts.height };
        this.sent = [];
        this.ops = [];
        this._winEvents = {};
        this._wcEvents = {};
        this.webContents = {
          mainFrame: {},
          send: (ch, payload) => {
            this.sent.push([ch, payload]);
          },
          focus() {},
          setWindowOpenHandler() {},
          on: (k, fn) => {
            this._wcEvents[k] = fn;
          },
          once: (k, fn) => {
            this._wcEvents[k] = fn;
          },
        };
        windows.push(this);
      }
      isDestroyed() {
        return false;
      }
      getBounds() {
        return { ...this.bounds };
      }
      setBounds(next) {
        this.bounds = { ...next };
        this.ops.push(["setBounds", next]);
      }
      setIgnoreMouseEvents(ignore, opts) {
        this.ops.push(["setIgnoreMouseEvents", ignore, Boolean(opts?.forward)]);
      }
      setContentProtection(v) {
        this.ops.push(["setContentProtection", v]);
      }
      setAlwaysOnTop(v, level) {
        this.ops.push(["setAlwaysOnTop", v, level]);
      }
      setVisibleOnAllWorkspaces() {}
      setFocusable() {}
      show() {
        this.ops.push(["show"]);
      }
      showInactive() {
        this.ops.push(["showInactive"]);
      }
      hide() {
        this.ops.push(["hide"]);
      }
      focus() {}
      blur() {}
      loadURL(u) {
        this.loadedUrl = u;
        this.webContents.mainFrame.url = u;
      }
      once(k, fn) {
        this._winEvents[k] = fn;
      }
      on(k, fn) {
        this._winEvents[k] = fn;
      }
    },
  };

  const modules = {
    electron,
    "node:path": path,
    "node:crypto": { randomBytes: () => Buffer.from("0123456789abcdef0123456789abcdef") },
    "node:child_process": { spawn: () => ({ once() {}, kill() {} }) },
    "node:net": {
      createServer: () => ({
        unref() {},
        on() {},
        listen(_p, _h, cb) {
          cb();
        },
        address: () => ({ port: 8000 }),
        close: (cb) => cb?.(),
      }),
    },
    "node:fs": { mkdirSync() {}, existsSync: () => false },
    "node:http": {
      request: () => ({ on() {}, end() {} }),
      get(_u, _o, cb) {
        const obj = { ok: true, service: "mysky-ui", runtime: "virtual" };
        cb({
          statusCode: 200,
          on(k, fn) {
            if (k === "data") fn(Buffer.from(JSON.stringify(obj)));
            if (k === "end") fn();
          },
        });
        return { on() {} };
      },
    },
  };

  vm.runInNewContext(source, {
    require: (k) => modules[k],
    process: {
      env: {
        MYSKY_VIRTUAL: "1",
        MYSKY_UI_HTTP: "http://127.0.0.1:8000",
        MYSKY_UI_TOKEN: "tok",
        MYSKY_ELECTRON_DATA: "/tmp/mysky-isolated-data",
      },
      platform: "darwin",
    },
    console: { log() {}, error() {} },
    __dirname: "/fixture/desktop/electron",
    URL,
    Buffer,
    setTimeout,
  });
  await boot;

  // Cold boot creates only HUD; overlay stays lazy until needed.
  assert.equal(windows.length, 1);
  const hudWin = windows[0];
  assert.equal(hudWin.loadedUrl, "http://127.0.0.1:8000/hud.html");

  // Voice global shortcut notifies HUD renderer.
  assert.equal(typeof shortcuts["CommandOrControl+Shift+M"], "function");
  shortcuts["CommandOrControl+Shift+M"]();
  assert.deepEqual(hudWin.sent, [["hud:toggle-voice", undefined]]);

  const ev = { sender: hudWin.webContents, senderFrame: hudWin.webContents.mainFrame };
  const badEv = { sender: {}, senderFrame: hudWin.webContents.mainFrame };

  // Unauthorized sender & passive clear events do NOT create overlay.
  handlers["hud:overlay-event"](badEv, { type: "pointer.action", action: "click", label: "点击", x: 500, y: 500 });
  handlers["hud:overlay-event"](ev, { type: "overlay.reset" });
  handlers["hud:overlay-event"](ev, { type: "caption.clear" });
  assert.equal(windows.length, 1);

  // First active overlay event lazily builds the transparent click-through overlay window.
  const clickEv = { type: "pointer.action", action: "click", label: "点击", x: 300, y: 400 };
  handlers["hud:overlay-event"](ev, clickEv);
  assert.equal(windows.length, 2);
  const overlayWin = windows[1];
  assert.equal(overlayWin.loadedUrl, "http://127.0.0.1:8000/overlay.html");
  assert.equal(overlayWin.opts.focusable, false);
  assert.equal(overlayWin.opts.transparent, true);
  assert.ok(overlayWin.ops.some((op) => op[0] === "setIgnoreMouseEvents" && op[1] === true));
  assert.ok(overlayWin.ops.some((op) => op[0] === "setContentProtection" && op[1] === true));

  // Queued until did-finish-load, then flushed in order.
  assert.equal(overlayWin.sent.length, 0);
  overlayWin._winEvents["ready-to-show"]?.();
  overlayWin._wcEvents["did-finish-load"]?.();
  assert.deepEqual(JSON.parse(JSON.stringify(overlayWin.sent)), [["overlay:event", clickEv]]);

  // Display resize re-syncs overlay bounds.
  primaryDisplay = {
    bounds: { x: 0, y: 0, width: 1728, height: 1117 },
    workArea: { x: 0, y: 37, width: 1728, height: 1080 },
  };
  screenHandlers["display-metrics-changed"]?.();
  assert.deepEqual(overlayWin.bounds, { x: 0, y: 0, width: 1728, height: 1117 });

  // Menu toggle disables overlay (sends reset + hides) and ignores further events until re-enabled.
  overlayWin.sent.length = 0;
  overlayWin.ops.length = 0;
  handlers["hud:show-menu"](ev, { recording: false, active: false });
  const toggleItem = lastMenuItems.find((it) => it.label === "✓ 屏幕跟随动效与字幕");
  assert.ok(toggleItem, "expected overlay toggle menu item");
  toggleItem.click();
  assert.deepEqual(JSON.parse(JSON.stringify(overlayWin.sent)), [["overlay:event", { type: "overlay.reset" }]]);
  assert.ok(overlayWin.ops.some((op) => op[0] === "hide"));

  overlayWin.sent.length = 0;
  handlers["hud:overlay-event"](ev, clickEv);
  assert.equal(overlayWin.sent.length, 0);

  // Re-enabling via menu restores overlay and forwards new events.
  handlers["hud:show-menu"](ev, { recording: false, active: false });
  const enableItem = lastMenuItems.find((it) => it.label === "屏幕跟随动效与字幕");
  assert.ok(enableItem);
  enableItem.click();
  assert.ok(overlayWin.ops.some((op) => op[0] === "showInactive"));
  handlers["hud:overlay-event"](ev, clickEv);
  assert.deepEqual(JSON.parse(JSON.stringify(overlayWin.sent)), [["overlay:event", clickEv]]);
});

test("AudioStreamHandle.setActive sends partial_interval_ms when provided", () => {
  const sent = [];
  const origWs = globalThis.WebSocket;
  globalThis.WebSocket = class FakeWs {
    static OPEN = 1;
    readyState = 1;
    binaryType = "";
    send(data) {
      sent.push(JSON.parse(String(data)));
    }
    close() {}
  };
  try {
    const handle = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal() {},
      onUnavailable() {},
      onClose() {},
    });
    handle.setActive(false, false, DEFAULT_AUDIO_PARTIAL_INTERVAL_MS);
    handle.setActive(true, true, 0);
    handle.closeImmediate();
  } finally {
    globalThis.WebSocket = origWs;
  }
  assert.deepEqual(sent, [
    { type: "state", active: false, tts_active: false, partial_interval_ms: DEFAULT_AUDIO_PARTIAL_INTERVAL_MS },
    { type: "state", active: true, tts_active: true, partial_interval_ms: 0 },
  ]);
});

test("main.cjs toggles Trace click-through while running and yields Settings/Trace focus when collapsed", async () => {
  const source = fs.readFileSync(
    path.resolve(import.meta.dirname, "..", "electron", "main.cjs"),
    "utf8",
  );
  const handlers = {};
  const windows = [];
  const appOps = [];
  let focusedWindow = null;
  let boot = null;

  class MockBrowserWindow {
    static getFocusedWindow() {
      return focusedWindow;
    }
    constructor(opts) {
      this.opts = opts;
      this.bounds = { x: opts.x || 0, y: opts.y || 0, width: opts.width || 96, height: opts.height || 50 };
      this.focused = false;
      this.visible = Boolean(opts.show);
      this.sent = [];
      this.ops = [];
      this._winEvents = {};
      this._wcEvents = {};
      this.webContents = {
        mainFrame: {},
        send: (ch, payload) => {
          this.sent.push([ch, payload]);
        },
        focus() {},
        setWindowOpenHandler() {},
        on: (k, fn) => {
          this._wcEvents[k] = fn;
        },
        once: (k, fn) => {
          this._wcEvents[k] = fn;
        },
      };
      windows.push(this);
    }
    isDestroyed() {
      return false;
    }
    isFocused() {
      return this.focused;
    }
    isVisible() {
      return this.visible;
    }
    isMinimized() {
      return false;
    }
    getBounds() {
      return { ...this.bounds };
    }
    setBounds(next) {
      this.bounds = { ...next };
    }
    setPosition(x, y) {
      this.bounds.x = x;
      this.bounds.y = y;
    }
    setIgnoreMouseEvents(ignore, opts) {
      this.ops.push(["setIgnoreMouseEvents", Boolean(ignore), Boolean(opts?.forward)]);
    }
    setContentProtection() {}
    setAlwaysOnTop() {}
    setVisibleOnAllWorkspaces() {}
    setFocusable() {}
    show() {
      this.visible = true;
      this.ops.push(["show"]);
    }
    showInactive() {
      this.visible = true;
      this.ops.push(["showInactive"]);
    }
    hide() {
      this.visible = false;
      this.ops.push(["hide"]);
    }
    focus() {
      this.focused = true;
      focusedWindow = this;
      this.ops.push(["focus"]);
    }
    blur() {
      this.focused = false;
      if (focusedWindow === this) focusedWindow = null;
      this.ops.push(["blur"]);
    }
    loadURL(u) {
      this.loadedUrl = u;
      this.webContents.mainFrame.url = u;
    }
    once(k, fn) {
      this._winEvents[k] = fn;
    }
    on(k, fn) {
      this._winEvents[k] = fn;
    }
  }

  let lastMenuItems = [];
  const electron = {
    app: {
      setPath() {},
      whenReady() {
        return {
          then(fn) {
            return {
              catch(err) {
                boot = fn().catch(err);
              },
            };
          },
        };
      },
      on() {},
      hide() {
        appOps.push("hide");
        for (const w of windows) {
          w.focused = false;
        }
        focusedWindow = null;
      },
      focus() {
        appOps.push("focus");
      },
      quit() {},
    },
    screen: {
      getPrimaryDisplay() {
        return {
          bounds: { x: 0, y: 0, width: 1470, height: 956 },
          workArea: { x: 0, y: 33, width: 1470, height: 923 },
        };
      },
      getAllDisplays() {
        return [this.getPrimaryDisplay()];
      },
      getDisplayMatching() {
        return this.getPrimaryDisplay();
      },
      on() {},
    },
    clipboard: { writeText() {} },
    dialog: { showErrorBox() {} },
    session: { defaultSession: { setPermissionRequestHandler() {} } },
    globalShortcut: { register: () => true, unregisterAll() {} },
    Menu: {
      buildFromTemplate(items) {
        lastMenuItems = items;
        return { popup() {} };
      },
    },
    ipcMain: {
      handle(k, fn) {
        handlers[k] = fn;
      },
      on(k, fn) {
        handlers[k] = fn;
      },
    },
    BrowserWindow: MockBrowserWindow,
  };

  const modules = {
    electron,
    "node:path": path,
    "node:crypto": { randomBytes: () => Buffer.from("0123456789abcdef0123456789abcdef") },
    "node:child_process": { spawn: () => ({ once() {}, kill() {} }) },
    "node:net": {
      createServer: () => ({
        unref() {},
        on() {},
        listen(_p, _h, cb) {
          cb();
        },
        address: () => ({ port: 8000 }),
        close: (cb) => cb?.(),
      }),
    },
    "node:fs": { mkdirSync() {}, existsSync: () => false },
    "node:http": {
      request: () => ({ on() {}, end() {} }),
      get(_u, _o, cb) {
        const obj = { ok: true, service: "mysky-ui", runtime: "virtual" };
        cb({
          statusCode: 200,
          on(k, fn) {
            if (k === "data") fn(Buffer.from(JSON.stringify(obj)));
            if (k === "end") fn();
          },
        });
        return { on() {} };
      },
    },
  };

  vm.runInNewContext(source, {
    require: (k) => modules[k],
    process: {
      env: {
        MYSKY_VIRTUAL: "1",
        MYSKY_UI_HTTP: "http://127.0.0.1:8000",
        MYSKY_UI_TOKEN: "tok",
        MYSKY_ELECTRON_DATA: "/tmp/mysky-isolated-data",
      },
      platform: "darwin",
    },
    console: { log() {}, error() {} },
    __dirname: "/fixture/desktop/electron",
    URL,
    Buffer,
    setTimeout,
  });
  await boot;

  const hudWin = windows[0];
  const hudEv = { sender: hudWin.webContents, senderFrame: hudWin.webContents.mainFrame };

  // Enable Trace click-through BEFORE opening Trace; opening mid-run must use showInactive + click-through.
  handlers["hud:set-trace-passthrough"](hudEv, true);
  handlers["hud:open-trace"](hudEv);
  const traceWin = windows[1];
  assert.equal(traceWin.loadedUrl, "http://127.0.0.1:8000/trace.html");
  assert.ok(traceWin.ops.some((op) => op[0] === "setIgnoreMouseEvents" && op[1] === true));
  traceWin._winEvents["ready-to-show"]?.();
  traceWin._wcEvents["did-finish-load"]?.();
  assert.ok(traceWin.ops.some((op) => op[0] === "showInactive"));
  assert.equal(traceWin.ops.some((op) => op[0] === "focus"), false);
  assert.deepEqual(traceWin.sent.at(-1), ["trace:passthrough", true]);

  // Unauthorized sender (Trace itself) cannot flip Trace passthrough.
  const traceEv = { sender: traceWin.webContents, senderFrame: traceWin.webContents.mainFrame };
  traceWin.ops.length = 0;
  handlers["hud:set-trace-passthrough"](traceEv, false);
  assert.equal(traceWin.ops.length, 0);

  // Open Settings and focus it; yielding focus from a collapsed HUD must still call app.hide()
  // and re-apply Trace click-through after trace.showInactive().
  handlers["hud:show-menu"](hudEv, { recording: false, active: true });
  const prefItem = lastMenuItems.find((it) => it.label === "偏好设置…");
  assert.ok(prefItem);
  prefItem.click();
  const settingsWin = windows[2];
  settingsWin._winEvents["ready-to-show"]?.();
  assert.equal(settingsWin.isFocused(), true);

  appOps.length = 0;
  traceWin.ops.length = 0;
  const syncEv = { ...hudEv, returnValue: undefined };
  handlers["hud:set-layout"](syncEv, {
    expanded: false,
    width: 248,
    height: 38,
    releaseFocus: true,
    yieldToExternal: true,
    epoch: 1,
  });
  assert.equal(syncEv.returnValue, true);
  assert.deepEqual(appOps, ["hide"]);
  assert.deepEqual(traceWin.ops, [
    ["showInactive"],
    ["setIgnoreMouseEvents", true, false],
  ]);

  // Stopping the run immediately restores Trace clickability; HUD close also resets passthrough.
  traceWin.ops.length = 0;
  handlers["hud:set-trace-passthrough"](hudEv, false);
  assert.deepEqual(traceWin.ops, [["setIgnoreMouseEvents", false, false]]);
  assert.deepEqual(traceWin.sent.at(-1), ["trace:passthrough", false]);

  handlers["hud:set-trace-passthrough"](hudEv, true);
  traceWin.ops.length = 0;
  hudWin._winEvents["closed"]?.();
  assert.deepEqual(traceWin.ops, [["setIgnoreMouseEvents", false, false]]);
});

test("deriveBriefText suppresses duplicate voice transcripts when center overlay is active and overlay styles use emerald cursor", () => {
  // When center overlay handles voice transcripts, right-hand HUD capsule must not repeat them.
  assert.equal(
    deriveBriefText({
      livePartial: "打开小红书…",
      toastText: "",
      lastRecognized: "",
      engineState: "idle",
      statusActive: false,
      noticeText: "",
      hasPendingStart: false,
      voiceActive: true,
      voiceHint: "聆听中",
      suppressVoiceTranscript: true,
    }),
    "收音中",
  );
  assert.equal(
    deriveBriefText({
      livePartial: "",
      toastText: "",
      lastRecognized: "打开小红书",
      engineState: "idle",
      statusActive: false,
      noticeText: "",
      hasPendingStart: false,
      voiceActive: false,
      voiceHint: "",
      suppressVoiceTranscript: true,
    }),
    "",
  );
  // Active task status and error toasts still surface on the right-hand HUD capsule.
  assert.equal(
    deriveBriefText({
      livePartial: "点下面…",
      toastText: "",
      lastRecognized: "点下面",
      engineState: "running",
      statusActive: true,
      noticeText: "滚动页面",
      hasPendingStart: false,
      voiceActive: true,
      voiceHint: "聆听中",
      suppressVoiceTranscript: true,
    }),
    "滚动页面",
  );
  // Fallback when overlay is disabled still displays recognized text on the HUD.
  assert.equal(
    deriveBriefText({
      livePartial: "",
      toastText: "",
      lastRecognized: "打开小红书",
      engineState: "idle",
      statusActive: false,
      noticeText: "",
      hasPendingStart: false,
      voiceActive: false,
      voiceHint: "",
      suppressVoiceTranscript: false,
    }),
    "打开小红书",
  );

  // Verify sculpted emerald Skydive cursor SVG and unified emerald overlay palette.
  const overlayTsx = fs.readFileSync(
    path.resolve(import.meta.dirname, "..", "src", "overlay", "OverlayApp.tsx"),
    "utf8",
  );
  const overlayCss = fs.readFileSync(
    path.resolve(import.meta.dirname, "..", "src", "overlay", "styles.css"),
    "utf8",
  );
  assert.ok(overlayTsx.includes("msOvCursorEmerald"), "expected emerald cursor gradient");
  assert.ok(overlayTsx.includes("ms-ov-tip-halo"), "expected subtle tip beacon");
  assert.ok(overlayCss.includes("--ov-emerald: #34d399"), "expected emerald theme token");
  assert.ok(!overlayCss.includes("#0ea5e9"), "should not retain legacy cyan cursor fill");
  assert.ok(!overlayCss.includes("#38bdf8"), "should not retain legacy cyan ripple/caption theme");

  // Compact HUD listening capsule stays compact (84px inside 96px canvas) with emerald recording trigger.
  const hudCss = fs.readFileSync(
    path.resolve(import.meta.dirname, "..", "src", "hud", "styles.css"),
    "utf8",
  );
  assert.ok(hudCss.includes(".ms-pill.collapsed.compact.listening"), "expected compact listening rule");
  assert.ok(hudCss.includes(".ms-mic-trigger.recording"), "expected compact recording mic trigger");

  // Spoken steering notices must not echo transcript text on the right HUD while overlay owns captions.
  assert.equal(sanitizeHudNoticeText("已实时纠偏：向下滚动", true), "已实时纠偏");
  assert.equal(sanitizeHudNoticeText("已实时纠偏:点第一个", true), "已实时纠偏");
  assert.equal(sanitizeHudNoticeText("已实时纠偏：向下滚动", false), "已实时纠偏：向下滚动");
  assert.equal(sanitizeHudNoticeText("点击「提交」", true), "点击「提交」");
  assert.equal(
    deriveBriefText({
      livePartial: "",
      toastText: "",
      lastRecognized: "向下滚动",
      engineState: "running",
      statusActive: true,
      noticeText: "已实时纠偏：向下滚动",
      hasPendingStart: false,
      voiceActive: true,
      voiceHint: "聆听中",
      suppressVoiceTranscript: true,
    }),
    "已实时纠偏",
  );
  assert.equal(
    deriveBriefText({
      livePartial: "",
      toastText: "",
      lastRecognized: "",
      engineState: "running",
      statusActive: true,
      noticeText: "已实时纠偏：向下滚动",
      hasPendingStart: false,
      voiceActive: true,
      voiceHint: "聆听中",
      suppressVoiceTranscript: false,
    }),
    "已实时纠偏：向下滚动",
  );

  // Reduced-motion query must cover `.ms-ov-cursor-body.pressing` specificity.
  const reducedMotionIdx = overlayCss.indexOf("@media (prefers-reduced-motion: reduce)");
  assert.ok(reducedMotionIdx >= 0, "expected reduced-motion media query");
  assert.ok(
    overlayCss.slice(reducedMotionIdx).includes(".ms-ov-cursor-body.pressing"),
    "reduced-motion media query must override .ms-ov-cursor-body.pressing transition duration",
  );

  // Overlay caption effect must invalidate cache on disable and depend on overlayEnabled for replay.
  const hudTsx = fs.readFileSync(
    path.resolve(import.meta.dirname, "..", "src", "hud", "HudApp.tsx"),
    "utf8",
  );
  const captionEffectIdx = hudTsx.indexOf("deriveOverlayCaption({");
  assert.ok(captionEffectIdx >= 0);
  const captionEffectSlice = hudTsx.slice(captionEffectIdx - 220, captionEffectIdx + 900);
  assert.ok(
    captionEffectSlice.includes("if (!overlayEnabled)") &&
      captionEffectSlice.includes("lastOverlayCaptionRef.current = null"),
    "disabling overlay must invalidate cached caption so re-enabling replays unchanged text",
  );
  assert.ok(
    captionEffectSlice.includes("overlayEnabled,"),
    "overlay caption effect must depend on overlayEnabled",
  );
  assert.ok(
    hudTsx.includes("noticeText={hudNoticeText}"),
    "HudSheets must receive sanitized hudNoticeText",
  );
});

test("macOS full-screen Space pinning hides Dock, uses NSPanel windows, and re-pins HUD/overlay/trace", async () => {
  const source = fs.readFileSync(new URL("../electron/main.cjs", import.meta.url), "utf8");
  const handlers = {};
  const windows = [];
  const appOps = [];
  let lastMenuItems = [];
  let boot;

  const electron = {
    app: {
      dock: {
        hide() {
          appOps.push(["dock.hide"]);
        },
      },
      setPath() {},
      focus(opts) {
        appOps.push(["app.focus", opts]);
      },
      hide() {
        appOps.push(["app.hide"]);
      },
      whenReady() {
        return {
          then(fn) {
            return {
              catch(err) {
                boot = fn().catch(err);
              },
            };
          },
        };
      },
      on() {},
      quit() {},
    },
    screen: {
      getPrimaryDisplay: () => ({
        bounds: { x: 0, y: 0, width: 1440, height: 900 },
        workArea: { x: 0, y: 25, width: 1440, height: 855 },
      }),
    },
    dialog: { showErrorBox() {} },
    globalShortcut: { register: () => true, unregisterAll() {} },
    Menu: {
      buildFromTemplate(items) {
        lastMenuItems = items;
        return { popup() {} };
      },
    },
    ipcMain: {
      handle(k, fn) {
        handlers[k] = fn;
      },
      on(k, fn) {
        handlers[k] = fn;
      },
    },
    BrowserWindow: class {
      constructor(opts) {
        this.opts = opts;
        this.ops = [];
        this._winEvents = {};
        this._wcEvents = {};
        this.webContents = {
          mainFrame: {},
          send() {},
          focus() {},
          setWindowOpenHandler() {},
          on: (k, fn) => {
            this._wcEvents[k] = fn;
          },
          once: (k, fn) => {
            this._wcEvents[k] = fn;
          },
        };
        windows.push(this);
      }
      isDestroyed() {
        return false;
      }
      isVisible() {
        return true;
      }
      isMinimized() {
        return false;
      }
      setVisibleOnAllWorkspaces(visible, opts) {
        this.ops.push(["setVisibleOnAllWorkspaces", visible, opts]);
      }
      setAlwaysOnTop(flag, level, rel) {
        this.ops.push(["setAlwaysOnTop", flag, level, rel]);
      }
      setIgnoreMouseEvents() {}
      setContentProtection() {}
      setFocusable() {}
      show() {
        this.ops.push(["show"]);
      }
      showInactive() {
        this.ops.push(["showInactive"]);
      }
      hide() {}
      focus() {}
      blur() {}
      loadURL(u) {
        this.loadedUrl = u;
        this.webContents.mainFrame.url = u;
      }
      once(k, fn) {
        this._winEvents[k] = fn;
      }
      on(k, fn) {
        this._winEvents[k] = fn;
      }
    },
  };

  const modules = {
    electron,
    "node:path": path,
    "node:crypto": { randomBytes: () => Buffer.from("0123456789abcdef0123456789abcdef") },
    "node:child_process": { spawn: () => ({ once() {}, kill() {} }) },
    "node:net": {
      createServer: () => ({
        unref() {},
        on() {},
        listen(_p, _h, cb) {
          cb();
        },
        address: () => ({ port: 8000 }),
        close: (cb) => cb?.(),
      }),
    },
    "node:fs": { mkdirSync() {}, existsSync: () => false },
    "node:http": {
      request: () => ({ on() {}, end() {} }),
      get(_u, _o, cb) {
        const obj = { ok: true, service: "mysky-ui", runtime: "virtual" };
        cb({
          statusCode: 200,
          on(k, fn) {
            if (k === "data") fn(Buffer.from(JSON.stringify(obj)));
            if (k === "end") fn();
          },
        });
        return { on() {} };
      },
    },
  };

  vm.runInNewContext(source, {
    require: (k) => modules[k],
    process: {
      env: {
        MYSKY_VIRTUAL: "1",
        MYSKY_UI_HTTP: "http://127.0.0.1:8000",
        MYSKY_UI_TOKEN: "tok",
        MYSKY_ELECTRON_DATA: "/tmp/mysky-isolated-data",
      },
      platform: "darwin",
    },
    console: { log() {}, error() {} },
    __dirname: "/fixture/desktop/electron",
    URL,
    Buffer,
    setTimeout,
  });
  await boot;

  // 1) macOS hides Dock icon to run as an accessory agent app before creating panels.
  assert.deepEqual(JSON.parse(JSON.stringify(appOps)), [["dock.hide"]]);
  const hudWin = windows[0];
  assert.equal(hudWin.opts.type, "panel");
  assert.ok(
    hudWin.ops.some(
      (op) =>
        op[0] === "setVisibleOnAllWorkspaces" &&
        op[1] === true &&
        op[2]?.visibleOnFullScreen === true &&
        op[2]?.skipTransformProcessType === true,
    ),
  );
  assert.ok(
    hudWin.ops.some((op) => op[0] === "setAlwaysOnTop" && op[1] === true && op[2] === "screen-saver" && op[3] === 1),
  );

  // 2) Overlay window uses NSPanel at screen-saver level 0 (above full-screen apps, below HUD level 1).
  const ev = { sender: hudWin.webContents, senderFrame: hudWin.webContents.mainFrame };
  handlers["hud:overlay-event"](ev, { type: "pointer.action", action: "click", label: "点击", x: 500, y: 500 });
  const overlayWin = windows[1];
  assert.equal(overlayWin.opts.type, "panel");
  assert.ok(
    overlayWin.ops.some(
      (op) =>
        op[0] === "setVisibleOnAllWorkspaces" &&
        op[1] === true &&
        op[2]?.visibleOnFullScreen === true &&
        op[2]?.skipTransformProcessType === true,
    ),
  );
  assert.ok(
    overlayWin.ops.some(
      (op) => op[0] === "setAlwaysOnTop" && op[1] === true && op[2] === "screen-saver" && op[3] === 0,
    ),
  );
  overlayWin._winEvents["ready-to-show"]?.();

  // 3) Releasing HUD focus after app.hide() re-applies full-screen Space pinning on HUD and overlay.
  hudWin.ops.length = 0;
  overlayWin.ops.length = 0;
  handlers["hud:focus"](ev, { epoch: 1 });
  handlers["hud:release-focus"](ev, { epoch: 2 });
  assert.ok(
    hudWin.ops.some(
      (op) =>
        op[0] === "setVisibleOnAllWorkspaces" &&
        op[1] === true &&
        op[2]?.visibleOnFullScreen === true &&
        op[2]?.skipTransformProcessType === true,
    ),
  );
  assert.ok(
    overlayWin.ops.some(
      (op) =>
        op[0] === "setVisibleOnAllWorkspaces" &&
        op[1] === true &&
        op[2]?.visibleOnFullScreen === true &&
        op[2]?.skipTransformProcessType === true,
    ),
  );

  // 4) Unpinning via HUD menu clears full-screen Space pinning; re-pinning restores it.
  hudWin.ops.length = 0;
  handlers["hud:show-menu"](ev, { recording: false, active: false });
  const unpinItem = lastMenuItems.find((it) => it.label === "✓ 置顶悬浮");
  assert.ok(unpinItem);
  unpinItem.click();
  assert.ok(
    hudWin.ops.some(
      (op) =>
        op[0] === "setVisibleOnAllWorkspaces" &&
        op[1] === false &&
        op[2]?.visibleOnFullScreen === false &&
        op[2]?.skipTransformProcessType === true,
    ),
  );
  assert.ok(hudWin.ops.some((op) => op[0] === "setAlwaysOnTop" && op[1] === false && op[2] === "normal"));

  // 5) Opening Preferences steals macOS app focus so Settings surfaces even with Dock hidden.
  appOps.length = 0;
  handlers["hud:show-menu"](ev, { recording: false, active: false });
  const prefItem = lastMenuItems.find((it) => it.label === "偏好设置…");
  assert.ok(prefItem);
  prefItem.click();
  const settingsWin = windows[2];
  assert.equal(settingsWin.opts.type, undefined);
  settingsWin._winEvents["ready-to-show"]?.();
  assert.deepEqual(JSON.parse(JSON.stringify(appOps)), [["app.focus", { steal: true }]]);
});

test("superseding voice final defers until newer utterance resolves, flush_ack drains multi-utterance cleanly, and errors tag source", async () => {
  // 1. Valid non-stop utterance with newer speech already started routes to `defer`,
  //    while `isStop: true` ALWAYS routes to `stop` immediately.
  assert.equal(
    decideVoiceFinalRoute({
      text: "打开设置",
      statusActive: false,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: false,
      hasNewerActiveSpeech: true,
    }),
    "defer",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "改点左边",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      hasNewerActiveSpeech: true,
    }),
    "defer",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "改点左边",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: false,
      isStop: false,
      hasNewerActiveSpeech: true,
    }),
    "defer",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "停下",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: true,
      hasNewerActiveSpeech: true,
    }),
    "stop",
  );

  // 2. AudioStreamHandle multi-utterance drain with flush_ack, legacy openUtteranceIds drain,
  //    drain timeout metadata, and transcript.error / audio.error source tagging.
  const origWs = globalThis.WebSocket;
  const origWin = globalThis.window;
  let lastSocket = null;
  class FakeAudioSocket {
    static OPEN = 1;
    static CLOSED = 3;
    constructor() {
      this.readyState = FakeAudioSocket.OPEN;
      this.sent = [];
      this.closed = false;
      lastSocket = this;
    }
    send(data) {
      this.sent.push(data);
    }
    close() {
      this.closed = true;
      this.readyState = FakeAudioSocket.CLOSED;
      this.onclose?.();
    }
  }
  globalThis.WebSocket = FakeAudioSocket;
  globalThis.window = { setTimeout, clearTimeout };

  try {
    // Case A: flush_ack: true waits for audio.flushed across 2 utterances and closes immediately on ack.
    const finalsA = [];
    let flushedInfoA = null;
    let closeCountA = 0;
    const hAck = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal(payload) {
        finalsA.push(payload.text);
      },
      onFlushed(info) {
        flushedInfoA = info;
      },
      onUnavailable() {},
      onClose() {
        closeCountA += 1;
      },
    });
    const sockA = lastSocket;
    sockA.onmessage?.({
      data: JSON.stringify({ type: "audio.ready", asr_mode: "local", flush_ack: true }),
    });
    sockA.onmessage?.({ data: JSON.stringify({ type: "speech_start", utterance_id: 1 }) });
    sockA.onmessage?.({ data: JSON.stringify({ type: "speech_start", utterance_id: 2 }) });
    assert.equal(hAck.close({ graceful: true, drainTimeoutMs: 120 }), true);
    assert.deepEqual(JSON.parse(sockA.sent[sockA.sent.length - 1]), { type: "flush", ack: true });
    sockA.onmessage?.({
      data: JSON.stringify({ type: "transcript.final", text: "打开设置", utterance_id: 1 }),
    });
    assert.equal(sockA.closed, false);
    assert.equal(hAck.hasPendingDrain(), true);
    sockA.onmessage?.({
      data: JSON.stringify({ type: "transcript.final", text: "停下", is_stop: true, utterance_id: 2 }),
    });
    assert.equal(sockA.closed, false);
    sockA.onmessage?.({ data: JSON.stringify({ type: "audio.flushed" }) });
    assert.equal(sockA.closed, true);
    assert.deepEqual(finalsA, ["打开设置", "停下"]);
    assert.deepEqual(flushedInfoA, { hadUnfinalizedSpeech: false });
    assert.equal(closeCountA, 0);

    // Case B: legacy socket without flush_ack stays open after Utterance 1 until Utterance 2 finalizes.
    const finalsB = [];
    const hLegacy = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal(payload) {
        finalsB.push(payload.text);
      },
      onUnavailable() {},
      onClose() {},
    });
    const sockB = lastSocket;
    sockB.onmessage?.({ data: JSON.stringify({ type: "audio.ready" }) });
    sockB.onmessage?.({ data: JSON.stringify({ type: "speech_start", utterance_id: "u1" }) });
    sockB.onmessage?.({ data: JSON.stringify({ type: "speech_start", utterance_id: "u2" }) });
    assert.equal(hLegacy.close({ graceful: true, drainTimeoutMs: 120 }), true);
    sockB.onmessage?.({
      data: JSON.stringify({ type: "transcript.final", text: "第一句", utterance_id: "u1" }),
    });
    assert.equal(sockB.closed, false);
    assert.equal(hLegacy.hasPendingDrain(), true);
    sockB.onmessage?.({
      data: JSON.stringify({ type: "transcript.final", text: "第二句", utterance_id: "u2" }),
    });
    assert.equal(sockB.closed, true);
    assert.deepEqual(finalsB, ["第一句", "第二句"]);

    // Case C: drain timeout with unfinalized speech reports `{ timedOut: true, hadUnfinalizedSpeech: true }`.
    let closeInfoC = null;
    const hTimeout = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal() {},
      onUnavailable() {},
      onClose(info) {
        closeInfoC = info;
      },
    });
    const sockC = lastSocket;
    sockC.onmessage?.({
      data: JSON.stringify({ type: "audio.ready", asr_mode: "local", flush_ack: true }),
    });
    sockC.onmessage?.({ data: JSON.stringify({ type: "speech_start", utterance_id: 9 }) });
    assert.equal(hTimeout.close({ graceful: true, drainTimeoutMs: 20 }), true);
    await new Promise((r) => setTimeout(r, 50));
    assert.deepEqual(closeInfoC, { timedOut: true, hadUnfinalizedSpeech: true });

    // Case D: transcript.error and audio.error pass explicit source to onUnavailable and close drain.
    const errorsD = [];
    const hErr = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal() {},
      onUnavailable(detail, source) {
        errorsD.push({ detail, source });
      },
      onClose() {},
    });
    const sockD = lastSocket;
    sockD.onmessage?.({ data: JSON.stringify({ type: "speech_start", utterance_id: 11 }) });
    assert.equal(hErr.close({ graceful: true, drainTimeoutMs: 120 }), true);
    sockD.onmessage?.({
      data: JSON.stringify({
        type: "transcript.error",
        detail: "ASR backend failed (RuntimeError)",
        utterance_id: 11,
      }),
    });
    assert.equal(sockD.closed, true);
    assert.deepEqual(errorsD, [
      { detail: "ASR backend failed (RuntimeError)", source: "transcript.error" },
    ]);

    // Case E: unexpected ws.onclose (non-timeout) while utterance is open reports hadUnfinalizedSpeech: true.
    let closeInfoE = null;
    const hCloseE = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal() {},
      onUnavailable() {},
      onClose(info) {
        closeInfoE = info;
      },
    });
    const sockE = lastSocket;
    sockE.onmessage?.({ data: JSON.stringify({ type: "barge_in", utterance_id: 21 }) });
    assert.equal(hCloseE.hasUnfinalizedSpeech(), true);
    sockE.onclose?.();
    assert.deepEqual(closeInfoE, { timedOut: false, hadUnfinalizedSpeech: true });
    assert.equal(hCloseE.hasUnfinalizedSpeech(), false);

    // Case F: whenDrained() stays pending until callbacks finish settling across flush_ack,
    // legacy final, drain timeout, and explicit closeImmediate().
    const orderF = [];
    const hDrainF = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal(payload) {
        orderF.push(`final:${payload.text}`);
      },
      onFlushed() {
        orderF.push("flushed");
      },
      onUnavailable() {},
      onClose() {},
    });
    const sockF = lastSocket;
    sockF.onmessage?.({
      data: JSON.stringify({ type: "audio.ready", asr_mode: "local", flush_ack: true }),
    });
    sockF.onmessage?.({ data: JSON.stringify({ type: "speech_start", utterance_id: 31 }) });
    assert.equal(hDrainF.close({ graceful: true, drainTimeoutMs: 120 }), true);
    let drainSettledF = false;
    const drainDoneF = hDrainF.whenDrained().then(() => {
      drainSettledF = true;
      orderF.push("drained");
    });
    await Promise.resolve();
    assert.equal(drainSettledF, false);
    sockF.onmessage?.({
      data: JSON.stringify({ type: "transcript.final", text: "不要点击", utterance_id: 31 }),
    });
    await Promise.resolve();
    assert.equal(drainSettledF, false);
    sockF.onmessage?.({ data: JSON.stringify({ type: "audio.flushed" }) });
    await drainDoneF;
    assert.equal(drainSettledF, true);
    assert.deepEqual(orderF, ["final:不要点击", "flushed", "drained"]);

    // Case G: drain timeout invokes onClose BEFORE resolving whenDrained().
    const orderG = [];
    const hDrainG = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal() {},
      onUnavailable() {},
      onClose(info) {
        orderG.push(`close:${info?.timedOut}:${info?.hadUnfinalizedSpeech}`);
      },
    });
    const sockG = lastSocket;
    sockG.onmessage?.({
      data: JSON.stringify({ type: "audio.ready", asr_mode: "local", flush_ack: true }),
    });
    sockG.onmessage?.({ data: JSON.stringify({ type: "speech_start", utterance_id: 32 }) });
    assert.equal(hDrainG.close({ graceful: true, drainTimeoutMs: 20 }), true);
    const drainDoneG = hDrainG.whenDrained().then(() => {
      orderG.push("drained");
    });
    await drainDoneG;
    assert.deepEqual(orderG, ["close:true:true", "drained"]);

    // Case H: explicit closeImmediate() resolves whenDrained() without hanging.
    const hDrainH = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal() {},
      onUnavailable() {},
      onClose() {},
    });
    const sockH = lastSocket;
    sockH.onmessage?.({ data: JSON.stringify({ type: "audio.ready", flush_ack: true }) });
    assert.equal(hDrainH.close({ graceful: true, drainTimeoutMs: 500 }), true);
    const drainDoneH = hDrainH.whenDrained();
    hDrainH.closeImmediate();
    await drainDoneH;

    // Case I: throwing onFinal (legacy non-flush_ack) and throwing onUnavailable
    // (transcript.error / audio.error) still close immediately and settle whenDrained() without timeout.
    const hThrowFinal = new AudioStreamHandle(
      "http://127.0.0.1:8000",
      "ws://127.0.0.1:8000/ws/hud-audio",
      {
        onReady() {},
        onSpeechStart() {},
        onPartial() {},
        onFinal() {
          throw new Error("boom in onFinal");
        },
        onUnavailable() {},
        onClose() {},
      },
    );
    const sockThrowFinal = lastSocket;
    sockThrowFinal.onmessage?.({ data: JSON.stringify({ type: "audio.ready" }) });
    sockThrowFinal.onmessage?.({ data: JSON.stringify({ type: "speech_start", utterance_id: "t1" }) });
    assert.equal(hThrowFinal.close({ graceful: true, drainTimeoutMs: 5000 }), true);
    let settledFinal = false;
    const drainFinalPromise = hThrowFinal.whenDrained().then(() => {
      settledFinal = true;
    });
    assert.throws(
      () =>
        sockThrowFinal.onmessage?.({
          data: JSON.stringify({ type: "transcript.final", text: "测试", utterance_id: "t1" }),
        }),
      /boom in onFinal/,
    );
    assert.equal(sockThrowFinal.closed, true);
    await drainFinalPromise;
    assert.equal(settledFinal, true);

    for (const errType of ["transcript.error", "audio.error"]) {
      const hThrowErr = new AudioStreamHandle(
        "http://127.0.0.1:8000",
        "ws://127.0.0.1:8000/ws/hud-audio",
        {
          onReady() {},
          onSpeechStart() {},
          onPartial() {},
          onFinal() {},
          onUnavailable() {
            throw new Error(`boom in ${errType}`);
          },
          onClose() {},
        },
      );
      const sockThrowErr = lastSocket;
      sockThrowErr.onmessage?.({
        data: JSON.stringify({ type: "audio.ready", asr_mode: "local", flush_ack: true }),
      });
      sockThrowErr.onmessage?.({
        data: JSON.stringify({ type: "speech_start", utterance_id: 41 }),
      });
      assert.equal(hThrowErr.close({ graceful: true, drainTimeoutMs: 5000 }), true);
      let settledErr = false;
      const drainErrPromise = hThrowErr.whenDrained().then(() => {
        settledErr = true;
      });
      assert.throws(
        () =>
          sockThrowErr.onmessage?.({
            data: JSON.stringify({ type: errType, detail: "err", utterance_id: 41 }),
          }),
        new RegExp(`boom in ${errType}`),
      );
      assert.equal(sockThrowErr.closed, true);
      await drainErrPromise;
      assert.equal(settledErr, true);
    }
  } finally {
    globalThis.WebSocket = origWs;
    globalThis.window = origWin;
  }
});

test("decideVoiceSettingsChangeAction supports seamless hot-switch without leaking audio to old endpoint", () => {
  // 1. Mic off -> no-op.
  assert.equal(
    decideVoiceSettingsChangeAction({
      prevChannel: "local",
      nextChannel: "gateway",
      gatewayChanged: false,
      micOn: false,
      micStarting: false,
      drainingReopen: false,
    }),
    "none",
  );

  // 2. Changing gateway_url while staying on local SenseVoice keeps local mic untouched.
  assert.equal(
    decideVoiceSettingsChangeAction({
      prevChannel: "local",
      nextChannel: "local",
      gatewayChanged: true,
      micOn: true,
      micStarting: false,
      drainingReopen: false,
    }),
    "none",
  );

  // 3. Switching to "off" while mic is open tears down gracefully (never abrupt).
  assert.equal(
    decideVoiceSettingsChangeAction({
      prevChannel: "local",
      nextChannel: "off",
      gatewayChanged: false,
      micOn: true,
      micStarting: false,
      drainingReopen: false,
    }),
    "teardown_graceful",
  );
  assert.equal(
    decideVoiceSettingsChangeAction({
      prevChannel: "local",
      nextChannel: "off",
      gatewayChanged: false,
      micOn: false,
      micStarting: true,
      drainingReopen: false,
    }),
    "teardown_immediate",
  );

  // 4. Switching local <-> gateway while mic is open immediately starts graceful drain & reconnect
  //    (decoupled from task barge-in/draft pause so zero subsequent audio leaks to the old endpoint).
  assert.equal(
    decideVoiceSettingsChangeAction({
      prevChannel: "local",
      nextChannel: "gateway",
      gatewayChanged: false,
      micOn: true,
      micStarting: false,
      drainingReopen: false,
    }),
    "reconnect_graceful",
  );
  assert.equal(
    decideVoiceSettingsChangeAction({
      prevChannel: "gateway",
      nextChannel: "local",
      gatewayChanged: false,
      micOn: true,
      micStarting: false,
      drainingReopen: false,
    }),
    "reconnect_graceful",
  );
  assert.equal(
    decideVoiceSettingsChangeAction({
      prevChannel: "local",
      nextChannel: "gateway",
      gatewayChanged: false,
      micOn: false,
      micStarting: true,
      drainingReopen: false,
    }),
    "reconnect_immediate",
  );

  // 5. Active drainingReopen lets the old drain settle before opening on the latest channel (or stopping).
  assert.equal(
    decideVoiceSettingsChangeAction({
      prevChannel: "local",
      nextChannel: "gateway",
      gatewayChanged: false,
      micOn: false,
      micStarting: true,
      drainingReopen: true,
    }),
    "defer_reopen_switch",
  );
  assert.equal(
    decideVoiceSettingsChangeAction({
      prevChannel: "local",
      nextChannel: "off",
      gatewayChanged: false,
      micOn: false,
      micStarting: true,
      drainingReopen: true,
    }),
    "defer_reopen_off",
  );

  // 6. Changing gateway_url while on gateway tears down gracefully (never leaking new audio to Gateway A).
  assert.equal(
    decideVoiceSettingsChangeAction({
      prevChannel: "gateway",
      nextChannel: "gateway",
      gatewayChanged: true,
      micOn: true,
      micStarting: false,
      drainingReopen: false,
    }),
    "teardown_graceful",
  );
});

test("Rev 3 P1 A/B/C: decoupled voice switch cuts old capture immediately, audio.handover retires native IDs, and stale post-stop finals never start tasks", async () => {
  // Wiring guard in useHudVoice.ts: no deferred barge-in coupling; immediate graceful teardown/reconnect,
  // audio.handover cleanup, and origin_run_id stale-final suppression.
  const voiceSrc = fs.readFileSync(new URL("../src/hud/useHudVoice.ts", import.meta.url), "utf8");
  assert.ok(!voiceSrc.includes("pendingVoiceSwitchRef"), "useHudVoice.ts should not defer voice switch across barge-in");
  assert.ok(!voiceSrc.includes("defer_barge_in"), "useHudVoice.ts should not keep defer_barge_in");
  for (const symbol of [
    "activeAudioBindingRef",
    "onHandover:",
    "utteranceOriginRunIdRef",
    "staleFromEndedRun",
    "bargeInActiveRef.current && !bargeInHoldReasonRef.current",
  ]) {
    assert.ok(voiceSrc.includes(symbol), `useHudVoice.ts missing ${symbol}`);
  }

  // P1 B & P1 C: AudioStreamHandle handles audio.handover & parses origin_run_id / stale_after_stop.
  const origWs = globalThis.WebSocket;
  const origWin = globalThis.window;
  let lastSocket = null;
  class FakeWebSocket {
    static OPEN = 1;
    static CLOSED = 3;
    constructor(url) {
      this.url = url;
      this.readyState = FakeWebSocket.OPEN;
      this.sent = [];
      this.closed = false;
      lastSocket = this;
    }
    send(data) {
      this.sent.push(data);
    }
    close() {
      this.closed = true;
      this.readyState = FakeWebSocket.CLOSED;
    }
  }
  globalThis.WebSocket = FakeWebSocket;
  globalThis.window = {
    setTimeout: globalThis.setTimeout.bind(globalThis),
    clearTimeout: globalThis.clearTimeout.bind(globalThis),
  };

  try {
    const handedOffLog = [];
    const finalsLog = [];
    const flushedLog = [];
    const handle = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onHandover(ids) {
        handedOffLog.push(ids);
      },
      onFinal(payload) {
        finalsLog.push(payload);
      },
      onFlushed(info) {
        flushedLog.push(info);
      },
      onUnavailable() {},
      onClose() {},
    });
    const sock = lastSocket;
    sock.onmessage?.({ data: JSON.stringify({ type: "audio.ready", flush_ack: true }) });
    sock.onmessage?.({ data: JSON.stringify({ type: "barge_in", utterance_id: "native-abcd-1" }) });
    assert.equal(handle.hasUnfinalizedSpeech(), true);

    // audio.handover clears orphaned native ID so subsequent upstream finals & mic-off never wedge.
    sock.onmessage?.({
      data: JSON.stringify({ type: "audio.handover", utterance_ids: ["native-abcd-1"] }),
    });
    assert.deepEqual(handedOffLog, [["native-abcd-1"]]);
    assert.equal(handle.hasUnfinalizedSpeech(), false);

    // Upstream utterance arrives with origin_run_id & stale_after_stop fields parsed cleanly.
    sock.onmessage?.({ data: JSON.stringify({ type: "barge_in", utterance_id: 1 }) });
    assert.equal(handle.hasUnfinalizedSpeech(), true);
    sock.onmessage?.({
      data: JSON.stringify({
        type: "transcript.final",
        utterance_id: 1,
        text: "",
        suppressed: true,
        origin_run_id: 7,
        stale_after_stop: true,
      }),
    });
    assert.equal(handle.hasUnfinalizedSpeech(), false);
    assert.equal(finalsLog.length, 1);
    assert.equal(finalsLog[0].originRunId, 7);
    assert.equal(finalsLog[0].staleAfterStop, true);

    // Graceful close + audio.flushed reports hadUnfinalizedSpeech === false.
    assert.equal(handle.close({ graceful: true, drainTimeoutMs: 500 }), true);
    const drainDone = handle.whenDrained();
    sock.onmessage?.({ data: JSON.stringify({ type: "audio.flushed" }) });
    await drainDone;
    assert.deepEqual(flushedLog, [{ hadUnfinalizedSpeech: false }]);
  } finally {
    globalThis.WebSocket = origWs;
    globalThis.window = origWin;
  }

  // P1 C: decideVoiceFinalRoute blocks stale post-stop utterances while allowing fresh idle speech.
  assert.equal(
    decideVoiceFinalRoute({
      text: "请打开黄色文件夹",
      statusActive: false,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: false,
      staleAfterStop: true,
      originRunId: 1,
      currentRunId: 2,
    }),
    "ignore",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "请打开黄色文件夹",
      statusActive: false,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: false,
      originRunId: 1,
      currentRunId: 2,
    }),
    "ignore",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "请打开黄色文件夹",
      statusActive: true,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: false,
      originRunId: 1,
      currentRunId: 2,
    }),
    "ignore",
  );
  // Same active run steers normally.
  assert.equal(
    decideVoiceFinalRoute({
      text: "请打开黄色文件夹",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      originRunId: 1,
      currentRunId: 1,
    }),
    "steer",
  );
  // Fresh utterance spoken while idle (no originRunId) starts a new task normally.
  assert.equal(
    decideVoiceFinalRoute({
      text: "请显示红色文档",
      statusActive: false,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: false,
      currentRunId: 2,
    }),
    "start",
  );
  // Emergency stop STILL wins even if staleAfterStop is set.
  assert.equal(
    decideVoiceFinalRoute({
      text: "停止",
      statusActive: false,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: true,
      staleAfterStop: true,
      originRunId: 1,
      currentRunId: 2,
    }),
    "stop",
  );
});

test("Rev 5: trace viewer renders atomic action DSL, useHudVoice preserves multi-chunk suppressed utterances, and MYSKY_ALLOW_SCREEN_CAPTURE toggles contentProtection", () => {
  // 1. Atomic action DSL rendering prefers verbatim `atomicAction` and falls back to Skydive-17 DSL.
  assert.equal(
    formatStepAtomicOutput({
      step: 1,
      atomicAction: "move 540,103\nclick",
      action: { action: "click", x: 540, y: 103 },
    }),
    "move 540,103\nclick",
  );
  assert.equal(formatActionAsAtomicDsl({ action: "click", x: 540, y: 103 }), "move 540,103\nclick");
  assert.equal(
    formatActionAsAtomicDsl({ action: "right_click", x: 540, y: 103 }),
    "move 540,103\nclick right",
  );
  assert.equal(formatActionAsAtomicDsl({ action: "type_text", text: "具身智能" }), "text 具身智能");
  assert.equal(formatActionAsAtomicDsl({ action: "type_text", text_len: 4 }), "text <4 chars>");
  assert.equal(formatActionAsAtomicDsl({ action: "hotkey", keys: ["enter"] }), "press enter");
  assert.equal(formatActionAsAtomicDsl({ action: "scroll", delta_y: -3 }), "scroll -3");
  assert.equal(formatActionAsAtomicDsl({ action: "scroll", delta_y: -3, delta_x: 2 }), "scroll -3,2");
  assert.equal(formatActionAsAtomicDsl({ action: "wait", duration_ms: 500 }), "sleep 500");
  assert.equal(formatActionAsAtomicDsl({ action: "done", reason: "skydive_stop" }), "stop");
  assert.equal(
    formatActionAsAtomicDsl({ action: "ask", x: 400, y: 300, reason: "confirm delete" }),
    "confirm 3000 400,300 : confirm delete",
  );

  const logText = formatRunsAsAtomicLog([
    {
      runId: 1,
      goal: "搜索具身智能",
      state: "done",
      endReason: "skydive_stop",
      steps: [
        { step: 1, model: "AURA_2", modelLatencyMs: 311, atomicAction: "move 540,103\nclick", status: "ok" },
        { step: 2, model: "AURA_2", modelLatencyMs: 290, action: { action: "done" }, status: "ok" },
      ],
    },
  ]);
  assert.match(logText, /move 540,103\nclick/);
  assert.match(logText, /\nstop\b/);
  assert.doesNotMatch(logText, /"action":/);

  // 2. TraceApp.tsx no longer renders JSON.stringify for normal actions or "复制 JSON".
  const traceSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/trace/TraceApp.tsx"),
    "utf8",
  );
  assert.match(traceSrc, /formatStepAtomicOutput/);
  assert.match(traceSrc, /复制日志/);
  assert.doesNotMatch(traceSrc, /复制 JSON/);
  assert.doesNotMatch(traceSrc, /JSON\.stringify\(rawAction/);

  // 3. Multi-chunk reassembly keeps lastIndex intact across suppressed truncated chunks.
  const m0 = mergeUtteranceChunk(null, { utteranceId: "u1", chunkIndex: 0, text: "" });
  assert.equal(m0.ok, true);
  assert.deepEqual(m0.parts, []);
  assert.equal(m0.lastIndex ?? m0.chunkIdx, 0);
  const m1 = mergeUtteranceChunk(
    { key: m0.uttKey, parts: m0.parts, lastIndex: m0.chunkIdx },
    { utteranceId: "u1", chunkIndex: 1, text: "先不要点击" },
  );
  assert.equal(m1.ok, true);
  assert.equal(m1.joined, "先不要点击");
  const m2 = mergeUtteranceChunk(
    { key: m1.uttKey, parts: m1.parts, lastIndex: m1.chunkIdx },
    { utteranceId: "u1", chunkIndex: 2, text: "" },
  );
  assert.equal(m2.ok, true);
  assert.equal(m2.joined, "先不要点击");

  const hookSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/hud/useHudVoice.ts"),
    "utf8",
  );
  assert.match(hookSrc, /isTruncatedSuppressed\s*=\s*Boolean\(\s*payload\.suppressed\s*&&\s*payload\.chunkTruncated/);
  assert.match(hookSrc, /pendingUtteranceRef\.current\.parts\.length\s*>\s*0/);
  assert.match(hookSrc, /suppressed:\s*Boolean\(payload\.suppressed\s*&&\s*!finalText\)/);

  // 4. Opt-in screen capture toggle defaults to contentProtection=true and allows demo capture when set.
  const mainSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../electron/main.cjs"),
    "utf8",
  );
  assert.match(mainSrc, /MYSKY_ALLOW_SCREEN_CAPTURE/);
  assert.match(mainSrc, /win\.setContentProtection\(!ALLOW_SCREEN_CAPTURE\)/);

  // 5. Rev 6: collapsed error alert sizes non-macOS windows cleanly, never leaks voice sheet,
  //    scopes suppressed pending-utterance cleanup, and keeps compact drainingReopen label in sync.
  assert.deepEqual(
    computeHudLayout({
      isOpen: false,
      isCollapsedActive: true,
      hasCollapsedAlert: true,
      measuredHeight: 110,
    }),
    { expanded: false, width: 392, height: 122 },
  );
  assert.deepEqual(
    computeHudLayout({
      isOpen: false,
      isCollapsedActive: false,
      hasCollapsedAlert: true,
      measuredHeight: 60,
    }),
    { expanded: false, width: 392, height: 96 },
  );
  const sheetsSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/hud/HudSheets.tsx"),
    "utf8",
  );
  assert.match(sheetsSrc, /\{isOpen\s*&&\s*!confirmReq\s*&&\s*!dispatchError\s*&&\s*voiceActive\s*&&/);
  assert.match(sheetsSrc, /\{isOpen\s*&&\s*confirmReq\s*&&/);
  assert.match(sheetsSrc, /\{isOpen\s*&&\s*!confirmReq\s*&&\s*dispatchError\s*&&/);

  const hudAppSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/hud/HudApp.tsx"),
    "utf8",
  );
  assert.match(hudAppSrc, /hasCollapsedAlert\s*=\s*Boolean\(/);
  assert.match(hudAppSrc, /\(!isOpen\s*&&\s*!hasCollapsedAlert\)/);

  assert.match(
    hookSrc,
    /if\s*\(!payload\.utteranceId\s*\|\|\s*pendingUtteranceRef\.current\?\.key\s*===\s*uttKey\)\s*\{\s*clearPendingUtterance\(\);/,
  );

  const pillSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/hud/HudPill.tsx"),
    "utf8",
  );
  assert.match(pillSrc, /aria-label=\{drainingReopen\s*\?\s*"取消重开"/);
});

test("macOS releaseHudFocus tracks appActive when Electron is frontmost without a focused window", async () => {
  const source = fs.readFileSync(new URL("../electron/main.cjs", import.meta.url), "utf8");
  const handlers = {};
  const appEvents = {};
  const windows = [];
  const appOps = [];
  let lastMenuItems = [];
  let boot;

  class MockWindow {
    static getFocusedWindow() {
      return null;
    }
    constructor(opts) {
      this.opts = opts;
      this.visible = true;
      this._winEvents = {};
      this.webContents = {
        mainFrame: {},
        send() {},
        focus() {},
        setWindowOpenHandler() {},
        on() {},
        once() {},
      };
      windows.push(this);
    }
    isDestroyed() {
      return false;
    }
    isVisible() {
      return this.visible;
    }
    isFocused() {
      return false;
    }
    isMinimized() {
      return false;
    }
    setVisibleOnAllWorkspaces() {}
    setAlwaysOnTop() {}
    setIgnoreMouseEvents() {}
    setContentProtection() {}
    setFocusable() {}
    show() {
      this.visible = true;
    }
    showInactive() {
      this.visible = true;
    }
    hide() {
      this.visible = false;
    }
    focus() {}
    blur() {}
    loadURL(u) {
      this.webContents.mainFrame.url = u;
    }
    once(k, fn) {
      this._winEvents[k] = fn;
    }
    on(k, fn) {
      this._winEvents[k] = fn;
    }
  }

  const electron = {
    app: {
      dock: { hide() {} },
      setPath() {},
      focus(opts) {
        appOps.push(["app.focus", opts]);
      },
      hide() {
        appOps.push(["app.hide"]);
      },
      whenReady() {
        return {
          then(fn) {
            return {
              catch(err) {
                boot = fn().catch(err);
              },
            };
          },
        };
      },
      on(k, fn) {
        appEvents[k] = fn;
      },
      quit() {},
    },
    screen: {
      getPrimaryDisplay: () => ({
        bounds: { x: 0, y: 0, width: 1440, height: 900 },
        workArea: { x: 0, y: 25, width: 1440, height: 855 },
      }),
    },
    dialog: { showErrorBox() {} },
    globalShortcut: { register: () => true, unregisterAll() {} },
    Menu: {
      buildFromTemplate(items) {
        lastMenuItems = items;
        return { popup() {} };
      },
    },
    ipcMain: {
      handle(k, fn) {
        handlers[k] = fn;
      },
      on(k, fn) {
        handlers[k] = fn;
      },
    },
    BrowserWindow: MockWindow,
  };

  const modules = {
    electron,
    "node:path": path,
    "node:crypto": { randomBytes: () => Buffer.from("0123456789abcdef0123456789abcdef") },
    "node:child_process": { spawn: () => ({ once() {}, kill() {} }) },
    "node:net": {
      createServer: () => ({
        unref() {},
        on() {},
        listen(_p, _h, cb) {
          cb();
        },
        address: () => ({ port: 8000 }),
        close: (cb) => cb?.(),
      }),
    },
    "node:fs": { mkdirSync() {}, existsSync: () => false },
    "node:http": {
      request: () => ({ on() {}, end() {} }),
      get(_u, _o, cb) {
        const obj = { ok: true, service: "mysky-ui", runtime: "virtual" };
        cb({
          statusCode: 200,
          on(k, fn) {
            if (k === "data") fn(Buffer.from(JSON.stringify(obj)));
            if (k === "end") fn();
          },
        });
        return { on() {} };
      },
    },
  };

  vm.runInNewContext(source, {
    require: (k) => modules[k],
    process: {
      env: {
        MYSKY_VIRTUAL: "1",
        MYSKY_UI_HTTP: "http://127.0.0.1:8000",
        MYSKY_UI_TOKEN: "tok",
        MYSKY_ELECTRON_DATA: "/tmp/mysky-isolated-data",
      },
      platform: "darwin",
    },
    console: { log() {}, error() {} },
    __dirname: "/fixture/desktop/electron",
    URL,
    Buffer,
    setTimeout,
  });
  await boot;

  const hudWin = windows[0];
  const ev = { sender: hudWin.webContents, senderFrame: hudWin.webContents.mainFrame };

  // 1) Opening Preferences steals macOS app focus; closing/hiding it leaves zero focused windows,
  //    yet Electron stays frontmost until releaseHudFocus calls app.hide().
  handlers["hud:show-menu"](ev, { recording: false, active: false });
  lastMenuItems.find((it) => it.label === "偏好设置…").click();
  const settingsWin = windows[1];
  settingsWin._winEvents["ready-to-show"]?.();
  settingsWin._winEvents["close"]?.({ preventDefault() {} });
  assert.equal(settingsWin.isVisible(), false);

  appOps.length = 0;
  handlers["hud:release-focus"](ev, { yieldToExternal: true, epoch: 1 });
  assert.deepEqual(JSON.parse(JSON.stringify(appOps)), [["app.hide"]]);

  // 2) Immediately releasing again does not double-hide once appActive was cleared.
  appOps.length = 0;
  handlers["hud:release-focus"](ev, { yieldToExternal: true, epoch: 2 });
  assert.deepEqual(JSON.parse(JSON.stringify(appOps)), []);

  // 3) OS activation without any focused BrowserWindow still yields on releaseHudFocus.
  appEvents["did-become-active"]?.();
  appOps.length = 0;
  handlers["hud:release-focus"](ev, { yieldToExternal: true, epoch: 3 });
  assert.deepEqual(JSON.parse(JSON.stringify(appOps)), [["app.hide"]]);

  // 4) When the user switches to an external app (did-resign-active), stale focus flags clear
  //    so subsequent voice starts do not redundantly call app.hide().
  handlers["hud:show-menu"](ev, { recording: false, active: false });
  lastMenuItems.find((it) => it.label === "偏好设置…").click();
  appEvents["did-resign-active"]?.();
  appOps.length = 0;
  handlers["hud:release-focus"](ev, { yieldToExternal: true, epoch: 4 });
  assert.deepEqual(JSON.parse(JSON.stringify(appOps)), []);
});

test("macOS MYSKY_ALLOW_SCREEN_CAPTURE=1 syncs exact overlay window_ids and clears on quit", async () => {
  const source = fs.readFileSync(
    path.resolve(import.meta.dirname, "../electron/main.cjs"),
    "utf8",
  );
  const handlers = {};
  const appEvents = {};
  const windows = [];
  const postedExclusions = [];
  let nextWid = 4100;
  let bootDone;
  const boot = new Promise((r) => {
    bootDone = r;
  });

  class FakeBrowserWindow {
    constructor(opts) {
      this._opts = opts;
      this._wid = nextWid++;
      this._winEvents = {};
      this._destroyed = false;
      this.contentProtection = null;
      this.webContents = {
        mainFrame: { url: "http://127.0.0.1:8000/hud.html" },
        send() {},
        setWindowOpenHandler() {},
        on() {},
        once() {},
        focus() {},
      };
      windows.push(this);
    }
    getMediaSourceId() {
      return `window:${this._wid}:0`;
    }
    setContentProtection(v) {
      this.contentProtection = v;
    }
    setAlwaysOnTop() {}
    setVisibleOnAllWorkspaces() {}
    setFullScreenable() {}
    setIgnoreMouseEvents() {}
    setBounds() {}
    setFocusable() {}
    showInactive() {}
    show() {}
    focus() {}
    hide() {}
    isDestroyed() {
      return this._destroyed;
    }
    destroy() {
      this._destroyed = true;
      this._winEvents.closed?.();
    }
    once(k, fn) {
      this._winEvents[k] = fn;
    }
    on(k, fn) {
      this._winEvents[k] = fn;
    }
    loadURL() {}
  }

  let lastMenuItems = [];
  const modules = {
    "node:crypto": { randomBytes: () => Buffer.from("0123456789abcdef") },
    "node:fs": { mkdirSync() {}, existsSync: () => false },
    "node:net": { createServer() {} },
    "node:path": path,
    "node:child_process": { spawn() {} },
    electron: {
      app: {
        setPath() {},
        dock: { hide() {} },
        focus() {},
        hide() {},
        on(k, fn) {
          appEvents[k] = fn;
        },
        whenReady: () => ({
          then(fn) {
            Promise.resolve()
              .then(fn)
              .then(() => bootDone());
            return { catch() {} };
          },
        }),
        quit() {},
      },
      BrowserWindow: FakeBrowserWindow,
      Menu: {
        buildFromTemplate(items) {
          lastMenuItems = items;
          return { popup() {} };
        },
      },
      clipboard: { writeText() {} },
      ipcMain: {
        handle(ch, fn) {
          handlers[ch] = fn;
        },
        on(ch, fn) {
          handlers[ch] = fn;
        },
      },
      screen: {
        getPrimaryDisplay: () => ({
          workArea: { x: 0, y: 0, width: 1440, height: 900 },
          bounds: { x: 0, y: 0, width: 1440, height: 900 },
        }),
        getAllDisplays: () => [],
        on() {},
      },
      dialog: { showErrorBox() {} },
      globalShortcut: { register() {}, unregisterAll() {} },
      session: {
        defaultSession: { setPermissionCheckHandler() {}, setPermissionRequestHandler() {} },
      },
    },
    "node:http": {
      request(opts, cb) {
        return {
          on() {},
          destroy() {},
          end(body) {
            if (opts.path === "/api/capture-exclusions") {
              assert.equal(opts.headers["x-mysky-ui-token"], "tok");
              postedExclusions.push(JSON.parse(String(body || "{}")));
            }
            cb?.({ statusCode: 200, resume() {} });
          },
        };
      },
      get(_u, _o, cb) {
        const obj = { ok: true, service: "mysky-ui", runtime: "virtual" };
        cb({
          statusCode: 200,
          on(k, fn) {
            if (k === "data") fn(Buffer.from(JSON.stringify(obj)));
            if (k === "end") fn();
          },
        });
        return { on() {} };
      },
    },
  };

  vm.runInNewContext(source, {
    require: (k) => modules[k],
    process: {
      pid: 24680,
      env: {
        MYSKY_VIRTUAL: "1",
        MYSKY_UI_HTTP: "http://127.0.0.1:8000",
        MYSKY_UI_TOKEN: "tok",
        MYSKY_ALLOW_SCREEN_CAPTURE: "1",
        MYSKY_ELECTRON_DATA: "/tmp/mysky-capture-excl-data",
      },
      platform: "darwin",
    },
    console: { log() {}, error() {} },
    __dirname: "/fixture/desktop/electron",
    URL,
    Buffer,
    setTimeout,
  });
  await boot;
  await new Promise((r) => setTimeout(r, 0));

  const hudWin = windows[0];
  assert.equal(hudWin.contentProtection, false);
  assert.deepEqual(JSON.parse(JSON.stringify(postedExclusions.at(-1))), {
    window_ids: [4100],
    owner_pid: 24680,
  });

  // Opening Trace and Overlay appends their exact window_ids; Preferences window is NOT excluded.
  const ev = { sender: hudWin.webContents, senderFrame: hudWin.webContents.mainFrame };
  handlers["hud:open-trace"](ev);
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(windows[1].contentProtection, false);
  assert.deepEqual(JSON.parse(JSON.stringify(postedExclusions.at(-1))), {
    window_ids: [4100, 4101],
    owner_pid: 24680,
  });

  handlers["hud:overlay-event"](ev, { type: "pointer.show", x: 0.5, y: 0.5 });
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(windows[2].contentProtection, false);
  assert.deepEqual(JSON.parse(JSON.stringify(postedExclusions.at(-1))), {
    window_ids: [4100, 4101, 4102],
    owner_pid: 24680,
  });

  handlers["hud:show-menu"](ev, { recording: false, active: false });
  lastMenuItems.find((it) => it.label === "偏好设置…").click();
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(JSON.parse(JSON.stringify(postedExclusions.at(-1))), {
    window_ids: [4100, 4101, 4102],
    owner_pid: 24680,
  });

  // Quitting clears capture exclusions on an attached external daemon.
  appEvents["before-quit"]?.();
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(JSON.parse(JSON.stringify(postedExclusions.at(-1))), {
    window_ids: [],
    owner_pid: null,
  });
});

test("stop-preview guard blocks drifted standalone stop finals while preserving real steering", () => {
  // 1. Standalone "停一下。" drifting on trailing silence to "留一下。" -> conflict!
  let preview = updateUtteranceStopPreview(undefined, "停一下。", isEmergencyStopUtterance);
  assert.deepEqual(preview, { stopTextLen: 3, sawNonStopContinuation: false });
  assert.equal(isConflictingStopPreviewFinal(preview, "留一下。", isEmergencyStopUtterance), true);
  // Idle must NOT start a task; active must NOT steer or auto-resume.
  assert.equal(
    decideVoiceFinalRoute({
      text: "留一下。",
      statusActive: false,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: false,
      stopPreviewConflict: true,
    }),
    "ignore",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "留一下。",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      stopPreviewConflict: true,
    }),
    "ignore",
  );

  // 2. Active standalone "停下。" x2 -> "请下。" and "请停一下。" -> "请调一下。" -> conflict!
  let p2 = updateUtteranceStopPreview(undefined, "停下。", isEmergencyStopUtterance);
  p2 = updateUtteranceStopPreview(p2, "停下。", isEmergencyStopUtterance);
  assert.equal(isConflictingStopPreviewFinal(p2, "请下。", isEmergencyStopUtterance), true);

  let p3 = updateUtteranceStopPreview(undefined, "请停一下。", isEmergencyStopUtterance);
  p3 = updateUtteranceStopPreview(p3, "请调一下。", isEmergencyStopUtterance); // same-len jitter
  assert.equal(p3?.sawNonStopContinuation, false);
  assert.equal(isConflictingStopPreviewFinal(p3, "请调一下。", isEmergencyStopUtterance), true);
  assert.equal(isConflictingStopPreviewFinal(p3, "", isEmergencyStopUtterance), true);

  // 3. Accurate standalone final ("停一下。") is NOT a conflict (routed straight to stop).
  assert.equal(isConflictingStopPreviewFinal(preview, "停一下。", isEmergencyStopUtterance), false);

  // 4. Real mid-task steering ("停一下。" -> "停一下，别往。" -> full sentence) marks continuation.
  let pSteer = updateUtteranceStopPreview(undefined, "停一下。", isEmergencyStopUtterance);
  pSteer = updateUtteranceStopPreview(pSteer, "停一下，别往。", isEmergencyStopUtterance);
  assert.equal(pSteer?.sawNonStopContinuation, true);
  assert.equal(
    isConflictingStopPreviewFinal(
      pSteer,
      "停一下，别往下滚了，点击打开第一个视频。",
      isEmergencyStopUtterance,
    ),
    false,
  );
  // Even if the opener word in a long final had typos, continuation evidence preserves steering.
  assert.equal(
    isConflictingStopPreviewFinal(
      pSteer,
      "留一下，别往下滚了，点击打开第一个视频。",
      isEmergencyStopUtterance,
    ),
    false,
  );

  // 5. Fast steering with zero intermediate partials still passes via stop+clause or length growth.
  const pFast = updateUtteranceStopPreview(undefined, "停下。", isEmergencyStopUtterance);
  assert.equal(isConflictingStopPreviewFinal(pFast, "停下，点左边", isEmergencyStopUtterance), false);
  assert.equal(
    isConflictingStopPreviewFinal(preview, "停一下，打开设置", isEmergencyStopUtterance),
    false,
  );

  // 6. Voiced-activity gate blocks trailing-silence pinyin drift even when char length expands:
  //    - just12: "停下。" (512ms voiced) + 256ms silence -> final "平ing夏。" (512ms voiced, 5 chars)
  //    - stay1:  "停住。" (480ms voiced) + 448ms silence -> partial "平ingzhu。" (480ms) -> final "Tingzhu." (480ms)
  let pJust12 = updateUtteranceStopPreview(undefined, "停下。", isEmergencyStopUtterance, {
    voicedMs: 512,
  });
  pJust12 = updateUtteranceStopPreview(pJust12, "停下。", isEmergencyStopUtterance, {
    voicedMs: 512,
  });
  assert.equal(
    isConflictingStopPreviewFinal(pJust12, "平ing夏。", isEmergencyStopUtterance, {
      voicedMs: 512,
    }),
    true,
  );

  let pStay1 = updateUtteranceStopPreview(undefined, "停住。", isEmergencyStopUtterance, {
    voicedMs: 480,
  });
  pStay1 = updateUtteranceStopPreview(pStay1, "平ingzhu。", isEmergencyStopUtterance, {
    voicedMs: 480,
  });
  assert.equal(pStay1?.sawNonStopContinuation, false);
  assert.equal(
    isConflictingStopPreviewFinal(pStay1, "Tingzhu.", isEmergencyStopUtterance, {
      voicedMs: 480,
    }),
    true,
  );

  // Real continued speech adds voiced_ms >= 160ms and passes both partial and final gates.
  let pRealSteer = updateUtteranceStopPreview(undefined, "停一下。", isEmergencyStopUtterance, {
    voicedMs: 320,
  });
  pRealSteer = updateUtteranceStopPreview(pRealSteer, "停一下，别往。", isEmergencyStopUtterance, {
    voicedMs: 768,
  });
  assert.equal(pRealSteer?.sawNonStopContinuation, true);
  assert.equal(
    isConflictingStopPreviewFinal(
      pRealSteer,
      "停一下，别往下滚了，点击打开第一个视频。",
      isEmergencyStopUtterance,
      { voicedMs: 2240 },
    ),
    false,
  );
  const pFastVoiced = updateUtteranceStopPreview(undefined, "停下。", isEmergencyStopUtterance, {
    voicedMs: 320,
  });
  assert.equal(
    isConflictingStopPreviewFinal(pFastVoiced, "停下，点左边", isEmergencyStopUtterance, {
      voicedMs: 704,
    }),
    false,
  );

  // 7. Verify `useHudVoice.ts` tracks per-utterance stop preview with voicedMs and guards both idle and active.
  const hookSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/hud/useHudVoice.ts"),
    "utf8",
  );
  assert.match(hookSrc, /utteranceStopPreviewRef/);
  assert.match(hookSrc, /updateUtteranceStopPreview\(/);
  assert.match(hookSrc, /isConflictingStopPreviewFinal\(/);
  assert.match(hookSrc, /holdOnStopPreviewConflict\(/);
  assert.match(hookSrc, /voicedMs:\s*payload\.voicedMs/);

  // 8. Verify `main.cjs` strips stale `MYSKY_CAPTURE_EXCLUDE_PID` when screen capture is disabled.
  const mainSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../electron/main.cjs"),
    "utf8",
  );
  assert.match(mainSrc, /delete childEnv\.MYSKY_CAPTURE_EXCLUDE_PID/);
});

test("shouldDispatchPartialSteer enforces pure length/delta and safety guards without intent keywords", () => {
  assert.equal(MIN_PARTIAL_STEER_CHARS, 4);
  assert.equal(MIN_PARTIAL_STEER_DELTA_CHARS, 2);

  // Disabled / guarded states always suppress.
  const base = {
    text: "帮我打开设置页面",
    actWhileSpeaking: true,
    voiceAutoSend: true,
    isStopPreview: false,
    isNoise: false,
    audioIncomplete: false,
  };
  assert.equal(shouldDispatchPartialSteer(base), true);
  assert.equal(shouldDispatchPartialSteer({ ...base, actWhileSpeaking: false }), false);
  assert.equal(shouldDispatchPartialSteer({ ...base, voiceAutoSend: false }), false);
  assert.equal(shouldDispatchPartialSteer({ ...base, isStopPreview: true }), false);
  assert.equal(shouldDispatchPartialSteer({ ...base, isNoise: true }), false);
  assert.equal(shouldDispatchPartialSteer({ ...base, audioIncomplete: true }), false);

  // Short fragments (< 4 non-punctuation chars) are suppressed; >= 4 pass.
  assert.equal(shouldDispatchPartialSteer({ ...base, text: "打开设" }), false);
  assert.equal(shouldDispatchPartialSteer({ ...base, text: "打开，设。" }), false);
  assert.equal(shouldDispatchPartialSteer({ ...base, text: "打开设置" }), true);

  // Punctuation-only jitter or 1-char ASR growth/edit is throttled; >= 2 char delta passes.
  assert.equal(
    shouldDispatchPartialSteer({ ...base, text: "打开设置。", prevDispatchedText: "打开设置" }),
    false,
  );
  assert.equal(
    shouldDispatchPartialSteer({ ...base, text: "打开设置页", prevDispatchedText: "打开设置" }),
    false,
  );
  assert.equal(
    shouldDispatchPartialSteer({ ...base, text: "打开设置页面", prevDispatchedText: "打开设置" }),
    true,
  );
  // 1-char mid-text ASR jitter suppressed; 2-char revision passes.
  assert.equal(
    shouldDispatchPartialSteer({ ...base, text: "打开舍置页面", prevDispatchedText: "打开设置页面" }),
    false,
  );
  assert.equal(
    shouldDispatchPartialSteer({ ...base, text: "打开网络页面", prevDispatchedText: "打开设置页面" }),
    true,
  );

  // P1-A: mismatched stop_epoch suppresses stale partial; matching epoch passes.
  assert.equal(
    shouldDispatchPartialSteer({ ...base, utteranceStopEpoch: 0, currentStopEpoch: 1 }),
    false,
  );
  assert.equal(
    shouldDispatchPartialSteer({ ...base, utteranceStopEpoch: 1, currentStopEpoch: 1 }),
    true,
  );

  // P1-D: active non-barge-in task rejects partial steer; barge-in or idle-streaming allows.
  assert.equal(
    shouldDispatchPartialSteer({ ...base, statusActive: true, bargeInActive: false }),
    false,
  );
  assert.equal(
    shouldDispatchPartialSteer({ ...base, statusActive: true, bargeInActive: true }),
    true,
  );
  assert.equal(
    shouldDispatchPartialSteer({
      ...base,
      statusActive: true,
      bargeInActive: false,
      isIdleStreamingRun: true,
    }),
    true,
  );
});

test("isUnpromotedStreamingInitStatus distinguishes empty speculative runs from real tasks", () => {
  assert.equal(
    isUnpromotedStreamingInitStatus({
      active: true,
      barge_in: true,
      goal: "",
      streaming_init: true,
    }),
    true,
  );
  assert.equal(
    isUnpromotedStreamingInitStatus({ active: true, barge_in: true, goal: "" }),
    true,
  );
  assert.equal(
    isUnpromotedStreamingInitStatus({ active: false, barge_in: false, goal: "" }, true),
    true,
  );
  assert.equal(
    isUnpromotedStreamingInitStatus(
      { active: true, barge_in: true, goal: "打开设置", streaming_init: false },
      true,
    ),
    false,
  );
  assert.equal(
    isUnpromotedStreamingInitStatus({ active: true, barge_in: true, goal: "原任务" }),
    false,
  );
  assert.equal(isUnpromotedStreamingInitStatus(null, false), false);
});

test("MySkyHudClient.partialSteer sends exact task.partial_steer wire payload", () => {
  const sent = [];
  const origWs = globalThis.WebSocket;
  const origWin = globalThis.window;

  class FakeWebSocket {
    static OPEN = 1;
    static CLOSED = 3;
    constructor(url, protocols) {
      this.url = url;
      this.protocols = protocols;
      this.readyState = FakeWebSocket.OPEN;
    }
    send(raw) {
      sent.push(JSON.parse(raw));
    }
    close() {
      this.readyState = FakeWebSocket.CLOSED;
    }
  }

  globalThis.WebSocket = FakeWebSocket;
  globalThis.window = {
    setTimeout,
    clearTimeout,
    setInterval: () => 0,
    clearInterval: () => {},
  };

  try {
    const client = new MySkyHudClient(
      "http://127.0.0.1:8000",
      "ws://127.0.0.1:8000/ws/hud",
      {
        onConnectionChange() {},
        onSnapshot() {},
        onStatus() {},
        onSettings() {},
        onConfirmRequest() {},
        onConfirmResolved() {},
        onNotice() {},
      },
      "",
    );
    assert.equal(client.partialSteer("点击搜索框", "utt-1"), false);
    client.connect();
    assert.equal(client.partialSteer("   ", "utt-1"), false);
    assert.equal(client.partialSteer("  点击搜索框  ", "utt-1"), true);
    assert.equal(client.partialSteer("点击确认"), true);
    assert.equal(client.partialSteer("带代次点击", "utt-2", 3), true);
    assert.equal(client.partialSteer("非法代次忽略", "utt-3", -1), true);
    assert.equal(client.partialSteer("带音频会话点击", "1", 2, "as-deadbeef"), true);
    assert.deepEqual(sent, [
      { type: "task.partial_steer", text: "点击搜索框", utterance_id: "utt-1" },
      { type: "task.partial_steer", text: "点击确认" },
      { type: "task.partial_steer", text: "带代次点击", utterance_id: "utt-2", stop_epoch: 3 },
      { type: "task.partial_steer", text: "非法代次忽略", utterance_id: "utt-3" },
      {
        type: "task.partial_steer",
        text: "带音频会话点击",
        utterance_id: "1",
        stop_epoch: 2,
        audio_session_id: "as-deadbeef",
      },
    ]);
    client.disconnect();

    // AudioStreamHandle tracks per-connection audio_session_id from `audio.ready`.
    let latestWs = null;
    globalThis.WebSocket = class CapturingAudioWs extends FakeWebSocket {
      constructor(url, protocols) {
        super(url, protocols);
        latestWs = this;
      }
    };
    let readyCount = 0;
    const stream = new AudioStreamHandle(
      "http://127.0.0.1:8000",
      "ws://127.0.0.1:8000/ws/hud-audio",
      {
        onReady() {
          readyCount += 1;
        },
        onSpeechStart() {},
        onPartial() {},
        onFinal() {},
        onUnavailable() {},
        onClose() {},
      },
      "",
    );
    const initialSid = stream.getSessionId();
    assert.ok(initialSid.startsWith("hud-as-"));
    latestWs.onmessage({
      data: JSON.stringify({
        type: "audio.ready",
        sample_rate: 16000,
        asr_mode: "local",
        audio_session_id: "as-1234abcd",
      }),
    });
    assert.equal(readyCount, 1);
    assert.equal(stream.getSessionId(), "as-1234abcd");
    stream.closeImmediate();
  } finally {
    globalThis.WebSocket = origWs;
    globalThis.window = origWin;
  }
});

test("Settings helpers persist, patch, and rebase act_while_speaking cleanly", () => {
  const saved = {
    work_mode: "continuous",
    voice_channel: "local",
    voice_auto_send: true,
    act_while_speaking: true,
    voice_tts: false,
    safety_mode: "supervised",
    takeover_guard: false,
    use_ax_tree: false,
    record_session: false,
    gateway_url: "ws://127.0.0.1:8000/ws/session",
    gateway_auth_configured: false,
    max_fps: 3,
    max_steps: 25,
    protected_titles: ["1password"],
    revision: 4,
  };

  // Missing `act_while_speaking` defaults to `true`.
  const legacySaved = { ...saved };
  delete legacySaved.act_while_speaking;
  assert.equal(toDraft(legacySaved).act_while_speaking, true);

  const draft = { ...toDraft(saved), act_while_speaking: false };
  const dirty = new Set(["act_while_speaking"]);
  const patch = buildSparsePatch(draft, saved, dirty);
  assert.deepEqual(patch, { expected_revision: 4, act_while_speaking: false });

  // Rebase preserves dirty `act_while_speaking` when remote updates an unrelated field.
  const remoteUpdated = { ...saved, max_steps: 40, revision: 5 };
  const rebased = rebaseDraftOnRemote(draft, toDraft(saved), dirty, remoteUpdated);
  assert.equal(rebased.nextDraft.act_while_speaking, false);
  assert.equal(rebased.nextDraft.max_steps, "40");
  assert.equal(rebased.nextDirty.has("act_while_speaking"), true);
  assert.equal(rebased.otherConflict, false);
});

test("Speculative act-while-speaking badges render in overlay, trace atomic log, notice, and UI sources", () => {
  // Overlay label and speculative flag.
  const overlayAct = extractOverlayActionFromTrace({
    kind: "step.proposal",
    step: 1,
    speculative: true,
    action: { action: "click", x: 500, y: 500 },
  });
  assert.ok(overlayAct);
  assert.equal(overlayAct.speculative, true);
  assert.equal(overlayAct.label, "边说边动 · 点击");

  // Trace atomic log meta includes `边说边动`.
  const logText = formatRunsAsAtomicLog([
    {
      runId: 1,
      goal: "点设置",
      state: "done",
      steps: [
        {
          step: 1,
          speculative: true,
          model: "test-model",
          modelLatencyMs: 180,
          status: "ok",
          atomicAction: "move 500,500\nclick",
        },
      ],
    },
  ]);
  assert.match(logText, /\[Step 1 · 边说边动 · test-model · 180ms · ok\]/);

  // Humanized notice preserves `边说边动 · ` prefix while localizing action text.
  assert.equal(
    humanizeNoticeText("边说边动 · click (500, 500) — CONFIRM"),
    "边说边动 · 点击「CONFIRM」(500, 500)",
  );

  // Source wiring checks for useHudVoice, HudApp, SettingsApp, and TraceApp.
  const hookSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/hud/useHudVoice.ts"),
    "utf8",
  );
  assert.match(hookSrc, /shouldDispatchPartialSteer\(/);
  assert.match(hookSrc, /clientRef\.current\?\.partialSteer\(/);
  assert.match(hookSrc, /partialSteerStartedIdleRunRef/);
  assert.match(hookSrc, /utteranceStopEpochRef/);
  assert.match(hookSrc, /isUnpromotedStreamingInit\(/);
  assert.match(hookSrc, /discardUnpromotedStreamingInit\(/);
  assert.match(hookSrc, /activeAnonPartialUidRef/);
  assert.match(hookSrc, /stopEpochIncreased/);
  assert.match(hookSrc, /getSessionId\(\)/);
  assert.match(hookSrc, /poisonedUnidentifiedRef\.current = false;/);

  const hudAppSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/hud/HudApp.tsx"),
    "utf8",
  );
  assert.match(hudAppSrc, /statusStopEpoch/);

  const settingsSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/settings/SettingsApp.tsx"),
    "utf8",
  );
  assert.match(settingsSrc, /title="边说边干"/);
  assert.match(settingsSrc, /badge="★ 推荐"/);
  assert.match(settingsSrc, /act_while_speaking/);

  // Stale optimistic idle-partial bargeInActive clears when a new non-barge-in run starts.
  assert.equal(
    shouldClearLocalBargeInOnStatus({
      bargeInActive: true,
      prevStatusActive: false,
      statusActive: true,
      prevBackendBargeIn: false,
      backendBargeIn: false,
      bargeInRunId: null,
      currentRunId: 9,
    }),
    true,
  );
  assert.equal(
    shouldClearLocalBargeInOnStatus({
      bargeInActive: true,
      prevStatusActive: false,
      statusActive: true,
      prevBackendBargeIn: false,
      backendBargeIn: true,
      bargeInRunId: null,
      currentRunId: 9,
    }),
    false,
  );

  const traceSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/trace/TraceApp.tsx"),
    "utf8",
  );
  assert.match(traceSrc, /ev\.kind === "run\.goal"/);
  assert.match(traceSrc, /ev\.reason === "discarded"/);
  assert.match(traceSrc, /ev\.reason === "streaming_utterance_discarded"/);
  assert.match(traceSrc, /run\.steps\.length === 0/);
});
