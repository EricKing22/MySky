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
  STEER_SENT_TOAST,
} from "../src/shared/copy.ts";
import {
  AudioStreamHandle,
  buildUiAuthHeaders,
  buildWsProtocols,
  MySkyHudClient,
  UI_TOKEN_HEADER,
  WS_SUBPROTOCOL,
  WS_TICKET_PREFIX,
} from "../src/shared/client.ts";
import {
  classifyHudKeyAction,
  decideSpeechStartAction,
  decideTextSubmitRoute,
  decideVoiceFinalRoute,
  deriveBriefText,
  deriveHudMood,
  joinUtteranceParts,
  mergeUtteranceChunk,
  rememberBoundedId,
  shouldClearLocalBargeInOnStatus,
  shouldResumeBargeInOnTeardown,
} from "../src/hud/hudHelpers.ts";

test("isEmergencyStopUtterance distinguishes standalone stops from normal commands", () => {
  assert.equal(isEmergencyStopUtterance("停下"), true);
  assert.equal(isEmergencyStopUtterance("快停下来！"), true);
  assert.equal(isEmergencyStopUtterance("别操作了，停一下"), true);
  assert.equal(isEmergencyStopUtterance("stop"), true);
  assert.equal(isEmergencyStopUtterance("STOP now!"), true);
  assert.equal(isEmergencyStopUtterance("取消"), true);

  // Mid-speech partial mode must not false-trigger on ambiguous words like "取消" or "暂停"
  assert.equal(isEmergencyStopUtterance("取消", { partial: true }), false);
  assert.equal(isEmergencyStopUtterance("暂停", { partial: true }), false);
  assert.equal(isEmergencyStopUtterance("停下来", { partial: true }), true);
  assert.equal(isEmergencyStopUtterance("stop now", { partial: true }), true);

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
  assert.equal(
    humanizeNoticeText("gateway_error: dual_mode_unsupported"),
    "当前网关未开启双脑模式，请切回单模型（AURA）或检查网关双脑配置。",
  );
  assert.equal(
    humanizeNoticeText(
      "gateway_error: invalid goal.ack: error: Duplex mode 'dual' is not available on this gateway (supported: single)",
    ),
    "当前网关未开启双脑模式，请切回单模型（AURA）或检查网关双脑配置。",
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
          popup() {
            const dualItem = items.find((it) => typeof it.label === "string" && it.label.includes("双脑"));
            if (dualItem && typeof dualItem.click === "function") dualItem.click();
          },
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
  // Immediate release with current/newer epoch yields macOS app focus cleanly.
  handlers["hud:release-focus"](ev, { epoch: 3 });
  assert.deepEqual(trace, [
    ["hud.blur"],
    ["hud.setFocusable", false],
    ["app.hide"],
    ["hud.showInactive"],
  ]);
  // HUD menu displays single-model AURA (default) vs dual-brain toggle and sends mode IPC.
  trace.length = 0;
  handlers["hud:show-menu"](ev, { recording: false, active: false, duplexMode: "single" });
  const built = trace.find((item) => item[0] === "menu.build");
  assert.ok(built && built[1].includes("✓ 单模型（AURA 默认）"));
  assert.ok(built && built[1].includes("双脑协作模式"));
  assert.ok(
    trace.some((item) => item[0] === "wc.send" && item[1] === "hud:set-duplex-mode" && item[2] === "dual"),
  );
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
    "打断中，请说纠偏…",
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
  assert.equal(BARGE_IN_DRAFT_HINT, "已打断，确认后回车纠偏");
  assert.equal(STEER_SENT_TOAST, "已发送纠偏");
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
    assert.equal(client.steerGoal("  点下面那个按钮  "), true);
    assert.equal(client.steerGoal("   "), false);
    assert.equal(client.resumeAfterBargeIn(), true);

    assert.deepEqual(sent, [
      { type: "task.barge_in" },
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
