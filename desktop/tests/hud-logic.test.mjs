import test from "node:test";
import assert from "node:assert/strict";

import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

import {
  humanizeNoticeText,
  humanizeProbeError,
  isEmergencyStopUtterance,
  isIdleVoiceNoise,
} from "../src/shared/copy.ts";
import {
  buildUiAuthHeaders,
  buildWsProtocols,
  UI_TOKEN_HEADER,
  WS_SUBPROTOCOL,
  WS_TICKET_PREFIX,
} from "../src/shared/client.ts";
import {
  classifyHudKeyAction,
  joinUtteranceParts,
  mergeUtteranceChunk,
  rememberBoundedId,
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
