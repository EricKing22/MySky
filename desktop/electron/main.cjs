"use strict";

const crypto = require("node:crypto");
const fs = require("node:fs");
const http = require("node:http");
const net = require("node:net");
const path = require("node:path");
const { spawn } = require("node:child_process");
const electron = require("electron");

const { app, BrowserWindow, Menu, clipboard, ipcMain, screen } = electron;
const dialog = electron.dialog;
const globalShortcut = electron.globalShortcut;
const session = electron.session;

const PROJECT_ROOT = path.resolve(__dirname, "..", "..");
const DESKTOP_ROOT = path.resolve(__dirname, "..");
const RENDERER_DIST = path.join(DESKTOP_ROOT, "dist");
const PRELOAD_ENTRY = path.join(__dirname, "preload.cjs");
const ENV_DATA_DIR = String(process.env.MYSKY_ELECTRON_DATA || "").trim();
const DATA_DIR = ENV_DATA_DIR
  ? path.resolve(ENV_DATA_DIR)
  : path.join(PROJECT_ROOT, ".electron-data");
const ALLOW_SCREEN_CAPTURE = /^(1|true|yes|on)$/i.test(
  String(process.env.MYSKY_ALLOW_SCREEN_CAPTURE || "").trim(),
);

const MARGIN_EDGE = 20;
const CAPSULE_W = 96;
const CAPSULE_H = 50;
const HUD_CANVAS_W = 392;
const HUD_CANVAS_H = 300;
const UI_TOKEN_HEADER = "x-mysky-ui-token";

try {
  fs.mkdirSync(DATA_DIR, { recursive: true });
} catch (err) {
  const detail = err instanceof Error ? err.message : String(err);
  throw new Error(`Failed to prepare Electron data directory '${DATA_DIR}': ${detail}`);
}
app.setPath("userData", DATA_DIR);
app.setPath("sessionData", DATA_DIR);

const shell = {
  hud: null,
  settings: null,
  trace: null,
  overlay: null,
  daemonChild: null,
  daemonOrigin: "",
  daemonWs: "",
  uiToken: "",
  runtimeKind: "desktop",
  pinned: true,
  tracePinned: true,
  traceClickThrough: false,
  overlayEnabled: true,
  overlayReady: false,
  overlayVisible: false,
  overlayPendingEvents: [],
  expanded: false,
  hudFixedCanvas: false,
  hudIgnoreMouse: false,
  hudContentW: CAPSULE_W,
  hudContentH: CAPSULE_H,
  stoleAppFocus: false,
  appActive: false,
  clientFocusEpoch: 0,
  anchorRight: 0,
  anchorBottom: 0,
  captureExclusionsDesiredJson: "",
  captureExclusionsSentJson: "",
  captureExclusionsInFlight: false,
  shuttingDown: false,
};

function clampNumber(val, lo, hi) {
  return Math.max(lo, Math.min(hi, val));
}

function reserveLoopbackPort() {
  return new Promise((resolve, reject) => {
    const probe = net.createServer();
    probe.unref();
    probe.on("error", reject);
    probe.listen(0, "127.0.0.1", () => {
      const addr = probe.address();
      const port = typeof addr === "object" && addr ? addr.port : 0;
      probe.close(() => resolve(port));
    });
  });
}

function resolvePythonExecutable() {
  const explicit = (process.env.MYSKY_PYTHON || "").trim();
  if (explicit) return explicit;
  const venvBins = [
    path.join(PROJECT_ROOT, ".venv", "bin", "python"),
    path.join(PROJECT_ROOT, ".venv", "Scripts", "python.exe"),
  ];
  for (const candidate of venvBins) {
    if (fs.existsSync(candidate)) return candidate;
  }
  return process.platform === "win32" ? "python" : "python3";
}

function queryDaemonHealth(origin, token) {
  return new Promise((resolve) => {
    const headers = token ? { [UI_TOKEN_HEADER]: token } : {};
    const req = http.get(`${origin}/api/health`, { timeout: 1000, headers }, (res) => {
      const chunks = [];
      res.on("data", (chunk) => chunks.push(chunk));
      res.on("end", () => {
        if (res.statusCode !== 200) {
          resolve(null);
          return;
        }
        try {
          const parsed = JSON.parse(Buffer.concat(chunks).toString("utf8"));
          if (parsed && parsed.ok === true && parsed.service === "mysky-ui") {
            resolve(parsed);
            return;
          }
        } catch (_err) {
          // Ignore malformed health payload
        }
        resolve(null);
      });
    });
    req.on("error", () => resolve(null));
    req.on("timeout", () => {
      req.destroy();
      resolve(null);
    });
  });
}

function postDaemonStop(origin, token) {
  return new Promise((resolve) => {
    if (!origin || !token) {
      resolve(false);
      return;
    }
    const parsed = new URL(`${origin}/api/stop`);
    const req = http.request(
      {
        hostname: parsed.hostname,
        port: parsed.port,
        path: parsed.pathname,
        method: "POST",
        timeout: 1500,
        headers: {
          [UI_TOKEN_HEADER]: token,
          "Content-Length": "0",
        },
      },
      (res) => {
        res.resume();
        resolve(res.statusCode === 200);
      },
    );
    req.on("error", () => resolve(false));
    req.on("timeout", () => {
      req.destroy();
      resolve(false);
    });
    req.end();
  });
}

function extractNativeWindowId(win) {
  if (!win || win.isDestroyed() || typeof win.getMediaSourceId !== "function") {
    return null;
  }
  try {
    const raw = String(win.getMediaSourceId() || "");
    const match = /^window:(\d+):/.exec(raw);
    if (!match) return null;
    const id = Number.parseInt(match[1], 10);
    return Number.isSafeInteger(id) && id > 0 && id <= 0xffffffff ? id : null;
  } catch (_err) {
    return null;
  }
}

function postCaptureExclusions(origin, token, bodyJson) {
  return new Promise((resolve) => {
    if (!origin || !token) {
      resolve(false);
      return;
    }
    const parsed = new URL(`${origin}/api/capture-exclusions`);
    const req = http.request(
      {
        hostname: parsed.hostname,
        port: parsed.port,
        path: parsed.pathname,
        method: "POST",
        timeout: 1500,
        headers: {
          [UI_TOKEN_HEADER]: token,
          "Content-Type": "application/json",
          "Content-Length": String(Buffer.byteLength(bodyJson, "utf8")),
        },
      },
      (res) => {
        if (typeof res.resume === "function") res.resume();
        resolve(res.statusCode === 200);
      },
    );
    req.on("error", () => resolve(false));
    req.on("timeout", () => {
      if (typeof req.destroy === "function") req.destroy();
      resolve(false);
    });
    req.end(bodyJson);
  });
}

function buildCaptureExclusionsPayload({ clear = false } = {}) {
  if (clear) {
    return JSON.stringify({ window_ids: [], owner_pid: null });
  }
  const seen = new Set();
  for (const win of [shell.hud, shell.trace, shell.overlay]) {
    const wid = extractNativeWindowId(win);
    if (wid !== null) seen.add(wid);
  }
  const ownerPid =
    Number.isSafeInteger(process.pid) && process.pid > 0 && process.pid <= 0x7fffffff
      ? process.pid
      : null;
  return JSON.stringify({
    window_ids: Array.from(seen).sort((a, b) => a - b),
    owner_pid: ownerPid,
  });
}

function flushCaptureExclusions() {
  if (shell.captureExclusionsInFlight) return;
  const targetJson = shell.captureExclusionsDesiredJson;
  if (!targetJson || targetJson === shell.captureExclusionsSentJson) return;
  if (!shell.daemonOrigin || !shell.uiToken) return;
  shell.captureExclusionsInFlight = true;
  void postCaptureExclusions(shell.daemonOrigin, shell.uiToken, targetJson)
    .then((ok) => {
      if (ok) {
        shell.captureExclusionsSentJson = targetJson;
      }
    })
    .finally(() => {
      shell.captureExclusionsInFlight = false;
      if (
        shell.captureExclusionsDesiredJson &&
        shell.captureExclusionsDesiredJson !== targetJson
      ) {
        flushCaptureExclusions();
      }
    });
}

function syncCaptureExclusions(opts) {
  if (!ALLOW_SCREEN_CAPTURE || process.platform !== "darwin") return;
  if (!shell.daemonOrigin || !shell.uiToken) return;
  const clear = Boolean((opts && opts.clear) || shell.shuttingDown);
  shell.captureExclusionsDesiredJson = buildCaptureExclusionsPayload({ clear });
  flushCaptureExclusions();
}

async function waitForDaemonReady(origin, token, expectedRuntime, childRef, timeoutMs) {
  let exitInfo = null;
  let spawnErr = null;
  if (childRef && typeof childRef.once === "function") {
    childRef.once("error", (err) => {
      spawnErr = err;
    });
    childRef.once("exit", (code, signal) => {
      exitInfo = { code, signal };
    });
  }
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (spawnErr) {
      throw new Error(`Failed to launch MySky UI daemon: ${spawnErr.message || spawnErr}`);
    }
    if (exitInfo) {
      throw new Error(
        `MySky UI daemon exited prematurely (code=${exitInfo.code}, signal=${exitInfo.signal})`,
      );
    }
    const info = await queryDaemonHealth(origin, token);
    if (info) {
      if (info.runtime !== expectedRuntime) {
        throw new Error(
          `MySky UI daemon runtime mismatch: expected ${expectedRuntime}, got ${info.runtime}`,
        );
      }
      return info;
    }
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error(`Timed out waiting for MySky UI daemon at ${origin}`);
}

function parseLoopbackOrigin(raw) {
  const url = new URL(raw);
  const host = url.hostname.toLowerCase();
  if (!["http:", "https:"].includes(url.protocol)) {
    throw new Error("Only HTTP/HTTPS daemon URLs are permitted");
  }
  if (!["127.0.0.1", "localhost", "::1", "[::1]"].includes(host)) {
    throw new Error(`Refusing non-loopback UI daemon host: ${host}`);
  }
  if (url.username || url.password) {
    throw new Error("UI daemon URL must not include credentials");
  }
  return url.origin;
}

async function bootstrapDaemon() {
  const wantVirtual = ["1", "true", "yes"].includes(
    String(process.env.MYSKY_VIRTUAL || "").trim().toLowerCase(),
  );
  const expectedRuntime = wantVirtual ? "virtual" : "desktop";
  const externalHttp = (process.env.MYSKY_UI_HTTP || "").trim();
  const externalToken = (process.env.MYSKY_UI_TOKEN || "").trim();

  if (externalHttp) {
    if (!externalToken) {
      throw new Error("MYSKY_UI_HTTP requires MYSKY_UI_TOKEN for authenticated daemon reuse");
    }
    const origin = parseLoopbackOrigin(externalHttp);
    const health = await queryDaemonHealth(origin, externalToken);
    if (health && health.runtime === expectedRuntime) {
      shell.daemonOrigin = origin;
      shell.daemonWs = `${origin.replace(/^http/, "ws")}/ws/hud`;
      shell.uiToken = externalToken;
      shell.runtimeKind = health.runtime;
      return;
    }
    throw new Error(
      `External UI daemon at ${origin} failed authenticated health/runtime check (expected ${expectedRuntime})`,
    );
  }

  const port = await reserveLoopbackPort();
  const origin = `http://127.0.0.1:${port}`;
  const token = externalToken || crypto.randomBytes(32).toString("base64url");
  const pyBin = resolvePythonExecutable();
  const spawnArgs = ["-m", "mysky", "ui", "--host", "127.0.0.1", "--port", String(port)];
  if (wantVirtual) spawnArgs.push("--virtual");
  const gatewayUrl = (process.env.MYSKY_GATEWAY_URL || "").trim();
  if (gatewayUrl) spawnArgs.push("--gateway-url", gatewayUrl);

  const childEnv = {
    ...process.env,
    MYSKY_UI_TOKEN: token,
    MYSKY_UI_DIST: RENDERER_DIST,
  };
  if (
    ALLOW_SCREEN_CAPTURE &&
    process.platform === "darwin" &&
    Number.isSafeInteger(process.pid) &&
    process.pid > 0 &&
    process.pid <= 0x7fffffff
  ) {
    childEnv.MYSKY_CAPTURE_EXCLUDE_PID = String(process.pid);
  } else {
    delete childEnv.MYSKY_CAPTURE_EXCLUDE_PID;
  }
  const isWin = process.platform === "win32";
  const proc = spawn(pyBin, spawnArgs, {
    cwd: PROJECT_ROOT,
    env: childEnv,
    stdio: isWin ? ["ignore", "pipe", "pipe"] : "inherit",
    ...(isWin ? { windowsHide: true } : {}),
  });
  if (isWin) {
    if (proc.stdout && process.stdout) proc.stdout.pipe(process.stdout);
    if (proc.stderr && process.stderr) proc.stderr.pipe(process.stderr);
  }
  shell.daemonChild = proc;

  const health = await waitForDaemonReady(origin, token, expectedRuntime, proc, 12000);
  shell.daemonOrigin = origin;
  shell.daemonWs = `ws://127.0.0.1:${port}/ws/hud`;
  shell.uiToken = token;
  shell.runtimeKind = health.runtime;
}

function lockWindowNavigation(win) {
  win.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  win.webContents.on("will-navigate", (ev, targetUrl) => {
    try {
      if (new URL(targetUrl).origin !== shell.daemonOrigin) {
        ev.preventDefault();
      }
    } catch (_err) {
      ev.preventDefault();
    }
  });
}

function isAuthorizedIpc(event, expectedWin) {
  if (!expectedWin || expectedWin.isDestroyed()) return false;
  if (event.sender !== expectedWin.webContents) return false;
  const frame = event.senderFrame;
  if (!frame || frame !== expectedWin.webContents.mainFrame) return false;
  if (!shell.daemonOrigin) return false;
  try {
    return new URL(frame.url).origin === shell.daemonOrigin;
  } catch (_err) {
    return false;
  }
}

function isAnyShellWindow(event) {
  return (
    isAuthorizedIpc(event, shell.hud) ||
    isAuthorizedIpc(event, shell.settings) ||
    isAuthorizedIpc(event, shell.trace)
  );
}

function hudWorkAreaForMove(rawRight, rawBottom, visibleW, visibleH, dx, dy) {
  const centerX = Math.round(rawRight - visibleW / 2);
  const centerY = Math.round(rawBottom - visibleH / 2);
  const probeX = dx > 0 ? Math.round(rawRight) : dx < 0 ? Math.round(rawRight - visibleW) : centerX;
  const probeY =
    dy > 0 ? Math.round(rawBottom) : dy < 0 ? Math.round(rawBottom - visibleH) : centerY;
  if (typeof screen.getDisplayNearestPoint === "function") {
    const nearest = screen.getDisplayNearestPoint({ x: probeX, y: probeY });
    if (nearest && nearest.workArea) return nearest.workArea;
  }
  return currentWorkArea();
}

function clampAnchorInDisplays(rawRight, rawBottom, visibleW, visibleH, area) {
  const displays = typeof screen.getAllDisplays === "function" ? screen.getAllDisplays() : [];
  const otherWorkAreas = [];
  for (const disp of displays) {
    const wa = disp && disp.workArea;
    if (!wa) continue;
    if (wa.x === area.x && wa.y === area.y && wa.width === area.width && wa.height === area.height) {
      continue;
    }
    otherWorkAreas.push(wa);
  }

  // Step 1: clamp vertical motion; only cross a top/bottom seam where the adjacent
  // display actually spans the capsule's horizontal footprint.
  const rawLeft = rawRight - visibleW;
  let topNeighbor = null;
  let bottomNeighbor = null;
  for (const wa of otherWorkAreas) {
    const fitsX = rawLeft >= wa.x + 8 && rawRight <= wa.x + wa.width - 8;
    if (!fitsX) continue;
    if (Math.abs(wa.y + wa.height - area.y) <= 2) topNeighbor = wa;
    if (Math.abs(wa.y - (area.y + area.height)) <= 2) bottomNeighbor = wa;
  }
  const minBottom = topNeighbor ? topNeighbor.y + 8 + visibleH : area.y + 8 + visibleH;
  const maxBottom = bottomNeighbor ? bottomNeighbor.y + bottomNeighbor.height - 8 : area.y + area.height - 8;
  const nextBottom = clampNumber(Math.round(rawBottom), minBottom, maxBottom);

  // If vertical motion crossed into a vertical neighbor, evaluate horizontal seams against it.
  let activeArea = area;
  if (topNeighbor && nextBottom - visibleH < area.y) {
    activeArea = topNeighbor;
  } else if (bottomNeighbor && nextBottom > area.y + area.height) {
    activeArea = bottomNeighbor;
  }

  // Step 2: clamp horizontal motion; only cross a left/right seam where the adjacent
  // display actually spans the capsule's clamped vertical footprint.
  const nextTop = nextBottom - visibleH;
  let leftNeighbor = null;
  let rightNeighbor = null;
  for (const disp of displays) {
    const wa = disp && disp.workArea;
    if (!wa) continue;
    if (
      wa.x === activeArea.x &&
      wa.y === activeArea.y &&
      wa.width === activeArea.width &&
      wa.height === activeArea.height
    ) {
      continue;
    }
    const fitsY = nextTop >= wa.y + 8 && nextBottom <= wa.y + wa.height - 8;
    if (!fitsY) continue;
    if (Math.abs(wa.x + wa.width - activeArea.x) <= 2) leftNeighbor = wa;
    if (Math.abs(wa.x - (activeArea.x + activeArea.width)) <= 2) rightNeighbor = wa;
  }
  const minRight = leftNeighbor ? leftNeighbor.x + 8 + visibleW : activeArea.x + 8 + visibleW;
  const maxRight = rightNeighbor
    ? rightNeighbor.x + rightNeighbor.width - 8
    : activeArea.x + activeArea.width - 8;
  const nextRight = clampNumber(Math.round(rawRight), minRight, maxRight);

  return { right: nextRight, bottom: nextBottom };
}

function currentWorkArea() {
  if (shell.hud && !shell.hud.isDestroyed() && typeof shell.hud.getBounds === "function") {
    const b = shell.hud.getBounds();
    if (shell.hudFixedCanvas) {
      const vw = Math.min(b.width, shell.hudContentW || CAPSULE_W);
      const vh = Math.min(b.height, shell.hudContentH || CAPSULE_H);
      return screen.getDisplayMatching({
        x: b.x + b.width - vw,
        y: b.y + b.height - vh,
        width: vw,
        height: vh,
      }).workArea;
    }
    return screen.getDisplayMatching(b).workArea;
  }
  return screen.getPrimaryDisplay().workArea;
}

function applyHudIgnoreMouse(ignore, opts) {
  const next = Boolean(ignore);
  if (!shell.hud || shell.hud.isDestroyed() || !shell.hudFixedCanvas) {
    shell.hudIgnoreMouse = false;
    return;
  }
  const force = Boolean(opts && opts.force);
  if (!force && shell.hudIgnoreMouse === next) return;
  shell.hudIgnoreMouse = next;
  if (typeof shell.hud.setIgnoreMouseEvents === "function") {
    if (next) {
      shell.hud.setIgnoreMouseEvents(true, { forward: true });
    } else {
      shell.hud.setIgnoreMouseEvents(false);
    }
  }
}

function placeHudAnchored(width, height) {
  if (!shell.hud || shell.hud.isDestroyed()) return;
  const area = currentWorkArea();
  const maxW = Math.max(CAPSULE_W, Math.min(460, area.width - 24));
  const maxH = Math.max(CAPSULE_H, Math.min(440, area.height - 24));
  const visibleW = clampNumber(Math.round(width), CAPSULE_W, maxW);
  const visibleH = clampNumber(Math.round(height), CAPSULE_H, maxH);
  shell.hudContentW = visibleW;
  shell.hudContentH = visibleH;
  const minW = shell.hudFixedCanvas ? Math.min(HUD_CANVAS_W, maxW) : CAPSULE_W;
  const minH = shell.hudFixedCanvas ? Math.min(HUD_CANVAS_H, maxH) : CAPSULE_H;
  const targetW = clampNumber(Math.max(visibleW, minW), minW, maxW);
  const targetH = clampNumber(Math.max(visibleH, minH), minH, maxH);
  const clampedRight = clampNumber(
    Math.round(shell.anchorRight),
    area.x + 8 + visibleW,
    area.x + area.width - 8,
  );
  const clampedBottom = clampNumber(
    Math.round(shell.anchorBottom),
    area.y + 8 + visibleH,
    area.y + area.height - 8,
  );
  const left = clampedRight - targetW;
  const top = clampedBottom - targetH;
  if (typeof shell.hud.getBounds === "function") {
    const cur = shell.hud.getBounds();
    if (
      cur &&
      cur.x === left &&
      cur.y === top &&
      cur.width === targetW &&
      cur.height === targetH
    ) {
      return;
    }
  }
  if (typeof shell.hud.setBounds === "function") {
    shell.hud.setBounds({ x: left, y: top, width: targetW, height: targetH }, false);
  }
}

function applyFloatingSpacePinning(win, opts) {
  if (!win || win.isDestroyed()) return;
  const pinned = opts ? opts.pinned !== false : true;
  const level = (opts && opts.level) || "screen-saver";
  const relativeLevel = opts && typeof opts.relativeLevel === "number" ? opts.relativeLevel : 0;
  if (process.platform === "darwin" && typeof win.setVisibleOnAllWorkspaces === "function") {
    // Keep floating NSPanel windows visible across every Space including native macOS
    // Full-Screen App Spaces, without triggering Electron's process-type bounce.
    win.setVisibleOnAllWorkspaces(pinned, {
      visibleOnFullScreen: pinned,
      skipTransformProcessType: true,
    });
  }
  if (typeof win.setAlwaysOnTop === "function") {
    if (pinned) {
      win.setAlwaysOnTop(true, level, relativeLevel);
    } else {
      win.setAlwaysOnTop(false, "normal");
    }
  }
}

function applyPinState(nextPinned) {
  shell.pinned = Boolean(nextPinned);
  applyFloatingSpacePinning(shell.hud, {
    pinned: shell.pinned,
    level: "screen-saver",
    relativeLevel: 1,
  });
}

function createHudWindow() {
  const area = screen.getPrimaryDisplay().workArea;
  shell.anchorRight = area.x + area.width - MARGIN_EDGE;
  shell.anchorBottom = area.y + area.height - MARGIN_EDGE;
  shell.clientFocusEpoch = 0;
  shell.expanded = false;
  shell.hudFixedCanvas = false;
  shell.hudIgnoreMouse = false;
  shell.hudContentW = CAPSULE_W;
  shell.hudContentH = CAPSULE_H;

  const protoHasClickThrough =
    process.platform === "darwin" &&
    typeof BrowserWindow.prototype?.setIgnoreMouseEvents === "function";
  const maxW = Math.max(CAPSULE_W, Math.min(460, area.width - 24));
  const maxH = Math.max(CAPSULE_H, Math.min(440, area.height - 24));
  const initialW = protoHasClickThrough ? Math.min(HUD_CANVAS_W, maxW) : CAPSULE_W;
  const initialH = protoHasClickThrough ? Math.min(HUD_CANVAS_H, maxH) : CAPSULE_H;

  const win = new BrowserWindow({
    ...(process.platform === "darwin" ? { type: "panel" } : {}),
    width: initialW,
    height: initialH,
    x: clampNumber(shell.anchorRight - initialW, area.x + 8, area.x + area.width - initialW - 8),
    y: clampNumber(shell.anchorBottom - initialH, area.y + 8, area.y + area.height - initialH - 8),
    frame: false,
    transparent: true,
    backgroundColor: "#00000000",
    hasShadow: false,
    resizable: false,
    movable: true,
    minimizable: false,
    maximizable: false,
    fullscreenable: false,
    skipTaskbar: true,
    focusable: false,
    alwaysOnTop: shell.pinned,
    show: false,
    webPreferences: {
      preload: PRELOAD_ENTRY,
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      webSecurity: true,
    },
  });

  if (typeof win.setContentProtection === "function") {
    // Exclude the floating HUD overlay (and its running spinner) from OS screen captures
    // (macOS NSWindow.sharingType = .none; Windows WDA_EXCLUDEFROMCAPTURE) so screen
    // capture / frame_digest / VLM grounding observe only the underlying desktop,
    // unless explicitly opted into screen recording via MYSKY_ALLOW_SCREEN_CAPTURE=1.
    win.setContentProtection(!ALLOW_SCREEN_CAPTURE);
  }
  applyFloatingSpacePinning(win, {
    pinned: shell.pinned,
    level: "screen-saver",
    relativeLevel: 1,
  });
  lockWindowNavigation(win);

  win.once("ready-to-show", () => {
    if (!win.isDestroyed()) {
      applyFloatingSpacePinning(win, {
        pinned: shell.pinned,
        level: "screen-saver",
        relativeLevel: 1,
      });
      win.showInactive();
      if (shell.hudFixedCanvas) {
        applyHudIgnoreMouse(shell.hudIgnoreMouse, { force: true });
      }
      syncCaptureExclusions();
    }
  });
  win.on("closed", () => {
    shell.hud = null;
    shell.hudFixedCanvas = false;
    shell.hudIgnoreMouse = false;
    applyTraceClickThrough(false);
    syncCaptureExclusions();
  });

  shell.hud = win;
  shell.hudFixedCanvas =
    process.platform === "darwin" && typeof win.setIgnoreMouseEvents === "function";
  if (shell.hudFixedCanvas) {
    if (!protoHasClickThrough) {
      placeHudAnchored(HUD_CANVAS_W, HUD_CANVAS_H);
    }
    applyHudIgnoreMouse(true, { force: true });
  }
  syncCaptureExclusions();
  win.loadURL(`${shell.daemonOrigin}/hud.html`);
}

function openPreferencesWindow() {
  if (shell.settings && !shell.settings.isDestroyed()) {
    if (shell.settings.isMinimized()) shell.settings.restore();
    if (process.platform === "darwin" && typeof app.focus === "function") {
      app.focus({ steal: true });
      shell.stoleAppFocus = true;
      shell.appActive = true;
    }
    shell.settings.show();
    shell.settings.focus();
    shell.settings.webContents.send("settings:refresh");
    return;
  }

  const win = new BrowserWindow({
    width: 780,
    height: 600,
    minWidth: 680,
    minHeight: 500,
    frame: false,
    transparent: true,
    backgroundColor: "#00000000",
    hasShadow: true,
    resizable: true,
    show: false,
    webPreferences: {
      preload: PRELOAD_ENTRY,
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      webSecurity: true,
    },
  });

  lockWindowNavigation(win);
  win.once("ready-to-show", () => {
    if (!win.isDestroyed()) {
      if (process.platform === "darwin" && typeof app.focus === "function") {
        app.focus({ steal: true });
        shell.stoleAppFocus = true;
        shell.appActive = true;
      }
      win.show();
      win.focus();
    }
  });
  win.on("close", (ev) => {
    if (!shell.shuttingDown) {
      ev.preventDefault();
      win.hide();
    }
  });
  win.on("closed", () => {
    shell.settings = null;
  });

  shell.settings = win;
  win.loadURL(`${shell.daemonOrigin}/settings.html`);
}

function applyTracePinState(nextPinned) {
  shell.tracePinned = Boolean(nextPinned);
  applyFloatingSpacePinning(shell.trace, {
    pinned: shell.tracePinned,
    level: "screen-saver",
    relativeLevel: 0,
  });
}

function applyTraceClickThrough(nextIgnore) {
  shell.traceClickThrough = Boolean(nextIgnore);
  if (
    shell.trace &&
    !shell.trace.isDestroyed() &&
    typeof shell.trace.setIgnoreMouseEvents === "function"
  ) {
    shell.trace.setIgnoreMouseEvents(shell.traceClickThrough);
  }
  if (
    shell.trace &&
    !shell.trace.isDestroyed() &&
    shell.trace.webContents &&
    typeof shell.trace.webContents.send === "function"
  ) {
    shell.trace.webContents.send("trace:passthrough", shell.traceClickThrough);
  }
}

function showTraceWindow(win) {
  if (!win || win.isDestroyed()) return;
  applyFloatingSpacePinning(win, {
    pinned: shell.tracePinned,
    level: "screen-saver",
    relativeLevel: 0,
  });
  if (
    (shell.traceClickThrough || (process.platform === "darwin" && shell.tracePinned)) &&
    typeof win.showInactive === "function"
  ) {
    win.showInactive();
    if (shell.traceClickThrough && typeof win.setIgnoreMouseEvents === "function") {
      win.setIgnoreMouseEvents(true);
    }
    return;
  }
  win.show();
  win.focus();
}

function openTraceWindow() {
  if (shell.trace && !shell.trace.isDestroyed()) {
    if (typeof shell.trace.isMinimized === "function" && shell.trace.isMinimized()) {
      shell.trace.restore();
    }
    applyTraceClickThrough(shell.traceClickThrough);
    showTraceWindow(shell.trace);
    return;
  }

  const area = currentWorkArea();
  const width = Math.min(480, Math.max(400, area.width - 80));
  const height = Math.min(600, Math.max(400, area.height - 96));
  const win = new BrowserWindow({
    ...(process.platform === "darwin" ? { type: "panel" } : {}),
    width,
    height,
    minWidth: 400,
    minHeight: 340,
    x: area.x + area.width - width - 20,
    y: area.y + 44,
    frame: false,
    transparent: true,
    backgroundColor: "#00000000",
    hasShadow: true,
    resizable: true,
    fullscreenable: false,
    alwaysOnTop: shell.tracePinned,
    show: false,
    webPreferences: {
      preload: PRELOAD_ENTRY,
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      webSecurity: true,
    },
  });

  if (typeof win.setContentProtection === "function") {
    win.setContentProtection(!ALLOW_SCREEN_CAPTURE);
  }
  applyFloatingSpacePinning(win, {
    pinned: shell.tracePinned,
    level: "screen-saver",
    relativeLevel: 0,
  });
  if (shell.traceClickThrough && typeof win.setIgnoreMouseEvents === "function") {
    win.setIgnoreMouseEvents(true);
  }
  lockWindowNavigation(win);
  win.once("ready-to-show", () => {
    showTraceWindow(win);
    syncCaptureExclusions();
  });
  if (win.webContents && typeof win.webContents.once === "function") {
    win.webContents.once("did-finish-load", () => {
      if (shell.trace === win && !win.isDestroyed()) {
        win.webContents.send("trace:passthrough", shell.traceClickThrough);
      }
    });
  }
  win.on("close", (ev) => {
    if (!shell.shuttingDown) {
      ev.preventDefault();
      win.hide();
    }
  });
  win.on("closed", () => {
    shell.trace = null;
    syncCaptureExclusions();
  });

  shell.trace = win;
  syncCaptureExclusions();
  win.loadURL(`${shell.daemonOrigin}/trace.html`);
}

function overlayDisplayRect() {
  const disp = typeof screen.getPrimaryDisplay === "function" ? screen.getPrimaryDisplay() : null;
  const rect = (disp && (disp.bounds || disp.workArea)) || {
    x: 0,
    y: 0,
    width: 1280,
    height: 720,
  };
  return {
    x: Math.round(rect.x || 0),
    y: Math.round(rect.y || 0),
    width: Math.max(320, Math.round(rect.width || 1280)),
    height: Math.max(240, Math.round(rect.height || 720)),
  };
}

function syncOverlayBounds() {
  if (!shell.overlay || shell.overlay.isDestroyed()) return;
  if (typeof shell.overlay.setBounds === "function") {
    shell.overlay.setBounds(overlayDisplayRect(), false);
  }
}

function ensureOverlayWindow() {
  if (!shell.overlayEnabled || shell.shuttingDown || !shell.daemonOrigin) {
    return null;
  }
  if (shell.overlay && !shell.overlay.isDestroyed()) {
    return shell.overlay;
  }

  const rect = overlayDisplayRect();
  const win = new BrowserWindow({
    ...(process.platform === "darwin" ? { type: "panel", enableLargerThanScreen: true } : {}),
    x: rect.x,
    y: rect.y,
    width: rect.width,
    height: rect.height,
    frame: false,
    transparent: true,
    backgroundColor: "#00000000",
    hasShadow: false,
    resizable: false,
    movable: false,
    minimizable: false,
    maximizable: false,
    fullscreenable: false,
    skipTaskbar: true,
    focusable: false,
    alwaysOnTop: true,
    show: false,
    webPreferences: {
      preload: PRELOAD_ENTRY,
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      webSecurity: true,
    },
  });

  if (typeof win.setIgnoreMouseEvents === "function") {
    win.setIgnoreMouseEvents(true);
  }
  if (typeof win.setContentProtection === "function") {
    // Exclude AI pointer & subtitle overlay from OS screen capture so model frames stay clean,
    // unless explicitly opted into demo screen recording via MYSKY_ALLOW_SCREEN_CAPTURE=1.
    win.setContentProtection(!ALLOW_SCREEN_CAPTURE);
  }
  applyFloatingSpacePinning(win, {
    pinned: true,
    level: "screen-saver",
    relativeLevel: 0,
  });
  lockWindowNavigation(win);

  shell.overlay = win;
  shell.overlayReady = false;
  shell.overlayVisible = false;

  win.once("ready-to-show", () => {
    if (shell.overlay !== win || win.isDestroyed() || !shell.overlayEnabled) return;
    applyFloatingSpacePinning(win, {
      pinned: true,
      level: "screen-saver",
      relativeLevel: 0,
    });
    if (typeof win.showInactive === "function") {
      win.showInactive();
    } else if (typeof win.show === "function") {
      win.show();
    }
    shell.overlayVisible = true;
    syncCaptureExclusions();
  });

  if (win.webContents && typeof win.webContents.once === "function") {
    win.webContents.once("did-finish-load", () => {
      if (shell.overlay !== win || win.isDestroyed()) return;
      shell.overlayReady = true;
      if (shell.overlayEnabled && shell.overlayPendingEvents.length > 0) {
        const queued = shell.overlayPendingEvents.splice(0, shell.overlayPendingEvents.length);
        for (const item of queued) {
          win.webContents.send("overlay:event", item);
        }
      }
    });
  } else {
    shell.overlayReady = true;
  }

  win.on("closed", () => {
    if (shell.overlay === win) {
      shell.overlay = null;
      shell.overlayReady = false;
      shell.overlayVisible = false;
      shell.overlayPendingEvents = [];
      syncCaptureExclusions();
    }
  });

  syncCaptureExclusions();
  win.loadURL(`${shell.daemonOrigin}/overlay.html`);
  return win;
}

function forwardOverlayEvent(payload) {
  if (!payload || typeof payload !== "object" || typeof payload.type !== "string") {
    return;
  }
  const passiveClear =
    payload.type === "overlay.reset" ||
    payload.type === "caption.clear" ||
    payload.type === "pointer.hide";
  if (!shell.overlayEnabled) return;
  if (passiveClear && (!shell.overlay || shell.overlay.isDestroyed())) {
    return;
  }
  const win = ensureOverlayWindow();
  if (!win || win.isDestroyed()) return;
  if (!shell.overlayReady) {
    if (payload.type === "overlay.reset") {
      shell.overlayPendingEvents = [payload];
    } else {
      shell.overlayPendingEvents.push(payload);
      if (shell.overlayPendingEvents.length > 16) {
        shell.overlayPendingEvents.splice(0, shell.overlayPendingEvents.length - 16);
      }
    }
    return;
  }
  if (!shell.overlayVisible && !passiveClear && typeof win.showInactive === "function") {
    syncOverlayBounds();
    applyFloatingSpacePinning(win, {
      pinned: true,
      level: "screen-saver",
      relativeLevel: 0,
    });
    win.showInactive();
    shell.overlayVisible = true;
  }
  win.webContents.send("overlay:event", payload);
}

function applyOverlayEnabled(nextEnabled) {
  shell.overlayEnabled = Boolean(nextEnabled);
  if (
    shell.hud &&
    !shell.hud.isDestroyed() &&
    shell.hud.webContents &&
    typeof shell.hud.webContents.send === "function"
  ) {
    shell.hud.webContents.send("hud:overlay-enabled", shell.overlayEnabled);
  }
  if (!shell.overlay || shell.overlay.isDestroyed()) {
    shell.overlayPendingEvents = [];
    return;
  }
  if (!shell.overlayEnabled) {
    shell.overlayPendingEvents = [];
    if (shell.overlayReady && shell.overlay.webContents) {
      shell.overlay.webContents.send("overlay:event", { type: "overlay.reset" });
    }
    if (typeof shell.overlay.hide === "function") {
      shell.overlay.hide();
    }
    shell.overlayVisible = false;
    return;
  }
  syncOverlayBounds();
  applyFloatingSpacePinning(shell.overlay, {
    pinned: true,
    level: "screen-saver",
    relativeLevel: 0,
  });
  if (typeof shell.overlay.showInactive === "function") {
    shell.overlay.showInactive();
    shell.overlayVisible = true;
  }
}

function registerOverlayDisplaySync() {
  if (!screen || typeof screen.on !== "function") return;
  const resync = () => syncOverlayBounds();
  screen.on("display-metrics-changed", resync);
  screen.on("display-added", resync);
  screen.on("display-removed", resync);
}

function configurePermissions() {
  if (!session || !session.defaultSession) return;
  session.defaultSession.setPermissionRequestHandler((webContents, permission, callback) => {
    try {
      const origin = new URL(webContents.getURL()).origin;
      callback(origin === shell.daemonOrigin && permission === "media");
    } catch (_err) {
      callback(false);
    }
  });
}

function registerEmergencyShortcut() {
  if (!globalShortcut || typeof globalShortcut.register !== "function") return;
  const triggerEmergencyStop = () => {
    void postDaemonStop(shell.daemonOrigin, shell.uiToken);
    if (shell.hud && !shell.hud.isDestroyed()) {
      shell.hud.webContents.send("hud:emergency-stop", "global_hotkey");
    }
  };
  try {
    let ok = globalShortcut.register("CommandOrControl+Shift+Escape", triggerEmergencyStop);
    if (!ok && process.platform === "win32") {
      // On Windows, Ctrl+Shift+Esc is reserved by the OS for Task Manager.
      ok = globalShortcut.register("Alt+Shift+Escape", triggerEmergencyStop);
    }
    if (!ok) {
      console.error("[MySky] Warning: failed to register global emergency stop shortcut");
    }
  } catch (_err) {
    // Non-fatal in headless environments without a display manager
  }
  try {
    globalShortcut.register("CommandOrControl+Shift+M", () => {
      if (shell.hud && !shell.hud.isDestroyed()) {
        shell.hud.webContents.send("hud:toggle-voice");
      }
    });
  } catch (_err) {
    // Non-fatal if another desktop app already owns this shortcut
  }
}

function releaseHudFocus(opts) {
  if (!shell.hud || shell.hud.isDestroyed()) return;
  const yieldToExternal = Boolean(opts && typeof opts === "object" && opts.yieldToExternal);
  const wasFocused = Boolean(
    shell.stoleAppFocus ||
      shell.appActive ||
      (typeof BrowserWindow.getFocusedWindow === "function" &&
        BrowserWindow.getFocusedWindow() !== null) ||
      (typeof shell.hud.isFocused === "function" && shell.hud.isFocused()) ||
      (shell.trace &&
        !shell.trace.isDestroyed() &&
        typeof shell.trace.isFocused === "function" &&
        shell.trace.isFocused()) ||
      (shell.settings &&
        !shell.settings.isDestroyed() &&
        typeof shell.settings.isFocused === "function" &&
        shell.settings.isFocused()),
  );
  const settingsVisible = Boolean(
    shell.settings &&
      !shell.settings.isDestroyed() &&
      typeof shell.settings.isVisible === "function" &&
      shell.settings.isVisible(),
  );
  const willHideDarwinApp = Boolean(
    !shell.expanded &&
      process.platform === "darwin" &&
      wasFocused &&
      (yieldToExternal || !settingsVisible) &&
      typeof app.hide === "function",
  );
  const willFocusSettings = Boolean(
    !shell.expanded &&
      process.platform === "darwin" &&
      wasFocused &&
      !yieldToExternal &&
      settingsVisible &&
      shell.settings &&
      !shell.settings.isDestroyed() &&
      typeof shell.settings.focus === "function",
  );
  // On macOS, BrowserWindow.blur() on a transparent always-on-top HUD triggers AppKit's
  // order-out shrink/fade animation (visible ~20ms twitch right after collapse). Skip
  // hud.blur() on darwin whenever setFocusable(false) + app.hide() or focusing Settings
  // already yields focus cleanly without ordering out the floating HUD window.
  const canYieldWithoutDarwinBlur = Boolean(
    process.platform === "darwin" &&
      !shell.expanded &&
      (!wasFocused || willHideDarwinApp || willFocusSettings),
  );
  if (!canYieldWithoutDarwinBlur && typeof shell.hud.blur === "function") {
    shell.hud.blur();
  }
  if (!shell.expanded) {
    if (typeof shell.hud.setFocusable === "function") shell.hud.setFocusable(false);
    if (process.platform === "darwin" && wasFocused) {
      shell.stoleAppFocus = false;
      if (willHideDarwinApp) {
        shell.appActive = false;
        const traceVisible = Boolean(
          shell.trace &&
            !shell.trace.isDestroyed() &&
            typeof shell.trace.isVisible === "function" &&
            shell.trace.isVisible(),
        );
        app.hide();
        if (typeof shell.hud.showInactive === "function") {
          shell.hud.showInactive();
        }
        applyFloatingSpacePinning(shell.hud, {
          pinned: shell.pinned,
          level: "screen-saver",
          relativeLevel: 1,
        });
        if (shell.hudFixedCanvas) {
          applyHudIgnoreMouse(shell.hudIgnoreMouse, { force: true });
        }
        if (
          traceVisible &&
          shell.tracePinned &&
          shell.trace &&
          !shell.trace.isDestroyed() &&
          typeof shell.trace.showInactive === "function"
        ) {
          shell.trace.showInactive();
          applyFloatingSpacePinning(shell.trace, {
            pinned: shell.tracePinned,
            level: "screen-saver",
            relativeLevel: 0,
          });
          if (shell.traceClickThrough && typeof shell.trace.setIgnoreMouseEvents === "function") {
            shell.trace.setIgnoreMouseEvents(true);
          }
        }
        if (
          shell.overlayEnabled &&
          shell.overlayVisible &&
          shell.overlay &&
          !shell.overlay.isDestroyed() &&
          typeof shell.overlay.showInactive === "function"
        ) {
          shell.overlay.showInactive();
          applyFloatingSpacePinning(shell.overlay, {
            pinned: true,
            level: "screen-saver",
            relativeLevel: 0,
          });
        }
      } else if (willFocusSettings) {
        shell.settings.focus();
      }
    }
  }
}

function focusHudWindow(opts) {
  if (!shell.hud || shell.hud.isDestroyed()) return;
  if (opts && typeof opts === "object" && typeof opts.epoch === "number") {
    shell.clientFocusEpoch = Math.max(shell.clientFocusEpoch || 0, opts.epoch);
  }
  shell.expanded = true;
  if (typeof shell.hud.setFocusable === "function") shell.hud.setFocusable(true);
  if (process.platform === "darwin" && typeof app.focus === "function") {
    app.focus({ steal: true });
    shell.stoleAppFocus = true;
    shell.appActive = true;
  }
  if (typeof shell.hud.show === "function") shell.hud.show();
  if (typeof shell.hud.focus === "function") shell.hud.focus();
  if (shell.hud.webContents && typeof shell.hud.webContents.focus === "function") {
    shell.hud.webContents.focus();
  }
}

function applyHudLayout(layout) {
  if (!shell.hud || shell.hud.isDestroyed() || !layout || typeof layout !== "object") {
    return false;
  }
  const hasEpoch = typeof layout.epoch === "number";
  if (hasEpoch && layout.epoch < (shell.clientFocusEpoch || 0)) {
    return false;
  }
  if (hasEpoch) {
    shell.clientFocusEpoch = Math.max(shell.clientFocusEpoch || 0, layout.epoch);
  }
  const nextExpanded = Boolean(layout.expanded);
  shell.expanded = nextExpanded;
  if (nextExpanded && typeof shell.hud.setFocusable === "function") {
    shell.hud.setFocusable(true);
  }
  placeHudAnchored(Number(layout.width) || CAPSULE_W, Number(layout.height) || CAPSULE_H);
  if (nextExpanded && layout.focus) {
    focusHudWindow({ epoch: layout.epoch });
  } else if (!nextExpanded && layout.releaseFocus !== false) {
    releaseHudFocus({ yieldToExternal: Boolean(layout.yieldToExternal) });
  }
  return true;
}

function registerIpcEndpoints() {
  ipcMain.handle("shell:get-config", (event) => {
    if (!isAnyShellWindow(event)) {
      throw new Error("Unauthorized IPC sender");
    }
    return {
      daemonHttp: shell.daemonOrigin,
      daemonWs: shell.daemonWs,
      uiToken: shell.uiToken,
      runtime: shell.runtimeKind,
      platform: process.platform,
      overlayEnabled: Boolean(shell.overlayEnabled),
    };
  });

  ipcMain.handle("shell:copy-text", (event, rawText) => {
    if (!isAnyShellWindow(event)) {
      throw new Error("Unauthorized IPC sender");
    }
    if (!clipboard || typeof clipboard.writeText !== "function") {
      return false;
    }
    clipboard.writeText(String(rawText ?? ""));
    return true;
  });

  ipcMain.on("hud:set-layout", (event, layout) => {
    if (!isAuthorizedIpc(event, shell.hud) || !layout || typeof layout !== "object") {
      event.returnValue = false;
      return;
    }
    event.returnValue = applyHudLayout(layout);
  });

  ipcMain.handle("hud:set-layout-async", (event, layout) => {
    if (!isAuthorizedIpc(event, shell.hud) || !layout || typeof layout !== "object") {
      return false;
    }
    return applyHudLayout(layout);
  });

  ipcMain.on("hud:set-ignore-mouse", (event, ignore) => {
    if (!isAuthorizedIpc(event, shell.hud)) return;
    applyHudIgnoreMouse(Boolean(ignore));
  });

  ipcMain.on("hud:set-trace-passthrough", (event, ignore) => {
    if (!isAuthorizedIpc(event, shell.hud)) return;
    applyTraceClickThrough(Boolean(ignore));
  });

  ipcMain.on("hud:overlay-event", (event, payload) => {
    if (!isAuthorizedIpc(event, shell.hud)) return;
    forwardOverlayEvent(payload);
  });

  ipcMain.on("hud:move-by", (event, delta) => {
    if (!isAuthorizedIpc(event, shell.hud) || !delta || typeof delta !== "object") return;
    const dx = Number(delta.dx) || 0;
    const dy = Number(delta.dy) || 0;
    const bounds = shell.hud.getBounds();
    const rawRight = bounds.x + bounds.width + dx;
    const rawBottom = bounds.y + bounds.height + dy;
    const visibleW = shell.hudFixedCanvas
      ? Math.min(bounds.width, shell.hudContentW || CAPSULE_W)
      : bounds.width;
    const visibleH = shell.hudFixedCanvas
      ? Math.min(bounds.height, shell.hudContentH || CAPSULE_H)
      : bounds.height;
    const area = hudWorkAreaForMove(rawRight, rawBottom, visibleW, visibleH, dx, dy);
    const clamped = clampAnchorInDisplays(rawRight, rawBottom, visibleW, visibleH, area);
    const nextRight = clamped.right;
    const nextBottom = clamped.bottom;
    const nextX = nextRight - bounds.width;
    const nextY = nextBottom - bounds.height;
    shell.hud.setPosition(nextX, nextY, false);
    shell.anchorRight = nextRight;
    shell.anchorBottom = nextBottom;
  });

  ipcMain.on("hud:focus", (event, opts) => {
    if (!isAuthorizedIpc(event, shell.hud)) return;
    focusHudWindow(opts);
  });

  ipcMain.on("hud:release-focus", (event, opts) => {
    if (!isAuthorizedIpc(event, shell.hud)) return;
    const isStaleEpoch = Boolean(
      opts &&
        typeof opts === "object" &&
        typeof opts.epoch === "number" &&
        opts.epoch < (shell.clientFocusEpoch || 0),
    );
    const blockedByExpanded = Boolean(
      opts && typeof opts === "object" && opts.ifCollapsed && shell.expanded,
    );
    if (isStaleEpoch || blockedByExpanded) {
      return;
    }
    shell.expanded = false;
    releaseHudFocus({
      yieldToExternal: Boolean(opts && typeof opts === "object" && opts.yieldToExternal),
    });
  });

  ipcMain.on("hud:show-menu", (event, state) => {
    if (!isAuthorizedIpc(event, shell.hud)) return;
    const recordingNow = Boolean(state && state.recording);
    const activeNow = Boolean(state && state.active);

    const items = [];
    if (activeNow) {
      items.push({
        label: "立即停止当前任务",
        click: () => {
          void postDaemonStop(shell.daemonOrigin, shell.uiToken);
          shell.hud?.webContents.send("hud:emergency-stop", "menu");
        },
      });
      items.push({ type: "separator" });
    }
    items.push(
      {
        label: shell.pinned ? "✓ 置顶悬浮" : "置顶悬浮",
        click: () => applyPinState(!shell.pinned),
      },
      {
        label: shell.overlayEnabled ? "✓ 屏幕跟随动效与字幕" : "屏幕跟随动效与字幕",
        click: () => applyOverlayEnabled(!shell.overlayEnabled),
      },
      {
        label: recordingNow ? "停止录制本次会话" : "开始录制本次会话",
        click: () => shell.hud?.webContents.send("hud:toggle-recording"),
      },
      { type: "separator" },
      {
        label: "模型返回日志…",
        click: () => openTraceWindow(),
      },
      {
        label: "偏好设置…",
        click: () => openPreferencesWindow(),
      },
      { type: "separator" },
      {
        label: "退出 MySky",
        click: () => {
          shell.shuttingDown = true;
          app.quit();
        },
      },
    );
    Menu.buildFromTemplate(items).popup({
      window: shell.hud,
      callback: () => {
        if (!shell.hudFixedCanvas || !shell.hud || shell.hud.isDestroyed()) return;
        let payload = { inside: false, clientX: -1, clientY: -1 };
        if (
          typeof screen.getCursorScreenPoint === "function" &&
          typeof shell.hud.getBounds === "function"
        ) {
          const pt = screen.getCursorScreenPoint();
          const b = shell.hud.getBounds();
          const inside =
            pt.x >= b.x && pt.x <= b.x + b.width && pt.y >= b.y && pt.y <= b.y + b.height;
          payload = { inside, clientX: pt.x - b.x, clientY: pt.y - b.y };
        }
        if (!payload.inside) {
          applyHudIgnoreMouse(true);
        }
        shell.hud.webContents?.send("hud:sync-mouse-passthrough", payload);
      },
    });
  });

  ipcMain.on("hud:open-trace", (event) => {
    if (!isAuthorizedIpc(event, shell.hud)) return;
    openTraceWindow();
  });

  ipcMain.on("settings:close", (event) => {
    if (!isAuthorizedIpc(event, shell.settings)) return;
    shell.settings.hide();
  });

  ipcMain.on("settings:minimize", (event) => {
    if (!isAuthorizedIpc(event, shell.settings)) return;
    shell.settings.minimize();
  });

  ipcMain.on("trace:close", (event) => {
    if (!isAuthorizedIpc(event, shell.trace)) return;
    shell.trace.hide();
  });

  ipcMain.on("trace:minimize", (event) => {
    if (!isAuthorizedIpc(event, shell.trace)) return;
    shell.trace.minimize();
  });

  ipcMain.handle("trace:set-pinned", (event, nextPinned) => {
    if (!isAuthorizedIpc(event, shell.trace)) {
      throw new Error("Unauthorized IPC sender");
    }
    applyTracePinState(nextPinned);
    return shell.tracePinned;
  });
}

function stopDaemonChild() {
  if (shell.daemonChild && !shell.daemonChild.killed && typeof shell.daemonChild.kill === "function") {
    try {
      shell.daemonChild.kill("SIGTERM");
    } catch (_err) {
      // Best-effort cleanup
    }
  }
  shell.daemonChild = null;
}

app.on("did-become-active", () => {
  shell.appActive = true;
});

app.on("did-resign-active", () => {
  shell.appActive = false;
  shell.stoleAppFocus = false;
});

app.on("browser-window-focus", () => {
  shell.appActive = true;
});

app.on("activate", () => {
  if (!shell.shuttingDown && shell.daemonOrigin && (!shell.hud || shell.hud.isDestroyed())) {
    createHudWindow();
  }
});

app.on("before-quit", () => {
  shell.shuttingDown = true;
  syncCaptureExclusions({ clear: true });
  if (globalShortcut && typeof globalShortcut.unregisterAll === "function") {
    try {
      globalShortcut.unregisterAll();
    } catch (_err) {
      // Ignore during shutdown
    }
  }
  if (shell.overlay && !shell.overlay.isDestroyed()) {
    if (typeof shell.overlay.destroy === "function") {
      shell.overlay.destroy();
    } else if (typeof shell.overlay.close === "function") {
      shell.overlay.close();
    }
    shell.overlay = null;
  }
  stopDaemonChild();
});

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") {
    app.quit();
  }
});

app.whenReady()
  .then(async () => {
    if (process.platform === "darwin" && app.dock && typeof app.dock.hide === "function") {
      // Run as an accessory agent app on macOS so NSPanel floating windows (HUD, overlay, trace)
      // remain visible over native Full-Screen App Spaces without triggering Space switches.
      app.dock.hide();
    }
    await bootstrapDaemon();
    syncCaptureExclusions();
    configurePermissions();
    registerIpcEndpoints();
    registerOverlayDisplaySync();
    createHudWindow();
    registerEmergencyShortcut();
    console.log(`[MySky] Shell ready (${shell.runtimeKind}): ${shell.daemonOrigin}/hud.html`);
  })
  .catch((err) => {
    const message = err instanceof Error ? err.message : String(err);
    console.error(`[MySky] Startup failed: ${message}`);
    if (shell.overlay && !shell.overlay.isDestroyed()) {
      if (typeof shell.overlay.destroy === "function") {
        shell.overlay.destroy();
      } else if (typeof shell.overlay.close === "function") {
        shell.overlay.close();
      }
      shell.overlay = null;
    }
    stopDaemonChild();
    if (dialog && typeof dialog.showErrorBox === "function") {
      dialog.showErrorBox("MySky 启动失败", message);
    }
    if (typeof app.quit === "function") {
      app.quit();
    }
  });
