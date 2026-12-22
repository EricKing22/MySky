"use strict";

const { contextBridge, ipcRenderer } = require("electron");

function bindChannel(channel, listener) {
  const wrapped = (_event, payload) => listener(payload);
  ipcRenderer.on(channel, wrapped);
  return () => ipcRenderer.removeListener(channel, wrapped);
}

contextBridge.exposeInMainWorld("myskyDesktop", {
  getConfig: () => ipcRenderer.invoke("shell:get-config"),
  copyText: (text) => ipcRenderer.invoke("shell:copy-text", String(text ?? "")),
  setHudLayout: (layout) => ipcRenderer.sendSync("hud:set-layout", layout),
  setHudLayoutAsync: (layout) => ipcRenderer.invoke("hud:set-layout-async", layout),
  setHudIgnoreMouse: (ignore) => ipcRenderer.send("hud:set-ignore-mouse", Boolean(ignore)),
  setTracePassthrough: (ignore) => ipcRenderer.send("hud:set-trace-passthrough", Boolean(ignore)),
  sendOverlayEvent: (event) => ipcRenderer.send("hud:overlay-event", event),
  moveHudBy: (dx, dy) => ipcRenderer.send("hud:move-by", { dx, dy }),
  showHudMenu: (state) => ipcRenderer.send("hud:show-menu", state),
  focusHud: (opts) => ipcRenderer.send("hud:focus", opts),
  releaseFocus: (opts) => ipcRenderer.send("hud:release-focus", opts),
  openTrace: () => ipcRenderer.send("hud:open-trace"),
  closeSettings: () => ipcRenderer.send("settings:close"),
  minimizeSettings: () => ipcRenderer.send("settings:minimize"),
  closeTrace: () => ipcRenderer.send("trace:close"),
  minimizeTrace: () => ipcRenderer.send("trace:minimize"),
  setTracePinned: (pinned) => ipcRenderer.invoke("trace:set-pinned", pinned),
  onToggleRecording: (cb) => bindChannel("hud:toggle-recording", cb),
  onToggleVoice: (cb) => bindChannel("hud:toggle-voice", cb),
  onEmergencyStop: (cb) => bindChannel("hud:emergency-stop", cb),
  onSyncMousePassthrough: (cb) => bindChannel("hud:sync-mouse-passthrough", cb),
  onOverlayEvent: (cb) => bindChannel("overlay:event", cb),
  onOverlayEnabled: (cb) => bindChannel("hud:overlay-enabled", cb),
  onTracePassthrough: (cb) => bindChannel("trace:passthrough", cb),
  onSettingsRefresh: (cb) => bindChannel("settings:refresh", cb),
});
