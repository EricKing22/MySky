"use strict";

const { contextBridge, ipcRenderer } = require("electron");

function bindChannel(channel, listener) {
  const wrapped = (_event, payload) => listener(payload);
  ipcRenderer.on(channel, wrapped);
  return () => ipcRenderer.removeListener(channel, wrapped);
}

contextBridge.exposeInMainWorld("myskyDesktop", {
  getConfig: () => ipcRenderer.invoke("shell:get-config"),
  setHudLayout: (layout) => ipcRenderer.sendSync("hud:set-layout", layout),
  moveHudBy: (dx, dy) => ipcRenderer.send("hud:move-by", { dx, dy }),
  showHudMenu: (state) => ipcRenderer.send("hud:show-menu", state),
  focusHud: (opts) => ipcRenderer.send("hud:focus", opts),
  releaseFocus: (opts) => ipcRenderer.send("hud:release-focus", opts),
  closeSettings: () => ipcRenderer.send("settings:close"),
  minimizeSettings: () => ipcRenderer.send("settings:minimize"),
  onToggleRecording: (cb) => bindChannel("hud:toggle-recording", cb),
  onSetDuplexMode: (cb) => bindChannel("hud:set-duplex-mode", cb),
  onEmergencyStop: (cb) => bindChannel("hud:emergency-stop", cb),
  onSettingsRefresh: (cb) => bindChannel("settings:refresh", cb),
});
