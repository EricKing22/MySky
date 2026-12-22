import React, { useEffect, useRef, useState } from "react";
import { buildUiAuthHeaders, resolveBrowserDaemonConfig } from "../shared/client";
import { humanizeProbeError } from "../shared/copy";
import type {
  DuplexMode,
  GatewayProbeResult,
  SafetyMode,
  UiSettings,
  UiSettingsPatch,
  VoiceChannel,
  WorkMode,
} from "../shared/types";

type Notice = { ok: boolean; text: string };

interface SettingsDraft {
  work_mode: WorkMode;
  duplex_mode: DuplexMode;
  voice_channel: VoiceChannel;
  voice_auto_send: boolean;
  voice_tts: boolean;
  safety_mode: SafetyMode;
  takeover_guard: boolean;
  record_session: boolean;
  gateway_url: string;
  gateway_auth_token: string;
  clear_auth_token: boolean;
  max_fps: string;
  max_steps: string;
  protected_titles: string;
}

type DraftKey = keyof SettingsDraft;

const SAFETY_KEYS: ReadonlySet<DraftKey> = new Set([
  "safety_mode",
  "takeover_guard",
  "protected_titles",
]);

/**
 * Normalize a gateway URL into a scheme+host+port origin key matching the backend policy
 * (http/ws share non-TLS level, https/wss share TLS level; downgrades or host changes differ).
 */
export function normalizeGatewayOrigin(rawUrl: string): string {
  const trimmed = (rawUrl || "").trim();
  if (!trimmed) return "";
  try {
    const parsed = new URL(trimmed);
    const scheme = parsed.protocol.toLowerCase();
    if (scheme !== "ws:" && scheme !== "wss:" && scheme !== "http:" && scheme !== "https:") {
      return "";
    }
    const tls = scheme === "wss:" || scheme === "https:";
    const host = parsed.hostname.toLowerCase();
    if (!host) return "";
    const port = parsed.port || (tls ? "443" : "80");
    return `${tls ? "wss" : "ws"}://${host}:${port}`;
  } catch {
    return "";
  }
}

function toDraft(s: UiSettings): SettingsDraft {
  return {
    work_mode: s.work_mode,
    duplex_mode: s.duplex_mode || "single",
    voice_channel: s.voice_channel,
    voice_auto_send: s.voice_auto_send,
    voice_tts: s.voice_tts,
    safety_mode: s.safety_mode,
    takeover_guard: s.takeover_guard,
    record_session: s.record_session,
    gateway_url: s.gateway_url,
    gateway_auth_token: "",
    clear_auth_token: false,
    max_fps: String(s.max_fps),
    max_steps: String(s.max_steps),
    protected_titles: s.protected_titles.join(", "),
  };
}

/**
 * Rebase local edits onto a fresher server snapshot without clobbering untouched fields,
 * silently reverting remotely updated safety controls, or carrying an unsaved gateway token
 * across a gateway origin/TLS change.
 */
function rebaseDraftOnRemote(
  currentDraft: SettingsDraft,
  prevBase: SettingsDraft,
  dirtyKeys: ReadonlySet<DraftKey>,
  remote: UiSettings,
): {
  nextDraft: SettingsDraft;
  nextBase: SettingsDraft;
  nextDirty: Set<DraftKey>;
  safetyConflict: boolean;
  originTokenDropped: boolean;
  otherConflict: boolean;
} {
  const freshBase = toDraft(remote);
  const nextDraft: SettingsDraft = { ...freshBase };
  const nextDirty = new Set<DraftKey>();
  let safetyConflict = false;
  let originTokenDropped = false;
  let otherConflict = false;

  const remoteOriginChanged =
    normalizeGatewayOrigin(freshBase.gateway_url) !== normalizeGatewayOrigin(prevBase.gateway_url);

  for (const key of dirtyKeys) {
    const remoteChanged = freshBase[key] !== prevBase[key];
    if (SAFETY_KEYS.has(key) && remoteChanged) {
      // Never allow stale safety drafts to silently revert newly strengthened protections.
      safetyConflict = true;
      continue;
    }
    if (key === "gateway_auth_token" || key === "clear_auth_token") {
      // Never carry an unsaved credential draft onto a different remote gateway origin.
      if (remoteOriginChanged) {
        originTokenDropped = true;
        continue;
      }
    }
    if (remoteChanged) {
      otherConflict = true;
    }
    (nextDraft as unknown as Record<string, unknown>)[key] = currentDraft[key];
    nextDirty.add(key);
  }
  return {
    nextDraft,
    nextBase: freshBase,
    nextDirty,
    safetyConflict,
    originTokenDropped,
    otherConflict,
  };
}

/**
 * Build a sparse patch containing ONLY fields explicitly modified by the user.
 */
function buildSparsePatch(
  draft: SettingsDraft,
  saved: UiSettings,
  dirtyKeys: ReadonlySet<DraftKey>,
): UiSettingsPatch {
  const patch: UiSettingsPatch = { expected_revision: saved.revision };
  if (dirtyKeys.has("work_mode")) patch.work_mode = draft.work_mode;
  if (dirtyKeys.has("duplex_mode")) patch.duplex_mode = draft.duplex_mode;
  if (dirtyKeys.has("voice_channel")) patch.voice_channel = draft.voice_channel;
  if (dirtyKeys.has("voice_auto_send")) patch.voice_auto_send = draft.voice_auto_send;
  if (dirtyKeys.has("voice_tts")) patch.voice_tts = draft.voice_tts;
  if (dirtyKeys.has("safety_mode")) patch.safety_mode = draft.safety_mode;
  if (dirtyKeys.has("takeover_guard")) patch.takeover_guard = draft.takeover_guard;
  if (dirtyKeys.has("record_session")) patch.record_session = draft.record_session;
  if (dirtyKeys.has("gateway_url")) {
    const trimmed = draft.gateway_url.trim();
    if (trimmed) patch.gateway_url = trimmed;
  }
  if (dirtyKeys.has("clear_auth_token") && draft.clear_auth_token) {
    patch.clear_auth_token = true;
  } else if (dirtyKeys.has("gateway_auth_token") && draft.gateway_auth_token.trim()) {
    patch.gateway_auth_token = draft.gateway_auth_token.trim();
    patch.expected_gateway_url = (patch.gateway_url || saved.gateway_url).trim();
  }
  if (dirtyKeys.has("max_fps")) {
    patch.max_fps = Math.min(15, Math.max(0.5, Number(draft.max_fps) || saved.max_fps));
  }
  if (dirtyKeys.has("max_steps")) {
    patch.max_steps = Math.min(100, Math.max(1, Math.round(Number(draft.max_steps) || saved.max_steps)));
  }
  if (dirtyKeys.has("protected_titles")) {
    patch.protected_titles = draft.protected_titles
      .split(",")
      .map((t) => t.trim().toLowerCase())
      .filter(Boolean);
  }
  return patch;
}

function BrandMark() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <circle cx="12" cy="12" r="8.4" stroke="currentColor" strokeWidth="1.9" />
      <circle cx="12" cy="12" r="2.8" fill="currentColor" />
    </svg>
  );
}

function ChevronGlyph() {
  return (
    <svg
      className="dev-chevron"
      width="12"
      height="12"
      viewBox="0 0 12 12"
      fill="none"
      aria-hidden="true"
    >
      <path
        d="M4.25 2.5 7.75 6l-3.5 3.5"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function SwitchRow({
  title,
  desc,
  checked,
  onChange,
  className,
}: {
  title: string;
  desc?: string;
  checked: boolean;
  onChange: (next: boolean) => void;
  className?: string;
}) {
  return (
    <label className={`pref-row${className ? ` ${className}` : ""}`}>
      <span className="pref-copy">
        <span className="pref-title">{title}</span>
        {desc && <span className="pref-desc">{desc}</span>}
      </span>
      <span className="ios-switch">
        <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
        <span className="ios-track" />
      </span>
    </label>
  );
}

function SettingsEditor({
  http,
  uiToken,
  initial,
}: {
  http: string;
  uiToken: string;
  initial: UiSettings;
}) {
  const [saved, setSaved] = useState(initial);
  const [baseDraft, setBaseDraft] = useState(() => toDraft(initial));
  const [draft, setDraft] = useState(() => toDraft(initial));
  const [dirtyKeys, setDirtyKeys] = useState<Set<DraftKey>>(() => new Set());
  const [busy, setBusy] = useState<"save" | "probe" | null>(null);
  const [notice, setNotice] = useState<Notice | null>(null);
  const [probeMsg, setProbeMsg] = useState<Notice | null>(null);
  const [devOpen, setDevOpen] = useState(false);
  const devDrawerRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (!devOpen) return;
    const timer = window.setTimeout(() => {
      const reduced =
        typeof window.matchMedia === "function" &&
        window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      devDrawerRef.current?.scrollIntoView({
        behavior: reduced ? "auto" : "smooth",
        block: "nearest",
      });
    }, 120);
    return () => window.clearTimeout(timer);
  }, [devOpen]);

  const savedRef = useRef(saved);
  const baseDraftRef = useRef(baseDraft);
  const draftRef = useRef(draft);
  const dirtyKeysRef = useRef(dirtyKeys);
  const busyRef = useRef(busy);
  const refreshingRef = useRef(false);

  savedRef.current = saved;
  baseDraftRef.current = baseDraft;
  draftRef.current = draft;
  dirtyKeysRef.current = dirtyKeys;
  busyRef.current = busy;

  const dirty = dirtyKeys.size > 0;

  const applyRemoteRebase = (remote: UiSettings) => {
    const result = rebaseDraftOnRemote(
      draftRef.current,
      baseDraftRef.current,
      dirtyKeysRef.current,
      remote,
    );
    savedRef.current = remote;
    baseDraftRef.current = result.nextBase;
    draftRef.current = result.nextDraft;
    dirtyKeysRef.current = result.nextDirty;
    setSaved(remote);
    setBaseDraft(result.nextBase);
    setDraft(result.nextDraft);
    setDirtyKeys(result.nextDirty);
    return result;
  };

  // Keep a hidden Settings window fresh whenever reopened or focused, rebasing safely.
  useEffect(() => {
    const syncFromDaemon = async () => {
      if (refreshingRef.current || busyRef.current) return;
      refreshingRef.current = true;
      try {
        const res = await fetch(`${http}/api/settings`, {
          cache: "no-store",
          headers: buildUiAuthHeaders(uiToken),
        });
        if (!res.ok) return;
        const fresh = (await res.json()) as UiSettings;
        if (busyRef.current) return;
        if (JSON.stringify(fresh) === JSON.stringify(savedRef.current)) return;

        const { nextDirty, safetyConflict, originTokenDropped, otherConflict } =
          applyRemoteRebase(fresh);
        if (originTokenDropped) {
          setNotice({
            ok: false,
            text: "其他窗口已修改网关地址，已清空未保存的鉴权令牌，请核对新地址后重新输入。",
          });
        } else if (safetyConflict) {
          setNotice({
            ok: false,
            text: "其他窗口已更新安全保护项，已同步最新安全状态，请核对后再保存。",
          });
        } else if (otherConflict) {
          setNotice({
            ok: false,
            text: "其他窗口修改了部分配置项，已保留你的草稿，请核对后再保存。",
          });
        } else if (nextDirty.size === 0) {
          setNotice(null);
        }
      } catch {
        // Ignore transient background refresh errors.
      } finally {
        refreshingRef.current = false;
      }
    };
    const onFocus = () => void syncFromDaemon();
    window.addEventListener("focus", onFocus);
    const offRefresh = window.myskyDesktop?.onSettingsRefresh?.(() => void syncFromDaemon());
    return () => {
      window.removeEventListener("focus", onFocus);
      offRefresh?.();
    };
  }, [http, uiToken]);

  const update = (fields: Partial<SettingsDraft>) => {
    if ("gateway_url" in fields || "gateway_auth_token" in fields || "clear_auth_token" in fields) {
      setProbeMsg(null);
    }
    setNotice(null);
    const merged: Partial<SettingsDraft> = { ...fields };
    if ("gateway_url" in fields) {
      const prevOrigin = normalizeGatewayOrigin(draftRef.current.gateway_url);
      const nextOrigin = normalizeGatewayOrigin(fields.gateway_url ?? "");
      if (prevOrigin !== nextOrigin) {
        // Clear any unsaved token draft or pending clear flag whenever gateway origin changes.
        merged.gateway_auth_token = "";
        merged.clear_auth_token = false;
      }
    }
    const nextDraft = { ...draftRef.current, ...merged };
    const nextDirty = new Set(dirtyKeysRef.current);
    for (const k of Object.keys(merged) as DraftKey[]) {
      if (nextDraft[k] === baseDraftRef.current[k]) {
        nextDirty.delete(k);
      } else {
        nextDirty.add(k);
      }
    }
    draftRef.current = nextDraft;
    dirtyKeysRef.current = nextDirty;
    setDraft(nextDraft);
    setDirtyKeys(nextDirty);
  };

  const reset = (next: UiSettings) => {
    const freshDraft = toDraft(next);
    const emptyDirty = new Set<DraftKey>();
    savedRef.current = next;
    baseDraftRef.current = freshDraft;
    draftRef.current = freshDraft;
    dirtyKeysRef.current = emptyDirty;
    setSaved(next);
    setBaseDraft(freshDraft);
    setDraft(freshDraft);
    setDirtyKeys(emptyDirty);
    setNotice(null);
    setProbeMsg(null);
  };

  const probe = async () => {
    if (busy) return;
    if (!draft.gateway_url.trim()) {
      setProbeMsg({ ok: false, text: "请先填写网关地址。" });
      return;
    }
    setBusy("probe");
    setProbeMsg(null);
    try {
      const explicitToken = draft.clear_auth_token
        ? ""
        : draft.gateway_auth_token.trim() || undefined;
      const res = await fetch(`${http}/api/gateway/probe`, {
        method: "POST",
        headers: buildUiAuthHeaders(uiToken, { "Content-Type": "application/json" }),
        body: JSON.stringify({
          gateway_url: draft.gateway_url.trim(),
          gateway_auth_token: explicitToken,
        }),
      });
      const result = (await res.json()) as GatewayProbeResult & { detail?: string };
      if (!res.ok || !result.ok) {
        const rawErr = result.error || result.detail || `HTTP ${res.status}`;
        throw new Error(humanizeProbeError(rawErr));
      }
      const modes = Array.isArray(result.duplex_modes) ? result.duplex_modes : [];
      const modeTag =
        modes.length > 0
          ? modes.includes("dual")
            ? `（支持单模型 / 双脑${result.grounding_model ? `：${result.grounding_model}` : ""}）`
            : "（仅单模型）"
          : "";
      setProbeMsg({
        ok: true,
        text: `连接正常 · ${result.latency_ms ?? 0} ms${result.model ? ` · ${result.model}` : ""}${modeTag}`,
      });
    } catch (err) {
      setProbeMsg({
        ok: false,
        text: humanizeProbeError(err instanceof Error ? err.message : "连接失败。"),
      });
    } finally {
      setBusy(null);
    }
  };

  const save = async () => {
    if (busy || dirtyKeysRef.current.size === 0) return;
    setBusy("save");
    setNotice(null);
    try {
      const patch = buildSparsePatch(draftRef.current, savedRef.current, dirtyKeysRef.current);
      const res = await fetch(`${http}/api/settings`, {
        method: "PUT",
        headers: buildUiAuthHeaders(uiToken, { "Content-Type": "application/json" }),
        body: JSON.stringify(patch),
      });
      const data = await res.json();
      if (res.status === 409) {
        if (data?.current) {
          const remote = data.current as UiSettings;
          const { safetyConflict, originTokenDropped, otherConflict } = applyRemoteRebase(remote);
          if (originTokenDropped || data?.code === "gateway_origin_mismatch") {
            throw new Error("其他窗口修改了网关地址，已清空未保存的鉴权令牌，请核对新地址后重新输入。");
          }
          if (safetyConflict) {
            throw new Error("其他窗口修改了安全项，已同步最新安全状态，请核对后再保存。");
          }
          if (otherConflict) {
            throw new Error("其他窗口同时修改了你正在编辑的配置项，请核对后再保存。");
          }
          throw new Error("其他配置已更新，已保留你的未冲突修改并同步最新版本，请再次点击保存。");
        }
        throw new Error("配置已被其他操作更新，请重试。");
      }
      if (!res.ok) throw new Error(data?.detail || "保存失败。");
      reset(data as UiSettings);
      setNotice({ ok: true, text: "已保存并生效" });
    } catch (err) {
      setNotice({ ok: false, text: err instanceof Error ? err.message : "无法连接本地服务。" });
    } finally {
      setBusy(null);
    }
  };

  const isContinuous = draft.work_mode === "continuous";
  const isSingleAura = draft.duplex_mode !== "dual";
  const voiceEnabled = draft.voice_channel !== "off";
  const isConfigured = Boolean(saved.gateway_url);
  const draftMatchesSavedOrigin =
    Boolean(draft.gateway_url.trim()) &&
    normalizeGatewayOrigin(draft.gateway_url) === normalizeGatewayOrigin(saved.gateway_url);
  const showSavedTokenBadge =
    saved.has_auth_token && draftMatchesSavedOrigin && !draft.clear_auth_token;

  return (
    <>
      <main className="content">
        <fieldset disabled={Boolean(busy)}>
          {/* 1. Voice Interaction Mode */}
          <section className="pref-group">
            <div className="pref-group-head">
              <h2>交互模式</h2>
              <span className={`conn-pill ${isConfigured ? "ok" : "warn"}`}>
                <i />
                {isConfigured ? "服务已配置" : "未配置服务"}
              </span>
            </div>
            <div className="mode-cards" role="radiogroup" aria-label="交互模式">
              <button
                type="button"
                className={`mode-card ${isContinuous ? "active" : ""}`}
                aria-pressed={isContinuous}
                onClick={() => update({ work_mode: "continuous" })}
              >
                <span className="mode-name">连续语音模式</span>
                <span className="mode-desc">默认 · 执行与急停后保持麦克风待命，随时语音打断</span>
              </button>
              <button
                type="button"
                className={`mode-card ${!isContinuous ? "active" : ""}`}
                aria-pressed={!isContinuous}
                onClick={() => update({ work_mode: "step" })}
              >
                <span className="mode-name">单次收音模式</span>
                <span className="mode-desc">单轮发令并按需开麦，停止后自动关闭麦克风</span>
              </button>
            </div>
          </section>

          {/* 1.5. Full-Duplex Reasoning Mode */}
          <section className="pref-group">
            <h2>模型推理模式</h2>
            <div className="mode-cards" role="radiogroup" aria-label="模型推理模式">
              <button
                type="button"
                className={`mode-card ${isSingleAura ? "active" : ""}`}
                aria-pressed={isSingleAura}
                onClick={() => update({ duplex_mode: "single" })}
              >
                <span className="mode-name">单模型 AURA</span>
                <span className="mode-desc">默认 · 由 AURA 全双工模型直接规划并输出桌面操作，延迟更低</span>
              </button>
              <button
                type="button"
                className={`mode-card ${!isSingleAura ? "active" : ""}`}
                aria-pressed={!isSingleAura}
                onClick={() => update({ duplex_mode: "dual" })}
              >
                <span className="mode-name">双脑协作模式</span>
                <span className="mode-desc">AURA 负责实时视听感知与门控，后台视觉模型负责精准定位与执行</span>
              </button>
            </div>
          </section>

          {/* 2. Voice & Feedback */}
          <section className="pref-group">
            <h2>语音与反馈</h2>
            <div className="pref-list">
              <SwitchRow
                title="启用语音输入"
                desc="点击悬浮胶囊麦克风直接口述指令"
                checked={voiceEnabled}
                onChange={(on) => update({ voice_channel: on ? "gateway" : "off" })}
              />
              {voiceEnabled && (
                <SwitchRow
                  className="conditional"
                  title="说完自动发送"
                  desc="关闭后转写文字会先填入输入框供确认"
                  checked={draft.voice_auto_send}
                  onChange={(voice_auto_send) => update({ voice_auto_send })}
                />
              )}
              <SwitchRow
                title="语音播报结果"
                desc="朗读模型的提问与完成提示"
                checked={draft.voice_tts}
                onChange={(voice_tts) => update({ voice_tts })}
              />
            </div>
          </section>

          {/* 3. Safety & Controls */}
          <section className="pref-group">
            <h2>安全与操作</h2>
            <div className="pref-list">
              <div className="pref-row">
                <span className="pref-copy">
                  <span className="pref-title">运行策略</span>
                  <span className="pref-desc">控制高风险操作的确认与执行范围</span>
                </span>
                <select
                  className="pref-select"
                  value={draft.safety_mode}
                  onChange={(e) => update({ safety_mode: e.target.value as SafetyMode })}
                >
                  <option value="supervised">敏感操作确认（推荐）</option>
                  <option value="guide">仅标注指导</option>
                  <option value="autonomous">宽松自动执行</option>
                </select>
              </div>
              {draft.safety_mode === "supervised" && (
                <div className="pref-row conditional">
                  <span className="pref-copy">
                    <span className="pref-title">高风险动作弹窗确认（已强制开启）</span>
                    <span className="pref-desc">
                      敏感操作确认模式下始终拦截高风险点击、热键与破坏性输入；如需免确认请切换至「宽松自动执行」
                    </span>
                  </span>
                  <span className="pref-badge">已启用</span>
                </div>
              )}
              <SwitchRow
                title="我动鼠标时自动暂停"
                desc="默认关闭；开启后，检测到移动鼠标将立即暂停并交还控制权"
                checked={draft.takeover_guard}
                onChange={(takeover_guard) => update({ takeover_guard })}
              />
              <SwitchRow
                title="本地录制会话轨迹"
                desc="仅写入结构化步骤类型与耗时到 .mysky/sessions/（0600 私有权限，不含文本与凭据）"
                checked={draft.record_session}
                onChange={(record_session) => update({ record_session })}
              />
            </div>
          </section>

          {/* 4. Developer / Connection Drawer (collapsed by default) */}
          <section ref={devDrawerRef} className={`dev-drawer ${devOpen ? "open" : ""}`}>
            <button
              type="button"
              className="dev-summary"
              aria-expanded={devOpen}
              aria-controls="mysky-dev-body"
              onClick={() => setDevOpen((prev) => !prev)}
            >
              <ChevronGlyph />
              <span>开发者与连接配置</span>
            </button>
            <div id="mysky-dev-body" className="dev-collapse" aria-hidden={!devOpen}>
              <div className="dev-collapse-inner">
                <fieldset className="dev-fieldset" disabled={!devOpen || Boolean(busy)}>
                  <div className="dev-body">
                    <label className="field">
                      推理网关地址 (WebSocket，切换主机或降级协议时会自动清除旧令牌)
                      <input
                        value={draft.gateway_url}
                        placeholder="ws://127.0.0.1:8000/ws/session"
                        onChange={(e) => update({ gateway_url: e.target.value })}
                      />
                    </label>
                    <label className="field">
                      <span>
                        鉴权令牌 (Bearer Token)
                        {showSavedTokenBadge && <small>已保存</small>}
                        {draft.clear_auth_token && draftMatchesSavedOrigin && (
                          <small>保存后清除</small>
                        )}
                      </span>
                      <input
                        type="password"
                        autoComplete="new-password"
                        value={draft.gateway_auth_token}
                        placeholder={
                          showSavedTokenBadge
                            ? "留空保留当前同源令牌"
                            : saved.has_auth_token && !draftMatchesSavedOrigin
                              ? "目标网关已变更，如需鉴权请重新输入"
                              : "无需鉴权可留空"
                        }
                        onChange={(e) =>
                          update({ gateway_auth_token: e.target.value, clear_auth_token: false })
                        }
                      />
                    </label>
                    <div className="probe-row">
                      <button type="button" className="btn" onClick={() => void probe()}>
                        {busy === "probe" && <span className="btn-spinner" aria-hidden="true" />}
                        <span>{busy === "probe" ? "检测中…" : "测试连接"}</span>
                      </button>
                      {showSavedTokenBadge && (
                        <button
                          type="button"
                          className="btn subtle"
                          onClick={() => update({ clear_auth_token: true, gateway_auth_token: "" })}
                        >
                          清除已存令牌
                        </button>
                      )}
                      {probeMsg && (
                        <span
                          key={`${probeMsg.ok}-${probeMsg.text}`}
                          role="status"
                          className={`status-feedback ${probeMsg.ok ? "ok" : "error"}`}
                        >
                          <i aria-hidden="true" />
                          <span>{probeMsg.text}</span>
                        </span>
                      )}
                    </div>
                    <div className="field-grid">
                      <label className="field">
                        最大推帧速率 (FPS)
                        <input
                          type="number"
                          step="0.5"
                          min="0.5"
                          max="15"
                          value={draft.max_fps}
                          onChange={(e) => update({ max_fps: e.target.value })}
                        />
                      </label>
                      <label className="field">
                        单任务最大步数
                        <input
                          type="number"
                          min="1"
                          max="100"
                          value={draft.max_steps}
                          onChange={(e) => update({ max_steps: e.target.value })}
                        />
                      </label>
                    </div>
                    <label className="field">
                      受保护窗口关键词（英文逗号分隔）
                      <input
                        value={draft.protected_titles}
                        placeholder="1password, bitwarden, keychain"
                        onChange={(e) => update({ protected_titles: e.target.value })}
                      />
                    </label>
                  </div>
                </fieldset>
              </div>
            </div>
          </section>
        </fieldset>
      </main>

      <footer>
        <span
          key={notice ? `${notice.ok}-${notice.text}` : dirty ? "dirty" : "clean"}
          role="status"
          className={`footer-status ${notice ? `status-feedback ${notice.ok ? "ok" : "error"}` : dirty ? "is-dirty" : ""}`}
        >
          {notice && <i aria-hidden="true" />}
          <span>{notice?.text || (dirty ? "有未保存的更改" : "")}</span>
        </span>
        {dirty && (
          <button
            className="btn subtle"
            type="button"
            disabled={Boolean(busy)}
            onClick={() => reset(saved)}
          >
            还原
          </button>
        )}
        <button
          className="btn primary"
          type="button"
          disabled={Boolean(busy) || !dirty}
          onClick={() => void save()}
        >
          {busy === "save" && <span className="btn-spinner dark" aria-hidden="true" />}
          <span>{busy === "save" ? "保存中…" : "保存"}</span>
        </button>
      </footer>
    </>
  );
}

export function SettingsApp() {
  const [loaded, setLoaded] = useState<{
    http: string;
    uiToken: string;
    settings: UiSettings;
  } | null>(null);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      try {
        const shellCfg = await window.myskyDesktop?.getConfig();
        const fallback = resolveBrowserDaemonConfig();
        const http = (shellCfg?.daemonHttp || fallback.daemonHttp).replace(/\/+$/, "");
        const uiToken = shellCfg?.uiToken || fallback.uiToken;
        const res = await fetch(`${http}/api/settings`, {
          signal: controller.signal,
          headers: buildUiAuthHeaders(uiToken),
        });
        if (!res.ok) throw new Error(res.statusText);
        const settings = (await res.json()) as UiSettings;
        if (!controller.signal.aborted) setLoaded({ http, uiToken, settings });
      } catch {
        if (!controller.signal.aborted) setFailed(true);
      }
    }
    void load();
    return () => controller.abort();
  }, [attempt]);

  return (
    <div className="settings-shell">
      <header>
        <span className="brand-mark">
          <BrandMark />
        </span>
        <strong>MySky</strong>
        <span className="header-sub">偏好设置</span>
        <div className="window-controls">
          <button
            type="button"
            title="最小化"
            onClick={() => window.myskyDesktop?.minimizeSettings()}
          >
            —
          </button>
          <button type="button" title="关闭" onClick={() => window.myskyDesktop?.closeSettings()}>
            ✕
          </button>
        </div>
      </header>
      {loaded ? (
        <SettingsEditor http={loaded.http} uiToken={loaded.uiToken} initial={loaded.settings} />
      ) : (
        <main className="loading">
          {failed ? (
            <>
              <p>无法读取本机配置，请确认 MySky 客户端服务已启动并已携带有效会话令牌。</p>
              <button
                type="button"
                className="btn"
                onClick={() => {
                  setFailed(false);
                  setAttempt((n) => n + 1);
                }}
              >
                重试
              </button>
            </>
          ) : (
            "正在读取设置…"
          )}
        </main>
      )}
    </div>
  );
}
