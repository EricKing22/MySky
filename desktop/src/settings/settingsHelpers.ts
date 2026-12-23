import type {
  SafetyMode,
  UiSettings,
  UiSettingsPatch,
  VoiceChannel,
  WorkMode,
} from "../shared/types";

export interface SettingsDraft {
  work_mode: WorkMode;
  voice_channel: VoiceChannel;
  voice_auto_send: boolean;
  act_while_speaking: boolean;
  voice_tts: boolean;
  safety_mode: SafetyMode;
  takeover_guard: boolean;
  use_ax_tree: boolean;
  record_session: boolean;
  gateway_url: string;
  gateway_auth_token: string;
  clear_auth_token: boolean;
  max_fps: string;
  max_steps: string;
  protected_titles: string;
}

export type DraftKey = keyof SettingsDraft;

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

export function toDraft(s: UiSettings): SettingsDraft {
  return {
    work_mode: s.work_mode,
    voice_channel: s.voice_channel,
    voice_auto_send: s.voice_auto_send,
    act_while_speaking: s.act_while_speaking !== false,
    voice_tts: s.voice_tts,
    safety_mode: s.safety_mode,
    takeover_guard: s.takeover_guard,
    use_ax_tree: Boolean(s.use_ax_tree),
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
export function rebaseDraftOnRemote(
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
export function buildSparsePatch(
  draft: SettingsDraft,
  saved: UiSettings,
  dirtyKeys: ReadonlySet<DraftKey>,
): UiSettingsPatch {
  const patch: UiSettingsPatch = { expected_revision: saved.revision };
  if (dirtyKeys.has("work_mode")) patch.work_mode = draft.work_mode;
  if (dirtyKeys.has("voice_channel")) patch.voice_channel = draft.voice_channel;
  if (dirtyKeys.has("voice_auto_send")) patch.voice_auto_send = draft.voice_auto_send;
  if (dirtyKeys.has("act_while_speaking")) patch.act_while_speaking = draft.act_while_speaking;
  if (dirtyKeys.has("voice_tts")) patch.voice_tts = draft.voice_tts;
  if (dirtyKeys.has("safety_mode")) patch.safety_mode = draft.safety_mode;
  if (dirtyKeys.has("takeover_guard")) patch.takeover_guard = draft.takeover_guard;
  if (dirtyKeys.has("use_ax_tree")) patch.use_ax_tree = draft.use_ax_tree;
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
    patch.max_steps = Math.min(
      100,
      Math.max(1, Math.round(Number(draft.max_steps) || saved.max_steps)),
    );
  }
  if (dirtyKeys.has("protected_titles")) {
    patch.protected_titles = draft.protected_titles
      .split(",")
      .map((t) => t.trim().toLowerCase())
      .filter(Boolean);
  }
  return patch;
}
