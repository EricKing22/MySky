import type { ConfirmRequest, EngineState, HudLayout, HudStatus, NoticeItem } from "../shared/types";

export const MAX_UTTERANCE_CHUNKS = 8;
export const MAX_UTTERANCE_CHARS = 1200;
export const UTTERANCE_CHUNK_TTL_MS = 20_000;
export const MAX_TRACKED_UTTERANCE_IDS = 64;

export interface PendingUtterance {
  key: string;
  parts: string[];
  lastIndex: number;
  timer: number | null;
}

export type HudKeyAction =
  | "confirm_approve"
  | "confirm_reject"
  | "emergency_stop"
  | "collapse"
  | "none";

export type HudMood = "offline" | "confirm" | "listening" | "waiting" | "running" | "idle";

export type HudVisualTone =
  | "offline"
  | "confirm"
  | "barge_in"
  | "listening"
  | "waiting"
  | "running"
  | "error"
  | "done"
  | "idle";

/**
 * Shared HUD motion timing invariants (kept in lockstep with `shared/motion.css`
 * and `hud/styles.css`). `collapseMs` must remain strictly below `windowShrinkDelayMs`
 * so the Electron window never clips the capsule mid-collapse.
 */
export const HUD_MOTION_TIMINGS = Object.freeze({
  expandMs: 255,
  collapseMs: 205,
  windowShrinkDelayMs: 220,
  bodyRevealDelayMs: 52,
});

export type VoiceActivityPhase = "off" | "connecting" | "listening" | "speaking" | "barge_in";
export type DialogueRole = "user" | "assistant";
export type DialogueTone = "normal" | "action" | "ask" | "done" | "error";

export interface DialogueEntry {
  id: number;
  role: DialogueRole;
  text: string;
  tone?: DialogueTone;
  step?: number;
}

export const VOICE_SPEECH_RMS_THRESHOLD = 0.014;
export const VOICE_SPEECH_HOLD_MS = 380;
export const MAX_DIALOGUE_ENTRIES = 24;

export const LEVEL_BAR_WEIGHTS: readonly number[] = [0.52, 0.88, 1.0, 0.78, 0.46];

export type SpeechStartAction = "barge_in" | "listen";

export type VoiceFinalRoute =
  | "stop"
  | "steer"
  | "ack_applied"
  | "start"
  | "draft"
  | "resume"
  | "ignore"
  | "defer";

export type BargeInHoldReason = "draft" | "error";

export type TextSubmitRoute = "start" | "steer" | "ignore";

/**
 * Pure speech-onset decision: trigger acoustic barge-in immediately when a task
 * is active and not yet paused for barge-in; otherwise stay in normal listening.
 */
export function decideSpeechStartAction(params: {
  statusActive: boolean;
  bargeInActive: boolean;
}): SpeechStartAction {
  if (params.statusActive && !params.bargeInActive) {
    return "barge_in";
  }
  return "listen";
}

function isMatchingBargeInRun(
  bargeInRunId: number | null | undefined,
  currentRunId: number | null | undefined,
): boolean {
  return typeof bargeInRunId !== "number" || bargeInRunId === currentRunId;
}

/**
 * Pure final-utterance routing shared between live voice capture and zero-DOM tests.
 *
 * Priority order:
 * 1. Deterministic emergency stop ALWAYS wins (active or idle).
 * 2. Explicit audio transport/chunk/model errors (`audioError`) ALWAYS return `ignore`
 *    (outranking `suppressed`, `appliedSteer`, and `dropped`) so an audio error can NEVER
 *    auto-resume a paused barge-in task or dispatch a steer/start.
 * 3. Gateway-suppressed finals resume a prior active barge-in for the SAME run
 *    (unless a newer speech onset is already active), even if `appliedSteer` is set.
 * 4. Native-audio `appliedSteer` finals (already merged on the persistent WS by the gateway)
 *    return `ack_applied` while active so HUD updates copy and clears local `bargeInActive`
 *    without duplicating `task.steer` or prematurely sending `task.resume` (and `ignore` if idle).
 * 5. Empty / noise / incomplete / discarded utterances resume a prior active barge-in
 *    for the SAME run (unless a newer speech onset is already active) so coughs never freeze a task.
 * 6. Valid utterances respect `voiceAutoSend` (`draft` vs immediate dispatch).
 * 7. Immediate dispatch sends `steer` when a task is active (never restarting via `start`),
 *    and `start` only when idle.
 */
export function decideVoiceFinalRoute(params: {
  text: string;
  statusActive: boolean;
  bargeInActive: boolean;
  voiceAutoSend: boolean;
  isStop: boolean;
  audioError?: boolean;
  suppressed?: boolean;
  appliedSteer?: boolean;
  isNoise?: boolean;
  audioIncomplete?: boolean;
  discarded?: boolean;
  holdReason?: BargeInHoldReason | null;
  hasNewerActiveSpeech?: boolean;
  bargeInRunId?: number | null;
  currentRunId?: number | null;
}): VoiceFinalRoute {
  if (params.isStop) {
    return "stop";
  }
  if (params.audioError) {
    return "ignore";
  }
  const canResumeBargeIn =
    params.statusActive &&
    params.bargeInActive &&
    !params.holdReason &&
    !params.hasNewerActiveSpeech &&
    isMatchingBargeInRun(params.bargeInRunId, params.currentRunId);
  if (params.suppressed) {
    return canResumeBargeIn ? "resume" : "ignore";
  }
  if (params.appliedSteer && !params.audioIncomplete && !params.discarded) {
    return params.statusActive ? "ack_applied" : "ignore";
  }
  const clean = params.text.trim();
  const dropped =
    Boolean(params.audioIncomplete) ||
    Boolean(params.discarded) ||
    !clean ||
    Boolean(params.isNoise);
  if (dropped) {
    return canResumeBargeIn ? "resume" : "ignore";
  }
  if (params.hasNewerActiveSpeech) {
    return "defer";
  }
  if (!params.voiceAutoSend) {
    return "draft";
  }
  return params.statusActive ? "steer" : "start";
}

/**
 * Map a `transcript.final` error reason into concise Chinese warning copy without
 * releasing an active barge-in pause.
 */
export function formatAudioFinalErrorToast(
  error: string,
  opts: { statusActive: boolean; bargeInActive: boolean },
): string {
  if (opts.statusActive && opts.bargeInActive) {
    return "语音传输异常，任务已保持暂停，请重试或改用文字";
  }
  if (error.trim() === "idle_asr_unavailable") {
    return "当前仅支持任务中语音打断，请先文字输入目标";
  }
  return "语音识别异常，请重试";
}

/**
 * Pure manual text-submit router: steer the active session in place while running,
 * or start a new goal when idle.
 */
export function decideTextSubmitRoute(params: {
  text: string;
  statusActive: boolean;
}): TextSubmitRoute {
  if (!params.text.trim()) return "ignore";
  return params.statusActive ? "steer" : "start";
}

/**
 * Determine whether audio teardown / disconnect must send `task.resume` immediately
 * so a task paused by local acoustic barge-in never stays deadlocked.
 *
 * When `gracefulDrainActive` is true, the audio socket is draining a trailing utterance
 * (e.g. "停止" or a live steer), so teardown must defer resolution to the draining stream's
 * `onFinal` / `onClose` / `onUnavailable` callback rather than resuming prematurely.
 */
export function shouldResumeBargeInOnTeardown(params: {
  statusActive: boolean;
  bargeInActive: boolean;
  stoppingTask?: boolean;
  gracefulDrainActive?: boolean;
  holdReason?: BargeInHoldReason | null;
  bargeInRunId?: number | null;
  currentRunId?: number | null;
}): boolean {
  return Boolean(
    params.statusActive &&
      params.bargeInActive &&
      !params.stoppingTask &&
      !params.gracefulDrainActive &&
      !params.holdReason &&
      isMatchingBargeInRun(params.bargeInRunId, params.currentRunId),
  );
}

/**
 * Determine whether an incoming backend status transition should clear local `bargeInActive`.
 *
 * Clears on:
 * - task becoming inactive (`!statusActive`),
 * - `run_id` changing away from `bargeInRunId`,
 * - backend `barge_in` transitioning `true -> false` (e.g. backend auto-resume or another client).
 *
 * Preserves local `bargeInActive` across `false -> false` so in-flight status frames sent before
 * the backend processed our `task.barge_in` do not clear it prematurely.
 */
export function shouldClearLocalBargeInOnStatus(params: {
  bargeInActive: boolean;
  statusActive: boolean;
  prevBackendBargeIn: boolean;
  backendBargeIn: boolean;
  bargeInRunId?: number | null;
  currentRunId?: number | null;
}): boolean {
  if (!params.bargeInActive) return false;
  if (!params.statusActive) return true;
  if (!isMatchingBargeInRun(params.bargeInRunId, params.currentRunId)) return true;
  return Boolean(params.prevBackendBargeIn && !params.backendBargeIn);
}

export function rememberBoundedId(set: Set<string>, id: string): void {
  if (!id) return;
  if (set.has(id)) {
    set.delete(id);
  }
  set.add(id);
  while (set.size > MAX_TRACKED_UTTERANCE_IDS) {
    const oldest = set.values().next().value;
    if (oldest === undefined) break;
    set.delete(oldest);
  }
}

export function joinUtteranceParts(parts: string[]): string {
  let out = "";
  for (const raw of parts) {
    const piece = raw.trim();
    if (!piece) continue;
    if (!out) {
      out = piece;
      continue;
    }
    const needsSpace = /[A-Za-z0-9]$/.test(out) && /^[A-Za-z0-9]/.test(piece);
    out = needsSpace ? `${out} ${piece}` : `${out}${piece}`;
  }
  return out;
}

export type UtteranceMergeResult =
  | {
      ok: true;
      uttKey: string;
      chunkIdx: number;
      parts: string[];
      joined: string;
      abandonedPrevKey: string | null;
    }
  | {
      ok: false;
      reason: "missing_chunk" | "too_long";
      abandonedPrevKey: string | null;
    };

/**
 * Pure bounded chunk-reassembly transition shared by truncated interim chunks
 * and closing final chunks.
 */
export function mergeUtteranceChunk(
  prev: Pick<PendingUtterance, "key" | "parts" | "lastIndex"> | null,
  params: { utteranceId?: string; chunkIndex?: number; text: string },
): UtteranceMergeResult {
  const uttKey = params.utteranceId ?? "__default__";
  const hasIndex = typeof params.chunkIndex === "number";
  const chunkIdx = hasIndex ? (params.chunkIndex as number) : 0;
  let abandonedPrevKey: string | null = null;
  let parts: string[];

  if (prev && prev.key === uttKey) {
    if (hasIndex && chunkIdx !== prev.lastIndex + 1) {
      return { ok: false, reason: "missing_chunk", abandonedPrevKey: null };
    }
    // A 0-byte empty-text exact-cap terminator closes `prev.parts` without adding a new part.
    parts = params.text ? [...prev.parts, params.text] : [...prev.parts];
  } else {
    if (prev) {
      abandonedPrevKey = prev.key;
    }
    if (hasIndex && chunkIdx > 0) {
      return { ok: false, reason: "missing_chunk", abandonedPrevKey };
    }
    parts = params.text ? [params.text] : [];
  }

  const joined = joinUtteranceParts(parts);
  if (parts.length > MAX_UTTERANCE_CHUNKS || joined.length > MAX_UTTERANCE_CHARS) {
    return { ok: false, reason: "too_long", abandonedPrevKey };
  }
  return { ok: true, uttKey, chunkIdx, parts, joined, abandonedPrevKey };
}

/**
 * Pure keyboard shortcut classifier for MySky HUD:
 * - While a confirmation card is open and text input is unfocused, Y approves and N rejects.
 * - Pressing Escape immediately stops any active run, or collapses the expanded sheet when idle.
 */
export function classifyHudKeyAction(
  ev: Pick<KeyboardEvent, "key" | "code" | "repeat" | "isComposing" | "ctrlKey" | "metaKey" | "altKey">,
  opts: {
    hasConfirm: boolean;
    hasActiveTask: boolean;
    isExpanded: boolean;
    inputFocused: boolean;
  },
): HudKeyAction {
  if (ev.repeat || ev.isComposing) return "none";
  if (ev.key === "Escape") {
    if (opts.hasActiveTask) return "emergency_stop";
    if (opts.isExpanded && !opts.hasConfirm) return "collapse";
    return "none";
  }
  if (!opts.hasConfirm || opts.inputFocused || ev.ctrlKey || ev.metaKey || ev.altKey) {
    return "none";
  }
  const lower = (ev.key || "").toLowerCase();
  // Negative/reject always wins on conflicting key vs physical code (e.g. key="n", code="KeyY").
  if (lower === "n" || ev.code === "KeyN") return "confirm_reject";
  if (lower === "y") return "confirm_approve";
  // Fall back to physical KeyY only when `ev.key` is not another explicit Latin letter or IME key.
  if (
    ev.code === "KeyY" &&
    (!lower || !/^[a-z]$/.test(lower)) &&
    lower !== "process" &&
    lower !== "dead"
  ) {
    return "confirm_approve";
  }
  return "none";
}

export function deriveHudMood(params: {
  connected: boolean;
  confirmReq: ConfirmRequest | null;
  voiceActive: boolean;
  engineState: EngineState;
  status: HudStatus | null;
  hasPendingStart: boolean;
  bargeInActive?: boolean;
}): HudMood {
  if (!params.connected) return "offline";
  if (params.confirmReq) return "confirm";
  if (params.status?.active && (params.status?.barge_in || params.bargeInActive)) {
    return "waiting";
  }
  if (params.voiceActive) return "listening";
  if (params.engineState === "waiting_user") return "waiting";
  if (params.status?.active || params.hasPendingStart) return "running";
  return "idle";
}

/**
 * Pure visual atmosphere classifier built on top of the HUD state machine.
 * Preserves `deriveHudMood` compatibility while distinguishing `barge_in`,
 * transient completion (`done`), and idle/dispatch `error` cues for subtle
 * rim lighting and indicator motion.
 */
export function deriveHudVisualTone(params: {
  connected: boolean;
  confirmReq: ConfirmRequest | null;
  voiceActive: boolean;
  engineState: EngineState;
  status: HudStatus | null;
  hasPendingStart: boolean;
  bargeInActive?: boolean;
  dispatchError?: string;
  noticeKind?: NoticeItem["kind"] | null;
  toastText?: string;
  toastTone?: "info" | "warn" | "error";
}): HudVisualTone {
  if (!params.connected) return "offline";
  if (params.confirmReq) return "confirm";
  if (params.status?.active && (params.status?.barge_in || params.bargeInActive)) {
    return "barge_in";
  }
  if (params.voiceActive) return "listening";
  if (params.engineState === "waiting_user") return "waiting";
  if (params.status?.active || params.hasPendingStart) return "running";
  const hasErrorToast = Boolean(params.toastText) && params.toastTone === "error";
  if (Boolean(params.dispatchError) || hasErrorToast || params.noticeKind === "error") {
    return "error";
  }
  if (params.noticeKind === "done" && Boolean(params.toastText) && params.toastTone !== "error") {
    return "done";
  }
  return "idle";
}

/**
 * Quantize raw microphone RMS level to 0.01 granularity so normal conversational
 * speech (`0.01..0.12` RMS) animates smoothly without flooding React state on silence.
 */
export function quantizeAudioLevel(rawLevel: number): number {
  if (!Number.isFinite(rawLevel) || rawLevel <= 0) return 0;
  return Math.round(Math.min(1, rawLevel) * 100) / 100;
}

/**
 * Pure voice-pickup visual state classifier shared by the HUD capsule and overlay caption.
 */
export function deriveVoiceActivityPhase(params: {
  micOn: boolean;
  micStarting: boolean;
  isBargeIn: boolean;
  userSpeaking: boolean;
  hasLivePartial: boolean;
}): VoiceActivityPhase {
  if (params.isBargeIn) return "barge_in";
  if (params.micStarting && !params.micOn) return "connecting";
  if (!params.micOn) return "off";
  if (params.userSpeaking || params.hasLivePartial) return "speaking";
  return "listening";
}

/**
 * Asymmetric exponential attack/decay smoother for live microphone levels.
 * Fast attack keeps voice onset crisp; exponential decay lets bars settle smoothly.
 */
export function smoothAudioLevel(prev: number, rawLevel: number): number {
  const safePrev = Number.isFinite(prev) ? Math.max(0, Math.min(1, prev)) : 0;
  const normalized = Number.isFinite(rawLevel) ? Math.max(0, Math.min(1, rawLevel * 5.2)) : 0;
  const shaped = normalized <= 0 ? 0 : Math.pow(normalized, 0.72);
  const alpha = shaped >= safePrev ? 0.56 : 0.22;
  const next = safePrev + (shaped - safePrev) * alpha;
  return next < 0.005 ? 0 : Math.min(1, next);
}

/**
 * Compute GPU-composited `scaleY` factors in `[0.24, 1]` for the 5-bar waveform.
 */
export function computeLevelBarScales(smoothedLevel: number, connecting: boolean): number[] {
  if (connecting) {
    return [0.34, 0.56, 0.72, 0.52, 0.32];
  }
  const safe = Number.isFinite(smoothedLevel) ? smoothedLevel : 0;
  const energy = Math.max(0.14, Math.min(1, safe));
  return LEVEL_BAR_WEIGHTS.map((weight, idx) => {
    const organicSkew = 1 + (idx - 2) * 0.03 * energy;
    const scale = 0.24 + energy * weight * organicSkew * 0.76;
    return Number(Math.max(0.24, Math.min(1, scale)).toFixed(3));
  });
}

export function deriveBriefText(params: {
  livePartial: string;
  toastText: string;
  lastRecognized: string;
  engineState: EngineState;
  statusActive: boolean;
  statusBargeIn?: boolean;
  bargeInText?: string;
  noticeText: string;
  hasPendingStart: boolean;
  voiceActive: boolean;
  voiceHint: string;
}): string {
  if (params.livePartial) return params.livePartial;
  if (params.toastText) return params.toastText;
  if (params.lastRecognized) return params.lastRecognized;
  if (params.statusActive && params.statusBargeIn) {
    return params.bargeInText || "已暂停，请直接说要改什么…";
  }
  if (params.engineState === "waiting_user") return "等待回复";
  if (params.statusActive) return params.noticeText || "处理中…";
  if (params.hasPendingStart) return "发送中…";
  if (params.voiceActive) return params.voiceHint || "聆听中";
  return "";
}

export interface NativeAvCapabilitySummary {
  label: string;
  title: string;
}

/**
 * Build a minimal read-only label & tooltip when the gateway/daemon advertises
 * Skydive-17 action protocol or native full-duplex AV streaming capabilities.
 * Returns `null` for legacy/standard gateways so the HUD stays visually untouched.
 */
export function formatNativeAvCapability(
  status:
    | Pick<HudStatus, "action_format" | "native_audio_stream" | "video_stream_fps">
    | null
    | undefined,
): NativeAvCapabilitySummary | null {
  if (!status) return null;
  const isSkydive17 = status.action_format === "skydive_17";
  const hasNativeAudio = status.native_audio_stream === true;
  const rawFps = status.video_stream_fps;
  const hasVideoFps = typeof rawFps === "number" && Number.isFinite(rawFps) && rawFps > 0;
  if (!isSkydive17 && !hasNativeAudio && !hasVideoFps) {
    return null;
  }
  const labelParts: string[] = [];
  const titleParts: string[] = [];
  if (isSkydive17) {
    labelParts.push("Skydive-17");
    titleParts.push("Skydive-17 原生动作协议");
  }
  if (hasNativeAudio) {
    labelParts.push("原生音频");
    titleParts.push("原生全双工音频直通");
  }
  if (hasVideoFps) {
    const fpsText = Number.isInteger(rawFps) ? String(rawFps) : String(Number(rawFps.toFixed(1)));
    labelParts.push(`${fpsText}fps`);
    titleParts.push(`视频流 ${fpsText} FPS`);
  }
  return {
    label: labelParts.join(" · "),
    title: `全双工能力：${titleParts.join(" · ")}`,
  };
}

export function appendDialogueEntry(
  prev: readonly DialogueEntry[],
  next: Omit<DialogueEntry, "id">,
  id: number,
): DialogueEntry[] {
  const clean = next.text.trim();
  if (!clean) return prev as DialogueEntry[];
  const tone: DialogueTone = next.tone ?? "normal";
  const last = prev[prev.length - 1];
  if (last && last.role === next.role && last.text === clean && (last.tone ?? "normal") === tone) {
    return prev as DialogueEntry[];
  }
  if (
    last &&
    last.role === "user" &&
    next.role === "assistant" &&
    ((clean.startsWith("已按新指令调整：") &&
      clean.slice("已按新指令调整：".length).trim() === last.text) ||
      (clean.startsWith("已实时纠偏：") && clean.slice("已实时纠偏：".length).trim() === last.text))
  ) {
    return prev as DialogueEntry[];
  }
  const entry: DialogueEntry = {
    id,
    role: next.role,
    text: clean,
    tone,
    step: next.step,
  };
  const updated = [...prev, entry];
  return updated.length > MAX_DIALOGUE_ENTRIES
    ? updated.slice(updated.length - MAX_DIALOGUE_ENTRIES)
    : updated;
}

export function computeHudLayout(params: {
  isOpen: boolean;
  isCollapsedActive: boolean;
  measuredHeight: number;
  hasCapabilityBadge?: boolean;
  hasDialogueSheet?: boolean;
}): HudLayout {
  if (params.isOpen) {
    const minExpandedH = params.hasCapabilityBadge ? 90 : 58;
    return {
      expanded: true,
      width: 392,
      height: Math.min(460, Math.max(minExpandedH, params.measuredHeight + 12)),
    };
  }
  if (params.hasDialogueSheet) {
    return {
      expanded: false,
      width: 364,
      height: Math.min(300, Math.max(50, params.measuredHeight + 12)),
    };
  }
  if (params.isCollapsedActive) {
    return { expanded: false, width: 284, height: 50 };
  }
  return { expanded: false, width: 96, height: 50 };
}

export interface HudInteractiveRect {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

export const HUD_POINTER_HIT_PAD_PX = 4;

/**
 * Hit-test pointer coordinates against visible HUD surfaces (`.ms-pill`, `.ms-sheet`)
 * for the fixed transparent macOS HUD canvas. Includes a tight 4px halo inside stage
 * padding so rapid cursor entry disables click-through before mousedown lands.
 */
export function isPointInHudRegions(
  clientX: number,
  clientY: number,
  rects: readonly HudInteractiveRect[],
  padPx: number = HUD_POINTER_HIT_PAD_PX,
): boolean {
  if (!Number.isFinite(clientX) || !Number.isFinite(clientY)) return false;
  const pad = Number.isFinite(padPx) ? Math.max(0, padPx) : 0;
  for (const r of rects) {
    if (r.right <= r.left || r.bottom <= r.top) continue;
    if (
      clientX >= r.left - pad &&
      clientX <= r.right + pad &&
      clientY >= r.top - pad &&
      clientY <= r.bottom + pad
    ) {
      return true;
    }
  }
  return false;
}
