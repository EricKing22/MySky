import type {
  ConfirmRequest,
  EngineState,
  HudLayout,
  HudStatus,
  NoticeItem,
  VoiceChannel,
} from "../shared/types";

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

export const MIN_STOP_PREVIEW_CONTINUATION_VOICED_MS = 160;

export interface UtteranceStopPreview {
  stopTextLen: number;
  stopVoicedMs?: number;
  sawNonStopContinuation: boolean;
}

const STOP_PREVIEW_PUNCT_RE = /[，,。.！!？?、；;：:\s"'“”‘’()（）[\]【】]+/g;
const STOP_PREVIEW_CLAUSE_SPLIT_RE = /[，,。.！!？?、；;\s]+/;

function normalizeStopPreviewText(raw: string): string {
  return (raw || "").trim().replace(STOP_PREVIEW_PUNCT_RE, "");
}

function normalizeVoicedMs(raw: number | undefined): number | undefined {
  return typeof raw === "number" && Number.isFinite(raw) && raw >= 0 ? raw : undefined;
}

/**
 * Track whether an utterance previously produced a standalone stop-phrase partial
 * (such as "停一下" / "停下" / "停住") and whether a later partial showed genuine
 * continued speech rather than trailing-silence ASR/pinyin drift.
 */
export function updateUtteranceStopPreview(
  prev: UtteranceStopPreview | undefined,
  partialText: string,
  isStopFn: (raw: string) => boolean,
  opts?: { voicedMs?: number },
): UtteranceStopPreview | undefined {
  const cleaned = normalizeStopPreviewText(partialText);
  if (!cleaned) return prev;
  const voicedMs = normalizeVoicedMs(opts?.voicedMs);
  if (isStopFn(partialText)) {
    const nextVoicedMs =
      voicedMs !== undefined
        ? Math.max(prev?.stopVoicedMs ?? 0, voicedMs)
        : prev?.stopVoicedMs;
    return {
      stopTextLen: Math.max(prev?.stopTextLen ?? 0, cleaned.length),
      ...(nextVoicedMs !== undefined ? { stopVoicedMs: nextVoicedMs } : {}),
      sawNonStopContinuation: prev?.sawNonStopContinuation ?? false,
    };
  }
  if (!prev) return undefined;
  const hasVoicedEvidence =
    prev.stopVoicedMs !== undefined && voicedMs !== undefined
      ? voicedMs - prev.stopVoicedMs >= MIN_STOP_PREVIEW_CONTINUATION_VOICED_MS
      : true;
  if (hasVoicedEvidence && cleaned.length >= prev.stopTextLen + 2) {
    return { ...prev, sawNonStopContinuation: true };
  }
  return prev;
}

/**
 * Detect when a final transcript conflicts with an earlier stop-phrase partial for
 * the same utterance (e.g. standalone "停一下" / "停下" / "停住" drifting to "留一下" /
 * "平ing夏" / "Tingzhu" during trailing silence) without genuine subsequent speech.
 */
export function isConflictingStopPreviewFinal(
  preview: UtteranceStopPreview | undefined,
  finalText: string,
  isStopFn: (raw: string) => boolean,
  opts?: { multiChunk?: boolean; voicedMs?: number },
): boolean {
  if (!preview || opts?.multiChunk) return false;
  if (preview.sawNonStopContinuation) return false;
  const trimmed = (finalText || "").trim();
  if (!trimmed) return true;
  if (isStopFn(trimmed)) return false;

  const voicedMs = normalizeVoicedMs(opts?.voicedMs);
  if (preview.stopVoicedMs !== undefined && voicedMs !== undefined) {
    if (voicedMs - preview.stopVoicedMs < MIN_STOP_PREVIEW_CONTINUATION_VOICED_MS) {
      return true;
    }
  }

  const clauses = trimmed
    .split(STOP_PREVIEW_CLAUSE_SPLIT_RE)
    .map((c) => c.trim())
    .filter(Boolean);
  if (clauses.length >= 2 && isStopFn(clauses[0])) {
    const remainder = normalizeStopPreviewText(clauses.slice(1).join(""));
    if (remainder.length >= 2 && !isStopFn(remainder)) {
      return false;
    }
  }

  const cleanedFinal = normalizeStopPreviewText(trimmed);
  return cleanedFinal.length < preview.stopTextLen + 3;
}

export const MIN_PARTIAL_STEER_CHARS = 4;
export const MIN_PARTIAL_STEER_DELTA_CHARS = 2;

const PARTIAL_STEER_NORM_RE = /[，,。.！!？?、；;：:\s"'“”‘’()（）[\]【】…]+/g;

function normalizePartialSteerText(raw: string): string {
  return (raw || "").trim().replace(PARTIAL_STEER_NORM_RE, "");
}

/**
 * Detect whether the current run is an unpromoted empty-goal `streaming_init` session
 * created solely by idle `act_while_speaking` partials (and therefore must be silently
 * discarded on error/conflict/draft rather than held in barge-in like a real task).
 */
export function isUnpromotedStreamingInitStatus(
  status: Pick<HudStatus, "active" | "barge_in" | "goal" | "streaming_init"> | null | undefined,
  startedIdleStreamingRun = false,
): boolean {
  if (status?.streaming_init === true) return true;
  const hasGoal = Boolean((status?.goal || "").trim());
  if (status?.active && status?.barge_in && !hasGoal) return true;
  if (startedIdleStreamingRun && !hasGoal) return true;
  return false;
}

/**
 * Pure throttling gate for streaming partial-speech speculative dispatch.
 * Enforces ONLY deterministic configuration, stop-epoch/barge-in/stop-preview/noise/audio
 * guards, and normalized character length/delta thresholds — zero intent keyword lists.
 */
export function shouldDispatchPartialSteer(params: {
  text: string;
  prevDispatchedText?: string;
  actWhileSpeaking: boolean;
  voiceAutoSend: boolean;
  isStopPreview: boolean;
  isNoise: boolean;
  audioIncomplete?: boolean;
  statusActive?: boolean;
  bargeInActive?: boolean;
  isIdleStreamingRun?: boolean;
  utteranceStopEpoch?: number;
  currentStopEpoch?: number;
}): boolean {
  if (
    !params.actWhileSpeaking ||
    !params.voiceAutoSend ||
    params.isStopPreview ||
    params.isNoise ||
    params.audioIncomplete
  ) {
    return false;
  }
  if (
    typeof params.utteranceStopEpoch === "number" &&
    typeof params.currentStopEpoch === "number" &&
    params.utteranceStopEpoch !== params.currentStopEpoch
  ) {
    return false;
  }
  if (params.statusActive && !params.bargeInActive && !params.isIdleStreamingRun) {
    return false;
  }
  const norm = normalizePartialSteerText(params.text);
  if (norm.length < MIN_PARTIAL_STEER_CHARS) {
    return false;
  }
  if (params.prevDispatchedText !== undefined) {
    const prevNorm = normalizePartialSteerText(params.prevDispatchedText);
    if (norm === prevNorm) {
      return false;
    }
    if (norm.startsWith(prevNorm)) {
      if (norm.length - prevNorm.length < MIN_PARTIAL_STEER_DELTA_CHARS) {
        return false;
      }
    } else {
      let prefixLen = 0;
      const minLen = Math.min(norm.length, prevNorm.length);
      while (prefixLen < minLen && norm[prefixLen] === prevNorm[prefixLen]) {
        prefixLen += 1;
      }
      let suffixLen = 0;
      while (
        suffixLen < minLen - prefixLen &&
        norm[norm.length - 1 - suffixLen] === prevNorm[prevNorm.length - 1 - suffixLen]
      ) {
        suffixLen += 1;
      }
      const changedChars = Math.max(norm.length, prevNorm.length) - prefixLen - suffixLen;
      if (changedChars < MIN_PARTIAL_STEER_DELTA_CHARS) {
        return false;
      }
    }
  }
  return true;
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

export const VOICE_SPEECH_RMS_THRESHOLD = 0.014;
export const VOICE_SPEECH_HOLD_MS = 380;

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

export type VoiceSettingsChangeAction =
  | "none"
  | "teardown_graceful"
  | "teardown_immediate"
  | "reconnect_graceful"
  | "reconnect_immediate"
  | "defer_reopen_switch"
  | "defer_reopen_off";

/**
 * Pure transition policy when `settings.voice_channel` or `settings.gateway_url` updates
 * while the HUD is running. Decouples microphone capture/routing from active barge-in pause
 * so old capture stops immediately while any in-flight utterance drains safely and any
 * barge-in pause or editable draft stays intact.
 */
export function decideVoiceSettingsChangeAction(params: {
  prevChannel: VoiceChannel;
  nextChannel: VoiceChannel;
  gatewayChanged: boolean;
  micOn: boolean;
  micStarting: boolean;
  drainingReopen: boolean;
}): VoiceSettingsChangeAction {
  const channelChanged = params.prevChannel !== params.nextChannel;
  const affectsLiveAudio =
    channelChanged || (params.gatewayChanged && params.nextChannel === "gateway");
  if (!affectsLiveAudio || (!params.micOn && !params.micStarting)) {
    return "none";
  }
  if (params.drainingReopen) {
    return params.nextChannel === "off" ? "defer_reopen_off" : "defer_reopen_switch";
  }
  if (params.nextChannel === "off") {
    return params.micOn ? "teardown_graceful" : "teardown_immediate";
  }
  if (channelChanged) {
    return params.micOn ? "reconnect_graceful" : "reconnect_immediate";
  }
  return params.micOn ? "teardown_graceful" : "teardown_immediate";
}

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
  originRunId?: number | null;
  staleAfterStop?: boolean;
  stopPreviewConflict?: boolean;
}): VoiceFinalRoute {
  if (params.isStop) {
    return "stop";
  }
  if (params.audioError || params.stopPreviewConflict) {
    return "ignore";
  }
  const staleFromEndedRun =
    Boolean(params.staleAfterStop) ||
    (typeof params.originRunId === "number" &&
      (!params.statusActive || params.currentRunId !== params.originRunId));
  if (staleFromEndedRun) {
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
  prevStatusActive?: boolean;
  statusActive: boolean;
  prevBackendBargeIn: boolean;
  backendBargeIn: boolean;
  bargeInRunId?: number | null;
  currentRunId?: number | null;
}): boolean {
  if (!params.bargeInActive) return false;
  if (!params.statusActive) return true;
  if (
    params.prevStatusActive === false &&
    !params.backendBargeIn &&
    params.bargeInRunId == null
  ) {
    return true;
  }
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

const STEER_NOTICE_RE = /^已实时纠偏[：:]/;

/**
 * Keep steering acknowledgements concise when the bottom-center overlay owns spoken
 * transcripts so the right-hand HUD never echoes the same spoken correction twice.
 */
export function sanitizeHudNoticeText(
  text: string,
  suppressVoiceTranscript?: boolean,
): string {
  if (!suppressVoiceTranscript || !text) return text;
  if (STEER_NOTICE_RE.test(text.trim())) {
    return "已实时纠偏";
  }
  return text;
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
  suppressVoiceTranscript?: boolean;
}): string {
  const showTranscript = !params.suppressVoiceTranscript;
  if (showTranscript && params.livePartial) return params.livePartial;
  if (params.toastText) return params.toastText;
  if (showTranscript && params.lastRecognized) return params.lastRecognized;
  if (params.statusActive && params.statusBargeIn) {
    return params.bargeInText || "已暂停，请直接说要改什么…";
  }
  if (params.engineState === "waiting_user") return "等待回复";
  if (params.statusActive) {
    return sanitizeHudNoticeText(params.noticeText, params.suppressVoiceTranscript) || "处理中…";
  }
  if (params.hasPendingStart) return "发送中…";
  if (params.voiceActive) {
    if (!showTranscript && params.livePartial) return "收音中";
    return params.voiceHint || "聆听中";
  }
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

export function computeHudLayout(params: {
  isOpen: boolean;
  isCollapsedActive: boolean;
  measuredHeight: number;
  hasCapabilityBadge?: boolean;
  hasCollapsedAlert?: boolean;
}): HudLayout {
  if (params.isOpen) {
    const minExpandedH = params.hasCapabilityBadge ? 90 : 58;
    return {
      expanded: true,
      width: 392,
      height: Math.min(460, Math.max(minExpandedH, params.measuredHeight + 12)),
    };
  }
  if (params.hasCollapsedAlert) {
    return {
      expanded: false,
      width: 392,
      height: Math.min(180, Math.max(96, params.measuredHeight + 12)),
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
