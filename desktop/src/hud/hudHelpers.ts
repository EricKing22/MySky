import type { ConfirmRequest, EngineState, HudLayout, HudStatus } from "../shared/types";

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
}): HudMood {
  if (!params.connected) return "offline";
  if (params.confirmReq) return "confirm";
  if (params.voiceActive) return "listening";
  if (params.engineState === "waiting_user") return "waiting";
  if (params.status?.active || params.hasPendingStart) return "running";
  return "idle";
}

export function deriveBriefText(params: {
  livePartial: string;
  toastText: string;
  lastRecognized: string;
  engineState: EngineState;
  statusActive: boolean;
  noticeText: string;
  hasPendingStart: boolean;
  voiceActive: boolean;
  voiceHint: string;
}): string {
  if (params.livePartial) return params.livePartial;
  if (params.toastText) return params.toastText;
  if (params.lastRecognized) return params.lastRecognized;
  if (params.engineState === "waiting_user") return "等待回复";
  if (params.statusActive) return params.noticeText || "处理中…";
  if (params.hasPendingStart) return "发送中…";
  if (params.voiceActive) return params.voiceHint || "聆听中";
  return "";
}

export function computeHudLayout(params: {
  isOpen: boolean;
  isCollapsedActive: boolean;
  measuredHeight: number;
}): HudLayout {
  if (params.isOpen) {
    return {
      expanded: true,
      width: 392,
      height: Math.min(460, Math.max(56, params.measuredHeight + 12)),
    };
  }
  if (params.isCollapsedActive) {
    return { expanded: false, width: 284, height: 50 };
  }
  return { expanded: false, width: 92, height: 50 };
}
