import type {
  OverlayActionKind,
  OverlayEvent,
  OverlayScrollDirection,
  TraceEvent,
} from "../shared/types";

export const OVERLAY_COORD_MAX = 1000;
export const OVERLAY_POINTER_IDLE_MS = 3200;
export const OVERLAY_POINTER_SETTLE_MS = 1100;
export const OVERLAY_EFFECT_TTL_MS = 680;
export const OVERLAY_MAX_EFFECTS = 8;

const POINTER_ACTION_KINDS = new Set<OverlayActionKind>([
  "click",
  "double_click",
  "right_click",
  "move",
  "drag",
  "scroll",
  "annotate",
]);

const ACTION_LABELS: Record<OverlayActionKind, string> = {
  click: "点击",
  double_click: "双击",
  right_click: "右键",
  move: "移动",
  drag: "拖拽",
  scroll: "滚动",
  annotate: "标注",
  type_text: "输入",
  hotkey: "快捷键",
};

export interface ViewportPoint {
  x: number;
  y: number;
}

/**
 * Project MySky normalized `[0, 1000]` coordinates onto viewport pixels,
 * mirroring `NormCoord.to_display_xy` in `src/mysky/protocol.py`.
 */
export function normToViewportPoint(
  normX: number,
  normY: number,
  viewportWidth: number,
  viewportHeight: number,
): ViewportPoint | null {
  if (
    !Number.isFinite(normX) ||
    !Number.isFinite(normY) ||
    !Number.isFinite(viewportWidth) ||
    !Number.isFinite(viewportHeight) ||
    viewportWidth <= 0 ||
    viewportHeight <= 0
  ) {
    return null;
  }
  const cx = Math.max(0, Math.min(OVERLAY_COORD_MAX, normX));
  const cy = Math.max(0, Math.min(OVERLAY_COORD_MAX, normY));
  return {
    x: Math.round((cx * Math.max(1, viewportWidth - 1)) / OVERLAY_COORD_MAX),
    y: Math.round((cy * Math.max(1, viewportHeight - 1)) / OVERLAY_COORD_MAX),
  };
}

function asFiniteNumber(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

function normalizeActionKind(raw: unknown): OverlayActionKind | null {
  if (typeof raw !== "string") return null;
  const key = raw.trim().toLowerCase();
  if (key in ACTION_LABELS) {
    return key as OverlayActionKind;
  }
  return null;
}

export function inferScrollDirection(
  deltaX?: number,
  deltaY?: number,
): OverlayScrollDirection | undefined {
  const dx = typeof deltaX === "number" && Number.isFinite(deltaX) ? deltaX : 0;
  const dy = typeof deltaY === "number" && Number.isFinite(deltaY) ? deltaY : 0;
  if (dx === 0 && dy === 0) return undefined;
  if (Math.abs(dy) >= Math.abs(dx)) {
    return dy > 0 ? "down" : "up";
  }
  return dx > 0 ? "right" : "left";
}

export function formatOverlayActionLabel(
  kind: OverlayActionKind,
  opts?: { keys?: string[]; scrollDir?: OverlayScrollDirection },
): string {
  if (kind === "hotkey" && opts?.keys && opts.keys.length > 0) {
    const combo = opts.keys.slice(0, 4).join("+");
    return `快捷键 ${combo}`;
  }
  if (kind === "scroll" && opts?.scrollDir) {
    const dirLabel: Record<OverlayScrollDirection, string> = {
      up: "向上滚动",
      down: "向下滚动",
      left: "向左滚动",
      right: "向右滚动",
    };
    return dirLabel[opts.scrollDir];
  }
  return ACTION_LABELS[kind];
}

/**
 * Translate a live `TraceEvent` from the HUD WebSocket into a clean-room
 * overlay pointer/effect instruction. Returns `null` for non-visual events
 * (e.g. `wait`, `noop`, `run.start`).
 */
export function extractOverlayActionFromTrace(ev: TraceEvent): OverlayEvent | null {
  if (!ev || typeof ev !== "object") return null;

  if (ev.kind === "run.end") {
    return { type: "pointer.hide", delayMs: OVERLAY_POINTER_SETTLE_MS };
  }

  if (ev.kind === "step.error") {
    return {
      type: "pointer.result",
      ok: false,
      blocked: false,
      denied: false,
      step: typeof ev.step === "number" ? ev.step : undefined,
    };
  }

  if (ev.kind === "step.result") {
    const failed = ev.ok === false || Boolean(ev.blocked) || Boolean(ev.denied);
    if (!failed) return null;
    return {
      type: "pointer.result",
      ok: false,
      blocked: Boolean(ev.blocked),
      denied: Boolean(ev.denied),
      step: typeof ev.step === "number" ? ev.step : undefined,
    };
  }

  if (ev.kind !== "step.proposal" || !ev.action || typeof ev.action !== "object") {
    return null;
  }

  const action = ev.action;
  const actionKind = normalizeActionKind(action.action);
  if (!actionKind) return null;

  const x = asFiniteNumber(action.x);
  const y = asFiniteNumber(action.y);
  const endX = asFiniteNumber(action.end_x);
  const endY = asFiniteNumber(action.end_y);
  const deltaX = asFiniteNumber(action.delta_x);
  const deltaY = asFiniteNumber(action.delta_y);
  const keys = Array.isArray(action.keys)
    ? action.keys.filter((k): k is string => typeof k === "string" && k.trim().length > 0)
    : undefined;

  if (POINTER_ACTION_KINDS.has(actionKind)) {
    if (x === undefined || y === undefined) return null;
    const scrollDir = actionKind === "scroll" ? inferScrollDirection(deltaX, deltaY) : undefined;
    return {
      type: "pointer.action",
      action: actionKind,
      label: formatOverlayActionLabel(actionKind, { scrollDir }),
      x,
      y,
      endX: actionKind === "drag" ? endX : undefined,
      endY: actionKind === "drag" ? endY : undefined,
      scrollDir,
      step: typeof ev.step === "number" ? ev.step : undefined,
    };
  }

  // Non-coordinate actions (`type_text`, `hotkey`) update the floating badge at the
  // last pointer anchor (if visible) without moving it across the screen.
  return {
    type: "pointer.action",
    action: actionKind,
    label: formatOverlayActionLabel(actionKind, { keys }),
    step: typeof ev.step === "number" ? ev.step : undefined,
  };
}
