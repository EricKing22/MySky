/**
 * Format model action proposals as native Skydive-17 atomic actions for the Trace Viewer.
 */

export interface TraceStepForFormat {
  step: number;
  model?: string;
  modelLatencyMs?: number | null;
  atomicAction?: string;
  action?: Record<string, unknown>;
  status?: "pending" | "ok" | "blocked" | "denied" | "error";
  detail?: string;
  raw?: unknown;
  speculative?: boolean;
}

export interface TraceRunForFormat {
  runId: number;
  goal: string;
  state: "running" | "done" | "failed" | "cancelled";
  endReason?: string;
  steps: TraceStepForFormat[];
}

function asFiniteNumber(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function formatTextLines(rawText: string): string[] {
  const segments = rawText.replace(/\r\n/g, "\n").replace(/\r/g, "\n").split("\n");
  const lines: string[] = [];
  for (let i = 0; i < segments.length; i += 1) {
    if (segments[i]) lines.push(`text ${segments[i]}`);
    if (i < segments.length - 1) lines.push("press enter");
  }
  return lines.length > 0 ? lines : ["text"];
}

export function formatActionAsAtomicDsl(action?: Record<string, unknown> | null): string | null {
  if (!action || typeof action !== "object") return null;
  const kind = typeof action.action === "string" ? action.action.trim().toLowerCase() : "";
  if (!kind) return null;
  const x = asFiniteNumber(action.x);
  const y = asFiniteNumber(action.y);
  const hasCoord = x !== null && y !== null;
  const moveLine = hasCoord ? `move ${Math.round(x)},${Math.round(y)}` : null;

  if (kind === "click") {
    return moveLine ? `${moveLine}\nclick` : "click";
  }
  if (kind === "double_click") {
    return moveLine ? `${moveLine}\nclick\nclick` : "click\nclick";
  }
  if (kind === "right_click") {
    return moveLine ? `${moveLine}\nclick right` : "click right";
  }
  if (kind === "move" || kind === "annotate") {
    return moveLine || "move";
  }
  if (kind === "drag") {
    const endX = asFiniteNumber(action.end_x);
    const endY = asFiniteNumber(action.end_y);
    const lines: string[] = [];
    if (moveLine) lines.push(moveLine);
    lines.push("drag");
    if (endX !== null && endY !== null) lines.push(`move ${Math.round(endX)},${Math.round(endY)}`);
    lines.push("release");
    return lines.join("\n");
  }
  if (kind === "scroll") {
    const dx = asFiniteNumber(action.delta_x) ?? 0;
    const dy = asFiniteNumber(action.delta_y) ?? 0;
    const scrollLine = dx !== 0 ? `scroll ${Math.round(dy)},${Math.round(dx)}` : `scroll ${Math.round(dy)}`;
    return moveLine ? `${moveLine}\n${scrollLine}` : scrollLine;
  }
  if (kind === "type_text") {
    const lines: string[] = [];
    if (action.replace === true) {
      lines.push("hold cmd", "press a", "release", "press backspace");
    }
    if (typeof action.text === "string" && action.text.length > 0) {
      lines.push(...formatTextLines(action.text));
    } else if (typeof action.text_len === "number" && Number.isFinite(action.text_len)) {
      lines.push(`text <${Math.max(0, Math.round(action.text_len))} chars>`);
    } else {
      lines.push("text");
    }
    return lines.join("\n");
  }
  if (kind === "hotkey") {
    const rawKeys = Array.isArray(action.keys)
      ? action.keys.map((k) => String(k || "").trim().toLowerCase()).filter(Boolean)
      : [];
    if (rawKeys.length === 0) return "press";
    if (rawKeys.length === 1) return `press ${rawKeys[0]}`;
    const lines = rawKeys.slice(0, -1).map((mod) => `hold ${mod}`);
    lines.push(`press ${rawKeys[rawKeys.length - 1]}`, "release");
    return lines.join("\n");
  }
  if (kind === "open_app") {
    const lines = ["hotkey spotlight", "sleep 300"];
    if (typeof action.text === "string" && action.text.length > 0) {
      lines.push(...formatTextLines(action.text));
    } else if (typeof action.text_len === "number" && Number.isFinite(action.text_len)) {
      lines.push(`text <${Math.max(0, Math.round(action.text_len))} chars>`);
    } else {
      lines.push("text");
    }
    lines.push("press enter");
    return lines.join("\n");
  }
  if (kind === "wait") {
    const ms = Math.max(0, Math.round(asFiniteNumber(action.duration_ms) ?? 500));
    return `sleep ${ms}`;
  }
  if (kind === "done") {
    return "stop";
  }
  if (kind === "ask") {
    const cx = x !== null ? Math.round(x) : 500;
    const cy = y !== null ? Math.round(y) : 500;
    const reason = typeof action.reason === "string" ? action.reason.replace(/\s+/g, " ").trim() : "";
    return reason ? `confirm 3000 ${cx},${cy} : ${reason}` : `confirm 3000 ${cx},${cy}`;
  }
  if (kind === "noop") {
    return action.reason === "duplex_silent_gate" ? "silent" : "inspect";
  }
  return kind;
}

export function formatStepAtomicOutput(step: TraceStepForFormat): string | null {
  const direct = typeof step.atomicAction === "string" ? step.atomicAction.trim() : "";
  if (direct) return direct;
  const fromAction = formatActionAsAtomicDsl(step.action);
  if (fromAction) return fromAction;
  if (step.status === "error" && step.raw !== undefined && step.raw !== null) {
    return typeof step.raw === "string" ? step.raw : JSON.stringify(step.raw, null, 2);
  }
  return null;
}

export function formatRunsAsAtomicLog(runs: TraceRunForFormat[]): string {
  const blocks: string[] = [];
  for (const run of runs) {
    const lines: string[] = [`# Run #${run.runId} [${run.state}] ${run.goal}`];
    for (const st of run.steps) {
      const meta: string[] = [`Step ${st.step}`];
      if (st.speculative) meta.push("边说边动");
      if (st.model) meta.push(st.model);
      if (typeof st.modelLatencyMs === "number") meta.push(`${st.modelLatencyMs}ms`);
      if (st.status) meta.push(st.status);
      lines.push(`[${meta.join(" · ")}]`);
      const body = formatStepAtomicOutput(st);
      if (body) lines.push(body);
      if (st.detail) lines.push(`-> ${st.detail}`);
    }
    if (run.endReason) lines.push(`# End: ${run.endReason}`);
    blocks.push(lines.join("\n"));
  }
  return blocks.join("\n\n");
}
