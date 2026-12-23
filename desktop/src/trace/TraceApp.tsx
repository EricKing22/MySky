import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useStickToBottom } from "use-stick-to-bottom";
import {
  MySkyHudClient,
  buildUiAuthHeaders,
  resolveBrowserDaemonConfig,
} from "../shared/client";
import { humanizeNoticeText } from "../shared/copy";
import type { HudStatus, TraceEvent } from "../shared/types";
import { formatRunsAsAtomicLog, formatStepAtomicOutput } from "./traceHelpers";

interface StepView {
  key: string;
  firstEventId: number;
  step: number;
  actionId: string;
  model: string;
  modelLatencyMs?: number | null;
  action?: Record<string, unknown>;
  atomicAction?: string;
  windowApp?: string;
  windowTitle?: string;
  status: "pending" | "ok" | "blocked" | "denied" | "error";
  detail?: string;
  execLatencyMs?: number | null;
  raw?: unknown;
  speculative?: boolean;
  tsMs: number;
}

interface RunView {
  runId: number;
  firstEventId: number;
  goal: string;
  startedAt: number;
  endedAt?: number;
  elapsedMs?: number | null;
  state: "running" | "done" | "failed" | "cancelled";
  endReason?: string;
  stepsCount?: number;
  steps: StepView[];
}

function formatClock(tsMs: number): string {
  try {
    const d = new Date(tsMs);
    const pad = (n: number) => String(n).padStart(2, "0");
    return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  } catch {
    return "";
  }
}

function buildRunViews(events: TraceEvent[]): RunView[] {
  const byRun = new Map<number, RunView>();
  const order: number[] = [];

  const ensureRun = (ev: TraceEvent): RunView => {
    const rid = typeof ev.run_id === "number" ? ev.run_id : 0;
    let run = byRun.get(rid);
    if (!run) {
      run = {
        runId: rid,
        firstEventId: ev.id,
        goal: ev.goal || "(未记录指令)",
        startedAt: ev.ts_ms,
        state: "running",
        steps: [],
      };
      byRun.set(rid, run);
      order.push(rid);
    }
    return run;
  };

  for (const ev of events) {
    if (ev.kind === "step.partial_hold") continue;
    const run = ensureRun(ev);
    if (ev.kind === "run.start") {
      if (ev.goal) run.goal = ev.goal;
      run.startedAt = ev.ts_ms;
      run.state = "running";
    } else if (ev.kind === "run.goal") {
      if (ev.goal) run.goal = ev.goal;
    } else if (ev.kind === "step.proposal") {
      const stepNum = ev.step ?? run.steps.length + 1;
      const actionId = ev.action_id || `step-${stepNum}`;
      run.steps.push({
        key: `${run.runId}-${actionId}-${ev.id}`,
        firstEventId: ev.id,
        step: stepNum,
        actionId,
        model: ev.model || "",
        modelLatencyMs: ev.model_latency_ms,
        action: ev.action,
        atomicAction: ev.atomic_action,
        windowApp: ev.window_app,
        windowTitle: ev.window_title,
        status: "pending",
        speculative: ev.speculative === true,
        tsMs: ev.ts_ms,
      });
    } else if (ev.kind === "step.result") {
      const stepNum = ev.step ?? run.steps.length;
      const actionId = ev.action_id || `step-${stepNum}`;
      let target: StepView | undefined;
      for (let i = run.steps.length - 1; i >= 0; i -= 1) {
        if (run.steps[i].actionId === actionId && run.steps[i].step === stepNum) {
          target = run.steps[i];
          break;
        }
      }
      if (!target) {
        target = {
          key: `${run.runId}-${actionId}-${ev.id}`,
          firstEventId: ev.id,
          step: stepNum,
          actionId,
          model: ev.model || "",
          action: ev.action,
          atomicAction: ev.atomic_action,
          status: "pending",
          speculative: ev.speculative === true,
          tsMs: ev.ts_ms,
        };
        run.steps.push(target);
      }
      if (ev.speculative === true) target.speculative = true;
      if (ev.action && !target.action) target.action = ev.action;
      if (ev.atomic_action && !target.atomicAction) target.atomicAction = ev.atomic_action;
      target.detail = ev.detail;
      target.execLatencyMs = ev.exec_latency_ms;
      if (ev.ok) {
        target.status = "ok";
      } else if (ev.denied) {
        target.status = "denied";
      } else if (ev.blocked) {
        target.status = "blocked";
      } else {
        target.status = "error";
      }
    } else if (ev.kind === "step.error") {
      const stepNum = ev.step ?? run.steps.length + 1;
      run.steps.push({
        key: `${run.runId}-err-${ev.id}`,
        firstEventId: ev.id,
        step: stepNum,
        actionId: `err-${ev.id}`,
        model: ev.model || "",
        status: "error",
        detail: ev.detail || "模型返回格式错误或网关异常",
        raw: ev.raw,
        tsMs: ev.ts_ms,
      });
    } else if (ev.kind === "run.end") {
      run.endedAt = ev.ts_ms;
      run.elapsedMs = ev.elapsed_ms;
      run.stepsCount = ev.steps;
      run.endReason = ev.reason;
      if (ev.completed) {
        run.state = "done";
      } else if (
        ev.reason === "cancelled" ||
        ev.reason === "discarded" ||
        ev.reason === "streaming_utterance_discarded"
      ) {
        run.state = "cancelled";
      } else {
        run.state = "failed";
      }
    }
  }

  return order
    .map((rid) => byRun.get(rid)!)
    .filter(
      (run) =>
        Boolean(run) &&
        !(
          run.state === "cancelled" &&
          run.endReason === "streaming_utterance_discarded" &&
          run.steps.length === 0
        ),
    );
}

function actionKindClass(kind: string): string {
  if (kind === "done" || kind === "ask") return "terminal";
  if (kind === "noop" || kind === "wait") return "noop";
  if (kind === "error") return "error";
  return "";
}

function mergeTraceEvents(prev: TraceEvent[], incoming: TraceEvent[]): TraceEvent[] {
  if (incoming.length === 0) return prev;
  const byId = new Map<number, TraceEvent>();
  for (const ev of prev) byId.set(ev.id, ev);
  for (const ev of incoming) byId.set(ev.id, ev);
  const merged = Array.from(byId.values()).sort((a, b) => a.id - b.id);
  return merged.length > 250 ? merged.slice(merged.length - 250) : merged;
}

export function TraceApp() {
  const [events, setEvents] = useState<TraceEvent[]>([]);
  const [connected, setConnected] = useState(false);
  const [status, setStatus] = useState<HudStatus | null>(null);
  const [pinned, setPinned] = useState(true);
  const [passthrough, setPassthrough] = useState(false);
  const [copied, setCopied] = useState(false);
  const httpRef = useRef("");
  const tokenRef = useRef("");
  const initialMaxEventIdRef = useRef<number | null>(null);
  const copiedTimerRef = useRef<number | null>(null);
  const { scrollRef, contentRef, isAtBottom, scrollToBottom } = useStickToBottom({
    initial: "instant",
    resize: "smooth",
  });

  useEffect(() => {
    let disposed = false;
    let client: MySkyHudClient | null = null;
    let syncedOnce = false;
    let syncGen = 0;
    let bufferedDuringSync: TraceEvent[] | null = null;

    async function syncTracesSnapshot(httpBase: string, uiToken: string) {
      const gen = ++syncGen;
      bufferedDuringSync = [];
      try {
        const res = await fetch(`${httpBase}/api/traces`, {
          headers: buildUiAuthHeaders(uiToken),
        });
        if (disposed || gen !== syncGen) return;
        if (res.ok) {
          const data = (await res.json()) as { events?: TraceEvent[]; status?: HudStatus };
          if (disposed || gen !== syncGen) return;
          const serverEvents = Array.isArray(data.events)
            ? [...data.events].sort((a, b) => a.id - b.id).slice(-250)
            : [];
          if (!syncedOnce) {
            initialMaxEventIdRef.current = serverEvents.reduce(
              (acc, item) => Math.max(acc, item.id),
              0,
            );
            syncedOnce = true;
          }
          const liveDelta = bufferedDuringSync ?? [];
          bufferedDuringSync = null;
          setEvents(mergeTraceEvents(serverEvents, liveDelta));
          if (data.status) {
            setStatus(data.status);
          }
        } else if (!syncedOnce) {
          initialMaxEventIdRef.current = 0;
          syncedOnce = true;
        }
      } catch {
        // Ignore transient fetch errors; next WS connect will reconcile.
        if (!syncedOnce && !disposed && gen === syncGen) {
          initialMaxEventIdRef.current = 0;
          syncedOnce = true;
        }
      } finally {
        if (gen === syncGen) {
          bufferedDuringSync = null;
        }
      }
    }

    async function init() {
      const cfg = window.myskyDesktop
        ? await window.myskyDesktop.getConfig()
        : resolveBrowserDaemonConfig();
      if (disposed) return;

      const httpBase = cfg.daemonHttp.replace(/\/+$/, "");
      const uiToken = cfg.uiToken || "";
      httpRef.current = httpBase;
      tokenRef.current = uiToken;

      await syncTracesSnapshot(httpBase, uiToken);
      if (disposed) return;

      client = new MySkyHudClient(
        httpBase,
        cfg.daemonWs,
        {
          onConnectionChange: (ok) => {
            if (disposed) return;
            setConnected(ok);
            if (ok) {
              void syncTracesSnapshot(httpBase, uiToken);
            }
          },
          onSnapshot: (st) => {
            if (!disposed) {
              setStatus(st);
            }
          },
          onStatus: (st) => {
            if (!disposed) setStatus(st);
          },
          onSettings: () => undefined,
          onConfirmRequest: () => undefined,
          onConfirmResolved: () => undefined,
          onNotice: () => undefined,
          onTraceEvent: (ev) => {
            if (disposed) return;
            if (bufferedDuringSync !== null) {
              bufferedDuringSync.push(ev);
              if (bufferedDuringSync.length > 250) {
                bufferedDuringSync = bufferedDuringSync.slice(-250);
              }
            }
            setEvents((prev) => mergeTraceEvents(prev, [ev]));
          },
          onTraceCleared: () => {
            if (!disposed) {
              syncGen += 1;
              bufferedDuringSync = null;
              initialMaxEventIdRef.current = 0;
              setEvents([]);
            }
          },
        },
        uiToken,
        { observer: true },
      );
      client.connect();
    }

    void init();
    const offPassthrough = window.myskyDesktop?.onTracePassthrough?.((next) => {
      if (!disposed) setPassthrough(Boolean(next));
    });
    return () => {
      disposed = true;
      syncGen += 1;
      bufferedDuringSync = null;
      offPassthrough?.();
      if (copiedTimerRef.current !== null) {
        window.clearTimeout(copiedTimerRef.current);
        copiedTimerRef.current = null;
      }
      client?.disconnect();
    };
  }, []);

  const runs = useMemo(() => buildRunViews(events), [events]);

  const handleClear = useCallback(async () => {
    const base = httpRef.current;
    if (!base) return;
    try {
      const res = await fetch(`${base}/api/traces`, {
        method: "DELETE",
        headers: buildUiAuthHeaders(tokenRef.current),
      });
      if (!res.ok) return;
      initialMaxEventIdRef.current = 0;
      setEvents([]);
    } catch {
      // Keep visible trace entries when deletion fails.
    }
  }, []);

  const handleCopyAll = useCallback(async () => {
    const payload = formatRunsAsAtomicLog(runs);
    try {
      let ok = false;
      if (window.myskyDesktop?.copyText) {
        ok = await window.myskyDesktop.copyText(payload);
      }
      if (!ok && navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(payload);
        ok = true;
      }
      if (ok) {
        if (copiedTimerRef.current !== null) {
          window.clearTimeout(copiedTimerRef.current);
        }
        setCopied(true);
        copiedTimerRef.current = window.setTimeout(() => {
          setCopied(false);
          copiedTimerRef.current = null;
        }, 1600);
      }
    } catch {
      // ignore
    }
  }, [runs]);

  const handleTogglePin = useCallback(async () => {
    const next = !pinned;
    if (window.myskyDesktop?.setTracePinned) {
      try {
        const applied = await window.myskyDesktop.setTracePinned(next);
        setPinned(Boolean(applied));
        return;
      } catch {
        // ignore
      }
    }
    setPinned(next);
  }, [pinned]);

  const isRunning = Boolean(status?.active);
  const showJump = !isAtBottom && runs.length > 0;
  const freshThreshold = initialMaxEventIdRef.current;

  return (
    <div className={`trace-shell ${passthrough ? "passthrough" : ""}`}>
      <header className="trace-header">
        <span className={`trace-dot ${isRunning ? "running" : connected ? "ok" : ""}`} />
        <span className="trace-title">模型返回日志</span>
        {passthrough && <span className="trace-passthrough-badge">穿透防误点</span>}
        <div className="trace-actions">
          <button
            type="button"
            className={`trace-btn ${pinned ? "active" : ""}`}
            onClick={() => void handleTogglePin()}
            title="置顶在屏幕浮层（不遮挡前景窗口检测）"
          >
            {pinned ? "已置顶" : "置顶"}
          </button>
          <button
            type="button"
            className={`trace-btn ${copied ? "copied" : ""}`}
            onClick={() => void handleCopyAll()}
            disabled={events.length === 0}
          >
            {copied ? "✓ 已复制" : "复制日志"}
          </button>
          <button
            type="button"
            className="trace-btn"
            onClick={() => void handleClear()}
            disabled={events.length === 0}
          >
            清空
          </button>
          {window.myskyDesktop && (
            <>
              <button
                type="button"
                className="trace-btn win"
                onClick={() => window.myskyDesktop?.minimizeTrace()}
                title="最小化"
              >
                −
              </button>
              <button
                type="button"
                className="trace-btn win"
                onClick={() => window.myskyDesktop?.closeTrace()}
                title="关闭"
              >
                ×
              </button>
            </>
          )}
        </div>
      </header>

      <div className="trace-body-wrap">
        <main ref={scrollRef} className="trace-body">
          <div ref={contentRef} className="trace-content">
            {runs.length === 0 ? (
              <div className="trace-empty">
                <strong>等待任务执行</strong>
                <div>在右下角胶囊输入或说出一条指令后，这里会实时展示：</div>
                <div>
                  每一步模型返回的原始原子动作、模型耗时、前景窗口，以及本地实际执行回执或拦截原因。
                </div>
              </div>
            ) : (
              runs.map((run) => {
                const stateBadge =
                  run.state === "running"
                    ? { cls: "running", label: "执行中" }
                    : run.state === "done"
                      ? { cls: "ok", label: "已完成" }
                      : run.state === "cancelled"
                        ? { cls: "neutral", label: "已停止" }
                        : { cls: "err", label: "未完成 / 失败" };

                const isFreshRun = freshThreshold !== null && run.firstEventId > freshThreshold;
                return (
                  <section
                    key={run.runId}
                    className={`run-card${isFreshRun ? " is-fresh" : ""}${run.state === "running" ? " is-running" : ""}`}
                  >
                    <div className="run-head">
                      <div className="run-goal-wrap">
                        <div className="run-goal">{run.goal}</div>
                        <div className="run-meta">
                          <span>#{run.runId}</span>
                          <span>{formatClock(run.startedAt)}</span>
                          <span>{run.steps.length} 步</span>
                          {typeof run.elapsedMs === "number" && (
                            <span>{(run.elapsedMs / 1000).toFixed(2)} s</span>
                          )}
                        </div>
                      </div>
                      <span className={`pill ${stateBadge.cls}`}>{stateBadge.label}</span>
                    </div>

                    <div className="step-list">
                      {run.steps.length === 0 ? (
                        <div className="step-row">
                          <div className="step-receipt">
                            {run.state === "running"
                              ? "正在截屏并等待远端模型返回…"
                              : "未收到任何模型动作（可能在发送前即被拦截或连接失败）"}
                          </div>
                        </div>
                      ) : (
                        run.steps.map((st) => {
                          const atomicOutput = formatStepAtomicOutput(st);
                          const kindStr =
                            typeof st.action?.action === "string"
                              ? st.action.action
                              : st.status === "error"
                                ? "error"
                                : "unknown";
                          const stBadge =
                            st.status === "ok"
                              ? { cls: "ok", label: "已执行" }
                              : st.status === "blocked"
                                ? { cls: "warn", label: "已拦截" }
                                : st.status === "denied"
                                  ? { cls: "warn", label: "已拒绝" }
                                  : st.status === "error"
                                    ? { cls: "err", label: "错误" }
                                    : { cls: "running", label: "执行中" };
                          const isFreshStep =
                            freshThreshold !== null && st.firstEventId > freshThreshold;
                          return (
                            <div
                              key={st.key}
                              className={`step-row${isFreshStep ? " is-fresh" : ""}`}
                            >
                              <div className="step-top">
                                <span className="step-num">Step {st.step}</span>
                                <span className={`step-kind ${actionKindClass(kindStr)}`}>
                                  {kindStr}
                                </span>
                                {st.speculative && (
                                  <span className="pill speculative">边说边动</span>
                                )}
                                <span className={`pill ${stBadge.cls}`}>{stBadge.label}</span>
                                {st.model && <span className="step-model">{st.model}</span>}
                                {typeof st.modelLatencyMs === "number" && (
                                  <span className="step-model">{st.modelLatencyMs} ms</span>
                                )}
                              </div>
                              {(st.windowApp || st.windowTitle) && (
                                <div className="step-win">
                                  截屏前景：{st.windowApp || ""}
                                  {st.windowTitle && st.windowTitle !== st.windowApp
                                    ? ` · ${st.windowTitle}`
                                    : ""}
                                </div>
                              )}
                              {atomicOutput && <pre className="step-json">{atomicOutput}</pre>}
                              {st.detail && (
                                <div
                                  className={`step-receipt ${
                                    st.status === "blocked" ||
                                    st.status === "denied" ||
                                    st.status === "error"
                                      ? "err"
                                      : ""
                                  }`}
                                >
                                  <span>
                                    {st.status === "ok" ? "本地回执：" : "原因："}
                                    <code>{st.detail}</code>
                                    {humanizeNoticeText(st.detail, {
                                      ok: st.status === "ok",
                                      kind: st.status === "ok" ? "action" : "error",
                                    }) !== st.detail
                                      ? `（${humanizeNoticeText(st.detail, {
                                          ok: st.status === "ok",
                                          kind: st.status === "ok" ? "action" : "error",
                                        })}）`
                                      : ""}
                                  </span>
                                  {typeof st.execLatencyMs === "number" && st.execLatencyMs > 0 && (
                                    <span>· {st.execLatencyMs} ms</span>
                                  )}
                                </div>
                              )}
                            </div>
                          );
                        })
                      )}
                    </div>

                    {run.endReason && (
                      <div className={`run-foot ${run.state === "failed" ? "err" : ""}`}>
                        <span>
                          结束说明：
                          {humanizeNoticeText(run.endReason, {
                            ok: run.state === "done",
                            kind: run.state === "done" ? "done" : "error",
                          }) || run.endReason}
                          {humanizeNoticeText(run.endReason, {
                            ok: run.state === "done",
                            kind: run.state === "done" ? "done" : "error",
                          }) !== run.endReason
                            ? ` (${run.endReason})`
                            : ""}
                        </span>
                        {run.endedAt && <span>{formatClock(run.endedAt)}</span>}
                      </div>
                    )}
                  </section>
                );
              })
            )}
          </div>
        </main>
        {runs.length > 0 && (
          <button
            type="button"
            className={`trace-jump-btn ${showJump ? "is-visible" : ""}`}
            aria-hidden={!showJump}
            tabIndex={showJump ? 0 : -1}
            disabled={!showJump}
            onClick={() => void scrollToBottom("smooth")}
            title="回到底部并恢复自动下滑"
          >
            ↓ 回到最新
          </button>
        )}
      </div>
    </div>
  );
}
