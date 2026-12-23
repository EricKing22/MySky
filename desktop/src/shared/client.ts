import type {
  AudioTranscriptEvent,
  ConfirmRequest,
  HudStatus,
  NoticeItem,
  TraceEvent,
  UiSettings,
} from "./types";

export const UI_TOKEN_HEADER = "X-MySky-UI-Token";
export const WS_SUBPROTOCOL = "mysky.ui.v1";
export const WS_TICKET_PREFIX = "mysky-ticket.";
export const DEFAULT_AUDIO_PARTIAL_INTERVAL_MS = 450;
export const LOCAL_AUDIO_PARTIAL_INTERVAL_MS = 250;

/**
 * Resolve same-origin daemon endpoints and UI token cleanly for both Electron and browser tabs.
 * In standalone browser mode, extracts `#token=<value>` once and clears the URL fragment.
 */
export function resolveBrowserDaemonConfig(): {
  daemonHttp: string;
  daemonWs: string;
  uiToken: string;
} {
  let daemonHttp = "";
  let uiToken = "";

  if (typeof window !== "undefined" && window.location) {
    const { protocol, origin, hash, pathname, search } = window.location;
    if ((protocol === "http:" || protocol === "https:") && origin && origin !== "null") {
      daemonHttp = origin;
    }
    if (typeof hash === "string" && hash.includes("token=")) {
      const params = new URLSearchParams(hash.replace(/^#/, ""));
      const fromHash = (params.get("token") || "").trim();
      if (fromHash) {
        uiToken = fromHash;
        try {
          window.sessionStorage?.setItem("mysky_ui_token", fromHash);
          window.history?.replaceState?.(null, "", `${pathname || ""}${search || ""}`);
        } catch {
          // Ignore storage/history restrictions in test sandboxes
        }
      }
    }
    if (!uiToken) {
      try {
        uiToken = (window.sessionStorage?.getItem("mysky_ui_token") || "").trim();
      } catch {
        uiToken = "";
      }
    }
  }

  const wsBase = daemonHttp.replace(/^http/, "ws").replace(/\/+$/, "");
  const daemonWs = wsBase ? `${wsBase}/ws/hud` : "/ws/hud";
  return { daemonHttp, daemonWs, uiToken };
}

export function buildUiAuthHeaders(
  uiToken: string,
  extra?: Record<string, string>,
): Record<string, string> {
  const headers: Record<string, string> = { ...(extra || {}) };
  if (uiToken) {
    headers[UI_TOKEN_HEADER] = uiToken;
  }
  return headers;
}

/**
 * Build WebSocket `Sec-WebSocket-Protocol` values carrying a single-use, scope-bound ticket.
 * Never places UI tokens or tickets into URL query strings.
 */
export function buildWsProtocols(ticket?: string): string[] {
  const clean = (ticket || "").trim();
  return clean ? [WS_SUBPROTOCOL, `${WS_TICKET_PREFIX}${clean}`] : [WS_SUBPROTOCOL];
}

export async function requestWsTicket(
  httpBase: string,
  uiToken: string,
  scope: "hud" | "audio",
): Promise<string> {
  const base = httpBase.replace(/\/+$/, "");
  const res = await fetch(`${base}/api/ws-ticket`, {
    method: "POST",
    headers: buildUiAuthHeaders(uiToken, { "Content-Type": "application/json" }),
    body: JSON.stringify({ scope }),
  });
  if (!res.ok) {
    throw new Error(`ws_ticket_${res.status}`);
  }
  const data = (await res.json()) as { ticket?: unknown };
  const ticket = typeof data.ticket === "string" ? data.ticket.trim() : "";
  if (!ticket) {
    throw new Error("ws_ticket_empty");
  }
  return ticket;
}

export interface HudClientCallbacks {
  onConnectionChange: (connected: boolean) => void;
  onSnapshot: (status: HudStatus, settings: UiSettings) => void;
  onStatus: (status: HudStatus) => void;
  onSettings: (settings: UiSettings) => void;
  onConfirmRequest: (req: ConfirmRequest | null, status?: HudStatus) => void;
  onConfirmResolved: (requestId: string, approved: boolean, status?: HudStatus) => void;
  onNotice: (item: NoticeItem) => void;
  onTraceEvent?: (event: TraceEvent) => void;
  onTraceCleared?: () => void;
}

export interface AudioFinalPayload {
  text: string;
  isStop: boolean;
  suppressed?: boolean;
  bytes?: number;
  voicedMs?: number;
  chunkTruncated?: boolean;
  chunkReason?: string;
  chunkIndex?: number;
  utteranceId?: string;
  audioIncomplete?: boolean;
  nativeAudio?: boolean;
  appliedSteer?: boolean;
  originRunId?: number;
  staleAfterStop?: boolean;
  error?: string;
}

export interface AudioCloseInfo {
  timedOut?: boolean;
  hadUnfinalizedSpeech?: boolean;
}

export type AudioErrorSource = "audio.error" | "transcript.error";

export interface AudioStreamCallbacks {
  onReady: () => void;
  onSpeechStart: (isBargeIn: boolean, utteranceId?: string) => void;
  onPartial: (
    text: string,
    utteranceId?: string,
    audioIncomplete?: boolean,
    voicedMs?: number,
  ) => void;
  onFinal: (payload: AudioFinalPayload) => void;
  onHandover?: (utteranceIds: string[]) => void;
  onFlushed?: (info: { hadUnfinalizedSpeech: boolean }) => void;
  onBackpressureDrop?: () => void;
  onBackpressureRecovered?: () => void;
  onUnavailable: (detail: string, source?: AudioErrorSource) => void;
  onClose: (info?: AudioCloseInfo) => void;
}

function pcm16HasSpeechEnergy(buf: ArrayBuffer): boolean {
  if (buf.byteLength < 2) return false;
  const view = new Int16Array(buf, 0, Math.floor(buf.byteLength / 2));
  if (view.length === 0) return false;
  let sumSq = 0;
  for (let i = 0; i < view.length; i += 1) {
    const sample = view[i] / 32768;
    sumSq += sample * sample;
  }
  return Math.sqrt(sumSq / view.length) >= 0.008;
}

let audioStreamInstanceSeq = 0;

export class AudioStreamHandle {
  private ws: WebSocket | null = null;
  private disposed = false;
  private backpressureActive = false;
  private droppedSpeechUnderBackpressure = false;
  private supportsFlushAck = false;
  private audioSessionId: string;
  private readonly openUtteranceIds = new Set<string>();
  private drainTimer: number | null = null;
  private drainPromise: Promise<void> | null = null;
  private drainResolve: (() => void) | null = null;
  private readonly httpBase: string;
  private readonly wsUrl: string;
  private readonly cb: AudioStreamCallbacks;
  private readonly uiToken: string;

  constructor(httpBase: string, wsUrl: string, cb: AudioStreamCallbacks, uiToken = "") {
    this.httpBase = httpBase;
    this.wsUrl = wsUrl;
    this.cb = cb;
    this.uiToken = uiToken;
    audioStreamInstanceSeq += 1;
    this.audioSessionId = `hud-as-${Date.now().toString(36)}-${audioStreamInstanceSeq}`;
    this.open();
  }

  getSessionId(): string {
    return this.audioSessionId;
  }

  private open(): void {
    this.disposed = false;
    if (this.uiToken && this.httpBase && typeof fetch === "function") {
      void requestWsTicket(this.httpBase, this.uiToken, "audio")
        .then((ticket) => {
          if (this.disposed) return;
          this.attachSocket(new WebSocket(this.wsUrl, buildWsProtocols(ticket)));
        })
        .catch(() => {
          if (this.disposed) return;
          this.cb.onUnavailable("语音通道鉴权失败");
          this.cb.onClose();
        });
      return;
    }
    this.attachSocket(new WebSocket(this.wsUrl, buildWsProtocols()));
  }

  private attachSocket(ws: WebSocket): void {
    ws.binaryType = "arraybuffer";
    this.backpressureActive = false;
    this.droppedSpeechUnderBackpressure = false;
    this.supportsFlushAck = false;
    this.openUtteranceIds.clear();
    this.ws = ws;

    ws.onmessage = (ev) => {
      if (this.disposed || typeof ev.data !== "string") return;
      let msg: Record<string, unknown>;
      try {
        msg = JSON.parse(ev.data) as Record<string, unknown>;
      } catch {
        return;
      }
      const mtype = String(msg.type || "");
      const rawUttId = msg.utterance_id;
      const baseUtteranceId =
        typeof rawUttId === "number" || typeof rawUttId === "string"
          ? String(rawUttId).trim() || undefined
          : undefined;
      const utteranceId =
        baseUtteranceId &&
        msg.native_audio === true &&
        !baseUtteranceId.startsWith("native-") &&
        !baseUtteranceId.startsWith("native:")
          ? `native:${baseUtteranceId}`
          : baseUtteranceId;
      if (mtype === "audio.ready") {
        this.supportsFlushAck = msg.flush_ack === true || msg.asr_mode === "local";
        if (typeof msg.audio_session_id === "string" && msg.audio_session_id.trim()) {
          this.audioSessionId = msg.audio_session_id.trim().slice(0, 64);
        }
        this.cb.onReady();
      } else if (mtype === "audio.flushed") {
        if (this.drainTimer !== null) {
          const hadUnfinalizedSpeech = this.openUtteranceIds.size > 0;
          this.closeImmediate({ deferResolveDrain: true });
          try {
            this.cb.onFlushed?.({ hadUnfinalizedSpeech });
          } finally {
            this.resolveDrainWaiters();
          }
        }
      } else if (mtype === "audio.handover") {
        const rawIds = Array.isArray(msg.utterance_ids) ? msg.utterance_ids : [];
        const handedOff: string[] = [];
        for (const item of rawIds) {
          if (typeof item === "string" || typeof item === "number") {
            const id = String(item).trim();
            if (!id) continue;
            handedOff.push(id);
            this.openUtteranceIds.delete(id);
            this.openUtteranceIds.delete(`native:${id}`);
          }
        }
        if (handedOff.length > 0) {
          this.cb.onHandover?.(handedOff);
        }
      } else if (mtype === "speech_start") {
        if (utteranceId) this.openUtteranceIds.add(utteranceId);
        this.cb.onSpeechStart(false, utteranceId);
      } else if (mtype === "barge_in") {
        if (utteranceId) this.openUtteranceIds.add(utteranceId);
        this.cb.onSpeechStart(true, utteranceId);
      } else if (mtype === "transcript.partial") {
        if (utteranceId) this.openUtteranceIds.add(utteranceId);
        const text = String(msg.text || "").trim();
        const voicedMs =
          typeof msg.voiced_ms === "number" && Number.isFinite(msg.voiced_ms) && msg.voiced_ms >= 0
            ? msg.voiced_ms
            : undefined;
        if (text) this.cb.onPartial(text, utteranceId, Boolean(msg.audio_incomplete), voicedMs);
      } else if (mtype === "transcript.final") {
        const finalMsg = msg as Partial<AudioTranscriptEvent>;
        const chunkTruncated = Boolean(finalMsg.chunk_truncated);
        if (!chunkTruncated && utteranceId) {
          this.openUtteranceIds.delete(utteranceId);
        }
        const shouldCloseAfterFinal =
          this.drainTimer !== null &&
          !chunkTruncated &&
          !this.supportsFlushAck &&
          this.openUtteranceIds.size === 0;
        try {
          this.cb.onFinal({
            text: String(finalMsg.text || "").trim(),
            isStop: Boolean(finalMsg.is_stop),
            suppressed:
              typeof finalMsg.suppressed === "boolean" ? finalMsg.suppressed : undefined,
            bytes: typeof finalMsg.bytes === "number" ? finalMsg.bytes : undefined,
            voicedMs:
              typeof finalMsg.voiced_ms === "number" &&
              Number.isFinite(finalMsg.voiced_ms) &&
              finalMsg.voiced_ms >= 0
                ? finalMsg.voiced_ms
                : undefined,
            chunkTruncated,
            chunkReason: typeof finalMsg.reason === "string" ? finalMsg.reason : undefined,
            chunkIndex:
              typeof finalMsg.chunk_index === "number" ? finalMsg.chunk_index : undefined,
            utteranceId,
            audioIncomplete: Boolean(finalMsg.audio_incomplete),
            nativeAudio:
              typeof finalMsg.native_audio === "boolean" ? finalMsg.native_audio : undefined,
            appliedSteer:
              typeof finalMsg.applied_steer === "boolean" ? finalMsg.applied_steer : undefined,
            originRunId:
              typeof finalMsg.origin_run_id === "number" && Number.isInteger(finalMsg.origin_run_id)
                ? finalMsg.origin_run_id
                : undefined,
            staleAfterStop: Boolean(finalMsg.stale_after_stop),
            error:
              typeof finalMsg.error === "string" && finalMsg.error.trim()
                ? finalMsg.error.trim()
                : undefined,
          });
        } finally {
          if (shouldCloseAfterFinal && this.drainTimer !== null) {
            this.closeImmediate();
          }
        }
      } else if (mtype === "audio.error" || mtype === "transcript.error") {
        if (mtype === "transcript.error" && utteranceId) {
          this.openUtteranceIds.delete(utteranceId);
        }
        try {
          this.cb.onUnavailable(
            String(msg.detail || "语音识别通道异常"),
            mtype === "transcript.error" ? "transcript.error" : "audio.error",
          );
        } finally {
          if (this.drainTimer !== null) {
            this.closeImmediate();
          }
        }
      }
    };

    ws.onclose = () => {
      const hadUnfinalizedSpeech = this.openUtteranceIds.size > 0;
      this.clearDrainTimer();
      this.backpressureActive = false;
      this.droppedSpeechUnderBackpressure = false;
      this.openUtteranceIds.clear();
      this.ws = null;
      try {
        if (!this.disposed) this.cb.onClose({ timedOut: false, hadUnfinalizedSpeech });
      } finally {
        this.resolveDrainWaiters();
      }
    };
  }

  private resolveDrainWaiters(): void {
    const resolve = this.drainResolve;
    this.drainResolve = null;
    this.drainPromise = null;
    if (resolve) resolve();
  }

  private clearDrainTimer(): void {
    if (this.drainTimer !== null) {
      window.clearTimeout(this.drainTimer);
      this.drainTimer = null;
    }
  }

  setActive(
    active: boolean,
    ttsActive?: boolean,
    partialIntervalMs: number = DEFAULT_AUDIO_PARTIAL_INTERVAL_MS,
  ): void {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    const payload: Record<string, unknown> = { type: "state", active: Boolean(active) };
    if (ttsActive !== undefined) {
      payload.tts_active = Boolean(ttsActive);
    }
    if (Number.isFinite(partialIntervalMs) && partialIntervalMs >= 0) {
      payload.partial_interval_ms = Math.round(partialIntervalMs);
    }
    this.ws.send(JSON.stringify(payload));
  }

  sendPcm(buf: ArrayBuffer): boolean {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return false;
    if (this.ws.bufferedAmount > 256 * 1024) {
      if (pcm16HasSpeechEnergy(buf)) {
        this.droppedSpeechUnderBackpressure = true;
      }
      if (!this.backpressureActive) {
        this.backpressureActive = true;
        this.cb.onBackpressureDrop?.();
      }
      return true;
    }
    try {
      if (this.backpressureActive) {
        const speechDropped = this.droppedSpeechUnderBackpressure;
        this.backpressureActive = false;
        this.droppedSpeechUnderBackpressure = false;
        const resetMsg: Record<string, unknown> = speechDropped
          ? { type: "reset", speech_dropped: true }
          : { type: "reset" };
        this.openUtteranceIds.clear();
        this.ws.send(JSON.stringify(resetMsg));
        this.cb.onBackpressureRecovered?.();
      }
      this.ws.send(buf);
      return true;
    } catch {
      return false;
    }
  }

  hasPendingDrain(): boolean {
    return (
      this.drainTimer !== null &&
      !this.disposed &&
      (this.supportsFlushAck || this.openUtteranceIds.size > 0)
    );
  }

  hasUnfinalizedSpeech(): boolean {
    return this.openUtteranceIds.size > 0;
  }

  whenDrained(): Promise<void> {
    return this.drainPromise ?? Promise.resolve();
  }

  flush(opts?: { ack?: boolean }): void {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    const payload = opts?.ack ? { type: "flush", ack: true } : { type: "flush" };
    this.ws.send(JSON.stringify(payload));
  }

  /**
   * Close cleanly: when `graceful` is true, flush buffered audio and allow a brief
   * drain window for all trailing `transcript.final` events (and `audio.flushed` when supported)
   * before closing; otherwise abort immediately.
   * Returns `true` when the socket entered the graceful drain window, `false` if closed immediately.
   */
  close(opts?: { graceful?: boolean; drainTimeoutMs?: number }): boolean {
    const graceful = Boolean(opts?.graceful);
    if (graceful && this.ws && this.ws.readyState === WebSocket.OPEN && !this.disposed) {
      this.flush({ ack: true });
      this.clearDrainTimer();
      if (!this.drainPromise) {
        this.drainPromise = new Promise<void>((resolve) => {
          this.drainResolve = resolve;
        });
      }
      const timeoutMs = opts?.drainTimeoutMs ?? 1200;
      this.drainTimer = window.setTimeout(() => {
        if (this.disposed) return;
        const hadUnfinalizedSpeech = this.openUtteranceIds.size > 0;
        this.closeImmediate({ deferResolveDrain: true });
        try {
          this.cb.onClose({ timedOut: true, hadUnfinalizedSpeech });
        } finally {
          this.resolveDrainWaiters();
        }
      }, timeoutMs);
      return true;
    }
    this.closeImmediate();
    return false;
  }

  closeImmediate(opts?: { deferResolveDrain?: boolean }): void {
    this.disposed = true;
    this.clearDrainTimer();
    this.openUtteranceIds.clear();
    if (this.ws) {
      try {
        this.ws.close();
      } catch {
        // ignore
      }
      this.ws = null;
    }
    if (!opts?.deferResolveDrain) {
      this.resolveDrainWaiters();
    }
  }
}

export interface HudClientOptions {
  observer?: boolean;
}

export class MySkyHudClient {
  private ws: WebSocket | null = null;
  private reconnectTimer: number | null = null;
  private heartbeatTimer: number | null = null;
  private closed = false;
  private connectSeq = 0;
  private noticeSeq = 0;
  private readonly httpBase: string;
  private readonly wsUrl: string;
  private readonly cb: HudClientCallbacks;
  private readonly uiToken: string;

  constructor(
    httpBase: string,
    wsUrl: string,
    cb: HudClientCallbacks,
    uiToken = "",
    options: HudClientOptions = {},
  ) {
    this.httpBase = httpBase;
    this.wsUrl = options.observer
      ? `${wsUrl}${wsUrl.includes("?") ? "&" : "?"}role=observer`
      : wsUrl;
    this.cb = cb;
    this.uiToken = uiToken;
  }

  connect(): void {
    this.closed = false;
    this.openSocket();
  }

  disconnect(): void {
    this.closed = true;
    this.connectSeq += 1;
    this.clearTimers();
    if (this.ws) {
      try {
        this.ws.close();
      } catch {
        // ignore
      }
      this.ws = null;
    }
  }

  private clearTimers(): void {
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.heartbeatTimer !== null) {
      window.clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
  }

  private scheduleReconnect(): void {
    if (this.closed) return;
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
    }
    this.reconnectTimer = window.setTimeout(() => this.openSocket(), 1500);
  }

  private openSocket(): void {
    if (this.closed) return;
    const seq = ++this.connectSeq;
    if (this.uiToken && this.httpBase && typeof fetch === "function") {
      void requestWsTicket(this.httpBase, this.uiToken, "hud")
        .then((ticket) => {
          if (this.closed || seq !== this.connectSeq) return;
          this.attachSocket(new WebSocket(this.wsUrl, buildWsProtocols(ticket)), seq);
        })
        .catch(() => {
          if (this.closed || seq !== this.connectSeq) return;
          this.cb.onConnectionChange(false);
          this.scheduleReconnect();
        });
      return;
    }
    this.attachSocket(new WebSocket(this.wsUrl, buildWsProtocols()), seq);
  }

  private attachSocket(ws: WebSocket, seq: number): void {
    this.ws = ws;

    ws.onopen = () => {
      if (this.closed || seq !== this.connectSeq) return;
      this.cb.onConnectionChange(true);
      this.clearTimers();
      if (typeof window.setInterval === "function") {
        this.heartbeatTimer = window.setInterval(() => {
          if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.ws.send(JSON.stringify({ type: "ping" }));
          }
        }, 15000);
      }
    };

    ws.onmessage = (ev) => {
      if (typeof ev.data !== "string") return;
      let msg: Record<string, unknown>;
      try {
        msg = JSON.parse(ev.data) as Record<string, unknown>;
      } catch {
        return;
      }
      const mtype = String(msg.type || "");
      if (mtype === "snapshot") {
        const st = msg.status as HudStatus | undefined;
        const cfg = msg.settings as UiSettings | undefined;
        if (st && cfg) {
          this.cb.onSnapshot(st, cfg);
          if (st.confirmation) {
            this.cb.onConfirmRequest(st.confirmation);
          }
        }
      } else if (mtype === "status") {
        if (msg.status && typeof msg.status === "object") {
          this.cb.onStatus(msg.status as HudStatus);
        }
      } else if (mtype === "settings.updated") {
        if (msg.settings && typeof msg.settings === "object") {
          this.cb.onSettings(msg.settings as UiSettings);
        }
      } else if (mtype === "confirm.request") {
        const st =
          msg.status && typeof msg.status === "object" ? (msg.status as HudStatus) : undefined;
        const requestId = String(msg.request_id || "").trim();
        if (requestId) {
          this.cb.onConfirmRequest(
            {
              request_id: requestId,
              describe: String(msg.describe || ""),
              reason: String(msg.reason || ""),
            },
            st,
          );
        } else if (st) {
          this.cb.onStatus(st);
        }
      } else if (mtype === "confirm.resolved") {
        const st =
          msg.status && typeof msg.status === "object" ? (msg.status as HudStatus) : undefined;
        this.cb.onConfirmResolved(String(msg.request_id || ""), Boolean(msg.approved), st);
      } else if (mtype === "notice") {
        const rawKind = String(msg.kind || "action");
        const kind: NoticeItem["kind"] =
          rawKind === "ask" || rawKind === "done" || rawKind === "error" ? rawKind : "action";
        this.cb.onNotice({
          id: `n-${++this.noticeSeq}`,
          kind,
          text: String(msg.text || ""),
          ok: msg.ok === undefined ? undefined : Boolean(msg.ok),
          step: typeof msg.step === "number" ? msg.step : undefined,
          ...(msg.speculative === true ? { speculative: true } : {}),
        });
      } else if (mtype === "trace.event") {
        if (msg.event && typeof msg.event === "object") {
          this.cb.onTraceEvent?.(msg.event as TraceEvent);
        }
      } else if (mtype === "trace.cleared") {
        this.cb.onTraceCleared?.();
      }
    };

    ws.onclose = () => {
      if (seq !== this.connectSeq) return;
      this.cb.onConnectionChange(false);
      this.clearTimers();
      this.ws = null;
      this.scheduleReconnect();
    };

    ws.onerror = () => {
      // handled in onclose
    };
  }

  private sendJson(payload: Record<string, unknown>): boolean {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return false;
    try {
      this.ws.send(JSON.stringify(payload));
      return true;
    } catch {
      return false;
    }
  }

  isConnected(): boolean {
    return Boolean(this.ws && this.ws.readyState === WebSocket.OPEN);
  }

  startGoal(goal: string, clientReqId?: string): boolean {
    const clean = goal.trim();
    if (!clean) return false;
    const payload: Record<string, unknown> = { type: "task.start", goal: clean };
    if (clientReqId) payload.client_req_id = clientReqId;
    return this.sendJson(payload);
  }

  steerGoal(text: string): boolean {
    const clean = text.trim();
    if (!clean) return false;
    return this.sendJson({ type: "task.steer", text: clean });
  }

  partialSteer(
    text: string,
    utteranceId?: string,
    stopEpoch?: number,
    audioSessionId?: string,
  ): boolean {
    const clean = text.trim();
    if (!clean) return false;
    const uid = (utteranceId || "").trim();
    const payload: Record<string, unknown> = { type: "task.partial_steer", text: clean };
    if (uid) payload.utterance_id = uid;
    if (typeof stopEpoch === "number" && Number.isInteger(stopEpoch) && stopEpoch >= 0) {
      payload.stop_epoch = stopEpoch;
    }
    const sid = (audioSessionId || "").trim().slice(0, 64);
    if (sid) payload.audio_session_id = sid;
    return this.sendJson(payload);
  }

  bargeIn(): boolean {
    return this.sendJson({ type: "task.barge_in" });
  }

  holdBargeIn(
    runId: number | null | undefined,
    reason: "speech" | "error" | "draft" = "error",
  ): boolean {
    if (typeof runId !== "number" || !Number.isInteger(runId)) {
      return false;
    }
    return this.sendJson({ type: "task.barge_in_hold", reason, run_id: runId });
  }

  resumeAfterBargeIn(): boolean {
    return this.sendJson({ type: "task.resume" });
  }

  stopGoal(reason = "stopped_by_user", opts?: { cancelReqId?: string }): boolean {
    const payload: Record<string, unknown> = { type: "task.stop", reason };
    if (opts?.cancelReqId) payload.cancel_req_id = opts.cancelReqId;
    const sent = this.sendJson(payload);
    if (!sent && !opts?.cancelReqId && this.httpBase && typeof fetch === "function") {
      void fetch(`${this.httpBase.replace(/\/+$/, "")}/api/stop`, {
        method: "POST",
        headers: buildUiAuthHeaders(this.uiToken),
      }).catch(() => undefined);
    }
    return sent;
  }

  replyConfirm(requestId: string, approved: boolean): boolean {
    const cleanId = (requestId || "").trim();
    if (!cleanId || typeof approved !== "boolean") return false;
    return this.sendJson({ type: "confirm.reply", request_id: cleanId, approved });
  }

  setRecording(enabled: boolean): boolean {
    return this.sendJson({ type: "recording.set", enabled: Boolean(enabled) });
  }

  openAudioStream(callbacks: AudioStreamCallbacks): AudioStreamHandle {
    const wsBase = this.httpBase.replace(/^http/, "ws").replace(/\/+$/, "");
    const audioWs = wsBase ? `${wsBase}/ws/hud-audio` : "/ws/hud-audio";
    return new AudioStreamHandle(this.httpBase, audioWs, callbacks, this.uiToken);
  }
}
