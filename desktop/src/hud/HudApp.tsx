import React, { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { cancelSpeech, MicStreamCapture, speakText } from "../shared/audio";
import {
  MySkyHudClient,
  resolveBrowserDaemonConfig,
  type AudioFinalPayload,
  type AudioStreamHandle,
} from "../shared/client";
import { humanizeNoticeText, isEmergencyStopUtterance, isIdleVoiceNoise } from "../shared/copy";
import type {
  ConfirmRequest,
  DuplexMode,
  HudStatus,
  NoticeItem,
  UiSettings,
} from "../shared/types";

const MAX_UTTERANCE_CHUNKS = 8;
const MAX_UTTERANCE_CHARS = 1200;
const UTTERANCE_CHUNK_TTL_MS = 20_000;
const MAX_TRACKED_UTTERANCE_IDS = 64;

function rememberBoundedId(set: Set<string>, id: string): void {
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

function joinUtteranceParts(parts: string[]): string {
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

function VoiceGlyph({ size = 14 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" aria-hidden="true">
      <path
        d="M10 2.5a2.5 2.5 0 0 0-2.5 2.5v4.5a2.5 2.5 0 0 0 5 0V5A2.5 2.5 0 0 0 10 2.5Z"
        stroke="currentColor"
        strokeWidth="1.7"
      />
      <path
        d="M5.2 9.2a4.8 4.8 0 0 0 9.6 0M10 14v3.2M7.6 17.2h4.8"
        stroke="currentColor"
        strokeWidth="1.7"
        strokeLinecap="round"
      />
    </svg>
  );
}

function SubmitGlyph({ size = 13 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" aria-hidden="true">
      <path
        d="M10 15.5V4.5M5.5 9l4.5-4.5L14.5 9"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function HaltGlyph({ size = 10 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 12 12" fill="currentColor" aria-hidden="true">
      <rect x="2.2" y="2.2" width="7.6" height="7.6" rx="1.6" />
    </svg>
  );
}

function DismissGlyph({ size = 11 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" aria-hidden="true">
      <path d="M5 5l10 10M15 5L5 15" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
    </svg>
  );
}

function MenuGlyph({ size = 14 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="currentColor" aria-hidden="true">
      <circle cx="4.5" cy="10" r="1.4" />
      <circle cx="10" cy="10" r="1.4" />
      <circle cx="15.5" cy="10" r="1.4" />
    </svg>
  );
}

function LevelBars({ level, connecting }: { level: number; connecting?: boolean }) {
  const weights = [0.5, 0.9, 1.0, 0.72, 0.48];
  const base = connecting ? 0.14 : Math.max(0.16, Math.min(1, level * 5.2));
  return (
    <span className={`ms-wave ${connecting ? "connecting" : ""}`} aria-hidden="true">
      {weights.map((w, idx) => (
        <i key={idx} style={{ height: `${Math.round(4 + base * w * 12)}px` }} />
      ))}
    </span>
  );
}

/**
 * Pure keyboard shortcut classifier for MySky HUD:
 * - While a confirmation card is open and text input is unfocused, Y approves and N rejects.
 * - Pressing Escape immediately stops any active run, or collapses the expanded sheet when idle.
 */
function classifyHudKeyAction(
  ev: KeyboardEvent,
  opts: {
    hasConfirm: boolean;
    hasActiveTask: boolean;
    isExpanded: boolean;
    inputFocused: boolean;
  },
): "confirm_approve" | "confirm_reject" | "emergency_stop" | "collapse" | "none" {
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

interface PendingUtterance {
  key: string;
  parts: string[];
  lastIndex: number;
  timer: number | null;
}

export function HudApp() {
  const [connected, setConnected] = useState(false);
  const [status, setStatus] = useState<HudStatus | null>(null);
  const [settings, setSettings] = useState<UiSettings | null>(null);
  const [confirmReq, setConfirmReq] = useState<ConfirmRequest | null>(null);
  const [notice, setNotice] = useState<NoticeItem | null>(null);
  const [expanded, setExpanded] = useState(false);
  const [input, setInput] = useState("");
  const [dispatchError, setDispatchError] = useState("");
  const [micOn, setMicOn] = useState(false);
  const [micStarting, setMicStarting] = useState(false);
  const [audioLevel, setAudioLevel] = useState(0);
  const [voiceHint, setVoiceHint] = useState("");
  const [livePartial, setLivePartial] = useState("");
  const [lastRecognized, setLastRecognized] = useState("");
  const [ttsSpeaking, setTtsSpeaking] = useState(false);
  const [toastText, setToastText] = useState("");
  const [toastTone, setToastTone] = useState<"info" | "warn" | "error">("info");
  const [hasPendingStart, setHasPendingStart] = useState(false);

  const clientRef = useRef<MySkyHudClient | null>(null);
  const clientInstanceIdRef = useRef<string>(
    `hud-${
      typeof globalThis.crypto?.randomUUID === "function"
        ? globalThis.crypto.randomUUID().slice(0, 8)
        : Math.random().toString(36).slice(2, 10)
    }`,
  );
  const nextReqSeqRef = useRef<number>(0);
  const pendingStartRef = useRef<{ reqId: string; baseRunId: number } | null>(null);
  const lastStatusVersionRef = useRef<{ runId: number | null; seq: number | null } | null>(null);
  const releaseFocusTimerRef = useRef<number | null>(null);
  const domFocusTimerRef = useRef<number | null>(null);
  const focusEpochRef = useRef<number>(0);
  const audioRef = useRef<MicStreamCapture | null>(null);
  const audioStreamRef = useRef<AudioStreamHandle | null>(null);
  const drainingStreamRef = useRef<AudioStreamHandle | null>(null);
  const captureAbortRef = useRef<AbortController>(new AbortController());
  const pendingUtteranceRef = useRef<PendingUtterance | null>(null);
  const settledUtteranceIdsRef = useRef<Set<string>>(new Set());
  const activeSpeechUtteranceIdRef = useRef<string | null>(null);
  const poisonedUnidentifiedRef = useRef(false);
  const droppedAudioInFlightRef = useRef(false);
  const repliedConfirmRef = useRef<string | null>(null);
  const resolvedConfirmIdsRef = useRef<Set<string>>(new Set());
  const pendingConfirmTimerRef = useRef<{ requestId: string; timer: number } | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const rejectRef = useRef<HTMLButtonElement | null>(null);
  const stackRef = useRef<HTMLDivElement | null>(null);

  const statusRef = useRef(status);
  const settingsRef = useRef(settings);
  const confirmReqRef = useRef(confirmReq);
  const expandedRef = useRef(expanded);
  const micOnRef = useRef(micOn);
  const micStartingRef = useRef(micStarting);
  const ttsSpeakingRef = useRef(ttsSpeaking);
  const pendingRecChangeRef = useRef<boolean | null>(null);
  const pendingDuplexModeRef = useRef<DuplexMode | null>(null);
  const lastLayoutRef = useRef<{ expanded: boolean; width: number; height: number } | null>(null);
  const dragRef = useRef({ active: false, moved: false, startX: 0, startY: 0, lastX: 0, lastY: 0 });
  const toastTimerRef = useRef<number | null>(null);
  const recognizedTimerRef = useRef<number | null>(null);
  const idleNoticeTimerRef = useRef<number | null>(null);

  statusRef.current = status;
  settingsRef.current = settings;
  confirmReqRef.current = confirmReq;
  expandedRef.current = expanded;
  micOnRef.current = micOn;
  micStartingRef.current = micStarting;
  ttsSpeakingRef.current = ttsSpeaking;

  const setSpeakingState = useCallback((speaking: boolean) => {
    ttsSpeakingRef.current = speaking;
    setTtsSpeaking(speaking);
  }, []);

  const stopSpeech = useCallback(() => {
    cancelSpeech(setSpeakingState);
  }, [setSpeakingState]);

  const speakNotice = useCallback(
    (text: string) => {
      speakText(text, Boolean(settingsRef.current?.voice_tts), setSpeakingState);
    },
    [setSpeakingState],
  );

  const clearReleaseFocusTimer = useCallback(() => {
    if (releaseFocusTimerRef.current !== null) {
      window.clearTimeout(releaseFocusTimerRef.current);
      releaseFocusTimerRef.current = null;
    }
  }, []);

  const clearDomFocusTimer = useCallback(() => {
    if (domFocusTimerRef.current !== null) {
      window.clearTimeout(domFocusTimerRef.current);
      domFocusTimerRef.current = null;
    }
  }, []);

  const scheduleDomFocus = useCallback(
    (fn: () => void, delayMs = 60) => {
      clearDomFocusTimer();
      domFocusTimerRef.current = window.setTimeout(() => {
        domFocusTimerRef.current = null;
        fn();
      }, delayMs);
    },
    [clearDomFocusTimer],
  );

  const expandHud = useCallback(
    (opts?: { focus?: boolean }) => {
      clearReleaseFocusTimer();
      const epoch = ++focusEpochRef.current;
      expandedRef.current = true;
      setExpanded(true);
      if (opts?.focus) {
        window.myskyDesktop?.focusHud({ epoch });
      }
    },
    [clearReleaseFocusTimer],
  );

  const clearPendingStart = useCallback(() => {
    pendingStartRef.current = null;
    setHasPendingStart(false);
  }, []);

  const applyHudStatus = useCallback(
    (st: HudStatus, opts?: { resetBaseline?: boolean }): boolean => {
      const incomingRunId = typeof st.run_id === "number" ? st.run_id : null;
      const incomingSeq = typeof st.status_seq === "number" ? st.status_seq : null;
      if (!opts?.resetBaseline) {
        const prev = lastStatusVersionRef.current;
        if (prev !== null) {
          if (incomingRunId !== null && prev.runId !== null && incomingRunId < prev.runId) {
            return false;
          }
          if (incomingSeq !== null && prev.seq !== null && incomingSeq < prev.seq) {
            return false;
          }
        }
      }
      lastStatusVersionRef.current = {
        runId: incomingRunId,
        seq: incomingSeq,
      };
      statusRef.current = st;
      setStatus(st);
      const pending = pendingStartRef.current;
      if (opts?.resetBaseline) {
        clearPendingStart();
      } else if (pending) {
        if (
          st.active ||
          (st.client_req_id && st.client_req_id === pending.reqId) ||
          (incomingRunId !== null && incomingRunId > pending.baseRunId)
        ) {
          clearPendingStart();
        }
      }
      return true;
    },
    [clearPendingStart],
  );

  const collapseHud = useCallback(
    (releaseDelayMs = 30) => {
      clearReleaseFocusTimer();
      clearDomFocusTimer();
      const epoch = ++focusEpochRef.current;
      expandedRef.current = false;
      setExpanded(false);
      if (releaseDelayMs <= 0) {
        window.myskyDesktop?.releaseFocus({ epoch });
      } else {
        releaseFocusTimerRef.current = window.setTimeout(() => {
          releaseFocusTimerRef.current = null;
          if (
            focusEpochRef.current !== epoch ||
            expandedRef.current ||
            confirmReqRef.current
          ) {
            return;
          }
          window.myskyDesktop?.releaseFocus({ ifCollapsed: true, epoch });
        }, releaseDelayMs);
      }
    },
    [clearDomFocusTimer, clearReleaseFocusTimer],
  );

  const clearToast = useCallback(() => {
    if (toastTimerRef.current !== null) {
      window.clearTimeout(toastTimerRef.current);
      toastTimerRef.current = null;
    }
    setToastText("");
  }, []);

  const showToast = useCallback(
    (text: string, ms = 2400, opts?: { tone?: "info" | "warn" | "error" }) => {
      if (toastTimerRef.current !== null) {
        window.clearTimeout(toastTimerRef.current);
        toastTimerRef.current = null;
      }
      setToastTone(opts?.tone ?? "info");
      setToastText(text);
      toastTimerRef.current = window.setTimeout(() => {
        setToastText("");
        toastTimerRef.current = null;
      }, ms);
    },
    [],
  );

  const clearRecognized = useCallback(() => {
    if (recognizedTimerRef.current !== null) {
      window.clearTimeout(recognizedTimerRef.current);
      recognizedTimerRef.current = null;
    }
    setLastRecognized("");
  }, []);

  const showRecognized = useCallback((text: string, ms = 3000) => {
    if (recognizedTimerRef.current !== null) {
      window.clearTimeout(recognizedTimerRef.current);
      recognizedTimerRef.current = null;
    }
    setLastRecognized(text);
    recognizedTimerRef.current = window.setTimeout(() => {
      setLastRecognized("");
      recognizedTimerRef.current = null;
    }, ms);
  }, []);

  const clearPendingUtterance = useCallback(() => {
    const pending = pendingUtteranceRef.current;
    if (pending && pending.timer !== null) {
      window.clearTimeout(pending.timer);
    }
    pendingUtteranceRef.current = null;
  }, []);

  const clearPendingConfirmTimer = useCallback((requestId?: string) => {
    const pending = pendingConfirmTimerRef.current;
    if (!pending) return;
    if (requestId && pending.requestId !== requestId) return;
    window.clearTimeout(pending.timer);
    pendingConfirmTimerRef.current = null;
  }, []);

  /**
   * Release microphone tracks and AudioContext immediately.
   * When `graceful` is true (user clicked mic-off), flushes any buffered tail PCM samples
   * before sending `flush` and keeps the socket briefly in `drainingStreamRef` so any trailing
   * final transcript still completes cleanly without colliding with a newly reopened mic.
   */
  const teardownAudio = useCallback(
    (opts?: { graceful?: boolean }) => {
      const graceful = Boolean(opts?.graceful);
      if (drainingStreamRef.current) {
        drainingStreamRef.current.closeImmediate();
        drainingStreamRef.current = null;
      }
      if (!graceful) {
        captureAbortRef.current.abort();
        captureAbortRef.current = new AbortController();
        clearPendingUtterance();
        settledUtteranceIdsRef.current.clear();
        activeSpeechUtteranceIdRef.current = null;
        poisonedUnidentifiedRef.current = false;
        droppedAudioInFlightRef.current = false;
      }
      audioRef.current?.stop({ flushTail: graceful });
      audioRef.current = null;
      const stream = audioStreamRef.current;
      audioStreamRef.current = null;
      if (stream) {
        if (graceful) {
          drainingStreamRef.current = stream;
          stream.close({ graceful: true, drainTimeoutMs: 1200 });
        } else {
          stream.closeImmediate();
        }
      }
      micOnRef.current = false;
      micStartingRef.current = false;
      setMicOn(false);
      setMicStarting(false);
      setAudioLevel(0);
      setVoiceHint("");
      if (!graceful) {
        setLivePartial("");
        clearRecognized();
      }
    },
    [clearPendingUtterance, clearRecognized],
  );

  const stopAll = useCallback(
    (reason: string, opts?: { keepMic?: boolean }): boolean => {
      const pending = pendingStartRef.current;
      const shouldScopePending = Boolean(pending && !statusRef.current?.active);
      clearPendingStart();
      stopSpeech();
      clearPendingUtterance();
      clearPendingConfirmTimer();
      if (opts?.keepMic) {
        setLivePartial("");
        clearRecognized();
        audioStreamRef.current?.setActive(false, false);
        if (micOnRef.current) setVoiceHint("聆听中");
      } else {
        teardownAudio({ graceful: false });
      }
      setNotice((prev) => (prev?.kind === "ask" || prev?.kind === "error" ? null : prev));
      return Boolean(
        clientRef.current?.stopGoal(
          reason,
          shouldScopePending && pending ? { cancelReqId: pending.reqId } : undefined,
        ),
      );
    },
    [
      clearPendingConfirmTimer,
      clearPendingStart,
      clearPendingUtterance,
      clearRecognized,
      stopSpeech,
      teardownAudio,
    ],
  );

  const replyConfirm = useCallback(
    (requestId: string, approved: boolean) => {
      if (repliedConfirmRef.current === requestId) return;
      repliedConfirmRef.current = requestId;
      clearPendingConfirmTimer();
      confirmReqRef.current = null;
      setConfirmReq(null);
      collapseHud(0);
      if (approved && window.myskyDesktop) {
        // Restore focus to the original target window before approving destructive input.
        const timer = window.setTimeout(() => {
          if (pendingConfirmTimerRef.current?.requestId !== requestId) return;
          pendingConfirmTimerRef.current = null;
          if (resolvedConfirmIdsRef.current.has(requestId)) return;
          const sent = clientRef.current?.replyConfirm(requestId, true);
          if (!sent && repliedConfirmRef.current === requestId) {
            repliedConfirmRef.current = null;
          }
        }, 80);
        pendingConfirmTimerRef.current = { requestId, timer };
      } else {
        const sent = clientRef.current?.replyConfirm(requestId, approved);
        if (!sent && repliedConfirmRef.current === requestId) {
          repliedConfirmRef.current = null;
        }
      }
    },
    [clearPendingConfirmTimer, collapseHud],
  );

  const voiceActive = micOn || micStarting;
  const canStopTask = Boolean(status?.active || hasPendingStart);
  const isOpen = expanded || Boolean(confirmReq);
  const isCollapsedActive =
    !isOpen &&
    (voiceActive ||
      canStopTask ||
      Boolean(toastText) ||
      Boolean(livePartial) ||
      Boolean(lastRecognized));

  const syncLayout = useCallback(() => {
    if (!window.myskyDesktop?.setHudLayout) return;
    let next: { expanded: boolean; width: number; height: number };
    if (isOpen) {
      clearReleaseFocusTimer();
      const measuredH = stackRef.current
        ? Math.ceil(stackRef.current.getBoundingClientRect().height)
        : 44;
      next = { expanded: true, width: 392, height: Math.min(460, Math.max(56, measuredH + 12)) };
    } else if (isCollapsedActive) {
      next = { expanded: false, width: 284, height: 50 };
    } else {
      next = { expanded: false, width: 92, height: 50 };
    }
    const prev = lastLayoutRef.current;
    if (
      prev &&
      prev.width === next.width &&
      prev.height === next.height &&
      prev.expanded === next.expanded
    ) {
      return;
    }
    lastLayoutRef.current = next;
    window.myskyDesktop.setHudLayout(next);
  }, [clearReleaseFocusTimer, isOpen, isCollapsedActive]);

  useLayoutEffect(() => {
    syncLayout();
  }, [syncLayout, notice, voiceHint, toastText, dispatchError, status?.state]);

  useEffect(() => {
    if (!isOpen || !stackRef.current || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => syncLayout());
    ro.observe(stackRef.current);
    return () => ro.disconnect();
  }, [isOpen, syncLayout]);

  // Report both active-run state and actual TTS playback state to the audio gate.
  useEffect(() => {
    const running = Boolean(status?.active && status?.state === "running");
    audioStreamRef.current?.setActive(running, ttsSpeaking);
  }, [status?.active, status?.state, ttsSpeaking]);

  // Auto-clear lingering idle error notice after 10s so future prompts stay clean.
  useEffect(() => {
    if (idleNoticeTimerRef.current !== null) {
      window.clearTimeout(idleNoticeTimerRef.current);
      idleNoticeTimerRef.current = null;
    }
    if (notice?.kind === "error" && !status?.active) {
      idleNoticeTimerRef.current = window.setTimeout(() => {
        setNotice((prev) => (prev?.id === notice.id ? null : prev));
        idleNoticeTimerRef.current = null;
      }, 10_000);
    }
    return () => {
      if (idleNoticeTimerRef.current !== null) {
        window.clearTimeout(idleNoticeTimerRef.current);
        idleNoticeTimerRef.current = null;
      }
    };
  }, [notice, status?.active]);

  const submitGoal = useCallback(
    (rawText?: string) => {
      const text = (rawText ?? inputRef.current?.value ?? "").trim();
      if (!text || !clientRef.current) return;
      const isManualText = rawText === undefined;
      stopSpeech();
      setDispatchError("");
      setNotice((prev) => (prev?.kind === "error" ? null : prev));
      if (isManualText) clearToast();
      if (!clientRef.current.isConnected()) {
        expandHud();
        setDispatchError("连接已断开，指令未发送。");
        return;
      }
      // Yield macOS HUD focus synchronously before starting the task so Step 1 sees the
      // underlying target application instead of our floating Electron window.
      if (isManualText || expandedRef.current) {
        collapseHud(0);
      }
      const reqId = isManualText
        ? `${clientInstanceIdRef.current}-${++nextReqSeqRef.current}`
        : undefined;
      const sent = clientRef.current.startGoal(text, reqId);
      if (!sent) {
        expandHud({ focus: true });
        setDispatchError("连接已断开，指令未发送。");
        return;
      }
      if (isManualText) {
        setInput("");
      }
      if (isManualText && reqId) {
        const baseRunId =
          lastStatusVersionRef.current?.runId ??
          (typeof statusRef.current?.run_id === "number" ? statusRef.current.run_id : 0);
        pendingStartRef.current = { reqId, baseRunId };
        setHasPendingStart(true);
      }
    },
    [clearToast, collapseHud, expandHud, stopSpeech],
  );

  const markUtteranceSettled = useCallback((utteranceId?: string) => {
    if (utteranceId) {
      rememberBoundedId(settledUtteranceIdsRef.current, utteranceId);
    }
  }, []);

  const triggerVoiceEmergencyStop = useCallback(
    (opts: { utteranceId?: string; chunkTruncated?: boolean; fromPartial?: boolean }) => {
      clearPendingUtterance();
      setLivePartial("");
      if (opts.utteranceId) {
        markUtteranceSettled(opts.utteranceId);
      } else if (opts.fromPartial || opts.chunkTruncated) {
        poisonedUnidentifiedRef.current = true;
      }
      if (!opts.fromPartial) {
        activeSpeechUtteranceIdRef.current = null;
      }
      droppedAudioInFlightRef.current = false;
      const keepMic =
        (!opts.fromPartial || Boolean(opts.utteranceId)) &&
        settingsRef.current?.work_mode === "continuous" &&
        micOnRef.current;
      if (statusRef.current?.active) {
        const sent = stopAll("voice_stop", { keepMic });
        showToast(sent ? (opts.fromPartial ? "已停止" : "已发送停止指令") : "连接断开，已尝试停止", 2000, {
          tone: sent ? "warn" : "error",
        });
      } else {
        // Even when idle (or if status lags slightly), send stop safely and NEVER start a task.
        if (!keepMic) teardownAudio({ graceful: false });
        clientRef.current?.stopGoal("voice_stop");
        showToast("当前已停止", 1800, { tone: "info" });
      }
    },
    [clearPendingUtterance, markUtteranceSettled, showToast, stopAll, teardownAudio],
  );

  const handleFinalVoiceText = useCallback(
    (payload: AudioFinalPayload) => {
      const text = payload.text.trim();
      if (!payload.chunkTruncated && payload.utteranceId && activeSpeechUtteranceIdRef.current === payload.utteranceId) {
        activeSpeechUtteranceIdRef.current = null;
      }

      // Always consume emergency stop utterances FIRST in EVERY mode (both continuous & step,
      // both active & idle, including truncated mid-utterance chunks) so stop signals can NEVER
      // be mis-dispatched as `task.start`.
      if (payload.isStop || (text && isEmergencyStopUtterance(text))) {
        triggerVoiceEmergencyStop({
          utteranceId: payload.utteranceId,
          chunkTruncated: payload.chunkTruncated,
        });
        return;
      }

      // Discard incomplete post-reset tail utterances produced while recovering from
      // mid-utterance WS backpressure (emergency stops were already honored above).
      if (payload.audioIncomplete) {
        clearPendingUtterance();
        setLivePartial("");
        if (payload.utteranceId) {
          markUtteranceSettled(payload.utteranceId);
        } else if (payload.chunkTruncated) {
          poisonedUnidentifiedRef.current = true;
        }
        return;
      }

      // Discard any remaining chunks or replayed finals for an already-settled (stopped,
      // backpressure-poisoned, rejected, or submitted) utterance ID.
      if (payload.utteranceId && settledUtteranceIdsRef.current.has(payload.utteranceId)) {
        if (pendingUtteranceRef.current?.key === payload.utteranceId) {
          clearPendingUtterance();
        }
        setLivePartial("");
        return;
      }
      if (!payload.utteranceId && poisonedUnidentifiedRef.current) {
        clearPendingUtterance();
        setLivePartial("");
        if (!payload.chunkTruncated) {
          poisonedUnidentifiedRef.current = false;
        }
        return;
      }

      // If frames were dropped locally under WS backpressure before an utterance ID was known,
      // bind the poison strictly to THIS utterance so subsequent healthy utterances are unaffected.
      if (droppedAudioInFlightRef.current) {
        droppedAudioInFlightRef.current = false;
        clearPendingUtterance();
        setLivePartial("");
        if (payload.utteranceId) {
          markUtteranceSettled(payload.utteranceId);
        } else if (payload.chunkTruncated) {
          poisonedUnidentifiedRef.current = true;
        }
        return;
      }

      // Bounded utterance chunk reassembly: never dispatch an incomplete `chunkTruncated` prefix.
      const uttKey = payload.utteranceId ?? "__default__";
      const hasIndex = typeof payload.chunkIndex === "number";
      const chunkIdx = hasIndex ? (payload.chunkIndex as number) : 0;
      const prev = pendingUtteranceRef.current;

      if (payload.chunkTruncated) {
        let parts: string[];
        if (prev && prev.key === uttKey) {
          if (hasIndex && chunkIdx !== prev.lastIndex + 1) {
            clearPendingUtterance();
            markUtteranceSettled(payload.utteranceId);
            setLivePartial("");
            showToast("语音分段丢失，请重新口述", 2800, { tone: "warn" });
            return;
          }
          if (prev.timer !== null) window.clearTimeout(prev.timer);
          parts = text ? [...prev.parts, text] : [...prev.parts];
        } else {
          if (prev) {
            if (prev.key !== "__default__") markUtteranceSettled(prev.key);
            clearPendingUtterance();
            showToast("上一条长语音未完整结束，已忽略", 2400, { tone: "warn" });
          }
          if (hasIndex && chunkIdx > 0) {
            markUtteranceSettled(payload.utteranceId);
            setLivePartial("");
            showToast("语音分段丢失，请重新口述", 2800, { tone: "warn" });
            return;
          }
          parts = text ? [text] : [];
        }

        const joined = joinUtteranceParts(parts);
        if (parts.length > MAX_UTTERANCE_CHUNKS || joined.length > MAX_UTTERANCE_CHARS) {
          clearPendingUtterance();
          markUtteranceSettled(payload.utteranceId);
          setLivePartial("");
          showToast("语音指令过长，请分段下达", 3000, { tone: "warn" });
          return;
        }
        const timer = window.setTimeout(() => {
          pendingUtteranceRef.current = null;
          markUtteranceSettled(payload.utteranceId);
          setLivePartial("");
          showToast("长语音接收超时，未执行，请重试", 3000, { tone: "warn" });
        }, UTTERANCE_CHUNK_TTL_MS);
        pendingUtteranceRef.current = { key: uttKey, parts, lastIndex: chunkIdx, timer };
        if (joined) setLivePartial(`${joined}…`);
        return;
      }

      let finalParts: string[];
      if (prev) {
        clearPendingUtterance();
        if (prev.key === uttKey) {
          if (hasIndex && chunkIdx !== prev.lastIndex + 1) {
            markUtteranceSettled(payload.utteranceId);
            setLivePartial("");
            showToast("语音分段丢失，请重新口述", 2800, { tone: "warn" });
            return;
          }
          // A 0-byte empty-text exact-cap terminator closes `prev.parts` without adding a new part.
          finalParts = text ? [...prev.parts, text] : prev.parts;
        } else {
          if (prev.key !== "__default__") markUtteranceSettled(prev.key);
          showToast("上一条长语音未完整结束，已忽略", 2400, { tone: "warn" });
          if (hasIndex && chunkIdx > 0) {
            markUtteranceSettled(payload.utteranceId);
            setLivePartial("");
            showToast("语音分段丢失，请重新口述", 2800, { tone: "warn" });
            return;
          }
          finalParts = text ? [text] : [];
        }
      } else if (hasIndex && chunkIdx > 0) {
        markUtteranceSettled(payload.utteranceId);
        setLivePartial("");
        showToast("语音分段丢失，请重新口述", 2800, { tone: "warn" });
        return;
      } else {
        finalParts = text ? [text] : [];
      }

      const finalText = joinUtteranceParts(finalParts);
      if (finalParts.length > MAX_UTTERANCE_CHUNKS || finalText.length > MAX_UTTERANCE_CHARS) {
        markUtteranceSettled(payload.utteranceId);
        setLivePartial("");
        showToast("语音指令过长，请分段下达", 3000, { tone: "warn" });
        return;
      }

      if (!finalText) {
        markUtteranceSettled(payload.utteranceId);
        return;
      }
      if (isEmergencyStopUtterance(finalText)) {
        triggerVoiceEmergencyStop({ utteranceId: payload.utteranceId });
        return;
      }

      markUtteranceSettled(payload.utteranceId);
      if (!statusRef.current?.active && isIdleVoiceNoise(finalText)) return;
      if (settingsRef.current?.voice_auto_send !== false) {
        showRecognized(finalText, 3000);
        submitGoal(finalText);
      } else {
        setInput(finalText);
        expandHud({ focus: true });
        scheduleDomFocus(() => inputRef.current?.focus(), 60);
      }
    },
    [
      clearPendingUtterance,
      expandHud,
      markUtteranceSettled,
      scheduleDomFocus,
      showRecognized,
      showToast,
      submitGoal,
      triggerVoiceEmergencyStop,
    ],
  );

  const toggleVoice = useCallback(async () => {
    if (micStartingRef.current && !micOnRef.current) {
      teardownAudio({ graceful: false });
      return;
    }
    if (micOnRef.current) {
      // User manually clicked mic-off: release mic tracks immediately, flush tail PCM, and
      // allow a brief drain window so trailing spoken words still finalize cleanly.
      teardownAudio({ graceful: true });
      return;
    }
    if (audioStreamRef.current || audioRef.current) return;
    const client = clientRef.current;
    if (!client) return;
    if (settingsRef.current?.voice_channel === "off") {
      setDispatchError("当前仅键盘输入，可在设置中开启语音。");
      expandHud();
      return;
    }

    // Abort any prior draining audio session before opening a fresh microphone capture.
    if (drainingStreamRef.current) {
      drainingStreamRef.current.closeImmediate();
      drainingStreamRef.current = null;
    }
    captureAbortRef.current.abort();
    captureAbortRef.current = new AbortController();
    clearPendingUtterance();
    settledUtteranceIdsRef.current.clear();
    activeSpeechUtteranceIdRef.current = null;
    poisonedUnidentifiedRef.current = false;
    droppedAudioInFlightRef.current = false;

    stopSpeech();
    micStartingRef.current = true;
    setMicStarting(true);
    clearToast();
    setDispatchError("");
    setNotice((prev) => (prev?.kind === "error" ? null : prev));
    setVoiceHint("聆听中");

    const signal = captureAbortRef.current.signal;
    let preStreamPromise: Promise<{ stream?: MediaStream; error?: string }> | null = null;
    if (navigator.mediaDevices?.getUserMedia) {
      const p = navigator.mediaDevices
        .getUserMedia({
          audio: {
            channelCount: 1,
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: false,
          },
          video: false,
        })
        .then((stream): { stream?: MediaStream; error?: string } => {
          if (signal.aborted) {
            stream.getTracks().forEach((t) => t.stop());
            return {};
          }
          return { stream };
        })
        .catch((err): { stream?: MediaStream; error?: string } => ({
          error: err instanceof Error ? err.message : String(err),
        }));
      preStreamPromise = p;
      signal.addEventListener(
        "abort",
        () => {
          void p.then((res) => res.stream?.getTracks().forEach((t) => t.stop()));
        },
        { once: true },
      );
    }

    let handle: AudioStreamHandle | null = null;
    handle = client.openAudioStream({
      onReady: async () => {
        if (signal.aborted || audioRef.current) {
          handle?.closeImmediate();
          return;
        }
        const pre = preStreamPromise ? await preStreamPromise : {};
        preStreamPromise = null;
        if (signal.aborted || audioRef.current) {
          pre.stream?.getTracks().forEach((t) => t.stop());
          handle?.closeImmediate();
          return;
        }
        if (pre.error) {
          handle?.closeImmediate();
          if (audioStreamRef.current === handle) audioStreamRef.current = null;
          micStartingRef.current = false;
          setMicStarting(false);
          setVoiceHint("");
          setDispatchError(`无法启动麦克风：${pre.error}`);
          expandHud();
          return;
        }
        const capture = new MicStreamCapture({
          onPcmChunk: (chunk) => {
            if (!signal.aborted && !handle?.sendPcm(chunk)) {
              teardownAudio({ graceful: false });
              showToast("语音连接中断，请重试", 3200, { tone: "error" });
            }
          },
          onLevel: (lvl) => {
            const q = Math.round(lvl * 20) / 20;
            setAudioLevel((prev) => (prev === q ? prev : q));
          },
          onError: (msg) => {
            if (signal.aborted) return;
            teardownAudio({ graceful: false });
            setDispatchError(`无法启动麦克风：${msg}`);
            expandHud();
          },
        });
        audioRef.current = capture;
        await capture.start(pre.stream);
        if (signal.aborted || audioRef.current !== capture) {
          capture.stop();
          handle?.closeImmediate();
          return;
        }
        micStartingRef.current = false;
        setMicStarting(false);
        if (capture.active) {
          micOnRef.current = true;
          setMicOn(true);
          const running = Boolean(statusRef.current?.active && statusRef.current?.state === "running");
          handle?.setActive(running, ttsSpeakingRef.current);
          setVoiceHint("聆听中");
        } else {
          teardownAudio({ graceful: false });
        }
      },
      onSpeechStart: (_isBargeIn, utteranceId) => {
        if (signal.aborted) return;
        activeSpeechUtteranceIdRef.current = utteranceId ?? null;
        stopSpeech();
        setVoiceHint("聆听中…");
      },
      onBackpressureDrop: () => {
        if (signal.aborted) return;
        const activeUid = activeSpeechUtteranceIdRef.current;
        if (activeUid) {
          markUtteranceSettled(activeUid);
          droppedAudioInFlightRef.current = false;
        } else {
          droppedAudioInFlightRef.current = true;
        }
        clearPendingUtterance();
        setLivePartial("");
        showToast("音频发送拥塞丢帧，本次语音已作废，请重说", 3000, { tone: "warn" });
      },
      onBackpressureRecovered: () => {
        if (signal.aborted) return;
        droppedAudioInFlightRef.current = false;
        activeSpeechUtteranceIdRef.current = null;
      },
      onPartial: (text, utteranceId, audioIncomplete) => {
        if (signal.aborted) return;
        stopSpeech();
        if (utteranceId) {
          activeSpeechUtteranceIdRef.current = utteranceId;
        }
        // Always detect explicit emergency-stop previews FIRST (even while idle or if status lags)
        // so the same utterance's final transcript can never dispatch `task.start`.
        if (isEmergencyStopUtterance(text, { partial: true })) {
          triggerVoiceEmergencyStop({ utteranceId, fromPartial: true });
          return;
        }
        if (audioIncomplete) {
          markUtteranceSettled(utteranceId);
          return;
        }
        if (
          (utteranceId && settledUtteranceIdsRef.current.has(utteranceId)) ||
          droppedAudioInFlightRef.current
        ) {
          return;
        }
        clearToast();
        clearRecognized();
        setLivePartial(`${text}…`);
      },
      onFinal: (payload) => {
        if (signal.aborted) return;
        if (!payload.chunkTruncated) {
          setLivePartial("");
        }
        if (micOnRef.current) setVoiceHint("聆听中");
        handleFinalVoiceText(payload);
      },
      onUnavailable: (detail) => {
        if (drainingStreamRef.current === handle) {
          drainingStreamRef.current = null;
        }
        if (pendingUtteranceRef.current) {
          clearPendingUtterance();
          setLivePartial("");
        }
        if (audioStreamRef.current === handle) {
          teardownAudio({ graceful: false });
          showToast(detail || "语音服务暂不可用", 3200, { tone: "error" });
        }
      },
      onClose: () => {
        if (drainingStreamRef.current === handle) {
          drainingStreamRef.current = null;
        }
        if (pendingUtteranceRef.current) {
          clearPendingUtterance();
          setLivePartial("");
          showToast("语音连接断开，长语音未完整接收，已取消", 3000, { tone: "warn" });
        }
        if (audioStreamRef.current === handle) {
          audioStreamRef.current = null;
          if (audioRef.current || micStartingRef.current) {
            teardownAudio({ graceful: false });
            showToast("语音已断开，请重试", 3200, { tone: "error" });
          }
        }
      },
    });
    audioStreamRef.current = handle;
  }, [
    clearPendingUtterance,
    clearRecognized,
    clearToast,
    expandHud,
    handleFinalVoiceText,
    markUtteranceSettled,
    showToast,
    stopSpeech,
    teardownAudio,
    triggerVoiceEmergencyStop,
  ]);

  useEffect(() => {
    let mounted = true;
    let client: MySkyHudClient | null = null;

    async function init() {
      const shellCfg = window.myskyDesktop ? await window.myskyDesktop.getConfig() : null;
      const fallback = resolveBrowserDaemonConfig();
      if (!mounted) return;
      const daemonHttp = (shellCfg?.daemonHttp || fallback.daemonHttp).replace(/\/+$/, "");
      const daemonWs = shellCfg?.daemonWs || fallback.daemonWs;
      const uiToken = shellCfg?.uiToken || fallback.uiToken;

      client = new MySkyHudClient(
        daemonHttp,
        daemonWs,
        {
          onConnectionChange: (ok) => {
            setConnected(ok);
            if (!ok) {
              lastStatusVersionRef.current = null;
              pendingDuplexModeRef.current = null;
              clearPendingStart();
              clearPendingConfirmTimer();
              repliedConfirmRef.current = null;
              teardownAudio({ graceful: false });
              setStatus(null);
              statusRef.current = null;
              confirmReqRef.current = null;
              setConfirmReq(null);
            }
          },
          onSnapshot: (st, cfgSettings) => {
            applyHudStatus(st, { resetBaseline: true });
            settingsRef.current = cfgSettings;
            setSettings(cfgSettings);
            if (!st.confirmation) {
              clearPendingConfirmTimer();
              repliedConfirmRef.current = null;
              confirmReqRef.current = null;
              setConfirmReq(null);
            }
          },
          onStatus: (st) => {
            if (st.confirmation && resolvedConfirmIdsRef.current.has(st.confirmation.request_id)) {
              return;
            }
            if (!applyHudStatus(st)) {
              return;
            }
            if (!st.confirmation) {
              clearPendingConfirmTimer();
              repliedConfirmRef.current = null;
              confirmReqRef.current = null;
              setConfirmReq(null);
            }
          },
          onSettings: (next) => {
            const prev = settingsRef.current;
            if (
              prev &&
              (prev.gateway_url !== next.gateway_url || prev.voice_channel !== next.voice_channel)
            ) {
              const wasOn = Boolean(audioRef.current || micStartingRef.current);
              teardownAudio({ graceful: false });
              if (wasOn) showToast("连接配置已更新，已关闭麦克风", 2600, { tone: "warn" });
            }
            if (
              pendingRecChangeRef.current !== null &&
              next.record_session === pendingRecChangeRef.current
            ) {
              const confirmed = next.record_session;
              pendingRecChangeRef.current = null;
              showToast(confirmed ? "已开启本地轨迹录制" : "已停止录制", 1800, { tone: "info" });
            }
            if (
              pendingDuplexModeRef.current !== null &&
              next.duplex_mode === pendingDuplexModeRef.current
            ) {
              const confirmedMode = next.duplex_mode;
              pendingDuplexModeRef.current = null;
              const label = confirmedMode === "dual" ? "双脑协作模式" : "单模型 (AURA)";
              const suffix = statusRef.current?.active ? "（下次任务生效）" : "";
              showToast(`已切换为${label}${suffix}`, 2200, { tone: "info" });
            }
            settingsRef.current = next;
            setSettings(next);
          },
          onConfirmRequest: (req, st) => {
            if (
              req &&
              (resolvedConfirmIdsRef.current.has(req.request_id) ||
                repliedConfirmRef.current === req.request_id)
            ) {
              return;
            }
            if (st && !applyHudStatus(st)) {
              return;
            }
            clearPendingConfirmTimer();
            repliedConfirmRef.current = null;
            confirmReqRef.current = req;
            setConfirmReq(req);
            if (req) {
              expandHud({ focus: true });
              scheduleDomFocus(() => rejectRef.current?.focus(), 60);
            }
          },
          onConfirmResolved: (requestId, _approved, st) => {
            clearPendingConfirmTimer(requestId || undefined);
            const alreadyResolved = Boolean(
              requestId && resolvedConfirmIdsRef.current.has(requestId),
            );
            if (requestId) {
              rememberBoundedId(resolvedConfirmIdsRef.current, requestId);
            }
            if (repliedConfirmRef.current === requestId) {
              repliedConfirmRef.current = null;
            }
            const activeConfirm = confirmReqRef.current;
            if (activeConfirm && requestId && activeConfirm.request_id !== requestId) {
              return;
            }
            if (alreadyResolved) {
              return;
            }
            confirmReqRef.current = null;
            setConfirmReq(null);
            if (st) {
              applyHudStatus(st);
            }
          },
          onNotice: (item) => {
            setNotice(item);
            const friendly =
              humanizeNoticeText(item.text, { ok: item.ok, kind: item.kind }) || item.text;
            if (item.kind === "ask") {
              expandHud();
              speakNotice(friendly);
            } else if (item.kind === "done") {
              showToast(friendly.slice(0, 36), 3200, { tone: "info" });
              speakNotice(friendly);
            } else if (item.kind === "error") {
              showToast(friendly.slice(0, 42), 3600, { tone: "error" });
            } else if (item.kind === "action" && item.ok === false) {
              showToast(friendly.slice(0, 36), 3200, { tone: "error" });
            }
          },
        },
        uiToken,
      );
      clientRef.current = client;
      client.connect();
    }

    void init();

    const offRec = window.myskyDesktop?.onToggleRecording(() => {
      const next = !Boolean(settingsRef.current?.record_session);
      pendingRecChangeRef.current = next;
      const sent = clientRef.current?.setRecording(next);
      if (!sent) {
        pendingRecChangeRef.current = null;
        showToast("未连接到本地服务，录制状态未修改", 2200, { tone: "error" });
      }
    });
    const offDuplexMode = window.myskyDesktop?.onSetDuplexMode((mode) => {
      if (mode !== "single" && mode !== "dual") return;
      const current = settingsRef.current?.duplex_mode || statusRef.current?.duplex_mode || "single";
      if (current === mode) return;
      pendingDuplexModeRef.current = mode;
      const sent = clientRef.current?.setDuplexMode(mode);
      if (!sent) {
        pendingDuplexModeRef.current = null;
        showToast("未连接到本地服务，推理模式未修改", 2200, { tone: "error" });
      }
    });
    const offStop = window.myskyDesktop?.onEmergencyStop((reason) => {
      stopAll(reason || "global_hotkey");
      showToast("已紧急停止", 2000, { tone: "warn" });
    });

    return () => {
      mounted = false;
      offRec?.();
      offDuplexMode?.();
      offStop?.();
      if (toastTimerRef.current !== null) window.clearTimeout(toastTimerRef.current);
      if (recognizedTimerRef.current !== null) window.clearTimeout(recognizedTimerRef.current);
      if (idleNoticeTimerRef.current !== null) window.clearTimeout(idleNoticeTimerRef.current);
      clearReleaseFocusTimer();
      clearDomFocusTimer();
      clearPendingStart();
      clearPendingUtterance();
      clearPendingConfirmTimer();
      stopSpeech();
      teardownAudio({ graceful: false });
      if (clientRef.current === client) clientRef.current = null;
      client?.disconnect();
    };
  }, [
    applyHudStatus,
    clearDomFocusTimer,
    clearPendingConfirmTimer,
    clearPendingStart,
    clearPendingUtterance,
    clearReleaseFocusTimer,
    expandHud,
    scheduleDomFocus,
    showToast,
    speakNotice,
    stopAll,
    stopSpeech,
    teardownAudio,
  ]);

  useEffect(() => {
    const handleKey = (ev: KeyboardEvent) => {
      const action = classifyHudKeyAction(ev, {
        hasConfirm: Boolean(confirmReq),
        hasActiveTask: Boolean(
          statusRef.current?.active ||
            pendingStartRef.current ||
            micOnRef.current ||
            micStartingRef.current,
        ),
        isExpanded: expandedRef.current,
        inputFocused: document.activeElement === inputRef.current,
      });
      if (action === "none") return;

      if (action === "emergency_stop") {
        stopAll("esc_key");
        if (expandedRef.current && !confirmReq) {
          collapseHud();
        }
        return;
      }
      if (action === "collapse") {
        collapseHud();
        return;
      }
      if (confirmReq && (action === "confirm_approve" || action === "confirm_reject")) {
        ev.preventDefault();
        replyConfirm(confirmReq.request_id, action === "confirm_approve");
      }
    };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [collapseHud, confirmReq, replyConfirm, stopAll]);

  const currentDuplexMode: DuplexMode = settings?.duplex_mode || status?.duplex_mode || "single";

  const switchDuplexMode = useCallback(
    (nextMode: DuplexMode) => {
      const cur = settingsRef.current?.duplex_mode || statusRef.current?.duplex_mode || "single";
      if (cur === nextMode) return;
      pendingDuplexModeRef.current = nextMode;
      const sent = clientRef.current?.setDuplexMode(nextMode);
      if (!sent) {
        pendingDuplexModeRef.current = null;
        showToast("未连接到本地服务，推理模式未修改", 2200, { tone: "error" });
      }
    },
    [showToast],
  );

  const openMenu = (e?: React.MouseEvent) => {
    e?.preventDefault();
    window.myskyDesktop?.showHudMenu({
      recording: Boolean(settings?.record_session),
      active: canStopTask,
      duplexMode: currentDuplexMode,
    });
  };

  const onDragStart = (e: React.PointerEvent<HTMLElement>) => {
    if (e.button !== 0 || (e.target as HTMLElement).closest("button, input, form")) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    dragRef.current = {
      active: true,
      moved: false,
      startX: e.screenX,
      startY: e.screenY,
      lastX: e.screenX,
      lastY: e.screenY,
    };
  };

  const onDragMove = (e: React.PointerEvent<HTMLElement>) => {
    if (!dragRef.current.active) return;
    const total = Math.hypot(
      e.screenX - dragRef.current.startX,
      e.screenY - dragRef.current.startY,
    );
    if (!dragRef.current.moved && total > 4) dragRef.current.moved = true;
    if (dragRef.current.moved) {
      const dx = e.screenX - dragRef.current.lastX;
      const dy = e.screenY - dragRef.current.lastY;
      dragRef.current.lastX = e.screenX;
      dragRef.current.lastY = e.screenY;
      if (dx !== 0 || dy !== 0) window.myskyDesktop?.moveHudBy(dx, dy);
    }
  };

  const onDragEnd = (e: React.PointerEvent<HTMLElement>, onClick?: () => void) => {
    if (!dragRef.current.active) return;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    const moved = dragRef.current.moved;
    dragRef.current.active = false;
    dragRef.current.moved = false;
    if (!moved) onClick?.();
  };

  const engineState = status?.state || "idle";
  const mood = !connected
    ? "offline"
    : confirmReq
      ? "confirm"
      : voiceActive
        ? "listening"
        : engineState === "waiting_user"
          ? "waiting"
          : status?.active || hasPendingStart
            ? "running"
            : "idle";

  const noticeText = notice
    ? humanizeNoticeText(notice.text, { ok: notice.ok, kind: notice.kind }) || notice.text
    : "";
  const briefText = livePartial
    ? livePartial
    : toastText
      ? toastText
      : lastRecognized
        ? lastRecognized
        : engineState === "waiting_user"
          ? "等待回复"
          : status?.active
            ? noticeText || "处理中…"
            : hasPendingStart
              ? "发送中…"
              : voiceActive
                ? voiceHint || "聆听中"
                : "";

  const expandedVoiceText = livePartial || toastText || lastRecognized || voiceHint || "聆听中";
  const showNoticeSheet = Boolean(
    isOpen &&
      !confirmReq &&
      !dispatchError &&
      notice &&
      (notice.kind === "ask" || notice.kind === "error" || (!voiceActive && status?.active)),
  );
  const showExpandedToast = Boolean(
    isOpen &&
      !confirmReq &&
      !dispatchError &&
      !voiceActive &&
      toastText &&
      (!showNoticeSheet || toastText !== noticeText),
  );
  const micDisabled = !connected || (!voiceActive && settings?.voice_channel === "off");

  return (
    <div className="ms-stage" onContextMenu={openMenu}>
      <div ref={stackRef} className="ms-stack">
        {isOpen && confirmReq && (
          <div className="ms-sheet confirm">
            <div className="ms-sheet-title">
              需要确认 · {humanizeNoticeText(confirmReq.describe) || confirmReq.describe}
            </div>
            {confirmReq.reason && (
              <div className="ms-sheet-sub">{humanizeNoticeText(confirmReq.reason)}</div>
            )}
            <div className="ms-confirm-actions">
              <button
                ref={rejectRef}
                type="button"
                className="ms-btn ghost"
                onClick={() => replyConfirm(confirmReq.request_id, false)}
              >
                拒绝 (N)
              </button>
              <button
                type="button"
                className="ms-btn primary"
                onClick={() => replyConfirm(confirmReq.request_id, true)}
              >
                允许 (Y)
              </button>
            </div>
          </div>
        )}

        {isOpen && !confirmReq && dispatchError && (
          <div className="ms-sheet error dismissible" role="alert">
            <span className="ms-whisper-text">
              {humanizeNoticeText(dispatchError, { ok: false, kind: "error" })}
            </span>
            <button
              type="button"
              className="ms-sheet-close"
              title="关闭提示"
              onClick={() => setDispatchError("")}
            >
              <DismissGlyph size={10} />
            </button>
          </div>
        )}

        {showNoticeSheet && notice && (
          <div
            className={`ms-sheet whisper ${notice.kind} ${notice.kind === "error" ? "dismissible" : ""}`}
          >
            <span className="ms-whisper-text">{noticeText}</span>
            {notice.kind === "error" && (
              <button
                type="button"
                className="ms-sheet-close"
                title="关闭提示"
                onClick={() => {
                  setNotice(null);
                  clearToast();
                }}
              >
                <DismissGlyph size={10} />
              </button>
            )}
          </div>
        )}

        {showExpandedToast && (
          <div
            className={`ms-sheet whisper ${toastTone} dismissible`}
            role={toastTone === "error" ? "alert" : "status"}
          >
            <span className="ms-whisper-text">{toastText}</span>
            <button type="button" className="ms-sheet-close" title="关闭提示" onClick={clearToast}>
              <DismissGlyph size={10} />
            </button>
          </div>
        )}

        {isOpen && !confirmReq && !dispatchError && voiceActive && (
          <div className="ms-sheet whisper voice">
            <LevelBars level={audioLevel} connecting={micStarting && !micOn} />
            <span className="ms-whisper-text">{expandedVoiceText}</span>
          </div>
        )}

        {isOpen ? (
          <div
            className={`ms-pill expanded ${mood}`}
            onPointerDown={onDragStart}
            onPointerMove={onDragMove}
            onPointerUp={(e) => onDragEnd(e)}
          >
            <span className={`ms-dot ${mood}`} />
            <button
              type="button"
              className={`ms-mode-chip ${currentDuplexMode === "dual" ? "dual" : "single"}`}
              onClick={() => switchDuplexMode(currentDuplexMode === "dual" ? "single" : "dual")}
              disabled={!connected}
              title={
                currentDuplexMode === "dual"
                  ? "当前：双脑协作模式（点击切换单模型 AURA）"
                  : "当前：单模型 AURA 默认（点击切换双脑模式）"
              }
            >
              {currentDuplexMode === "dual" ? "双脑" : "单模"}
            </button>
            <form
              className="ms-form"
              onSubmit={(e) => {
                e.preventDefault();
                submitGoal();
              }}
            >
              <input
                ref={inputRef}
                className="ms-input"
                value={input}
                onChange={(e) => {
                  setInput(e.target.value);
                  if (dispatchError) setDispatchError("");
                  if (notice?.kind === "error") setNotice(null);
                  if (toastText) clearToast();
                }}
                placeholder={
                  engineState === "waiting_user"
                    ? "补充说明，回车继续…"
                    : status?.active
                      ? "中途改指令…"
                      : "输入指令，回车执行…"
                }
                disabled={!connected}
              />
              {canStopTask && (
                <button
                  type="button"
                  className="ms-icon-btn danger"
                  title="停止"
                  onClick={() => stopAll("user")}
                >
                  <HaltGlyph />
                </button>
              )}
              <button
                type="button"
                className={`ms-icon-btn ${voiceActive ? "recording" : ""}`}
                onClick={() => void toggleVoice()}
                disabled={micDisabled}
                title={voiceActive ? "关闭麦克风" : "语音输入"}
              >
                <VoiceGlyph size={14} />
              </button>
              {input.trim() ? (
                <button type="submit" className="ms-send-btn" disabled={!connected} title="发送">
                  <SubmitGlyph size={13} />
                </button>
              ) : (
                <>
                  <button
                    type="button"
                    className="ms-icon-btn subtle"
                    onClick={openMenu}
                    onContextMenu={openMenu}
                    title="更多选项（设置 / 置顶 / 录制 / 退出）"
                  >
                    <MenuGlyph size={14} />
                  </button>
                  {!confirmReq && (
                    <button
                      type="button"
                      className="ms-icon-btn subtle"
                      onClick={() => collapseHud()}
                      title="收起 (Esc)"
                    >
                      <DismissGlyph size={11} />
                    </button>
                  )}
                </>
              )}
            </form>
          </div>
        ) : (
          <div
            className={`ms-pill collapsed ${isCollapsedActive ? "active-bar" : "compact"} ${mood}`}
            onPointerDown={onDragStart}
            onPointerMove={onDragMove}
            onPointerUp={(e) =>
              onDragEnd(e, () => {
                expandHud({ focus: true });
                scheduleDomFocus(() => inputRef.current?.focus(), 60);
              })
            }
            title="点击输入 · 拖动移动 · 右键菜单"
          >
            {voiceActive ? (
              <LevelBars level={audioLevel} connecting={micStarting && !micOn} />
            ) : (status?.active && engineState === "running") || hasPendingStart ? (
              <span className="ms-spinner" aria-hidden="true" />
            ) : (
              <span className={`ms-dot ${mood}`} />
            )}

            {isCollapsedActive ? (
              <>
                <span className="ms-live-text">{briefText}</span>
                {canStopTask ? (
                  <button
                    type="button"
                    className="ms-mini-act danger"
                    onClick={() => stopAll("user")}
                    title="停止"
                  >
                    <HaltGlyph />
                  </button>
                ) : voiceActive ? (
                  <button
                    type="button"
                    className="ms-mini-act"
                    onClick={() => void toggleVoice()}
                    title="闭麦"
                  >
                    <DismissGlyph size={11} />
                  </button>
                ) : (
                  <button
                    type="button"
                    className="ms-mic-trigger"
                    onClick={() => void toggleVoice()}
                    disabled={micDisabled}
                    title="语音输入"
                  >
                    <VoiceGlyph size={14} />
                  </button>
                )}
              </>
            ) : (
              <>
                <span className="ms-divider" />
                <button
                  type="button"
                  className="ms-mic-trigger"
                  onClick={() => void toggleVoice()}
                  disabled={micDisabled}
                  title="语音输入"
                >
                  <VoiceGlyph size={14} />
                </button>
              </>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
