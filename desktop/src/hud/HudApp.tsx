import React, { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { cancelSpeech, speakText } from "../shared/audio";
import { MySkyHudClient, resolveBrowserDaemonConfig } from "../shared/client";
import {
  BARGE_IN_DRAFT_HINT,
  BARGE_IN_VOICE_HINT,
  humanizeNoticeText,
  STEER_SENT_TOAST,
} from "../shared/copy";
import type {
  ConfirmRequest,
  HudStatus,
  NoticeItem,
  OverlayCaptionPayload,
  TraceEvent,
  UiSettings,
} from "../shared/types";
import {
  deriveOverlayCaption,
  extractOverlayActionFromTrace,
  overlayCaptionsEqual,
} from "../overlay/overlayHelpers";
import {
  classifyHudKeyAction,
  computeHudLayout,
  decideTextSubmitRoute,
  deriveBriefText,
  deriveHudMood,
  deriveHudVisualTone,
  formatNativeAvCapability,
  HUD_MOTION_TIMINGS,
  isPointInHudRegions,
  rememberBoundedId,
  sanitizeHudNoticeText,
} from "./hudHelpers";
import { HudPill } from "./HudPill";
import { HudSheets } from "./HudSheets";
import { useHudVoice } from "./useHudVoice";

export function HudApp() {
  const [connected, setConnected] = useState(false);
  const [status, setStatus] = useState<HudStatus | null>(null);
  const [settings, setSettings] = useState<UiSettings | null>(null);
  const [confirmReq, setConfirmReq] = useState<ConfirmRequest | null>(null);
  const [notice, setNotice] = useState<NoticeItem | null>(null);
  const [expanded, setExpanded] = useState(false);
  const [input, setInput] = useState("");
  const [dispatchError, setDispatchError] = useState("");
  const [ttsSpeaking, setTtsSpeaking] = useState(false);
  const [toastText, setToastText] = useState("");
  const [toastTone, setToastTone] = useState<"info" | "warn" | "error">("info");
  const [hasPendingStart, setHasPendingStart] = useState(false);
  const [captionNotice, setCaptionNotice] = useState<NoticeItem | null>(null);
  const [overlayEnabled, setOverlayEnabled] = useState(() =>
    Boolean(typeof window !== "undefined" && window.myskyDesktop?.sendOverlayEvent),
  );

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
  const shrinkTimerRef = useRef<number | null>(null);
  const pendingShrinkRef = useRef<boolean>(false);
  const expandRafRef = useRef<number | null>(null);
  const domFocusTimerRef = useRef<number | null>(null);
  const focusEpochRef = useRef<number>(0);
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
  const hasCollapsedActiveRef = useRef(false);
  const hasCollapsedAlertRef = useRef(false);
  const ttsSpeakingRef = useRef(ttsSpeaking);
  const pendingRecChangeRef = useRef<boolean | null>(null);
  const lastLayoutRef = useRef<{ expanded: boolean; width: number; height: number } | null>(null);
  const dragRef = useRef({ active: false, moved: false, startX: 0, startY: 0, lastX: 0, lastY: 0 });
  const hudIgnoreMouseRef = useRef<boolean | null>(true);
  const lastPointerRef = useRef<{ x: number; y: number } | null>(null);
  const toastTimerRef = useRef<number | null>(null);
  const idleNoticeTimerRef = useRef<number | null>(null);
  const captionNoticeTimerRef = useRef<number | null>(null);
  const lastOverlayCaptionRef = useRef<OverlayCaptionPayload | null>(null);
  const clearBargeInRef = useRef<() => void>(() => {});
  const toggleVoiceRef = useRef<() => Promise<void>>(async () => {});
  const handleVoiceSettingsChangeRef = useRef<(prev: UiSettings, next: UiSettings) => void>(
    () => {},
  );

  statusRef.current = status;
  settingsRef.current = settings;
  confirmReqRef.current = confirmReq;
  expandedRef.current = expanded;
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

  const setHudMouseIgnore = useCallback((ignore: boolean, force = false) => {
    const desktop = window.myskyDesktop;
    if (!desktop?.setHudIgnoreMouse) return;
    if (!force && hudIgnoreMouseRef.current === ignore) return;
    hudIgnoreMouseRef.current = ignore;
    desktop.setHudIgnoreMouse(ignore);
  }, []);

  const syncMousePassthrough = useCallback(
    (clientX?: number, clientY?: number, force = false) => {
      if (!window.myskyDesktop?.setHudIgnoreMouse) return;
      if (dragRef.current.active) {
        setHudMouseIgnore(false, force);
        return;
      }
      const pt =
        typeof clientX === "number" && typeof clientY === "number"
          ? { x: clientX, y: clientY }
          : lastPointerRef.current;
      if (!pt || !stackRef.current) {
        setHudMouseIgnore(true, force);
        return;
      }
      const rects = Array.from(stackRef.current.querySelectorAll(".ms-pill, .ms-sheet")).map(
        (el) => el.getBoundingClientRect(),
      );
      setHudMouseIgnore(!isPointInHudRegions(pt.x, pt.y, rects), force);
    },
    [setHudMouseIgnore],
  );

  const clearShrinkTimer = useCallback(() => {
    if (shrinkTimerRef.current !== null) {
      window.clearTimeout(shrinkTimerRef.current);
      shrinkTimerRef.current = null;
    }
    pendingShrinkRef.current = false;
  }, []);

  const clearExpandRaf = useCallback(() => {
    if (expandRafRef.current !== null) {
      window.cancelAnimationFrame(expandRafRef.current);
      expandRafRef.current = null;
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
    (opts?: { focus?: boolean; immediate?: boolean; afterOpen?: () => void }) => {
      clearShrinkTimer();
      clearExpandRaf();
      const epoch = ++focusEpochRef.current;

      const finishOpen = () => {
        if (focusEpochRef.current !== epoch) return;
        expandedRef.current = true;
        setExpanded(true);
        if (opts?.afterOpen) {
          expandRafRef.current = window.requestAnimationFrame(() => {
            expandRafRef.current = null;
            if (focusEpochRef.current !== epoch) return;
            opts.afterOpen?.();
          });
        }
      };

      const desktop = window.myskyDesktop;
      const alreadyExpandedWindow = Boolean(lastLayoutRef.current?.expanded);
      if (alreadyExpandedWindow || opts?.immediate || !desktop?.setHudLayoutAsync) {
        expandedRef.current = true;
        setExpanded(true);
        if (opts?.focus) {
          desktop?.focusHud({ epoch });
        }
        if (opts?.afterOpen) {
          expandRafRef.current = window.requestAnimationFrame(() => {
            expandRafRef.current = null;
            if (focusEpochRef.current !== epoch) return;
            opts.afterOpen?.();
          });
        }
        return;
      }

      // Pre-expand the transparent Electron window FIRST while the pill remains visually
      // anchored at its exact collapsed bottom-right pixels, then morph smoothly at 60-120fps.
      const hasCapabilityBadge =
        Boolean(formatNativeAvCapability(statusRef.current)) && !confirmReqRef.current;
      const preLayout = computeHudLayout({
        isOpen: true,
        isCollapsedActive: false,
        measuredHeight: hasCapabilityBadge ? 78 : 44,
        hasCapabilityBadge,
      });
      lastLayoutRef.current = preLayout;
      void desktop
        .setHudLayoutAsync({
          ...preLayout,
          focus: Boolean(opts?.focus),
          epoch,
        })
        .then((applied) => {
          if (!applied || focusEpochRef.current !== epoch) return;
          expandRafRef.current = window.requestAnimationFrame(() => {
            expandRafRef.current = null;
            finishOpen();
          });
        })
        .catch(() => {
          finishOpen();
        });
    },
    [clearExpandRaf, clearShrinkTimer],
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
    (releaseDelayMs: number = HUD_MOTION_TIMINGS.windowShrinkDelayMs) => {
      clearDomFocusTimer();
      clearShrinkTimer();
      clearExpandRaf();
      const epoch = ++focusEpochRef.current;
      inputRef.current?.blur();
      expandedRef.current = false;
      setExpanded(false);
      const desktop = window.myskyDesktop;
      if (releaseDelayMs <= 0) {
        const collapsedAlert = hasCollapsedAlertRef.current;
        const measuredHeight =
          collapsedAlert && stackRef.current
            ? Math.ceil(stackRef.current.getBoundingClientRect().height)
            : 38;
        const target = computeHudLayout({
          isOpen: false,
          isCollapsedActive: hasCollapsedActiveRef.current,
          hasCollapsedAlert: collapsedAlert,
          measuredHeight,
        });
        lastLayoutRef.current = target;
        desktop?.setHudLayout({ ...target, releaseFocus: true, yieldToExternal: true, epoch });
        desktop?.releaseFocus({ yieldToExternal: true, epoch });
        syncMousePassthrough();
        return;
      }

      // Keep the expanded transparent canvas open while the pill glides smoothly back to
      // collapsed width, then update click-through and yield macOS focus once settled.
      pendingShrinkRef.current = true;
      shrinkTimerRef.current = window.setTimeout(() => {
        shrinkTimerRef.current = null;
        pendingShrinkRef.current = false;
        if (
          focusEpochRef.current !== epoch ||
          expandedRef.current ||
          confirmReqRef.current
        ) {
          return;
        }
        syncMousePassthrough();
        const collapsedAlert = hasCollapsedAlertRef.current;
        const measuredHeight =
          collapsedAlert && stackRef.current
            ? Math.ceil(stackRef.current.getBoundingClientRect().height)
            : 38;
        const target = computeHudLayout({
          isOpen: false,
          isCollapsedActive: hasCollapsedActiveRef.current,
          hasCollapsedAlert: collapsedAlert,
          measuredHeight,
        });
        lastLayoutRef.current = target;
        if (desktop?.setHudLayoutAsync) {
          void desktop.setHudLayoutAsync({ ...target, releaseFocus: true, epoch });
        } else {
          desktop?.setHudLayout({ ...target, releaseFocus: true, epoch });
          desktop?.releaseFocus({ ifCollapsed: true, epoch });
        }
      }, releaseDelayMs);
    },
    [clearDomFocusTimer, clearExpandRaf, clearShrinkTimer, syncMousePassthrough],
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

  const clearPendingConfirmTimer = useCallback((requestId?: string) => {
    const pending = pendingConfirmTimerRef.current;
    if (!pending) return;
    if (requestId && pending.requestId !== requestId) return;
    window.clearTimeout(pending.timer);
    pendingConfirmTimerRef.current = null;
  }, []);

  const clearCaptionNotice = useCallback(() => {
    if (captionNoticeTimerRef.current !== null) {
      window.clearTimeout(captionNoticeTimerRef.current);
      captionNoticeTimerRef.current = null;
    }
    setCaptionNotice(null);
  }, []);

  const submitSteer = useCallback(
    (text: string, steerOpts?: { isManualText?: boolean }): boolean => {
      const clean = text.trim();
      if (!clean || !clientRef.current) return false;
      const isManualText = Boolean(steerOpts?.isManualText);
      stopSpeech();
      setDispatchError("");
      setNotice((prev) => (prev?.kind === "error" ? null : prev));
      clearToast();
      clearCaptionNotice();
      if (!clientRef.current.isConnected()) {
        expandHud();
        setDispatchError("连接已断开，指令未发送。");
        return false;
      }
      // Always yield Electron app focus synchronously (including when triggered by voice while
      // collapsed, in case Trace or Settings currently holds macOS focus) before steering.
      collapseHud(0);
      const sent = clientRef.current.steerGoal(clean);
      if (!sent) {
        expandHud({ focus: true });
        setDispatchError("连接已断开，指令未发送。");
        return false;
      }
      clearBargeInRef.current();
      if (isManualText) {
        setInput("");
        showToast(STEER_SENT_TOAST, 2000, { tone: "info" });
      }
      return true;
    },
    [clearCaptionNotice, clearToast, collapseHud, expandHud, showToast, stopSpeech],
  );

  const submitGoal = useCallback(
    (rawText?: string) => {
      const text = (rawText ?? inputRef.current?.value ?? "").trim();
      const isManualText = rawText === undefined;
      const route = decideTextSubmitRoute({
        text,
        statusActive: Boolean(statusRef.current?.active),
      });
      if (route === "ignore" || !clientRef.current) return;
      if (route === "steer") {
        submitSteer(text, { isManualText });
        return;
      }
      stopSpeech();
      setDispatchError("");
      setNotice((prev) => (prev?.kind === "error" ? null : prev));
      if (isManualText) clearToast();
      clearCaptionNotice();
      if (!clientRef.current.isConnected()) {
        expandHud();
        setDispatchError("连接已断开，指令未发送。");
        return;
      }
      // Always yield Electron app focus synchronously before starting (including voice triggers
      // while collapsed, when Trace or Settings may hold focus) so Step 1 sees the target app.
      collapseHud(0);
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
    [clearCaptionNotice, clearToast, collapseHud, expandHud, stopSpeech, submitSteer],
  );

  const stopTaskCore = useCallback(
    (reason: string): boolean => {
      const pending = pendingStartRef.current;
      const shouldScopePending = Boolean(pending && !statusRef.current?.active);
      clearPendingStart();
      stopSpeech();
      clearPendingConfirmTimer();
      clearCaptionNotice();
      lastOverlayCaptionRef.current = null;
      window.myskyDesktop?.sendOverlayEvent?.({ type: "overlay.reset" });
      setNotice((prev) => (prev?.kind === "ask" || prev?.kind === "error" ? null : prev));
      return Boolean(
        clientRef.current?.stopGoal(
          reason,
          shouldScopePending && pending ? { cancelReqId: pending.reqId } : undefined,
        ),
      );
    },
    [clearCaptionNotice, clearPendingConfirmTimer, clearPendingStart, stopSpeech],
  );

  const statusActive = Boolean(status?.active);
  const statusBargeIn = Boolean(status?.barge_in);
  const statusRunId = status?.run_id;
  const statusStopEpoch = status?.stop_epoch;
  const isRunning = Boolean(status?.active && status?.state === "running");
  const voice = useHudVoice({
    clientRef,
    statusRef,
    settingsRef,
    ttsSpeakingRef,
    inputRef,
    statusActive,
    statusBargeIn,
    statusRunId,
    statusStopEpoch,
    isRunning,
    ttsSpeaking,
    stopSpeech,
    stopTaskCore,
    submitGoal,
    steerGoal: submitSteer,
    expandHud,
    scheduleDomFocus,
    clearToast,
    showToast,
    setInput,
    setDispatchError,
    setNotice,
  });

  const {
    micOn,
    micStarting,
    drainingReopen,
    micOnRef,
    micStartingRef,
    bargeInActive,
    audioLevel,
    voiceHint,
    livePartial,
    lastRecognized,
    voiceActive,
    voicePhase,
    teardownAudio,
    toggleVoice,
    handleVoiceSettingsChange,
    resetForStop,
    clearBargeInState,
    resumeBargeInIfIdleSpeech,
    cleanupVoice,
  } = voice;
  const overlayHandlesCaption = Boolean(
    window.myskyDesktop?.sendOverlayEvent && overlayEnabled && !confirmReq,
  );
  const handleToggleVoice = useCallback(async () => {
    const turningOn = !micOnRef.current && !micStartingRef.current;
    const canCollapseForVoice =
      turningOn &&
      overlayHandlesCaption &&
      !confirmReqRef.current &&
      settingsRef.current?.voice_channel !== "off";
    if (canCollapseForVoice && expandedRef.current) {
      collapseHud();
    }
    await toggleVoice();
  }, [collapseHud, micOnRef, micStartingRef, overlayHandlesCaption, toggleVoice]);

  clearBargeInRef.current = clearBargeInState;
  toggleVoiceRef.current = handleToggleVoice;
  handleVoiceSettingsChangeRef.current = handleVoiceSettingsChange;

  const stopAll = useCallback(
    (reason: string, opts?: { keepMic?: boolean }): boolean => {
      resetForStop(opts);
      return stopTaskCore(reason);
    },
    [resetForStop, stopTaskCore],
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

  const isBargeIn = Boolean(status?.active && (status?.barge_in || bargeInActive));
  const canStopTask = Boolean(status?.active || hasPendingStart);
  const tracePassthrough = Boolean(
    connected &&
      status?.active &&
      status?.state === "running" &&
      !isBargeIn &&
      !confirmReq,
  );
  const isOpen = expanded || Boolean(confirmReq);

  useEffect(() => {
    window.myskyDesktop?.setTracePassthrough?.(tracePassthrough);
  }, [tracePassthrough]);

  useEffect(() => {
    return () => {
      window.myskyDesktop?.setTracePassthrough?.(false);
    };
  }, []);
  const hasCollapsedActive =
    canStopTask ||
    isBargeIn ||
    Boolean(toastText) ||
    (!overlayHandlesCaption && (voiceActive || Boolean(livePartial) || Boolean(lastRecognized)));
  hasCollapsedActiveRef.current = hasCollapsedActive;
  const hasCollapsedAlert = Boolean(
    !isOpen && toastTone === "error" && toastText && !confirmReq && !dispatchError,
  );
  hasCollapsedAlertRef.current = hasCollapsedAlert;
  const isCollapsedActive = !isOpen && hasCollapsedActive;
  const nativeAvCapability = formatNativeAvCapability(status);
  const hasCapabilityBadge = Boolean(nativeAvCapability) && !confirmReq;

  const syncLayout = useCallback(() => {
    const desktop = window.myskyDesktop;
    if (!desktop?.setHudLayout && !desktop?.setHudLayoutAsync) return;
    if (isOpen || hasCollapsedAlert) {
      clearShrinkTimer();
    } else if (pendingShrinkRef.current) {
      return;
    }
    const measuredHeight = stackRef.current
      ? Math.ceil(stackRef.current.getBoundingClientRect().height)
      : 44;
    const next = computeHudLayout({
      isOpen,
      isCollapsedActive,
      measuredHeight,
      hasCapabilityBadge,
      hasCollapsedAlert,
    });
    const prev = lastLayoutRef.current;
    if (
      prev &&
      prev.width === next.width &&
      prev.height === next.height &&
      prev.expanded === next.expanded
    ) {
      return;
    }

    // When shrinking from collapsed active-bar -> compact, wait for the 205ms CSS glide
    // to finish before tightening the transparent window bounds.
    if (!isOpen && prev && !prev.expanded && next.width < prev.width) {
      const epoch = focusEpochRef.current;
      pendingShrinkRef.current = true;
      shrinkTimerRef.current = window.setTimeout(() => {
        shrinkTimerRef.current = null;
        pendingShrinkRef.current = false;
        if (focusEpochRef.current !== epoch || expandedRef.current || confirmReqRef.current) {
          return;
        }
        const collapsedAlert = hasCollapsedAlertRef.current;
        const settledHeight =
          collapsedAlert && stackRef.current
            ? Math.ceil(stackRef.current.getBoundingClientRect().height)
            : 38;
        const settled = computeHudLayout({
          isOpen: false,
          isCollapsedActive: hasCollapsedActiveRef.current,
          hasCollapsedAlert: collapsedAlert,
          measuredHeight: settledHeight,
        });
        lastLayoutRef.current = settled;
        if (desktop.setHudLayoutAsync) {
          void desktop.setHudLayoutAsync({ ...settled, releaseFocus: false, epoch });
        } else {
          desktop.setHudLayout({ ...settled, releaseFocus: false, epoch });
        }
      }, HUD_MOTION_TIMINGS.windowShrinkDelayMs);
      return;
    }

    lastLayoutRef.current = next;
    const epoch = focusEpochRef.current;
    const payload = { ...next, releaseFocus: false, epoch };
    if (desktop.setHudLayoutAsync && !(confirmReq && !prev?.expanded)) {
      void desktop.setHudLayoutAsync(payload);
    } else {
      desktop.setHudLayout(payload);
    }
  }, [
    clearShrinkTimer,
    confirmReq,
    hasCapabilityBadge,
    hasCollapsedAlert,
    isCollapsedActive,
    isOpen,
  ]);

  useLayoutEffect(() => {
    syncLayout();
    syncMousePassthrough();
  }, [
    syncLayout,
    syncMousePassthrough,
    notice,
    voiceHint,
    toastText,
    toastTone,
    dispatchError,
    status?.state,
    status?.barge_in,
    status?.action_format,
    status?.native_audio_stream,
    status?.video_stream_fps,
    bargeInActive,
    drainingReopen,
  ]);

  useEffect(() => {
    if (!window.myskyDesktop?.setHudIgnoreMouse) return;
    const onPointerTrack = (ev: MouseEvent) => {
      lastPointerRef.current = { x: ev.clientX, y: ev.clientY };
      syncMousePassthrough(ev.clientX, ev.clientY);
    };
    const onPointerLeave = () => {
      lastPointerRef.current = null;
      syncMousePassthrough();
    };
    const onPointerCancel = () => {
      dragRef.current.active = false;
      dragRef.current.moved = false;
      syncMousePassthrough();
    };
    const onWindowBlur = () => {
      hudIgnoreMouseRef.current = null;
    };
    const offSyncMouse = window.myskyDesktop?.onSyncMousePassthrough?.((pt) => {
      hudIgnoreMouseRef.current = null;
      if (pt && pt.inside && typeof pt.clientX === "number" && typeof pt.clientY === "number") {
        lastPointerRef.current = { x: pt.clientX, y: pt.clientY };
        syncMousePassthrough(pt.clientX, pt.clientY, true);
      } else {
        lastPointerRef.current = null;
        syncMousePassthrough(undefined, undefined, true);
      }
    });
    window.addEventListener("mousemove", onPointerTrack, { passive: true });
    window.addEventListener("pointermove", onPointerTrack, { passive: true });
    window.addEventListener("pointerdown", onPointerTrack, { passive: true });
    window.addEventListener("pointerup", onPointerTrack, { passive: true });
    window.addEventListener("pointercancel", onPointerCancel, { passive: true });
    window.addEventListener("blur", onWindowBlur);
    document.documentElement.addEventListener("mouseleave", onPointerLeave, { passive: true });
    return () => {
      offSyncMouse?.();
      window.removeEventListener("mousemove", onPointerTrack);
      window.removeEventListener("pointermove", onPointerTrack);
      window.removeEventListener("pointerdown", onPointerTrack);
      window.removeEventListener("pointerup", onPointerTrack);
      window.removeEventListener("pointercancel", onPointerCancel);
      window.removeEventListener("blur", onWindowBlur);
      document.documentElement.removeEventListener("mouseleave", onPointerLeave);
    };
  }, [syncMousePassthrough]);

  useEffect(() => {
    if ((!isOpen && !hasCollapsedAlert) || !stackRef.current || typeof ResizeObserver === "undefined") {
      return;
    }
    const ro = new ResizeObserver(() => syncLayout());
    ro.observe(stackRef.current);
    return () => ro.disconnect();
  }, [hasCollapsedAlert, isOpen, syncLayout]);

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

  useEffect(() => {
    let mounted = true;
    let client: MySkyHudClient | null = null;

    const clearConfirmUi = () => {
      clearPendingConfirmTimer();
      repliedConfirmRef.current = null;
      confirmReqRef.current = null;
      setConfirmReq(null);
    };

    async function init() {
      const shellCfg = window.myskyDesktop ? await window.myskyDesktop.getConfig() : null;
      const fallback = resolveBrowserDaemonConfig();
      if (!mounted) return;
      if (typeof shellCfg?.overlayEnabled === "boolean") {
        setOverlayEnabled(shellCfg.overlayEnabled);
      }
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
              clearPendingStart();
              clearConfirmUi();
              clearCaptionNotice();
              lastOverlayCaptionRef.current = null;
              window.myskyDesktop?.sendOverlayEvent?.({ type: "overlay.reset" });
              teardownAudio({ graceful: false });
              setStatus(null);
              statusRef.current = null;
            }
          },
          onSnapshot: (st, cfgSettings) => {
            applyHudStatus(st, { resetBaseline: true });
            settingsRef.current = cfgSettings;
            setSettings(cfgSettings);
            if (!st.confirmation) clearConfirmUi();
          },
          onStatus: (st) => {
            if (st.confirmation && resolvedConfirmIdsRef.current.has(st.confirmation.request_id)) {
              return;
            }
            if (!applyHudStatus(st)) return;
            if (!st.confirmation) clearConfirmUi();
          },
          onSettings: (next) => {
            const prev = settingsRef.current;
            settingsRef.current = next;
            setSettings(next);
            if (prev) {
              handleVoiceSettingsChangeRef.current(prev, next);
            }
            if (
              pendingRecChangeRef.current !== null &&
              next.record_session === pendingRecChangeRef.current
            ) {
              const confirmed = next.record_session;
              pendingRecChangeRef.current = null;
              showToast(confirmed ? "已开启本地轨迹录制" : "已停止录制", 1800, { tone: "info" });
            }
          },
          onConfirmRequest: (req, st) => {
            if (
              req &&
              (resolvedConfirmIdsRef.current.has(req.request_id) ||
                repliedConfirmRef.current === req.request_id)
            ) {
              return;
            }
            if (st && !applyHudStatus(st)) return;
            clearPendingConfirmTimer();
            repliedConfirmRef.current = null;
            confirmReqRef.current = req;
            setConfirmReq(req);
            if (req) {
              expandHud({ focus: true, immediate: true });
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
            if (alreadyResolved) return;
            confirmReqRef.current = null;
            setConfirmReq(null);
            if (st) applyHudStatus(st);
          },
          onNotice: (item) => {
            setNotice(item);
            const friendly =
              humanizeNoticeText(item.text, { ok: item.ok, kind: item.kind }) || item.text;
            if (item.kind === "ask") {
              if (captionNoticeTimerRef.current !== null) {
                window.clearTimeout(captionNoticeTimerRef.current);
                captionNoticeTimerRef.current = null;
              }
              setCaptionNotice(item);
              expandHud();
              speakNotice(friendly);
            } else if (item.kind === "done") {
              if (captionNoticeTimerRef.current !== null) {
                window.clearTimeout(captionNoticeTimerRef.current);
                captionNoticeTimerRef.current = null;
              }
              setCaptionNotice(item);
              captionNoticeTimerRef.current = window.setTimeout(() => {
                captionNoticeTimerRef.current = null;
                setCaptionNotice((prev) => (prev?.id === item.id ? null : prev));
              }, 4200);
              showToast(friendly.slice(0, 36), 3200, { tone: "info" });
              speakNotice(friendly);
            } else if (item.kind === "error") {
              clearCaptionNotice();
              showToast(friendly.slice(0, 42), 3600, { tone: "error" });
            } else if (item.kind === "action" && item.ok === false) {
              showToast(friendly.slice(0, 36), 3200, { tone: "error" });
            }
          },
          onTraceEvent: (ev: TraceEvent) => {
            const overlayEvent = extractOverlayActionFromTrace(ev);
            if (overlayEvent) {
              window.myskyDesktop?.sendOverlayEvent?.(overlayEvent);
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
    const offStop = window.myskyDesktop?.onEmergencyStop((reason) => {
      stopAll(reason || "global_hotkey");
      showToast("已紧急停止", 2000, { tone: "warn" });
    });
    const offToggleVoice = window.myskyDesktop?.onToggleVoice?.(() => {
      void toggleVoiceRef.current();
    });
    const offOverlayEnabled = window.myskyDesktop?.onOverlayEnabled?.((enabled) => {
      setOverlayEnabled(Boolean(enabled));
    });

    return () => {
      mounted = false;
      offRec?.();
      offStop?.();
      offToggleVoice?.();
      offOverlayEnabled?.();
      if (toastTimerRef.current !== null) window.clearTimeout(toastTimerRef.current);
      if (idleNoticeTimerRef.current !== null) window.clearTimeout(idleNoticeTimerRef.current);
      if (captionNoticeTimerRef.current !== null) window.clearTimeout(captionNoticeTimerRef.current);
      lastOverlayCaptionRef.current = null;
      window.myskyDesktop?.sendOverlayEvent?.({ type: "overlay.reset" });
      clearShrinkTimer();
      clearExpandRaf();
      clearDomFocusTimer();
      clearPendingStart();
      clearPendingConfirmTimer();
      stopSpeech();
      cleanupVoice();
      if (clientRef.current === client) clientRef.current = null;
      client?.disconnect();
    };
  }, [
    applyHudStatus,
    cleanupVoice,
    clearCaptionNotice,
    clearDomFocusTimer,
    clearExpandRaf,
    clearPendingConfirmTimer,
    clearPendingStart,
    clearShrinkTimer,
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
  }, [collapseHud, confirmReq, micOnRef, micStartingRef, replyConfirm, stopAll]);

  const openMenu = (e?: React.MouseEvent) => {
    e?.preventDefault();
    // Native menu dismissal can restore click-through in main.cjs while pointer is outside;
    // force the next pointer event to re-sync authoritative state.
    hudIgnoreMouseRef.current = null;
    window.myskyDesktop?.showHudMenu({
      recording: Boolean(settings?.record_session),
      active: canStopTask,
    });
  };

  const onDragStart = (e: React.PointerEvent<HTMLElement>) => {
    if (e.button !== 0 || (e.target as HTMLElement).closest("button, input, form")) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    setHudMouseIgnore(false);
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
    lastPointerRef.current = { x: e.clientX, y: e.clientY };
    syncMousePassthrough(e.clientX, e.clientY);
    if (!moved) onClick?.();
  };

  const engineState = status?.state || "idle";
  const mood = deriveHudMood({
    connected,
    confirmReq,
    voiceActive,
    engineState,
    status,
    hasPendingStart,
    bargeInActive,
  });
  const visualTone = deriveHudVisualTone({
    connected,
    confirmReq,
    voiceActive,
    engineState,
    status,
    hasPendingStart,
    bargeInActive,
    dispatchError,
    noticeKind: notice?.kind ?? null,
    toastText,
    toastTone,
  });

  const noticeText = notice
    ? humanizeNoticeText(notice.text, { ok: notice.ok, kind: notice.kind }) || notice.text
    : "";
  const hudNoticeText = sanitizeHudNoticeText(noticeText, overlayHandlesCaption);
  const bargeInCopy = drainingReopen
    ? "上一句识别中，暂未收音…"
    : voiceHint === BARGE_IN_DRAFT_HINT
      ? BARGE_IN_DRAFT_HINT
      : BARGE_IN_VOICE_HINT;
  const briefText = deriveBriefText({
    livePartial,
    toastText,
    lastRecognized,
    engineState,
    statusActive: Boolean(status?.active),
    statusBargeIn: isBargeIn,
    bargeInText: bargeInCopy,
    noticeText: hudNoticeText,
    hasPendingStart,
    voiceActive,
    voiceHint,
    suppressVoiceTranscript: overlayHandlesCaption,
  });

  const expandedVoiceText =
    (!overlayHandlesCaption ? livePartial : "") ||
    (drainingReopen ? "上一句识别中，暂未收音…" : "") ||
    toastText ||
    (!overlayHandlesCaption ? lastRecognized : "") ||
    (isBargeIn ? voiceHint || BARGE_IN_VOICE_HINT : voiceHint) ||
    (overlayHandlesCaption && (voicePhase === "speaking" || Boolean(livePartial))
      ? "收音中"
      : "聆听中");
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
      (!showNoticeSheet || toastText !== hudNoticeText),
  );
  const micDisabled = !connected || (!voiceActive && settings?.voice_channel === "off");
  const captionNoticeText = captionNotice
    ? humanizeNoticeText(captionNotice.text, {
        ok: captionNotice.ok,
        kind: captionNotice.kind,
      }) || captionNotice.text
    : "";

  useEffect(() => {
    const sendOverlay = window.myskyDesktop?.sendOverlayEvent;
    if (!sendOverlay) return;
    if (!overlayEnabled) {
      lastOverlayCaptionRef.current = null;
      return;
    }
    const nextCaption = deriveOverlayCaption({
      voiceActive,
      voicePhase,
      isBargeIn,
      audioLevel,
      livePartial,
      lastRecognized,
      voiceHint,
      notice: captionNotice,
      noticeText: captionNoticeText,
      confirmOpen: Boolean(confirmReq),
    });
    if (overlayCaptionsEqual(lastOverlayCaptionRef.current, nextCaption)) {
      return;
    }
    lastOverlayCaptionRef.current = nextCaption;
    if (nextCaption) {
      sendOverlay({ type: "caption.update", caption: nextCaption });
    } else {
      sendOverlay({ type: "caption.clear" });
    }
  }, [
    audioLevel,
    captionNotice,
    captionNoticeText,
    confirmReq,
    isBargeIn,
    lastRecognized,
    livePartial,
    overlayEnabled,
    voiceActive,
    voiceHint,
    voicePhase,
  ]);

  return (
    <div className="ms-stage" onContextMenu={openMenu}>
      <div
        ref={stackRef}
        className="ms-stack"
        onTransitionEnd={() => syncMousePassthrough()}
        title={isOpen && nativeAvCapability ? nativeAvCapability.title : undefined}
      >
        {isOpen && !confirmReq && nativeAvCapability && (
          <div className="ms-sheet whisper ms-cap-badge" title={nativeAvCapability.title}>
            {nativeAvCapability.label}
          </div>
        )}

        <HudSheets
          isOpen={isOpen}
          confirmReq={confirmReq}
          rejectRef={rejectRef}
          onReplyConfirm={replyConfirm}
          dispatchError={dispatchError}
          onDismissDispatchError={() => setDispatchError("")}
          showNoticeSheet={showNoticeSheet}
          notice={notice}
          noticeText={hudNoticeText}
          onDismissNotice={() => {
            setNotice(null);
            clearToast();
            clearCaptionNotice();
          }}
          showExpandedToast={showExpandedToast}
          toastText={toastText}
          toastTone={toastTone}
          onClearToast={clearToast}
          voiceActive={voiceActive}
          voicePhase={voicePhase}
          micStarting={micStarting}
          drainingReopen={drainingReopen}
          micOn={micOn}
          audioLevel={audioLevel}
          expandedVoiceText={expandedVoiceText}
        />

        <HudPill
          isOpen={isOpen}
          isCollapsedActive={isCollapsedActive}
          mood={mood}
          visualTone={visualTone}
          engineState={engineState}
          statusActive={Boolean(status?.active)}
          hasPendingStart={hasPendingStart}
          connected={connected}
          confirmReq={confirmReq}
          canStopTask={canStopTask}
          voiceActive={voiceActive}
          voicePhase={voicePhase}
          micStarting={micStarting}
          drainingReopen={drainingReopen}
          micOn={micOn}
          micDisabled={micDisabled}
          audioLevel={audioLevel}
          briefText={briefText}
          input={input}
          inputRef={inputRef}
          onInputChange={(val) => {
            setInput(val);
            if (dispatchError) setDispatchError("");
            if (notice?.kind === "error") setNotice(null);
            if (toastText) clearToast();
          }}
          onSubmit={() => submitGoal()}
          onStop={() => stopAll("user")}
          onToggleVoice={() => void handleToggleVoice()}
          onOpenMenu={openMenu}
          onCollapse={() => {
            resumeBargeInIfIdleSpeech();
            collapseHud();
          }}
          onExpandCollapsed={() => {
            expandHud({
              focus: true,
              afterOpen: () => {
                inputRef.current?.focus({ preventScroll: true });
                if (document.activeElement !== inputRef.current) {
                  scheduleDomFocus(() => inputRef.current?.focus({ preventScroll: true }), 24);
                }
              },
            });
          }}
          onDragStart={onDragStart}
          onDragMove={onDragMove}
          onDragEnd={onDragEnd}
        />
      </div>
    </div>
  );
}
