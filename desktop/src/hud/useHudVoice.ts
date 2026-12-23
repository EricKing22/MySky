import type React from "react";
import { useCallback, useEffect, useRef, useState } from "react";
import { MicStreamCapture } from "../shared/audio";
import {
  DEFAULT_AUDIO_PARTIAL_INTERVAL_MS,
  LOCAL_AUDIO_PARTIAL_INTERVAL_MS,
  type AudioFinalPayload,
  type AudioStreamHandle,
  type MySkyHudClient,
} from "../shared/client";
import {
  BARGE_IN_DRAFT_HINT,
  BARGE_IN_VOICE_HINT,
  isEmergencyStopUtterance,
  isIdleVoiceNoise,
  STEER_APPLIED_TOAST,
} from "../shared/copy";
import type { HudStatus, NoticeItem, UiSettings, VoiceChannel } from "../shared/types";
import {
  decideSpeechStartAction,
  decideVoiceFinalRoute,
  decideVoiceSettingsChangeAction,
  deriveVoiceActivityPhase,
  formatAudioFinalErrorToast,
  isConflictingStopPreviewFinal,
  isUnpromotedStreamingInitStatus,
  MAX_TRACKED_UTTERANCE_IDS,
  mergeUtteranceChunk,
  quantizeAudioLevel,
  rememberBoundedId,
  shouldClearLocalBargeInOnStatus,
  shouldDispatchPartialSteer,
  shouldResumeBargeInOnTeardown,
  updateUtteranceStopPreview,
  UTTERANCE_CHUNK_TTL_MS,
  VOICE_SPEECH_HOLD_MS,
  VOICE_SPEECH_RMS_THRESHOLD,
  type BargeInHoldReason,
  type PendingUtterance,
  type UtteranceStopPreview,
} from "./hudHelpers";

export interface UseHudVoiceOptions {
  clientRef: React.MutableRefObject<MySkyHudClient | null>;
  statusRef: React.MutableRefObject<HudStatus | null>;
  settingsRef: React.MutableRefObject<UiSettings | null>;
  ttsSpeakingRef: React.MutableRefObject<boolean>;
  inputRef: React.MutableRefObject<HTMLInputElement | null>;
  statusActive: boolean;
  statusBargeIn: boolean;
  statusRunId?: number;
  statusStopEpoch?: number;
  isRunning: boolean;
  ttsSpeaking: boolean;
  stopSpeech: () => void;
  stopTaskCore: (reason: string) => boolean;
  submitGoal: (rawText?: string) => void;
  steerGoal: (text: string) => boolean;
  expandHud: (opts?: { focus?: boolean }) => void;
  scheduleDomFocus: (fn: () => void, delayMs?: number) => void;
  clearToast: () => void;
  showToast: (text: string, ms?: number, opts?: { tone?: "info" | "warn" | "error" }) => void;
  setInput: React.Dispatch<React.SetStateAction<string>>;
  setDispatchError: React.Dispatch<React.SetStateAction<string>>;
  setNotice: React.Dispatch<React.SetStateAction<NoticeItem | null>>;
  onVoiceError?: (text: string) => void;
}

export function useHudVoice(opts: UseHudVoiceOptions) {
  const {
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
    steerGoal,
    expandHud,
    scheduleDomFocus,
    clearToast,
    showToast,
    setInput,
    setDispatchError,
    setNotice,
    onVoiceError,
  } = opts;

  const [micOn, setMicOn] = useState(false);
  const [micStarting, setMicStarting] = useState(false);
  const [drainingReopen, setDrainingReopen] = useState(false);
  const [audioLevel, setAudioLevel] = useState(0);
  const [voiceHint, setVoiceHint] = useState("");
  const [livePartial, setLivePartial] = useState("");
  const [lastRecognized, setLastRecognized] = useState("");
  const [bargeInActive, setBargeInActive] = useState(false);
  const [userSpeaking, setUserSpeaking] = useState(false);

  const micOnRef = useRef(micOn);
  const micStartingRef = useRef(micStarting);
  const drainingReopenRef = useRef(drainingReopen);
  const bargeInActiveRef = useRef(bargeInActive);
  const bargeInRunIdRef = useRef<number | null>(null);
  const bargeInHoldReasonRef = useRef<BargeInHoldReason | null>(null);
  const prevBackendBargeInRef = useRef(statusBargeIn);
  const prevStatusActiveRef = useRef(statusActive);
  const lastStopEpochRef = useRef<number | undefined>(statusStopEpoch);
  micOnRef.current = micOn;
  micStartingRef.current = micStarting;
  drainingReopenRef.current = drainingReopen;
  bargeInActiveRef.current = bargeInActive;

  const audioRef = useRef<MicStreamCapture | null>(null);
  const audioStreamRef = useRef<AudioStreamHandle | null>(null);
  const drainingStreamRef = useRef<AudioStreamHandle | null>(null);
  const activeAudioBindingRef = useRef<{ channel: VoiceChannel; gatewayUrl: string } | null>(null);
  const captureAbortRef = useRef<AbortController>(new AbortController());
  const pendingUtteranceRef = useRef<PendingUtterance | null>(null);
  const settledUtteranceIdsRef = useRef<Set<string>>(new Set());
  const openUtteranceIdsRef = useRef<Set<string>>(new Set());
  const utteranceOriginRunIdRef = useRef<Map<string, number>>(new Map());
  const utteranceStopEpochRef = useRef<Map<string, number>>(new Map());
  const utteranceStopPreviewRef = useRef<Map<string, UtteranceStopPreview>>(new Map());
  const lastPartialSteerTextRef = useRef<Map<string, string>>(new Map());
  const partialSteerStartedIdleRunRef = useRef<Set<string>>(new Set());
  const partialAnonSeqRef = useRef<number>(0);
  const activeAnonPartialUidRef = useRef<string | null>(null);
  const unnamedSpeechOriginRunIdRef = useRef<number | null>(null);
  const deferredVoiceTextRef = useRef<string>("");
  const activeSpeechUtteranceIdRef = useRef<string | null>(null);
  const poisonedUnidentifiedRef = useRef(false);
  const droppedAudioInFlightRef = useRef(false);
  const recognizedTimerRef = useRef<number | null>(null);
  const speechHoldTimerRef = useRef<number | null>(null);

  const clearUserSpeaking = useCallback(() => {
    if (speechHoldTimerRef.current !== null) {
      window.clearTimeout(speechHoldTimerRef.current);
      speechHoldTimerRef.current = null;
    }
    setUserSpeaking(false);
  }, []);

  const pulseUserSpeaking = useCallback((holdMs: number = VOICE_SPEECH_HOLD_MS) => {
    setUserSpeaking(true);
    if (speechHoldTimerRef.current !== null) {
      window.clearTimeout(speechHoldTimerRef.current);
    }
    speechHoldTimerRef.current = window.setTimeout(() => {
      speechHoldTimerRef.current = null;
      setUserSpeaking(false);
    }, holdMs);
  }, []);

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

  const clearDeferredVoiceAction = useCallback(() => {
    deferredVoiceTextRef.current = "";
  }, []);

  const resetCaptureSessionState = useCallback(() => {
    captureAbortRef.current.abort();
    captureAbortRef.current = new AbortController();
    clearPendingUtterance();
    clearDeferredVoiceAction();
    settledUtteranceIdsRef.current.clear();
    openUtteranceIdsRef.current.clear();
    utteranceOriginRunIdRef.current.clear();
    utteranceStopEpochRef.current.clear();
    utteranceStopPreviewRef.current.clear();
    lastPartialSteerTextRef.current.clear();
    partialSteerStartedIdleRunRef.current.clear();
    activeAnonPartialUidRef.current = null;
    unnamedSpeechOriginRunIdRef.current = null;
    activeSpeechUtteranceIdRef.current = null;
    poisonedUnidentifiedRef.current = false;
    droppedAudioInFlightRef.current = false;
  }, [clearDeferredVoiceAction, clearPendingUtterance]);

  const clearBargeInState = useCallback(() => {
    bargeInActiveRef.current = false;
    bargeInRunIdRef.current = null;
    bargeInHoldReasonRef.current = null;
    setBargeInActive(false);
    setVoiceHint((prev) =>
      prev === BARGE_IN_VOICE_HINT || prev === BARGE_IN_DRAFT_HINT
        ? micOnRef.current
          ? "聆听中"
          : ""
        : prev,
    );
  }, []);

  const resumeBargeInIfNeeded = useCallback(
    (resumeOpts?: { stoppingTask?: boolean; gracefulDrainActive?: boolean }): boolean => {
      const shouldResume = shouldResumeBargeInOnTeardown({
        statusActive: Boolean(statusRef.current?.active),
        bargeInActive: bargeInActiveRef.current,
        stoppingTask: resumeOpts?.stoppingTask,
        gracefulDrainActive: resumeOpts?.gracefulDrainActive,
        holdReason: bargeInHoldReasonRef.current,
        bargeInRunId: bargeInRunIdRef.current,
        currentRunId: statusRef.current?.run_id,
      });
      if (resumeOpts?.gracefulDrainActive) {
        return false;
      }
      if (
        bargeInHoldReasonRef.current &&
        !resumeOpts?.stoppingTask &&
        statusRef.current?.active &&
        (bargeInRunIdRef.current === null ||
          bargeInRunIdRef.current === statusRef.current?.run_id)
      ) {
        // Keep active barge-in pause intact while waiting on an editable draft or after an audio error.
        return false;
      }
      if (bargeInActiveRef.current) {
        clearBargeInState();
      }
      if (!shouldResume) return false;
      return Boolean(clientRef.current?.resumeAfterBargeIn());
    },
    [clearBargeInState, clientRef, statusRef],
  );

  const isUnpromotedStreamingInit = useCallback(
    (previewKey?: string): boolean =>
      isUnpromotedStreamingInitStatus(
        statusRef.current,
        previewKey
          ? partialSteerStartedIdleRunRef.current.has(previewKey)
          : partialSteerStartedIdleRunRef.current.size > 0,
      ),
    [statusRef],
  );

  const discardUnpromotedStreamingInit = useCallback(
    (previewKey?: string) => {
      if (previewKey) {
        partialSteerStartedIdleRunRef.current.delete(previewKey);
        lastPartialSteerTextRef.current.delete(previewKey);
      } else {
        partialSteerStartedIdleRunRef.current.clear();
        lastPartialSteerTextRef.current.clear();
      }
      clearBargeInState();
      clientRef.current?.resumeAfterBargeIn();
    },
    [clearBargeInState, clientRef],
  );

  const rememberUtteranceStopEpoch = useCallback(
    (previewKey: string): number | undefined => {
      const existing = utteranceStopEpochRef.current.get(previewKey);
      if (existing !== undefined) return existing;
      const curEpoch = statusRef.current?.stop_epoch;
      if (typeof curEpoch !== "number") return undefined;
      utteranceStopEpochRef.current.set(previewKey, curEpoch);
      while (utteranceStopEpochRef.current.size > MAX_TRACKED_UTTERANCE_IDS) {
        const oldest = utteranceStopEpochRef.current.keys().next().value;
        if (oldest === undefined) break;
        utteranceStopEpochRef.current.delete(oldest);
      }
      return curEpoch;
    },
    [statusRef],
  );

  const preserveBargeInHoldOnError = useCallback(
    (forceUnpromotedIdle = false): boolean => {
      if (forceUnpromotedIdle || isUnpromotedStreamingInit()) {
        discardUnpromotedStreamingInit();
        return false;
      }
    const statusNowActive = Boolean(statusRef.current?.active);
    const sameBargeInRun =
      bargeInRunIdRef.current === null ||
      statusRef.current?.run_id === undefined ||
      bargeInRunIdRef.current === statusRef.current?.run_id;
    const shouldHold = Boolean(statusNowActive && bargeInActiveRef.current && sameBargeInRun);
    if (shouldHold) {
      bargeInHoldReasonRef.current = "error";
      const effectiveRunId = bargeInRunIdRef.current ?? statusRef.current?.run_id ?? null;
      clientRef.current?.holdBargeIn(effectiveRunId, "error");
    }
    return shouldHold;
  }, [clientRef, discardUnpromotedStreamingInit, isUnpromotedStreamingInit, statusRef]);

  const resumeBargeInIfIdleSpeech = useCallback((): boolean => {
    if (
      activeSpeechUtteranceIdRef.current ||
      openUtteranceIdsRef.current.size > 0 ||
      deferredVoiceTextRef.current ||
      pendingUtteranceRef.current ||
      drainingStreamRef.current?.hasPendingDrain() ||
      drainingStreamRef.current?.hasUnfinalizedSpeech()
    ) {
      return false;
    }
    return resumeBargeInIfNeeded();
  }, [resumeBargeInIfNeeded]);

  /**
   * Release microphone tracks and AudioContext immediately.
   * When `graceful` is true (user clicked mic-off), flushes any buffered tail PCM samples
   * before sending `flush` and keeps the socket briefly in `drainingStreamRef` so any trailing
   * final transcript still completes cleanly without colliding with a newly reopened mic.
   */
  const teardownAudio = useCallback(
    (teardownOpts?: { graceful?: boolean; stoppingTask?: boolean }) => {
      const graceful = Boolean(teardownOpts?.graceful);
      const draining = drainingStreamRef.current;
      const hadUnresolvedBeforeTeardown = Boolean(
        !graceful &&
          !teardownOpts?.stoppingTask &&
          (pendingUtteranceRef.current ||
            deferredVoiceTextRef.current ||
            openUtteranceIdsRef.current.size > 0 ||
            activeSpeechUtteranceIdRef.current ||
            draining?.hasPendingDrain() ||
            draining?.hasUnfinalizedSpeech() ||
            audioStreamRef.current?.hasUnfinalizedSpeech()),
      );
      if (draining) {
        drainingStreamRef.current = null;
        draining.closeImmediate();
      }
      audioRef.current?.stop({ flushTail: graceful });
      audioRef.current = null;
      const stream = audioStreamRef.current;
      audioStreamRef.current = null;
      activeAudioBindingRef.current = null;
      let gracefulDrainActive = false;
      if (stream) {
        if (graceful) {
          gracefulDrainActive = stream.close({ graceful: true, drainTimeoutMs: 3000 });
          if (gracefulDrainActive) {
            drainingStreamRef.current = stream;
          }
        } else {
          stream.closeImmediate();
        }
      }
      const hadIdleStreamingBeforeTeardown = partialSteerStartedIdleRunRef.current.size > 0;
      if (!graceful) {
        resetCaptureSessionState();
      }
      let discardedIdleInTeardown = false;
      if (hadUnresolvedBeforeTeardown && !teardownOpts?.stoppingTask) {
        const wasAlreadyHeld = Boolean(bargeInHoldReasonRef.current);
        const preservedPause = preserveBargeInHoldOnError(hadIdleStreamingBeforeTeardown);
        if (!preservedPause && hadIdleStreamingBeforeTeardown) {
          discardedIdleInTeardown = true;
        }
        if (preservedPause && !wasAlreadyHeld) {
          const msg = "语音尚未收尾已中断，任务已保持暂停，请重试、改用文字或手动继续";
          showToast(msg, 3400, { tone: "error" });
          onVoiceError?.(msg);
        }
      }
      const resumed = resumeBargeInIfNeeded({
        stoppingTask: teardownOpts?.stoppingTask,
        gracefulDrainActive,
      });
      if (
        !resumed &&
        !discardedIdleInTeardown &&
        hadIdleStreamingBeforeTeardown &&
        !teardownOpts?.stoppingTask &&
        !gracefulDrainActive
      ) {
        discardUnpromotedStreamingInit();
      }
      micOnRef.current = false;
      micStartingRef.current = false;
      drainingReopenRef.current = false;
      setMicOn(false);
      setMicStarting(false);
      setDrainingReopen(false);
      setAudioLevel(0);
      clearUserSpeaking();
      setVoiceHint("");
      if (!graceful) {
        setLivePartial("");
        clearRecognized();
      }
    },
    [
      clearRecognized,
      clearUserSpeaking,
      discardUnpromotedStreamingInit,
      onVoiceError,
      preserveBargeInHoldOnError,
      resetCaptureSessionState,
      resumeBargeInIfNeeded,
      showToast,
    ],
  );

  const resolvePartialIntervalMs = useCallback(
    () =>
      settingsRef.current?.voice_channel === "local"
        ? LOCAL_AUDIO_PARTIAL_INTERVAL_MS
        : DEFAULT_AUDIO_PARTIAL_INTERVAL_MS,
    [settingsRef],
  );

  const resetForStop = useCallback(
    (stopOpts?: { keepMic?: boolean }) => {
      clearPendingUtterance();
      clearDeferredVoiceAction();
      clearBargeInState();
      clearUserSpeaking();
      if (stopOpts?.keepMic) {
        setLivePartial("");
        clearRecognized();
        audioStreamRef.current?.setActive(false, false, resolvePartialIntervalMs());
        if (micOnRef.current) setVoiceHint("聆听中");
      } else {
        teardownAudio({ graceful: false, stoppingTask: true });
      }
    },
    [
      clearBargeInState,
      clearDeferredVoiceAction,
      clearPendingUtterance,
      clearRecognized,
      clearUserSpeaking,
      resolvePartialIntervalMs,
      teardownAudio,
    ],
  );

  const hasLiveCapture = useCallback(
    () => Boolean(audioRef.current || micStartingRef.current),
    [],
  );

  const cleanupVoice = useCallback(() => {
    clearRecognized();
    clearUserSpeaking();
    clearPendingUtterance();
    teardownAudio({ graceful: false });
  }, [clearPendingUtterance, clearRecognized, clearUserSpeaking, teardownAudio]);

  const markUtteranceSettled = useCallback((utteranceId?: string) => {
    if (utteranceId) {
      rememberBoundedId(settledUtteranceIdsRef.current, utteranceId);
    }
  }, []);

  // Synchronize local barge-in state when the backend task stops, switches run_id,
  // transitions `barge_in` from true -> false, or bumps `stop_epoch` (e.g. external POST /api/stop).
  useEffect(() => {
    const prevBackendBargeIn = prevBackendBargeInRef.current;
    prevBackendBargeInRef.current = statusBargeIn;
    const prevActive = prevStatusActiveRef.current;
    prevStatusActiveRef.current = statusActive;
    const prevStopEpoch = lastStopEpochRef.current;
    lastStopEpochRef.current = statusStopEpoch;

    const stopEpochIncreased =
      typeof statusStopEpoch === "number" &&
      typeof prevStopEpoch === "number" &&
      statusStopEpoch > prevStopEpoch;

    if (stopEpochIncreased) {
      const hadUnnamedSpeech = Boolean(
        unnamedSpeechOriginRunIdRef.current !== null ||
          lastPartialSteerTextRef.current.has("__unnamed__") ||
          partialSteerStartedIdleRunRef.current.has("__unnamed__") ||
          utteranceStopEpochRef.current.has("__unnamed__") ||
          activeAnonPartialUidRef.current !== null,
      );
      for (const uid of openUtteranceIdsRef.current) {
        markUtteranceSettled(uid);
      }
      if (activeSpeechUtteranceIdRef.current) {
        markUtteranceSettled(activeSpeechUtteranceIdRef.current);
      }
      for (const key of lastPartialSteerTextRef.current.keys()) {
        if (key !== "__unnamed__") markUtteranceSettled(key);
      }
      if (hadUnnamedSpeech) {
        poisonedUnidentifiedRef.current = true;
      }
      openUtteranceIdsRef.current.clear();
      utteranceOriginRunIdRef.current.clear();
      utteranceStopEpochRef.current.clear();
      utteranceStopPreviewRef.current.clear();
      lastPartialSteerTextRef.current.clear();
      partialSteerStartedIdleRunRef.current.clear();
      activeAnonPartialUidRef.current = null;
      unnamedSpeechOriginRunIdRef.current = null;
      activeSpeechUtteranceIdRef.current = null;
      clearPendingUtterance();
      clearDeferredVoiceAction();
      clearBargeInState();
      setLivePartial("");
      return;
    }

    if (prevActive && !statusActive && partialSteerStartedIdleRunRef.current.size > 0) {
      partialSteerStartedIdleRunRef.current.clear();
      lastPartialSteerTextRef.current.clear();
    }

    if (
      shouldClearLocalBargeInOnStatus({
        bargeInActive: bargeInActiveRef.current,
        prevStatusActive: prevActive,
        statusActive,
        prevBackendBargeIn,
        backendBargeIn: statusBargeIn,
        bargeInRunId: bargeInRunIdRef.current,
        currentRunId: statusRunId,
      })
    ) {
      if (!prevActive && statusActive && !statusBargeIn && bargeInRunIdRef.current === null) {
        partialSteerStartedIdleRunRef.current.clear();
        lastPartialSteerTextRef.current.clear();
      }
      clearBargeInState();
    }
  }, [
    clearBargeInState,
    clearDeferredVoiceAction,
    clearPendingUtterance,
    markUtteranceSettled,
    statusActive,
    statusBargeIn,
    statusRunId,
    statusStopEpoch,
  ]);

  // Report both active-run state and actual TTS playback state to the audio gate.
  useEffect(() => {
    audioStreamRef.current?.setActive(isRunning, ttsSpeaking, resolvePartialIntervalMs());
  }, [isRunning, resolvePartialIntervalMs, ttsSpeaking]);

  const rememberUtteranceOriginRun = useCallback(
    (utteranceId?: string) => {
      if (!statusRef.current?.active || typeof statusRef.current?.run_id !== "number") {
        return;
      }
      const runId = statusRef.current.run_id;
      if (utteranceId) {
        if (utteranceOriginRunIdRef.current.has(utteranceId)) return;
        utteranceOriginRunIdRef.current.set(utteranceId, runId);
        while (utteranceOriginRunIdRef.current.size > MAX_TRACKED_UTTERANCE_IDS) {
          const oldest = utteranceOriginRunIdRef.current.keys().next().value;
          if (oldest === undefined) break;
          utteranceOriginRunIdRef.current.delete(oldest);
        }
      } else if (unnamedSpeechOriginRunIdRef.current === null) {
        unnamedSpeechOriginRunIdRef.current = runId;
      }
    },
    [statusRef],
  );

  const triggerVoiceEmergencyStop = useCallback(
    (stopOpts: { utteranceId?: string; chunkTruncated?: boolean; fromPartial?: boolean }) => {
      clearPendingUtterance();
      clearDeferredVoiceAction();
      clearBargeInState();
      setLivePartial("");
      if (stopOpts.utteranceId) {
        openUtteranceIdsRef.current.delete(stopOpts.utteranceId);
        utteranceStopEpochRef.current.delete(stopOpts.utteranceId);
        utteranceStopPreviewRef.current.delete(stopOpts.utteranceId);
        lastPartialSteerTextRef.current.delete(stopOpts.utteranceId);
        partialSteerStartedIdleRunRef.current.delete(stopOpts.utteranceId);
        markUtteranceSettled(stopOpts.utteranceId);
      } else if (stopOpts.fromPartial || stopOpts.chunkTruncated) {
        utteranceStopEpochRef.current.delete("__unnamed__");
        utteranceStopPreviewRef.current.delete("__unnamed__");
        lastPartialSteerTextRef.current.delete("__unnamed__");
        partialSteerStartedIdleRunRef.current.delete("__unnamed__");
        activeAnonPartialUidRef.current = null;
        poisonedUnidentifiedRef.current = true;
      }
      if (!stopOpts.fromPartial) {
        activeSpeechUtteranceIdRef.current = null;
      }
      droppedAudioInFlightRef.current = false;
      const keepMic =
        (!stopOpts.fromPartial || Boolean(stopOpts.utteranceId)) &&
        settingsRef.current?.work_mode === "continuous" &&
        micOnRef.current;
      if (statusRef.current?.active) {
        resetForStop({ keepMic });
        const sent = stopTaskCore("voice_stop");
        showToast(
          sent ? (stopOpts.fromPartial ? "已停止" : "已发送停止指令") : "连接断开，已尝试停止",
          2000,
          { tone: sent ? "warn" : "error" },
        );
      } else {
        // Even when idle (or if status lags slightly), send stop safely and NEVER start a task.
        if (!keepMic) teardownAudio({ graceful: false, stoppingTask: true });
        clientRef.current?.stopGoal("voice_stop");
        showToast("当前已停止", 1800, { tone: "info" });
      }
    },
    [
      clearBargeInState,
      clearDeferredVoiceAction,
      clearPendingUtterance,
      clientRef,
      markUtteranceSettled,
      resetForStop,
      settingsRef,
      showToast,
      statusRef,
      stopTaskCore,
      teardownAudio,
    ],
  );

  const dispatchResolvedVoiceText = useCallback(
    (combinedText: string, payload: AudioFinalPayload) => {
      const clean = combinedText.trim();
      if (!clean) return;
      const resolvedRoute = decideVoiceFinalRoute({
        text: clean,
        statusActive: Boolean(statusRef.current?.active),
        bargeInActive: bargeInActiveRef.current,
        voiceAutoSend: settingsRef.current?.voice_auto_send !== false,
        isStop: isEmergencyStopUtterance(clean),
        suppressed: false,
        appliedSteer: false,
        isNoise: isIdleVoiceNoise(clean),
        holdReason: bargeInHoldReasonRef.current,
        hasNewerActiveSpeech: false,
        bargeInRunId: bargeInRunIdRef.current,
        currentRunId: statusRef.current?.run_id,
        originRunId: payload.originRunId,
        staleAfterStop: payload.staleAfterStop,
      });
      if (resolvedRoute === "stop") {
        triggerVoiceEmergencyStop({ utteranceId: payload.utteranceId });
        return;
      }
      if (resolvedRoute === "resume") {
        resumeBargeInIfNeeded();
        return;
      }
      if (resolvedRoute === "ignore") {
        return;
      }
      if (resolvedRoute === "draft") {
        if (isUnpromotedStreamingInit()) {
          discardUnpromotedStreamingInit();
        } else if (statusRef.current?.active && bargeInActiveRef.current) {
          const sameBargeInRun =
            bargeInRunIdRef.current === null ||
            statusRef.current?.run_id === undefined ||
            bargeInRunIdRef.current === statusRef.current?.run_id;
          if (sameBargeInRun) {
            bargeInHoldReasonRef.current = "draft";
            const effectiveRunId = bargeInRunIdRef.current ?? statusRef.current?.run_id ?? null;
            clientRef.current?.holdBargeIn(effectiveRunId, "draft");
          }
        }
        setInput(clean);
        if (bargeInActiveRef.current && micOnRef.current) {
          setVoiceHint(BARGE_IN_DRAFT_HINT);
        }
        expandHud({ focus: true });
        scheduleDomFocus(() => inputRef.current?.focus(), 60);
        return;
      }
      if (resolvedRoute === "steer") {
        if (steerGoal(clean)) {
          showRecognized(clean, 3000);
        }
        return;
      }
      showRecognized(clean, 3000);
      submitGoal(clean);
    },
    [
      clientRef,
      discardUnpromotedStreamingInit,
      expandHud,
      inputRef,
      isUnpromotedStreamingInit,
      resumeBargeInIfNeeded,
      scheduleDomFocus,
      setInput,
      settingsRef,
      showRecognized,
      statusRef,
      steerGoal,
      submitGoal,
      triggerVoiceEmergencyStop,
    ],
  );

  const handleFinalVoiceText = useCallback(
    (payload: AudioFinalPayload) => {
      const text = payload.text.trim();
      const trackedOriginRunId = payload.utteranceId
        ? utteranceOriginRunIdRef.current.get(payload.utteranceId)
        : (unnamedSpeechOriginRunIdRef.current ?? undefined);
      const originRunId = payload.originRunId ?? trackedOriginRunId;
      const stopPreviewKey = payload.utteranceId ?? "__unnamed__";
      const stopPreview = utteranceStopPreviewRef.current.get(stopPreviewKey);
      const startedIdleStreamingRun = partialSteerStartedIdleRunRef.current.has(stopPreviewKey);
      const uttStopEpoch = utteranceStopEpochRef.current.get(stopPreviewKey);
      const unpromotedIdle = startedIdleStreamingRun || isUnpromotedStreamingInit(stopPreviewKey);
      if (!payload.chunkTruncated) {
        utteranceStopPreviewRef.current.delete(stopPreviewKey);
        utteranceStopEpochRef.current.delete(stopPreviewKey);
        lastPartialSteerTextRef.current.delete(stopPreviewKey);
        partialSteerStartedIdleRunRef.current.delete(stopPreviewKey);
        if (payload.utteranceId) {
          openUtteranceIdsRef.current.delete(payload.utteranceId);
          utteranceOriginRunIdRef.current.delete(payload.utteranceId);
          if (activeSpeechUtteranceIdRef.current === payload.utteranceId) {
            activeSpeechUtteranceIdRef.current = null;
          }
        } else {
          unnamedSpeechOriginRunIdRef.current = null;
          activeAnonPartialUidRef.current = null;
        }
      }
      let hasOtherOpenUtterance = false;
      for (const id of openUtteranceIdsRef.current) {
        if (id !== payload.utteranceId) {
          hasOtherOpenUtterance = true;
          break;
        }
      }
      const hasNewerActiveSpeech = Boolean(
        hasOtherOpenUtterance ||
          (activeSpeechUtteranceIdRef.current &&
            activeSpeechUtteranceIdRef.current !== payload.utteranceId),
      );
      const flushDeferredIfSettled = (): boolean => {
        if (hasNewerActiveSpeech || !deferredVoiceTextRef.current) return false;
        const pendingText = deferredVoiceTextRef.current;
        deferredVoiceTextRef.current = "";
        dispatchResolvedVoiceText(pendingText, payload);
        return true;
      };
      const resumeIfDiscarded = (discardOpts?: { audioIncomplete?: boolean }) => {
        if (payload.utteranceId && activeSpeechUtteranceIdRef.current === payload.utteranceId) {
          activeSpeechUtteranceIdRef.current = null;
        }
        const route = decideVoiceFinalRoute({
          text: "",
          statusActive: Boolean(statusRef.current?.active),
          bargeInActive: bargeInActiveRef.current,
          voiceAutoSend: settingsRef.current?.voice_auto_send !== false,
          isStop: false,
          audioIncomplete: discardOpts?.audioIncomplete,
          discarded: !discardOpts?.audioIncomplete,
          holdReason: bargeInHoldReasonRef.current,
          hasNewerActiveSpeech,
          bargeInRunId: bargeInRunIdRef.current,
          currentRunId: statusRef.current?.run_id,
        });
        if (route === "resume") {
          resumeBargeInIfNeeded();
        } else if (startedIdleStreamingRun && !hasNewerActiveSpeech) {
          clearBargeInState();
          clientRef.current?.resumeAfterBargeIn();
        }
      };

      // Always consume emergency stop utterances FIRST in EVERY mode (both continuous & step,
      // both active & idle, including truncated mid-utterance chunks) so stop signals can NEVER
      // be mis-dispatched as `task.start` or `task.steer`.
      if (
        payload.isStop ||
        (!payload.suppressed && !payload.error && text && isEmergencyStopUtterance(text))
      ) {
        triggerVoiceEmergencyStop({
          utteranceId: payload.utteranceId,
          chunkTruncated: payload.chunkTruncated,
        });
        return;
      }

      // Drop stale mid-task or pre-stop utterances whose origin run or stop_epoch has ended
      // so a late ASR final after `POST /api/stop` can never launch an unintended `task.start`.
      const staleFromStopEpoch =
        typeof uttStopEpoch === "number" &&
        typeof statusRef.current?.stop_epoch === "number" &&
        uttStopEpoch !== statusRef.current.stop_epoch;
      const staleFromEndedRun =
        Boolean(payload.staleAfterStop) ||
        staleFromStopEpoch ||
        (typeof originRunId === "number" &&
          (!statusRef.current?.active || statusRef.current?.run_id !== originRunId));
      if (staleFromEndedRun) {
        if (!payload.utteranceId || pendingUtteranceRef.current?.key === payload.utteranceId) {
          clearPendingUtterance();
        }
        clearDeferredVoiceAction();
        setLivePartial("");
        if (payload.utteranceId) {
          markUtteranceSettled(payload.utteranceId);
        } else if (payload.chunkTruncated) {
          poisonedUnidentifiedRef.current = true;
        } else {
          poisonedUnidentifiedRef.current = false;
        }
        return;
      }

      // Audio transport/chunk/model errors must NEVER be treated as benign silence that
      // auto-resumes a paused barge-in task. Keep any active barge-in pause intact and alert user.
      if (payload.error) {
        clearPendingUtterance();
        clearDeferredVoiceAction();
        setLivePartial("");
        if (payload.utteranceId) {
          markUtteranceSettled(payload.utteranceId);
        } else if (payload.chunkTruncated) {
          poisonedUnidentifiedRef.current = true;
        }
        const statusNowActive = Boolean(statusRef.current?.active);
        if (unpromotedIdle) {
          discardUnpromotedStreamingInit(stopPreviewKey);
        } else {
          preserveBargeInHoldOnError();
        }
        const effectiveStatusActive = unpromotedIdle ? false : statusNowActive;
        const effectiveBargeIn = unpromotedIdle ? false : bargeInActiveRef.current;
        const errorRoute = decideVoiceFinalRoute({
          text,
          statusActive: effectiveStatusActive,
          bargeInActive: effectiveBargeIn,
          voiceAutoSend: settingsRef.current?.voice_auto_send !== false,
          isStop: false,
          audioError: true,
          suppressed: payload.suppressed,
          appliedSteer: payload.appliedSteer,
          holdReason: bargeInHoldReasonRef.current,
          hasNewerActiveSpeech,
          bargeInRunId: bargeInRunIdRef.current,
          currentRunId: statusRef.current?.run_id,
        });
        if (errorRoute === "ignore") {
          const errMsg = formatAudioFinalErrorToast(payload.error, {
            statusActive: effectiveStatusActive,
            bargeInActive: effectiveBargeIn,
          });
          showToast(errMsg, 3200, { tone: "warn" });
          onVoiceError?.(errMsg);
        }
        return;
      }

      const holdOnStopPreviewConflict = (): void => {
        if (
          !payload.utteranceId ||
          pendingUtteranceRef.current?.key === (payload.utteranceId ?? "__default__")
        ) {
          clearPendingUtterance();
        }
        clearDeferredVoiceAction();
        setLivePartial("");
        markUtteranceSettled(payload.utteranceId);
        if (unpromotedIdle) {
          discardUnpromotedStreamingInit(stopPreviewKey);
          showToast("识别到疑似停止词，已忽略本次启动，请重说", 2800, { tone: "warn" });
          return;
        }
        const statusNowActive = Boolean(statusRef.current?.active);
        if (statusNowActive) {
          if (!bargeInActiveRef.current && clientRef.current?.bargeIn()) {
            const runId =
              typeof statusRef.current?.run_id === "number" ? statusRef.current.run_id : null;
            bargeInActiveRef.current = true;
            bargeInRunIdRef.current = runId;
            setBargeInActive(true);
          }
          preserveBargeInHoldOnError();
          showToast("识别到疑似停止词，任务已保持暂停，请确认停止或重说指令", 3400, {
            tone: "warn",
          });
        } else {
          showToast("识别到疑似停止词，已忽略本次启动，请重说", 2800, { tone: "warn" });
        }
      };

      // Gateway-suppressed noise/echo finals must never trigger steer/start or ack_applied;
      // route directly through `decideVoiceFinalRoute` so active barge-in resumes cleanly.
      // Never settle or resume on a mid-utterance `chunkTruncated` chunk: flow through
      // `mergeUtteranceChunk` with empty text so `lastIndex` and TTL stay intact until the end.
      const isTruncatedSuppressed = Boolean(
        payload.suppressed && payload.chunkTruncated && !payload.staleAfterStop,
      );
      if (payload.suppressed && !isTruncatedSuppressed) {
        const uttKey = payload.utteranceId ?? "__default__";
        const hasBufferedSameUtterance =
          !payload.staleAfterStop &&
          Boolean(
            pendingUtteranceRef.current &&
              pendingUtteranceRef.current.key === uttKey &&
              pendingUtteranceRef.current.parts.length > 0,
          );
        if (!hasBufferedSameUtterance) {
          if (stopPreview && !stopPreview.sawNonStopContinuation) {
            holdOnStopPreviewConflict();
            return;
          }
          if (!payload.utteranceId || pendingUtteranceRef.current?.key === uttKey) {
            clearPendingUtterance();
          }
          setLivePartial("");
          markUtteranceSettled(payload.utteranceId);
          if (flushDeferredIfSettled()) {
            return;
          }
          const suppressedRoute = decideVoiceFinalRoute({
            text,
            statusActive: Boolean(statusRef.current?.active),
            bargeInActive: bargeInActiveRef.current,
            voiceAutoSend: settingsRef.current?.voice_auto_send !== false,
            isStop: false,
            suppressed: true,
            appliedSteer: payload.appliedSteer,
            holdReason: bargeInHoldReasonRef.current,
            hasNewerActiveSpeech,
            bargeInRunId: bargeInRunIdRef.current,
            currentRunId: statusRef.current?.run_id,
          });
          if (suppressedRoute === "resume") {
            resumeBargeInIfNeeded();
          } else if (startedIdleStreamingRun && !hasNewerActiveSpeech) {
            clearBargeInState();
            clientRef.current?.resumeAfterBargeIn();
          }
          return;
        }
      }

      // Discard incomplete post-reset tail utterances produced while recovering from
      // mid-utterance WS backpressure (emergency stops were already honored above).
      if (payload.audioIncomplete) {
        clearPendingUtterance();
        clearDeferredVoiceAction();
        setLivePartial("");
        if (payload.utteranceId) {
          markUtteranceSettled(payload.utteranceId);
        } else if (payload.chunkTruncated) {
          poisonedUnidentifiedRef.current = true;
        }
        resumeIfDiscarded({ audioIncomplete: true });
        return;
      }

      // Discard any remaining chunks or replayed finals for an already-settled (stopped,
      // backpressure-poisoned, rejected, or submitted) utterance ID.
      if (payload.utteranceId && settledUtteranceIdsRef.current.has(payload.utteranceId)) {
        if (pendingUtteranceRef.current?.key === payload.utteranceId) {
          clearPendingUtterance();
        }
        setLivePartial("");
        if (flushDeferredIfSettled()) {
          return;
        }
        resumeIfDiscarded();
        return;
      }
      if (!payload.utteranceId && poisonedUnidentifiedRef.current) {
        clearPendingUtterance();
        clearDeferredVoiceAction();
        setLivePartial("");
        if (!payload.chunkTruncated) {
          poisonedUnidentifiedRef.current = false;
        }
        resumeIfDiscarded();
        return;
      }

      // If frames were dropped locally under WS backpressure before an utterance ID was known,
      // bind the poison strictly to THIS utterance so subsequent healthy utterances are unaffected.
      if (droppedAudioInFlightRef.current) {
        droppedAudioInFlightRef.current = false;
        clearPendingUtterance();
        clearDeferredVoiceAction();
        setLivePartial("");
        if (payload.utteranceId) {
          markUtteranceSettled(payload.utteranceId);
        } else if (payload.chunkTruncated) {
          poisonedUnidentifiedRef.current = true;
        }
        resumeIfDiscarded();
        return;
      }

      // Bounded utterance chunk reassembly: never dispatch an incomplete `chunkTruncated` prefix.
      const prev = pendingUtteranceRef.current;
      clearPendingUtterance();
      const merged = mergeUtteranceChunk(prev, {
        utteranceId: payload.utteranceId,
        chunkIndex: payload.chunkIndex,
        text: payload.suppressed ? "" : text,
      });
      if (merged.abandonedPrevKey && merged.abandonedPrevKey !== "__default__") {
        markUtteranceSettled(merged.abandonedPrevKey);
      }
      if (!merged.ok) {
        clearDeferredVoiceAction();
        markUtteranceSettled(payload.utteranceId);
        setLivePartial("");
        const preservedPause = preserveBargeInHoldOnError(unpromotedIdle);
        const msg =
          merged.reason === "missing_chunk"
            ? preservedPause
              ? "语音分段丢失，任务已保持暂停，请重新口述、改用文字或手动继续"
              : "语音分段丢失，请重新口述"
            : preservedPause
              ? "语音指令过长，任务已保持暂停，请分段重说、改用文字或手动继续"
              : "语音指令过长，请分段下达";
        showToast(msg, preservedPause ? 3400 : 3000, { tone: preservedPause ? "error" : "warn" });
        onVoiceError?.(msg);
        if (!preservedPause) {
          resumeIfDiscarded();
        }
        return;
      }
      if (merged.abandonedPrevKey) {
        showToast("上一条长语音未完整结束，已忽略", 2400, { tone: "warn" });
      }

      if (payload.chunkTruncated) {
        const timer = window.setTimeout(() => {
          const wasIdleStreaming =
            unpromotedIdle || partialSteerStartedIdleRunRef.current.has(stopPreviewKey);
          pendingUtteranceRef.current = null;
          utteranceStopPreviewRef.current.delete(stopPreviewKey);
          utteranceStopEpochRef.current.delete(stopPreviewKey);
          lastPartialSteerTextRef.current.delete(stopPreviewKey);
          partialSteerStartedIdleRunRef.current.delete(stopPreviewKey);
          if (!payload.utteranceId) {
            activeAnonPartialUidRef.current = null;
          }
          clearDeferredVoiceAction();
          markUtteranceSettled(payload.utteranceId);
          if (payload.utteranceId) {
            openUtteranceIdsRef.current.delete(payload.utteranceId);
            if (activeSpeechUtteranceIdRef.current === payload.utteranceId) {
              activeSpeechUtteranceIdRef.current = null;
            }
          }
          setLivePartial("");
          const preservedPause = preserveBargeInHoldOnError(wasIdleStreaming);
          const msg = preservedPause
            ? "长语音接收超时，任务已保持暂停，请重试、改用文字或手动继续"
            : "长语音接收超时，未执行，请重试";
          showToast(msg, 3400, { tone: preservedPause ? "error" : "warn" });
          onVoiceError?.(msg);
          if (!preservedPause) {
            const timeoutRoute = decideVoiceFinalRoute({
              text: "",
              statusActive: Boolean(statusRef.current?.active),
              bargeInActive: bargeInActiveRef.current,
              voiceAutoSend: settingsRef.current?.voice_auto_send !== false,
              isStop: false,
              discarded: true,
              holdReason: bargeInHoldReasonRef.current,
              hasNewerActiveSpeech: Boolean(
                activeSpeechUtteranceIdRef.current || openUtteranceIdsRef.current.size > 0,
              ),
              bargeInRunId: bargeInRunIdRef.current,
              currentRunId: statusRef.current?.run_id,
            });
            if (timeoutRoute === "resume") {
              resumeBargeInIfNeeded();
            }
          }
        }, UTTERANCE_CHUNK_TTL_MS);
        pendingUtteranceRef.current = {
          key: merged.uttKey,
          parts: merged.parts,
          lastIndex: merged.chunkIdx,
          timer,
        };
        setLivePartial(merged.joined ? `${merged.joined}…` : "");
        return;
      }

      const finalText = merged.joined;
      const isMultiChunk = merged.parts.length > 1 || (payload.chunkIndex ?? 0) > 0;
      const finalIsStop = Boolean(finalText && isEmergencyStopUtterance(finalText));
      const finalIsNoise = isIdleVoiceNoise(finalText);
      const stopPreviewConflict = Boolean(
        !finalIsStop &&
          !payload.appliedSteer &&
          stopPreview &&
          !stopPreview.sawNonStopContinuation &&
          !isMultiChunk &&
          (finalIsNoise ||
            isConflictingStopPreviewFinal(stopPreview, finalText, isEmergencyStopUtterance, {
              multiChunk: isMultiChunk,
              voicedMs: payload.voicedMs,
            })),
      );
      if (stopPreviewConflict) {
        holdOnStopPreviewConflict();
        return;
      }
      const route = decideVoiceFinalRoute({
        text: finalText,
        statusActive: Boolean(statusRef.current?.active),
        bargeInActive: bargeInActiveRef.current,
        voiceAutoSend: settingsRef.current?.voice_auto_send !== false,
        isStop: finalIsStop,
        suppressed: Boolean(payload.suppressed && !finalText),
        appliedSteer: payload.appliedSteer,
        isNoise: finalIsNoise,
        holdReason: bargeInHoldReasonRef.current,
        hasNewerActiveSpeech,
        bargeInRunId: bargeInRunIdRef.current,
        currentRunId: statusRef.current?.run_id,
        originRunId,
        staleAfterStop: payload.staleAfterStop,
        stopPreviewConflict,
      });

      if (route === "stop") {
        triggerVoiceEmergencyStop({ utteranceId: payload.utteranceId });
        return;
      }

      markUtteranceSettled(payload.utteranceId);

      if (route === "defer") {
        deferredVoiceTextRef.current = deferredVoiceTextRef.current
          ? `${deferredVoiceTextRef.current} ${finalText}`
          : finalText;
        return;
      }
      if (route === "ack_applied") {
        clearDeferredVoiceAction();
        clearBargeInState();
        if (finalText) {
          clearToast();
          showRecognized(finalText, 3000);
        } else {
          showToast(STEER_APPLIED_TOAST, 2000, { tone: "info" });
        }
        return;
      }
      if (route === "resume" || route === "ignore") {
        if (flushDeferredIfSettled()) {
          return;
        }
        if (route === "resume") {
          resumeBargeInIfNeeded();
        } else if (startedIdleStreamingRun && !hasNewerActiveSpeech) {
          clearBargeInState();
          clientRef.current?.resumeAfterBargeIn();
        }
        return;
      }
      const pendingText = deferredVoiceTextRef.current;
      deferredVoiceTextRef.current = "";
      const combinedText = pendingText ? `${pendingText} ${finalText}` : finalText;
      dispatchResolvedVoiceText(combinedText, payload);
    },
    [
      clearBargeInState,
      clearDeferredVoiceAction,
      clearPendingUtterance,
      clearToast,
      clientRef,
      discardUnpromotedStreamingInit,
      dispatchResolvedVoiceText,
      isUnpromotedStreamingInit,
      markUtteranceSettled,
      onVoiceError,
      preserveBargeInHoldOnError,
      resumeBargeInIfNeeded,
      settingsRef,
      showRecognized,
      showToast,
      statusRef,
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

    // Let any in-flight graceful drain finish settling (stop / steer / draft / noise resume /
    // error hold) before opening a fresh microphone capture, so rapidly turning the mic off and
    // back on never drops a trailing stop/correction or fires a premature `task.resume`.
    const draining = drainingStreamRef.current;
    let waitedForDrain = false;
    if (draining) {
      const mustWaitForDrain = Boolean(
        draining.hasPendingDrain() ||
          draining.hasUnfinalizedSpeech() ||
          (bargeInActiveRef.current && !bargeInHoldReasonRef.current) ||
          pendingUtteranceRef.current ||
          deferredVoiceTextRef.current ||
          openUtteranceIdsRef.current.size > 0 ||
          activeSpeechUtteranceIdRef.current,
      );
      if (mustWaitForDrain) {
        waitedForDrain = true;
        const drainSignal = captureAbortRef.current.signal;
        drainingReopenRef.current = true;
        setDrainingReopen(true);
        micStartingRef.current = true;
        setMicStarting(true);
        setDispatchError("");
        setVoiceHint("等待语音收尾…");
        try {
          await draining.whenDrained();
        } finally {
          if (!drainSignal.aborted && !audioStreamRef.current && !audioRef.current) {
            drainingReopenRef.current = false;
            setDrainingReopen(false);
          }
        }
        const latestVoiceChannel: string | undefined = settingsRef.current?.voice_channel;
        if (
          drainSignal.aborted ||
          !micStartingRef.current ||
          audioStreamRef.current ||
          audioRef.current ||
          latestVoiceChannel === "off"
        ) {
          if (!drainSignal.aborted && !audioStreamRef.current && !audioRef.current) {
            micStartingRef.current = false;
            setMicStarting(false);
            drainingReopenRef.current = false;
            setDrainingReopen(false);
            setVoiceHint("");
          }
          return;
        }
      }
      if (drainingStreamRef.current) {
        const leftover = drainingStreamRef.current;
        drainingStreamRef.current = null;
        const hadUnresolved = Boolean(
          leftover.hasPendingDrain() ||
            leftover.hasUnfinalizedSpeech() ||
            pendingUtteranceRef.current ||
            deferredVoiceTextRef.current ||
            openUtteranceIdsRef.current.size > 0 ||
            activeSpeechUtteranceIdRef.current,
        );
        leftover.closeImmediate();
        if (hadUnresolved) {
          const preservedPause = preserveBargeInHoldOnError();
          if (preservedPause) {
            const msg = "上一条语音尚未收尾，任务已保持暂停，请重新口述、改用文字或手动继续";
            showToast(msg, 3400, { tone: "error" });
            onVoiceError?.(msg);
          }
        } else if (!waitedForDrain) {
          resumeBargeInIfNeeded();
        }
      }
    }
    resetCaptureSessionState();

    stopSpeech();
    micStartingRef.current = true;
    setMicStarting(true);
    if (!waitedForDrain) {
      clearToast();
    }
    setDispatchError("");
    setNotice((prev) => (prev?.kind === "error" ? null : prev));
    setVoiceHint(
      bargeInHoldReasonRef.current === "draft"
        ? BARGE_IN_DRAFT_HINT
        : bargeInActiveRef.current
          ? BARGE_IN_VOICE_HINT
          : "聆听中",
    );

    const signal = captureAbortRef.current.signal;
    let preStreamPromise: Promise<{ stream?: MediaStream; error?: string }> | null = null;
    if (navigator.mediaDevices?.getUserMedia) {
      const p = navigator.mediaDevices
        .getUserMedia({
          audio: {
            channelCount: 1,
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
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

    const boundSettings = settingsRef.current;
    activeAudioBindingRef.current = boundSettings
      ? { channel: boundSettings.voice_channel, gatewayUrl: boundSettings.gateway_url }
      : null;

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
          if (audioStreamRef.current === handle) {
            audioStreamRef.current = null;
            activeAudioBindingRef.current = null;
          }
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
            const q = quantizeAudioLevel(lvl);
            setAudioLevel((prev) => (prev === q ? prev : q));
            if (q >= VOICE_SPEECH_RMS_THRESHOLD) {
              pulseUserSpeaking();
            }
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
          const running = Boolean(
            statusRef.current?.active && statusRef.current?.state === "running",
          );
          handle?.setActive(running, ttsSpeakingRef.current, resolvePartialIntervalMs());
          setVoiceHint(
            bargeInHoldReasonRef.current === "draft"
              ? BARGE_IN_DRAFT_HINT
              : bargeInActiveRef.current
                ? BARGE_IN_VOICE_HINT
                : "聆听中",
          );
        } else {
          teardownAudio({ graceful: false });
        }
      },
      onSpeechStart: (_isBargeIn, utteranceId) => {
        if (signal.aborted) return;
        const speechKey = utteranceId ?? "__unnamed__";
        if (utteranceId) {
          openUtteranceIdsRef.current.add(utteranceId);
        } else {
          activeAnonPartialUidRef.current = null;
        }
        rememberUtteranceStopEpoch(speechKey);
        if (!isUnpromotedStreamingInit(speechKey)) {
          rememberUtteranceOriginRun(utteranceId);
        }
        activeSpeechUtteranceIdRef.current = utteranceId ?? null;
        pulseUserSpeaking(900);
        stopSpeech();
        const speechAction = decideSpeechStartAction({
          statusActive: Boolean(statusRef.current?.active),
          bargeInActive: bargeInActiveRef.current,
        });
        if (speechAction === "barge_in" && clientRef.current?.bargeIn()) {
          const runId =
            typeof statusRef.current?.run_id === "number" ? statusRef.current.run_id : null;
          bargeInActiveRef.current = true;
          bargeInHoldReasonRef.current = null;
          bargeInRunIdRef.current = runId;
          setBargeInActive(true);
          if (runId !== null) {
            clientRef.current?.holdBargeIn(runId, "speech");
          }
        }
        setVoiceHint(bargeInActiveRef.current ? BARGE_IN_VOICE_HINT : "聆听中…");
      },
      onHandover: (utteranceIds) => {
        if (signal.aborted) return;
        for (const id of utteranceIds) {
          openUtteranceIdsRef.current.delete(id);
          openUtteranceIdsRef.current.delete(`native:${id}`);
          utteranceOriginRunIdRef.current.delete(id);
          utteranceOriginRunIdRef.current.delete(`native:${id}`);
          utteranceStopEpochRef.current.delete(id);
          utteranceStopEpochRef.current.delete(`native:${id}`);
          utteranceStopPreviewRef.current.delete(id);
          utteranceStopPreviewRef.current.delete(`native:${id}`);
          lastPartialSteerTextRef.current.delete(id);
          lastPartialSteerTextRef.current.delete(`native:${id}`);
          partialSteerStartedIdleRunRef.current.delete(id);
          partialSteerStartedIdleRunRef.current.delete(`native:${id}`);
          if (
            activeSpeechUtteranceIdRef.current === id ||
            activeSpeechUtteranceIdRef.current === `native:${id}`
          ) {
            activeSpeechUtteranceIdRef.current = null;
          }
          if (
            pendingUtteranceRef.current?.key === id ||
            pendingUtteranceRef.current?.key === `native:${id}`
          ) {
            clearPendingUtterance();
          }
          markUtteranceSettled(id);
        }
      },
      onBackpressureDrop: () => {
        if (signal.aborted) return;
        clearDeferredVoiceAction();
        const activeUid = activeSpeechUtteranceIdRef.current;
        let hadIdleStreaming = false;
        if (activeUid) {
          openUtteranceIdsRef.current.delete(activeUid);
          utteranceOriginRunIdRef.current.delete(activeUid);
          utteranceStopEpochRef.current.delete(activeUid);
          utteranceStopPreviewRef.current.delete(activeUid);
          lastPartialSteerTextRef.current.delete(activeUid);
          hadIdleStreaming = partialSteerStartedIdleRunRef.current.delete(activeUid);
          markUtteranceSettled(activeUid);
          activeSpeechUtteranceIdRef.current = null;
          droppedAudioInFlightRef.current = false;
        } else {
          utteranceStopEpochRef.current.delete("__unnamed__");
          utteranceStopPreviewRef.current.delete("__unnamed__");
          lastPartialSteerTextRef.current.delete("__unnamed__");
          hadIdleStreaming = partialSteerStartedIdleRunRef.current.delete("__unnamed__");
          activeAnonPartialUidRef.current = null;
          droppedAudioInFlightRef.current = true;
        }
        clearPendingUtterance();
        setLivePartial("");
        if (!resumeBargeInIfNeeded() && hadIdleStreaming) {
          clearBargeInState();
          clientRef.current?.resumeAfterBargeIn();
        }
        showToast("音频发送拥塞丢帧，本次语音已作废，请重说", 3000, { tone: "warn" });
      },
      onBackpressureRecovered: () => {
        if (signal.aborted) return;
        droppedAudioInFlightRef.current = false;
        openUtteranceIdsRef.current.clear();
        utteranceOriginRunIdRef.current.clear();
        utteranceStopEpochRef.current.clear();
        lastPartialSteerTextRef.current.clear();
        partialSteerStartedIdleRunRef.current.clear();
        activeAnonPartialUidRef.current = null;
        unnamedSpeechOriginRunIdRef.current = null;
        activeSpeechUtteranceIdRef.current = null;
      },
      onPartial: (text, utteranceId, audioIncomplete, voicedMs) => {
        if (signal.aborted) return;
        stopSpeech();
        // Always detect explicit emergency-stop previews FIRST (even while idle or if status lags)
        // so the same utterance's final transcript can never dispatch `task.start` or `task.steer`.
        if (isEmergencyStopUtterance(text, { partial: true })) {
          triggerVoiceEmergencyStop({ utteranceId, fromPartial: true });
          return;
        }
        if (audioIncomplete) {
          if (utteranceId) {
            openUtteranceIdsRef.current.delete(utteranceId);
            utteranceStopPreviewRef.current.delete(utteranceId);
            lastPartialSteerTextRef.current.delete(utteranceId);
          } else {
            utteranceStopPreviewRef.current.delete("__unnamed__");
            lastPartialSteerTextRef.current.delete("__unnamed__");
          }
          markUtteranceSettled(utteranceId);
          if (utteranceId && activeSpeechUtteranceIdRef.current === utteranceId) {
            activeSpeechUtteranceIdRef.current = null;
          }
          return;
        }
        if (
          (utteranceId && settledUtteranceIdsRef.current.has(utteranceId)) ||
          droppedAudioInFlightRef.current
        ) {
          return;
        }
        const previewKey = utteranceId ?? "__unnamed__";
        const uttStopEpoch = rememberUtteranceStopEpoch(previewKey);
        const currentStopEpoch = statusRef.current?.stop_epoch;
        if (
          typeof uttStopEpoch === "number" &&
          typeof currentStopEpoch === "number" &&
          uttStopEpoch !== currentStopEpoch
        ) {
          return;
        }
        const nextPreview = updateUtteranceStopPreview(
          utteranceStopPreviewRef.current.get(previewKey),
          text,
          isEmergencyStopUtterance,
          { voicedMs },
        );
        if (nextPreview) {
          utteranceStopPreviewRef.current.set(previewKey, nextPreview);
          while (utteranceStopPreviewRef.current.size > MAX_TRACKED_UTTERANCE_IDS) {
            const oldestKey = utteranceStopPreviewRef.current.keys().next().value;
            if (oldestKey === undefined) break;
            utteranceStopPreviewRef.current.delete(oldestKey);
          }
        }
        if (utteranceId) {
          openUtteranceIdsRef.current.add(utteranceId);
          activeSpeechUtteranceIdRef.current = utteranceId;
        }
        const isIdleStreamingRun =
          partialSteerStartedIdleRunRef.current.has(previewKey) ||
          isUnpromotedStreamingInit(previewKey);
        if (!isIdleStreamingRun) {
          rememberUtteranceOriginRun(utteranceId);
        }
        pulseUserSpeaking(1100);
        clearToast();
        clearRecognized();
        setLivePartial(`${text}…`);

        const isStopPreview = Boolean(nextPreview && !nextPreview.sawNonStopContinuation);
        const actWhileSpeaking = settingsRef.current?.act_while_speaking !== false;
        const voiceAutoSend = settingsRef.current?.voice_auto_send !== false;
        const statusNowActive = Boolean(statusRef.current?.active);
        if (
          shouldDispatchPartialSteer({
            text,
            prevDispatchedText: lastPartialSteerTextRef.current.get(previewKey),
            actWhileSpeaking,
            voiceAutoSend,
            isStopPreview,
            isNoise: isIdleVoiceNoise(text),
            audioIncomplete,
            statusActive: statusNowActive,
            bargeInActive: bargeInActiveRef.current,
            isIdleStreamingRun,
            utteranceStopEpoch: uttStopEpoch,
            currentStopEpoch,
          })
        ) {
          const wasIdle = !statusNowActive;
          let effectiveUid = utteranceId;
          if (!effectiveUid) {
            if (!activeAnonPartialUidRef.current) {
              activeAnonPartialUidRef.current = `partial-anon-${++partialAnonSeqRef.current}`;
            }
            effectiveUid = activeAnonPartialUidRef.current;
          }
          const audioSessionId = handle?.getSessionId() ?? audioStreamRef.current?.getSessionId();
          if (clientRef.current?.partialSteer(text, effectiveUid, uttStopEpoch, audioSessionId)) {
            lastPartialSteerTextRef.current.set(previewKey, text);
            while (lastPartialSteerTextRef.current.size > MAX_TRACKED_UTTERANCE_IDS) {
              const oldestKey = lastPartialSteerTextRef.current.keys().next().value;
              if (oldestKey === undefined) break;
              lastPartialSteerTextRef.current.delete(oldestKey);
            }
            if (wasIdle) {
              rememberBoundedId(partialSteerStartedIdleRunRef.current, previewKey);
              bargeInActiveRef.current = true;
              bargeInHoldReasonRef.current = null;
              bargeInRunIdRef.current = null;
              setBargeInActive(true);
            }
          }
        }
      },
      onFinal: (payload) => {
        if (signal.aborted) return;
        if (
          !payload.chunkTruncated &&
          drainingStreamRef.current === handle &&
          !handle?.hasPendingDrain()
        ) {
          drainingStreamRef.current = null;
        }
        handleFinalVoiceText(payload);
        if (!payload.chunkTruncated && openUtteranceIdsRef.current.size === 0) {
          setLivePartial("");
          clearUserSpeaking();
        }
        if (!payload.chunkTruncated && micOnRef.current && !bargeInActiveRef.current) {
          setVoiceHint("聆听中");
        }
      },
      onFlushed: (info) => {
        const isCurrentOrDraining =
          audioStreamRef.current === handle || drainingStreamRef.current === handle;
        if (!isCurrentOrDraining) return;
        if (drainingStreamRef.current === handle) {
          drainingStreamRef.current = null;
        }
        const hadDeferred = Boolean(deferredVoiceTextRef.current);
        const hadPendingChunk = Boolean(pendingUtteranceRef.current);
        const hadIdleStreaming = partialSteerStartedIdleRunRef.current.size > 0;
        clearDeferredVoiceAction();
        if (hadPendingChunk) {
          clearPendingUtterance();
          setLivePartial("");
        }
        openUtteranceIdsRef.current.clear();
        utteranceOriginRunIdRef.current.clear();
        utteranceStopEpochRef.current.clear();
        lastPartialSteerTextRef.current.clear();
        partialSteerStartedIdleRunRef.current.clear();
        activeAnonPartialUidRef.current = null;
        unnamedSpeechOriginRunIdRef.current = null;
        activeSpeechUtteranceIdRef.current = null;
        if (hadDeferred || hadPendingChunk || info.hadUnfinalizedSpeech) {
          const preservedPause = preserveBargeInHoldOnError(hadIdleStreaming);
          const msg = preservedPause
            ? "语音收尾异常，任务已保持暂停，请重试、改用文字或手动继续"
            : "语音收尾异常，未执行未确认指令，请重试";
          showToast(msg, 3400, { tone: preservedPause ? "error" : "warn" });
          onVoiceError?.(msg);
          return;
        }
        if (!resumeBargeInIfNeeded() && hadIdleStreaming) {
          discardUnpromotedStreamingInit();
        }
      },
      onUnavailable: (detail, source) => {
        const isCurrentOrDraining =
          audioStreamRef.current === handle || drainingStreamRef.current === handle;
        if (!isCurrentOrDraining) return;
        const hadIdleStreaming = partialSteerStartedIdleRunRef.current.size > 0;
        clearDeferredVoiceAction();
        openUtteranceIdsRef.current.clear();
        utteranceOriginRunIdRef.current.clear();
        utteranceStopEpochRef.current.clear();
        lastPartialSteerTextRef.current.clear();
        partialSteerStartedIdleRunRef.current.clear();
        activeAnonPartialUidRef.current = null;
        unnamedSpeechOriginRunIdRef.current = null;
        activeSpeechUtteranceIdRef.current = null;
        if (drainingStreamRef.current === handle) {
          drainingStreamRef.current = null;
        }
        if (pendingUtteranceRef.current) {
          clearPendingUtterance();
          setLivePartial("");
        }
        const preservedPause = preserveBargeInHoldOnError(hadIdleStreaming);
        const fallbackDetail =
          source === "transcript.error" ? "语音识别失败，请重试" : "语音服务暂不可用";
        const toastMsg = preservedPause
          ? "语音识别失败，任务已保持暂停，请重试或改用文字"
          : detail || fallbackDetail;
        const toastMs = preservedPause ? 3600 : 3200;
        if (audioStreamRef.current === handle) {
          teardownAudio({ graceful: false });
        } else {
          resumeBargeInIfNeeded();
        }
        showToast(toastMsg, toastMs, { tone: "error" });
        onVoiceError?.(toastMsg);
      },
      onClose: (info) => {
        const isCurrentOrDraining =
          audioStreamRef.current === handle || drainingStreamRef.current === handle;
        if (!isCurrentOrDraining) return;
        const hadDeferred = Boolean(deferredVoiceTextRef.current);
        const hadPendingChunk = Boolean(pendingUtteranceRef.current);
        const hadIdleStreaming = partialSteerStartedIdleRunRef.current.size > 0;
        const hadLocalOpenSpeech =
          openUtteranceIdsRef.current.size > 0 || Boolean(activeSpeechUtteranceIdRef.current);
        const unresolvedSpeech = Boolean(
          info?.hadUnfinalizedSpeech || hadDeferred || hadPendingChunk || hadLocalOpenSpeech,
        );
        clearDeferredVoiceAction();
        openUtteranceIdsRef.current.clear();
        utteranceOriginRunIdRef.current.clear();
        utteranceStopEpochRef.current.clear();
        lastPartialSteerTextRef.current.clear();
        partialSteerStartedIdleRunRef.current.clear();
        activeAnonPartialUidRef.current = null;
        unnamedSpeechOriginRunIdRef.current = null;
        activeSpeechUtteranceIdRef.current = null;
        if (drainingStreamRef.current === handle) {
          drainingStreamRef.current = null;
        }
        if (pendingUtteranceRef.current) {
          clearPendingUtterance();
          setLivePartial("");
          if (!info?.timedOut && !unresolvedSpeech) {
            showToast("语音连接断开，长语音未完整接收，已取消", 3000, { tone: "warn" });
          }
        }
        if (unresolvedSpeech) {
          const preservedPause = preserveBargeInHoldOnError(hadIdleStreaming);
          const msg = info?.timedOut
            ? preservedPause
              ? "语音收尾超时，任务已保持暂停，请重试、改用文字或手动继续"
              : "语音收尾超时，未执行未确认指令，请重试"
            : preservedPause
              ? "语音连接中断，任务已保持暂停，请重试、改用文字或手动继续"
              : "语音连接断开，未执行未确认指令，请重试";
          showToast(msg, 3600, { tone: preservedPause ? "error" : "warn" });
          onVoiceError?.(msg);
          if (audioStreamRef.current === handle) {
            audioStreamRef.current = null;
            activeAudioBindingRef.current = null;
            teardownAudio({ graceful: false });
          } else {
            resumeBargeInIfNeeded();
          }
          return;
        }
        if (audioStreamRef.current === handle) {
          audioStreamRef.current = null;
          activeAudioBindingRef.current = null;
          if (audioRef.current || micStartingRef.current) {
            teardownAudio({ graceful: false });
            const msg = "语音已断开，请重试";
            showToast(msg, 3200, { tone: "error" });
            onVoiceError?.(msg);
          } else {
            resumeBargeInIfNeeded();
          }
        } else {
          resumeBargeInIfNeeded();
        }
      },
    });
    audioStreamRef.current = handle;
  }, [
    clearDeferredVoiceAction,
    clearPendingUtterance,
    clearRecognized,
    clearToast,
    clearUserSpeaking,
    clientRef,
    discardUnpromotedStreamingInit,
    expandHud,
    handleFinalVoiceText,
    isUnpromotedStreamingInit,
    markUtteranceSettled,
    onVoiceError,
    preserveBargeInHoldOnError,
    pulseUserSpeaking,
    rememberUtteranceOriginRun,
    rememberUtteranceStopEpoch,
    resetCaptureSessionState,
    resolvePartialIntervalMs,
    resumeBargeInIfNeeded,
    setDispatchError,
    setNotice,
    settingsRef,
    showToast,
    statusRef,
    stopSpeech,
    teardownAudio,
    triggerVoiceEmergencyStop,
    ttsSpeakingRef,
  ]);

  const handleVoiceSettingsChange = useCallback(
    (prev: UiSettings, next: UiSettings) => {
      const bound = activeAudioBindingRef.current;
      const effectivePrevChannel = bound ? bound.channel : prev.voice_channel;
      const gatewayChanged = bound
        ? bound.gatewayUrl !== next.gateway_url
        : prev.gateway_url !== next.gateway_url;
      const action = decideVoiceSettingsChangeAction({
        prevChannel: effectivePrevChannel,
        nextChannel: next.voice_channel,
        gatewayChanged,
        micOn: micOnRef.current,
        micStarting: micStartingRef.current,
        drainingReopen: drainingReopenRef.current,
      });
      if (action === "none") {
        return;
      }

      const nextChannelLabel =
        next.voice_channel === "local" ? "本机极速识别" : "远端网关识别";

      if (action === "defer_reopen_off") {
        showToast("语音输入已关闭，当前语音收尾后将不再开麦", 2600, { tone: "info" });
        return;
      }
      if (action === "defer_reopen_switch") {
        showToast(`已切换为${nextChannelLabel}，收尾后自动重连`, 2600, { tone: "info" });
        return;
      }
      if (action === "teardown_graceful" || action === "teardown_immediate") {
        teardownAudio({ graceful: action === "teardown_graceful" });
        if (next.voice_channel === "off") {
          showToast("语音输入已关闭，已安全关闭麦克风", 2600, { tone: "info" });
        } else {
          showToast("网关地址已更新，已安全关闭麦克风", 2600, { tone: "warn" });
        }
        return;
      }
      if (action === "reconnect_graceful" || action === "reconnect_immediate") {
        teardownAudio({ graceful: action === "reconnect_graceful" });
        void toggleVoice();
        showToast(`已切换为${nextChannelLabel}`, 2400, { tone: "info" });
      }
    },
    [showToast, teardownAudio, toggleVoice],
  );

  const voicePhase = deriveVoiceActivityPhase({
    micOn,
    micStarting,
    isBargeIn: Boolean(statusActive && (statusBargeIn || bargeInActive)),
    userSpeaking,
    hasLivePartial: Boolean(livePartial),
  });

  return {
    micOn,
    micStarting,
    drainingReopen,
    micOnRef,
    micStartingRef,
    bargeInActive,
    userSpeaking,
    voicePhase,
    audioLevel,
    voiceHint,
    livePartial,
    lastRecognized,
    voiceActive: micOn || micStarting,
    teardownAudio,
    toggleVoice,
    handleVoiceSettingsChange,
    resetForStop,
    clearBargeInState,
    resumeBargeInIfIdleSpeech,
    hasLiveCapture,
    cleanupVoice,
  };
}
