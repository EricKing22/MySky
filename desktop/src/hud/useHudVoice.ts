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
import type { HudStatus, NoticeItem, UiSettings } from "../shared/types";
import {
  decideSpeechStartAction,
  decideVoiceFinalRoute,
  deriveVoiceActivityPhase,
  formatAudioFinalErrorToast,
  mergeUtteranceChunk,
  quantizeAudioLevel,
  rememberBoundedId,
  shouldClearLocalBargeInOnStatus,
  shouldResumeBargeInOnTeardown,
  UTTERANCE_CHUNK_TTL_MS,
  VOICE_SPEECH_HOLD_MS,
  VOICE_SPEECH_RMS_THRESHOLD,
  type BargeInHoldReason,
  type PendingUtterance,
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
  onUserUtterance?: (text: string) => void;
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
    onUserUtterance,
  } = opts;

  const [micOn, setMicOn] = useState(false);
  const [micStarting, setMicStarting] = useState(false);
  const [audioLevel, setAudioLevel] = useState(0);
  const [voiceHint, setVoiceHint] = useState("");
  const [livePartial, setLivePartial] = useState("");
  const [lastRecognized, setLastRecognized] = useState("");
  const [bargeInActive, setBargeInActive] = useState(false);
  const [userSpeaking, setUserSpeaking] = useState(false);

  const micOnRef = useRef(micOn);
  const micStartingRef = useRef(micStarting);
  const bargeInActiveRef = useRef(bargeInActive);
  const bargeInRunIdRef = useRef<number | null>(null);
  const bargeInHoldReasonRef = useRef<BargeInHoldReason | null>(null);
  const prevBackendBargeInRef = useRef(statusBargeIn);
  micOnRef.current = micOn;
  micStartingRef.current = micStarting;
  bargeInActiveRef.current = bargeInActive;

  const audioRef = useRef<MicStreamCapture | null>(null);
  const audioStreamRef = useRef<AudioStreamHandle | null>(null);
  const drainingStreamRef = useRef<AudioStreamHandle | null>(null);
  const captureAbortRef = useRef<AbortController>(new AbortController());
  const pendingUtteranceRef = useRef<PendingUtterance | null>(null);
  const settledUtteranceIdsRef = useRef<Set<string>>(new Set());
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

  const resetCaptureSessionState = useCallback(() => {
    captureAbortRef.current.abort();
    captureAbortRef.current = new AbortController();
    clearPendingUtterance();
    settledUtteranceIdsRef.current.clear();
    activeSpeechUtteranceIdRef.current = null;
    poisonedUnidentifiedRef.current = false;
    droppedAudioInFlightRef.current = false;
  }, [clearPendingUtterance]);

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

  const resumeBargeInIfIdleSpeech = useCallback((): boolean => {
    if (activeSpeechUtteranceIdRef.current) return false;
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
      if (drainingStreamRef.current) {
        drainingStreamRef.current.closeImmediate();
        drainingStreamRef.current = null;
      }
      audioRef.current?.stop({ flushTail: graceful });
      audioRef.current = null;
      const stream = audioStreamRef.current;
      audioStreamRef.current = null;
      let gracefulDrainActive = false;
      if (stream) {
        if (graceful) {
          gracefulDrainActive = stream.close({ graceful: true, drainTimeoutMs: 1200 });
          if (gracefulDrainActive) {
            drainingStreamRef.current = stream;
          }
        } else {
          stream.closeImmediate();
        }
      }
      if (!graceful) {
        resetCaptureSessionState();
      }
      resumeBargeInIfNeeded({
        stoppingTask: teardownOpts?.stoppingTask,
        gracefulDrainActive,
      });
      micOnRef.current = false;
      micStartingRef.current = false;
      setMicOn(false);
      setMicStarting(false);
      setAudioLevel(0);
      clearUserSpeaking();
      setVoiceHint("");
      if (!graceful) {
        setLivePartial("");
        clearRecognized();
      }
    },
    [clearRecognized, clearUserSpeaking, resetCaptureSessionState, resumeBargeInIfNeeded],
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

  // Synchronize local barge-in state when the backend task stops, switches run_id,
  // or transitions `barge_in` from true -> false (e.g. backend auto-resume).
  useEffect(() => {
    const prevBackendBargeIn = prevBackendBargeInRef.current;
    prevBackendBargeInRef.current = statusBargeIn;
    if (
      shouldClearLocalBargeInOnStatus({
        bargeInActive: bargeInActiveRef.current,
        statusActive,
        prevBackendBargeIn,
        backendBargeIn: statusBargeIn,
        bargeInRunId: bargeInRunIdRef.current,
        currentRunId: statusRunId,
      })
    ) {
      clearBargeInState();
    }
  }, [clearBargeInState, statusActive, statusBargeIn, statusRunId]);

  // Report both active-run state and actual TTS playback state to the audio gate.
  useEffect(() => {
    audioStreamRef.current?.setActive(isRunning, ttsSpeaking, resolvePartialIntervalMs());
  }, [isRunning, resolvePartialIntervalMs, ttsSpeaking]);

  const markUtteranceSettled = useCallback((utteranceId?: string) => {
    if (utteranceId) {
      rememberBoundedId(settledUtteranceIdsRef.current, utteranceId);
    }
  }, []);

  const triggerVoiceEmergencyStop = useCallback(
    (stopOpts: { utteranceId?: string; chunkTruncated?: boolean; fromPartial?: boolean }) => {
      clearPendingUtterance();
      clearBargeInState();
      setLivePartial("");
      if (stopOpts.utteranceId) {
        markUtteranceSettled(stopOpts.utteranceId);
      } else if (stopOpts.fromPartial || stopOpts.chunkTruncated) {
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

  const handleFinalVoiceText = useCallback(
    (payload: AudioFinalPayload) => {
      const text = payload.text.trim();
      if (
        !payload.chunkTruncated &&
        payload.utteranceId &&
        activeSpeechUtteranceIdRef.current === payload.utteranceId
      ) {
        activeSpeechUtteranceIdRef.current = null;
      }
      const hasNewerActiveSpeech = Boolean(
        activeSpeechUtteranceIdRef.current &&
          activeSpeechUtteranceIdRef.current !== payload.utteranceId,
      );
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

      // Audio transport/chunk/model errors must NEVER be treated as benign silence that
      // auto-resumes a paused barge-in task. Keep any active barge-in pause intact and alert user.
      if (payload.error) {
        clearPendingUtterance();
        setLivePartial("");
        if (payload.utteranceId) {
          markUtteranceSettled(payload.utteranceId);
        } else if (payload.chunkTruncated) {
          poisonedUnidentifiedRef.current = true;
        }
        const statusNowActive = Boolean(statusRef.current?.active);
        if (statusNowActive && bargeInActiveRef.current) {
          bargeInHoldReasonRef.current = "error";
        }
        const errorRoute = decideVoiceFinalRoute({
          text,
          statusActive: statusNowActive,
          bargeInActive: bargeInActiveRef.current,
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
          showToast(
            formatAudioFinalErrorToast(payload.error, {
              statusActive: statusNowActive,
              bargeInActive: bargeInActiveRef.current,
            }),
            3200,
            { tone: "warn" },
          );
        }
        return;
      }

      // Gateway-suppressed noise/echo finals must never trigger steer/start or ack_applied;
      // route directly through `decideVoiceFinalRoute` so active barge-in resumes cleanly.
      if (payload.suppressed) {
        clearPendingUtterance();
        setLivePartial("");
        markUtteranceSettled(payload.utteranceId);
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
        }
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
        resumeIfDiscarded();
        return;
      }
      if (!payload.utteranceId && poisonedUnidentifiedRef.current) {
        clearPendingUtterance();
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
        text,
      });
      if (merged.abandonedPrevKey && merged.abandonedPrevKey !== "__default__") {
        markUtteranceSettled(merged.abandonedPrevKey);
      }
      if (!merged.ok) {
        markUtteranceSettled(payload.utteranceId);
        setLivePartial("");
        showToast(
          merged.reason === "missing_chunk"
            ? "语音分段丢失，请重新口述"
            : "语音指令过长，请分段下达",
          merged.reason === "missing_chunk" ? 2800 : 3000,
          { tone: "warn" },
        );
        resumeIfDiscarded();
        return;
      }
      if (merged.abandonedPrevKey) {
        showToast("上一条长语音未完整结束，已忽略", 2400, { tone: "warn" });
      }

      if (payload.chunkTruncated) {
        const timer = window.setTimeout(() => {
          pendingUtteranceRef.current = null;
          markUtteranceSettled(payload.utteranceId);
          if (payload.utteranceId && activeSpeechUtteranceIdRef.current === payload.utteranceId) {
            activeSpeechUtteranceIdRef.current = null;
          }
          setLivePartial("");
          showToast("长语音接收超时，未执行，请重试", 3000, { tone: "warn" });
          const timeoutRoute = decideVoiceFinalRoute({
            text: "",
            statusActive: Boolean(statusRef.current?.active),
            bargeInActive: bargeInActiveRef.current,
            voiceAutoSend: settingsRef.current?.voice_auto_send !== false,
            isStop: false,
            discarded: true,
            holdReason: bargeInHoldReasonRef.current,
            hasNewerActiveSpeech: Boolean(activeSpeechUtteranceIdRef.current),
            bargeInRunId: bargeInRunIdRef.current,
            currentRunId: statusRef.current?.run_id,
          });
          if (timeoutRoute === "resume") {
            resumeBargeInIfNeeded();
          }
        }, UTTERANCE_CHUNK_TTL_MS);
        pendingUtteranceRef.current = {
          key: merged.uttKey,
          parts: merged.parts,
          lastIndex: merged.chunkIdx,
          timer,
        };
        if (merged.joined) setLivePartial(`${merged.joined}…`);
        return;
      }

      const finalText = merged.joined;
      const route = decideVoiceFinalRoute({
        text: finalText,
        statusActive: Boolean(statusRef.current?.active),
        bargeInActive: bargeInActiveRef.current,
        voiceAutoSend: settingsRef.current?.voice_auto_send !== false,
        isStop: Boolean(finalText && isEmergencyStopUtterance(finalText)),
        suppressed: payload.suppressed,
        appliedSteer: payload.appliedSteer,
        isNoise: isIdleVoiceNoise(finalText),
        holdReason: bargeInHoldReasonRef.current,
        hasNewerActiveSpeech,
        bargeInRunId: bargeInRunIdRef.current,
        currentRunId: statusRef.current?.run_id,
      });

      if (route === "stop") {
        triggerVoiceEmergencyStop({ utteranceId: payload.utteranceId });
        return;
      }

      markUtteranceSettled(payload.utteranceId);

      if (route === "ack_applied") {
        clearBargeInState();
        if (finalText) {
          clearToast();
          showRecognized(finalText, 3000);
          onUserUtterance?.(finalText);
        } else {
          showToast(STEER_APPLIED_TOAST, 2000, { tone: "info" });
        }
        return;
      }
      if (route === "resume") {
        resumeBargeInIfNeeded();
        return;
      }
      if (route === "ignore") {
        return;
      }
      if (route === "draft") {
        if (statusRef.current?.active && bargeInActiveRef.current) {
          bargeInHoldReasonRef.current = "draft";
        }
        setInput(finalText);
        if (bargeInActiveRef.current && micOnRef.current) {
          setVoiceHint(BARGE_IN_DRAFT_HINT);
        }
        expandHud({ focus: true });
        scheduleDomFocus(() => inputRef.current?.focus(), 60);
        return;
      }
      if (route === "steer") {
        if (steerGoal(finalText)) {
          showRecognized(finalText, 3000);
        }
        return;
      }
      showRecognized(finalText, 3000);
      submitGoal(finalText);
    },
    [
      clearBargeInState,
      clearPendingUtterance,
      clearToast,
      expandHud,
      inputRef,
      markUtteranceSettled,
      onUserUtterance,
      resumeBargeInIfNeeded,
      scheduleDomFocus,
      setInput,
      settingsRef,
      showRecognized,
      showToast,
      statusRef,
      steerGoal,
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
      resumeBargeInIfNeeded();
    }
    resetCaptureSessionState();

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
          setVoiceHint("聆听中");
        } else {
          teardownAudio({ graceful: false });
        }
      },
      onSpeechStart: (_isBargeIn, utteranceId) => {
        if (signal.aborted) return;
        activeSpeechUtteranceIdRef.current = utteranceId ?? null;
        pulseUserSpeaking(900);
        stopSpeech();
        const speechAction = decideSpeechStartAction({
          statusActive: Boolean(statusRef.current?.active),
          bargeInActive: bargeInActiveRef.current,
        });
        if (speechAction === "barge_in" && clientRef.current?.bargeIn()) {
          bargeInActiveRef.current = true;
          bargeInHoldReasonRef.current = null;
          bargeInRunIdRef.current =
            typeof statusRef.current?.run_id === "number" ? statusRef.current.run_id : null;
          setBargeInActive(true);
        }
        setVoiceHint(bargeInActiveRef.current ? BARGE_IN_VOICE_HINT : "聆听中…");
      },
      onBackpressureDrop: () => {
        if (signal.aborted) return;
        const activeUid = activeSpeechUtteranceIdRef.current;
        if (activeUid) {
          markUtteranceSettled(activeUid);
          activeSpeechUtteranceIdRef.current = null;
          droppedAudioInFlightRef.current = false;
        } else {
          droppedAudioInFlightRef.current = true;
        }
        clearPendingUtterance();
        setLivePartial("");
        resumeBargeInIfNeeded();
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
        // Always detect explicit emergency-stop previews FIRST (even while idle or if status lags)
        // so the same utterance's final transcript can never dispatch `task.start` or `task.steer`.
        if (isEmergencyStopUtterance(text, { partial: true })) {
          triggerVoiceEmergencyStop({ utteranceId, fromPartial: true });
          return;
        }
        if (audioIncomplete) {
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
        if (utteranceId) {
          activeSpeechUtteranceIdRef.current = utteranceId;
        }
        pulseUserSpeaking(1100);
        clearToast();
        clearRecognized();
        setLivePartial(`${text}…`);
      },
      onFinal: (payload) => {
        if (signal.aborted) return;
        if (!payload.chunkTruncated && drainingStreamRef.current === handle) {
          drainingStreamRef.current = null;
        }
        if (!payload.chunkTruncated) {
          setLivePartial("");
          clearUserSpeaking();
        }
        handleFinalVoiceText(payload);
        if (!payload.chunkTruncated && micOnRef.current && !bargeInActiveRef.current) {
          setVoiceHint("聆听中");
        }
      },
      onUnavailable: (detail) => {
        const isCurrentOrDraining =
          audioStreamRef.current === handle || drainingStreamRef.current === handle;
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
        } else if (isCurrentOrDraining) {
          resumeBargeInIfNeeded();
        }
      },
      onClose: () => {
        const isCurrentOrDraining =
          audioStreamRef.current === handle || drainingStreamRef.current === handle;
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
          } else {
            resumeBargeInIfNeeded();
          }
        } else if (isCurrentOrDraining) {
          resumeBargeInIfNeeded();
        }
      },
    });
    audioStreamRef.current = handle;
  }, [
    clearPendingUtterance,
    clearRecognized,
    clearToast,
    clearUserSpeaking,
    clientRef,
    expandHud,
    handleFinalVoiceText,
    markUtteranceSettled,
    pulseUserSpeaking,
    resetCaptureSessionState,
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
    resetForStop,
    clearBargeInState,
    resumeBargeInIfIdleSpeech,
    hasLiveCapture,
    cleanupVoice,
  };
}
