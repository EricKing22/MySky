import type React from "react";
import { useCallback, useEffect, useRef, useState } from "react";
import { MicStreamCapture } from "../shared/audio";
import type { AudioFinalPayload, AudioStreamHandle, MySkyHudClient } from "../shared/client";
import { isEmergencyStopUtterance, isIdleVoiceNoise } from "../shared/copy";
import type { HudStatus, NoticeItem, UiSettings } from "../shared/types";
import {
  mergeUtteranceChunk,
  rememberBoundedId,
  UTTERANCE_CHUNK_TTL_MS,
  type PendingUtterance,
} from "./hudHelpers";

export interface UseHudVoiceOptions {
  clientRef: React.MutableRefObject<MySkyHudClient | null>;
  statusRef: React.MutableRefObject<HudStatus | null>;
  settingsRef: React.MutableRefObject<UiSettings | null>;
  ttsSpeakingRef: React.MutableRefObject<boolean>;
  inputRef: React.MutableRefObject<HTMLInputElement | null>;
  isRunning: boolean;
  ttsSpeaking: boolean;
  stopSpeech: () => void;
  stopTaskCore: (reason: string) => boolean;
  submitGoal: (rawText?: string) => void;
  expandHud: (opts?: { focus?: boolean }) => void;
  scheduleDomFocus: (fn: () => void, delayMs?: number) => void;
  clearToast: () => void;
  showToast: (text: string, ms?: number, opts?: { tone?: "info" | "warn" | "error" }) => void;
  setInput: React.Dispatch<React.SetStateAction<string>>;
  setDispatchError: React.Dispatch<React.SetStateAction<string>>;
  setNotice: React.Dispatch<React.SetStateAction<NoticeItem | null>>;
}

export function useHudVoice(opts: UseHudVoiceOptions) {
  const {
    clientRef,
    statusRef,
    settingsRef,
    ttsSpeakingRef,
    inputRef,
    isRunning,
    ttsSpeaking,
    stopSpeech,
    stopTaskCore,
    submitGoal,
    expandHud,
    scheduleDomFocus,
    clearToast,
    showToast,
    setInput,
    setDispatchError,
    setNotice,
  } = opts;

  const [micOn, setMicOn] = useState(false);
  const [micStarting, setMicStarting] = useState(false);
  const [audioLevel, setAudioLevel] = useState(0);
  const [voiceHint, setVoiceHint] = useState("");
  const [livePartial, setLivePartial] = useState("");
  const [lastRecognized, setLastRecognized] = useState("");

  const micOnRef = useRef(micOn);
  const micStartingRef = useRef(micStarting);
  micOnRef.current = micOn;
  micStartingRef.current = micStarting;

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

  /**
   * Release microphone tracks and AudioContext immediately.
   * When `graceful` is true (user clicked mic-off), flushes any buffered tail PCM samples
   * before sending `flush` and keeps the socket briefly in `drainingStreamRef` so any trailing
   * final transcript still completes cleanly without colliding with a newly reopened mic.
   */
  const teardownAudio = useCallback(
    (teardownOpts?: { graceful?: boolean }) => {
      const graceful = Boolean(teardownOpts?.graceful);
      if (drainingStreamRef.current) {
        drainingStreamRef.current.closeImmediate();
        drainingStreamRef.current = null;
      }
      if (!graceful) {
        resetCaptureSessionState();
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
    [clearRecognized, resetCaptureSessionState],
  );

  const resetForStop = useCallback(
    (stopOpts?: { keepMic?: boolean }) => {
      clearPendingUtterance();
      if (stopOpts?.keepMic) {
        setLivePartial("");
        clearRecognized();
        audioStreamRef.current?.setActive(false, false);
        if (micOnRef.current) setVoiceHint("聆听中");
      } else {
        teardownAudio({ graceful: false });
      }
    },
    [clearPendingUtterance, clearRecognized, teardownAudio],
  );

  const hasLiveCapture = useCallback(
    () => Boolean(audioRef.current || micStartingRef.current),
    [],
  );

  const cleanupVoice = useCallback(() => {
    clearRecognized();
    clearPendingUtterance();
    teardownAudio({ graceful: false });
  }, [clearPendingUtterance, clearRecognized, teardownAudio]);

  // Report both active-run state and actual TTS playback state to the audio gate.
  useEffect(() => {
    audioStreamRef.current?.setActive(isRunning, ttsSpeaking);
  }, [isRunning, ttsSpeaking]);

  const markUtteranceSettled = useCallback((utteranceId?: string) => {
    if (utteranceId) {
      rememberBoundedId(settledUtteranceIdsRef.current, utteranceId);
    }
  }, []);

  const triggerVoiceEmergencyStop = useCallback(
    (stopOpts: { utteranceId?: string; chunkTruncated?: boolean; fromPartial?: boolean }) => {
      clearPendingUtterance();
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
        if (!keepMic) teardownAudio({ graceful: false });
        clientRef.current?.stopGoal("voice_stop");
        showToast("当前已停止", 1800, { tone: "info" });
      }
    },
    [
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
        return;
      }
      if (merged.abandonedPrevKey) {
        showToast("上一条长语音未完整结束，已忽略", 2400, { tone: "warn" });
      }

      if (payload.chunkTruncated) {
        const timer = window.setTimeout(() => {
          pendingUtteranceRef.current = null;
          markUtteranceSettled(payload.utteranceId);
          setLivePartial("");
          showToast("长语音接收超时，未执行，请重试", 3000, { tone: "warn" });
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
      inputRef,
      markUtteranceSettled,
      scheduleDomFocus,
      setInput,
      settingsRef,
      showRecognized,
      showToast,
      statusRef,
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
          const running = Boolean(
            statusRef.current?.active && statusRef.current?.state === "running",
          );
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
    clientRef,
    expandHud,
    handleFinalVoiceText,
    markUtteranceSettled,
    resetCaptureSessionState,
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

  return {
    micOn,
    micStarting,
    micOnRef,
    micStartingRef,
    audioLevel,
    voiceHint,
    livePartial,
    lastRecognized,
    voiceActive: micOn || micStarting,
    teardownAudio,
    toggleVoice,
    resetForStop,
    hasLiveCapture,
    cleanupVoice,
  };
}
