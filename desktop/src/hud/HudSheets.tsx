import { useEffect, useRef } from "react";
import type React from "react";
import { humanizeNoticeText } from "../shared/copy";
import type { ConfirmRequest, NoticeItem } from "../shared/types";
import { DismissGlyph, LevelBars } from "./Glyphs";
import type { DialogueEntry, VoiceActivityPhase } from "./hudHelpers";

export interface HudSheetsProps {
  isOpen: boolean;
  confirmReq: ConfirmRequest | null;
  rejectRef: React.RefObject<HTMLButtonElement>;
  onReplyConfirm: (requestId: string, approved: boolean) => void;
  dispatchError: string;
  onDismissDispatchError: () => void;
  showNoticeSheet: boolean;
  notice: NoticeItem | null;
  noticeText: string;
  onDismissNotice: () => void;
  showExpandedToast: boolean;
  toastText: string;
  toastTone: "info" | "warn" | "error";
  onClearToast: () => void;
  voiceActive: boolean;
  voicePhase?: VoiceActivityPhase;
  micStarting: boolean;
  micOn: boolean;
  audioLevel: number;
  expandedVoiceText: string;
  showDialogue?: boolean;
  dialogue?: readonly DialogueEntry[];
  livePartial?: string;
  statusActive?: boolean;
  onDismissDialogue?: () => void;
  onClearDialogue?: () => void;
}

const VOICE_PHASE_TAGS: Record<VoiceActivityPhase, string> = {
  off: "",
  connecting: "连接中",
  listening: "聆听中",
  speaking: "收音中",
  barge_in: "已暂停",
};

export function HudSheets(props: HudSheetsProps) {
  const {
    isOpen,
    confirmReq,
    rejectRef,
    onReplyConfirm,
    dispatchError,
    onDismissDispatchError,
    showNoticeSheet,
    notice,
    noticeText,
    onDismissNotice,
    showExpandedToast,
    toastText,
    toastTone,
    onClearToast,
    voiceActive,
    voicePhase = "listening",
    micStarting,
    micOn,
    audioLevel,
    expandedVoiceText,
    showDialogue = false,
    dialogue = [],
    livePartial = "",
    statusActive = false,
    onDismissDialogue,
    onClearDialogue,
  } = props;

  const listRef = useRef<HTMLDivElement | null>(null);
  const partialText = livePartial.trim();
  const showLiveVoiceBubble = Boolean(
    voiceActive &&
      (partialText ||
        voicePhase === "speaking" ||
        voicePhase === "barge_in" ||
        voicePhase === "connecting"),
  );

  useEffect(() => {
    const el = listRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
    }
  }, [dialogue.length, partialText, showLiveVoiceBubble, showDialogue]);

  const dialogueVisible = Boolean(showDialogue && !confirmReq);
  const showErrorAlertToast = Boolean(
    toastTone === "error" && toastText && !confirmReq && !dispatchError,
  );
  if (!isOpen && !dialogueVisible && !showErrorAlertToast) return null;

  const headerPhase =
    VOICE_PHASE_TAGS[voicePhase] || (statusActive ? "执行中" : "实时对话");
  const liveDraftText =
    partialText ||
    (voicePhase === "connecting"
      ? "正在连接语音通道…"
      : voicePhase === "barge_in"
        ? "请直接说新指令…"
        : "正在收音识别…");

  return (
    <>
      {isOpen && confirmReq && (
        <div className="ms-sheet confirm">
          <div className="ms-sheet-title">
            <span className="ms-confirm-dot" aria-hidden="true" />
            <span>
              需要确认 · {humanizeNoticeText(confirmReq.describe) || confirmReq.describe}
            </span>
          </div>
          {confirmReq.reason && (
            <div className="ms-sheet-sub">{humanizeNoticeText(confirmReq.reason)}</div>
          )}
          <div className="ms-confirm-actions">
            <button
              ref={rejectRef}
              type="button"
              className="ms-btn ghost"
              onClick={() => onReplyConfirm(confirmReq.request_id, false)}
            >
              拒绝 (N)
            </button>
            <button
              type="button"
              className="ms-btn primary"
              onClick={() => onReplyConfirm(confirmReq.request_id, true)}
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
            onClick={onDismissDispatchError}
          >
            <DismissGlyph size={10} />
          </button>
        </div>
      )}

      {dialogueVisible && (
        <div className="ms-sheet ms-dialogue" data-voice-phase={voicePhase}>
          <div className="ms-dialogue-head">
            <div className="ms-dialogue-status">
              {voiceActive ? (
                <LevelBars level={audioLevel} connecting={micStarting && !micOn} />
              ) : (
                <span className={`ms-dialogue-dot${statusActive ? " active" : ""}`} />
              )}
              <span className="ms-dialogue-title">{headerPhase}</span>
            </div>
            <div className="ms-dialogue-actions">
              {dialogue.length > 0 && onClearDialogue && (
                <button
                  type="button"
                  className="ms-dialogue-text-btn"
                  title="清空对话记录"
                  onClick={onClearDialogue}
                >
                  清空
                </button>
              )}
              {onDismissDialogue && (
                <button
                  type="button"
                  className="ms-sheet-close"
                  title="收起对话面板"
                  onClick={onDismissDialogue}
                >
                  <DismissGlyph size={10} />
                </button>
              )}
            </div>
          </div>

          <div ref={listRef} className="ms-dialogue-list">
            {dialogue.length === 0 && !showLiveVoiceBubble && (
              <div className="ms-dialogue-empty">
                {voiceActive ? "直接说话即可，我正听着…" : "输入或说出指令开始对话"}
              </div>
            )}
            {dialogue.map((item) => (
              <div
                key={item.id}
                className={`ms-msg ${item.role} tone-${item.tone ?? "normal"}`}
              >
                {item.role === "assistant" && typeof item.step === "number" && item.tone === "action" && (
                  <span className="ms-msg-step">#{item.step}</span>
                )}
                <span className="ms-msg-text">{item.text}</span>
              </div>
            ))}
            {showLiveVoiceBubble && (
              <div
                className={`ms-msg user live${voicePhase === "barge_in" ? " barge" : ""}`}
                aria-live="polite"
              >
                <span className="ms-msg-live-dot" aria-hidden="true" />
                <span className="ms-msg-text">{liveDraftText}</span>
              </div>
            )}
          </div>
        </div>
      )}

      {isOpen && !dialogueVisible && showNoticeSheet && notice && (
        <div
          className={`ms-sheet whisper ${notice.kind} ${notice.kind === "error" ? "dismissible" : ""}`}
        >
          <span className="ms-whisper-text">{noticeText}</span>
          {notice.kind === "error" && (
            <button
              type="button"
              className="ms-sheet-close"
              title="关闭提示"
              onClick={onDismissNotice}
            >
              <DismissGlyph size={10} />
            </button>
          )}
        </div>
      )}

      {(showErrorAlertToast || (isOpen && !dialogueVisible && showExpandedToast)) && (
        <div
          className={`ms-sheet whisper ${toastTone} dismissible`}
          role={toastTone === "error" ? "alert" : "status"}
        >
          <span className="ms-whisper-text">{toastText}</span>
          <button type="button" className="ms-sheet-close" title="关闭提示" onClick={onClearToast}>
            <DismissGlyph size={10} />
          </button>
        </div>
      )}

      {isOpen && !dialogueVisible && !confirmReq && !dispatchError && voiceActive && (
        <div className="ms-sheet whisper voice" data-voice-phase={voicePhase}>
          <LevelBars level={audioLevel} connecting={micStarting && !micOn} />
          {VOICE_PHASE_TAGS[voicePhase] && (
            <span className="ms-voice-tag">{VOICE_PHASE_TAGS[voicePhase]}</span>
          )}
          <span className="ms-whisper-text">{expandedVoiceText}</span>
        </div>
      )}
    </>
  );
}
