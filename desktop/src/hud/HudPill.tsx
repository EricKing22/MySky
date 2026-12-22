import { useRef } from "react";
import type React from "react";
import type { ConfirmRequest, EngineState } from "../shared/types";
import {
  DismissGlyph,
  HaltGlyph,
  LevelBars,
  MenuGlyph,
  SubmitGlyph,
  TraceGlyph,
  VoiceGlyph,
} from "./Glyphs";
import type { HudMood, HudVisualTone, VoiceActivityPhase } from "./hudHelpers";

export interface HudPillProps {
  isOpen: boolean;
  isCollapsedActive: boolean;
  mood: HudMood;
  visualTone: HudVisualTone;
  voicePhase?: VoiceActivityPhase;
  engineState: EngineState;
  statusActive: boolean;
  hasPendingStart: boolean;
  connected: boolean;
  confirmReq: ConfirmRequest | null;
  canStopTask: boolean;
  voiceActive: boolean;
  micStarting: boolean;
  drainingReopen?: boolean;
  micOn: boolean;
  micDisabled: boolean;
  audioLevel: number;
  briefText: string;
  input: string;
  inputRef: React.RefObject<HTMLInputElement>;
  onInputChange: (value: string) => void;
  onSubmit: () => void;
  onStop: () => void;
  onToggleVoice: () => void;
  onOpenMenu: (e?: React.MouseEvent) => void;
  onCollapse: () => void;
  onExpandCollapsed: () => void;
  onDragStart: (e: React.PointerEvent<HTMLElement>) => void;
  onDragMove: (e: React.PointerEvent<HTMLElement>) => void;
  onDragEnd: (e: React.PointerEvent<HTMLElement>, onClick?: () => void) => void;
}

export function HudPill(props: HudPillProps) {
  const {
    isOpen,
    isCollapsedActive,
    mood,
    visualTone,
    voicePhase = "off",
    engineState,
    statusActive,
    hasPendingStart,
    connected,
    confirmReq,
    canStopTask,
    voiceActive,
    micStarting,
    drainingReopen = false,
    micOn,
    micDisabled,
    audioLevel,
    briefText,
    input,
    inputRef,
    onInputChange,
    onSubmit,
    onStop,
    onToggleVoice,
    onOpenMenu,
    onCollapse,
    onExpandCollapsed,
    onDragStart,
    onDragMove,
    onDragEnd,
  } = props;

  const toggleDotDownRef = useRef(false);
  const showCollapsedWave = !isOpen && voiceActive;
  const showCollapsedSpinner =
    !isOpen &&
    !voiceActive &&
    visualTone !== "barge_in" &&
    ((statusActive && engineState === "running") || hasPendingStart);
  const leadingKind = showCollapsedWave ? "wave" : showCollapsedSpinner ? "spinner" : "dot";
  const pillModeClass = isOpen
    ? "expanded"
    : isCollapsedActive
      ? "collapsed active-bar"
      : "collapsed compact";

  return (
    <div
      className={`ms-pill ${pillModeClass} ${mood}`}
      data-tone={visualTone}
      data-voice-phase={voicePhase}
      onPointerDown={(e) => {
        toggleDotDownRef.current = Boolean(
          isOpen && !confirmReq && (e.target as HTMLElement).closest(".ms-leading.toggleable"),
        );
        onDragStart(e);
      }}
      onPointerMove={onDragMove}
      onPointerUp={(e) => {
        const clickedToggleDot =
          toggleDotDownRef.current ||
          Boolean(
            isOpen && !confirmReq && (e.target as HTMLElement).closest(".ms-leading.toggleable"),
          );
        toggleDotDownRef.current = false;
        onDragEnd(e, isOpen ? (clickedToggleDot ? onCollapse : undefined) : onExpandCollapsed);
      }}
      onPointerCancel={() => {
        toggleDotDownRef.current = false;
      }}
      title={isOpen ? "拖动移动 · 点击圆点收起 · 右键菜单" : "点击输入 · 拖动移动 · 右键菜单"}
    >
      <span
        className={`ms-leading${isOpen && !confirmReq ? " toggleable" : ""}`}
        data-kind={leadingKind}
        title={isOpen && !confirmReq ? "收起胶囊 (Esc)" : undefined}
      >
        <span key={leadingKind} className="ms-leading-glyph">
          {showCollapsedWave ? (
            <LevelBars level={audioLevel} connecting={micStarting && !micOn} />
          ) : showCollapsedSpinner ? (
            <span className="ms-spinner" aria-hidden="true" />
          ) : (
            <span className={`ms-dot ${mood}`} data-tone={visualTone} />
          )}
        </span>
      </span>

      {isOpen ? (
        <div className="ms-expanded-body">
          <form
            className="ms-form"
            onSubmit={(e) => {
              e.preventDefault();
              onSubmit();
            }}
          >
            <input
              ref={inputRef}
              className="ms-input"
              value={input}
              onChange={(e) => onInputChange(e.target.value)}
              placeholder={
                engineState === "waiting_user"
                  ? "补充说明，回车继续…"
                  : statusActive
                    ? "中途改指令…"
                    : "输入指令，回车执行…"
              }
              disabled={!connected}
            />
            {canStopTask && (
              <button type="button" className="ms-icon-btn danger" title="停止" onClick={onStop}>
                <HaltGlyph />
              </button>
            )}
            <button
              type="button"
              className={`ms-icon-btn ${voiceActive ? "recording" : ""}`}
              onClick={onToggleVoice}
              disabled={micDisabled}
              aria-label={drainingReopen ? "取消重开" : voiceActive ? "关闭麦克风" : "语音输入"}
              title={
                drainingReopen
                  ? "取消重开"
                  : voiceActive
                    ? "关闭麦克风 (⇧⌘M)"
                    : "语音输入 (⇧⌘M)"
              }
            >
              <VoiceGlyph size={14} />
            </button>
            {input.trim() ? (
              <button
                key="send"
                type="submit"
                className="ms-send-btn"
                disabled={!connected}
                title="发送"
              >
                <SubmitGlyph size={13} />
              </button>
            ) : (
              <span key="tools" className="ms-trailing-tools">
                {window.myskyDesktop && (
                  <button
                    type="button"
                    className="ms-icon-btn subtle"
                    onClick={() => window.myskyDesktop?.openTrace()}
                    title="模型返回日志"
                  >
                    <TraceGlyph size={14} />
                  </button>
                )}
                <button
                  type="button"
                  className="ms-icon-btn subtle"
                  onClick={onOpenMenu}
                  onContextMenu={onOpenMenu}
                  title="更多选项（日志 / 设置 / 置顶 / 录制 / 退出）"
                >
                  <MenuGlyph size={14} />
                </button>
                {!confirmReq && (
                  <button
                    type="button"
                    className="ms-icon-btn subtle"
                    onClick={onCollapse}
                    title="收起 (Esc)"
                  >
                    <DismissGlyph size={11} />
                  </button>
                )}
              </span>
            )}
          </form>
        </div>
      ) : (
        <div className={`ms-collapsed-body ${isCollapsedActive ? "active" : "compact"}`}>
          {isCollapsedActive ? (
            <>
              <span className="ms-live-text">{briefText}</span>
              {canStopTask ? (
                <button
                  type="button"
                  className="ms-mini-act danger"
                  onClick={onStop}
                  title="停止"
                >
                  <HaltGlyph />
                </button>
              ) : voiceActive ? (
                <button
                  type="button"
                  className="ms-mini-act"
                  onClick={onToggleVoice}
                  aria-label={drainingReopen ? "取消重开" : "关闭麦克风"}
                  title={drainingReopen ? "取消重开" : "闭麦"}
                >
                  <DismissGlyph size={11} />
                </button>
              ) : (
                <button
                  type="button"
                  className="ms-mic-trigger"
                  onClick={onToggleVoice}
                  disabled={micDisabled}
                  title="语音输入 (⇧⌘M)"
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
                className={`ms-mic-trigger${voiceActive ? " recording" : ""}`}
                onClick={onToggleVoice}
                disabled={micDisabled}
                aria-label={drainingReopen ? "取消重开" : voiceActive ? "关闭麦克风" : "语音输入"}
                title={
                  drainingReopen
                    ? "取消重开"
                    : voiceActive
                      ? "关闭麦克风 (⇧⌘M)"
                      : "语音输入 (⇧⌘M)"
                }
              >
                <VoiceGlyph size={14} />
              </button>
            </>
          )}
        </div>
      )}
    </div>
  );
}
