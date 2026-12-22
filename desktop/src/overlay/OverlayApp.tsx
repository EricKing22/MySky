import { useCallback, useEffect, useRef, useState } from "react";
import { LevelBars } from "../hud/Glyphs";
import type {
  OverlayActionKind,
  OverlayCaptionPayload,
  OverlayEvent,
  OverlayScrollDirection,
} from "../shared/types";
import {
  normToViewportPoint,
  OVERLAY_EFFECT_TTL_MS,
  OVERLAY_MAX_EFFECTS,
  OVERLAY_POINTER_IDLE_MS,
} from "./overlayHelpers";

interface PointerState {
  visible: boolean;
  x: number;
  y: number;
  action: OverlayActionKind;
  label: string;
  errorFlash: boolean;
  step?: number;
}

interface TransientEffect {
  id: number;
  kind: "click" | "double_click" | "right_click" | "annotate" | "scroll" | "drag" | "error";
  x: number;
  y: number;
  endX?: number;
  endY?: number;
  scrollDir?: OverlayScrollDirection;
}

const SCROLL_ARROWS: Record<OverlayScrollDirection, string> = {
  up: "↑",
  down: "↓",
  left: "←",
  right: "→",
};

export function OverlayApp() {
  const [pointer, setPointer] = useState<PointerState>({
    visible: false,
    x: 0,
    y: 0,
    action: "move",
    label: "",
    errorFlash: false,
  });
  const [effects, setEffects] = useState<TransientEffect[]>([]);
  const [caption, setCaption] = useState<OverlayCaptionPayload | null>(null);

  const effectSeqRef = useRef(0);
  const pointerRef = useRef(pointer);
  const pointerHideTimerRef = useRef<number | null>(null);
  const errorFlashTimerRef = useRef<number | null>(null);
  const effectTimersRef = useRef<Map<number, number>>(new Map());
  const dragGlideTimerRef = useRef<number | null>(null);

  pointerRef.current = pointer;

  const clearPointerTimer = useCallback(() => {
    if (pointerHideTimerRef.current !== null) {
      window.clearTimeout(pointerHideTimerRef.current);
      pointerHideTimerRef.current = null;
    }
  }, []);

  const clearErrorFlashTimer = useCallback(() => {
    if (errorFlashTimerRef.current !== null) {
      window.clearTimeout(errorFlashTimerRef.current);
      errorFlashTimerRef.current = null;
    }
  }, []);

  const clearDragGlideTimer = useCallback(() => {
    if (dragGlideTimerRef.current !== null) {
      window.clearTimeout(dragGlideTimerRef.current);
      dragGlideTimerRef.current = null;
    }
  }, []);

  const schedulePointerHide = useCallback(
    (delayMs: number) => {
      clearPointerTimer();
      pointerHideTimerRef.current = window.setTimeout(() => {
        pointerHideTimerRef.current = null;
        setPointer((prev) => (prev.visible ? { ...prev, visible: false, errorFlash: false } : prev));
      }, Math.max(0, delayMs));
    },
    [clearPointerTimer],
  );

  const pushEffect = useCallback((effect: Omit<TransientEffect, "id">, ttlMs = OVERLAY_EFFECT_TTL_MS) => {
    const id = ++effectSeqRef.current;
    setEffects((prev) => {
      const next = [...prev, { ...effect, id }];
      return next.length > OVERLAY_MAX_EFFECTS ? next.slice(next.length - OVERLAY_MAX_EFFECTS) : next;
    });
    const timer = window.setTimeout(() => {
      effectTimersRef.current.delete(id);
      setEffects((prev) => prev.filter((item) => item.id !== id));
    }, ttlMs);
    effectTimersRef.current.set(id, timer);
  }, []);

  const resetAll = useCallback(() => {
    clearPointerTimer();
    clearErrorFlashTimer();
    clearDragGlideTimer();
    for (const timer of effectTimersRef.current.values()) {
      window.clearTimeout(timer);
    }
    effectTimersRef.current.clear();
    setPointer((prev) => (prev.visible ? { ...prev, visible: false, errorFlash: false } : prev));
    setEffects([]);
    setCaption(null);
  }, [clearDragGlideTimer, clearErrorFlashTimer, clearPointerTimer]);

  const handleOverlayEvent = useCallback(
    (ev: OverlayEvent) => {
      if (!ev || typeof ev !== "object") return;

      if (ev.type === "overlay.reset") {
        resetAll();
        return;
      }

      if (ev.type === "caption.clear") {
        setCaption(null);
        return;
      }

      if (ev.type === "caption.update") {
        setCaption(ev.caption);
        return;
      }

      if (ev.type === "pointer.hide") {
        clearDragGlideTimer();
        schedulePointerHide(ev.delayMs ?? 0);
        return;
      }

      if (ev.type === "pointer.result") {
        if (!ev.ok && pointerRef.current.visible) {
          const { x, y } = pointerRef.current;
          setPointer((prev) => ({ ...prev, errorFlash: true }));
          clearErrorFlashTimer();
          errorFlashTimerRef.current = window.setTimeout(() => {
            errorFlashTimerRef.current = null;
            setPointer((prev) => (prev.errorFlash ? { ...prev, errorFlash: false } : prev));
          }, 560);
          pushEffect({ kind: "error", x, y }, 640);
        }
        return;
      }

      if (ev.type === "pointer.action") {
        const vw = window.innerWidth || 1280;
        const vh = window.innerHeight || 720;
        const hasCoords = typeof ev.x === "number" && typeof ev.y === "number";

        if (!hasCoords) {
          if (pointerRef.current.visible) {
            setPointer((prev) => ({
              ...prev,
              action: ev.action,
              label: ev.label,
              errorFlash: false,
              step: ev.step,
            }));
            schedulePointerHide(OVERLAY_POINTER_IDLE_MS);
          }
          return;
        }

        const target = normToViewportPoint(ev.x as number, ev.y as number, vw, vh);
        if (!target) return;

        clearDragGlideTimer();
        setPointer({
          visible: true,
          x: target.x,
          y: target.y,
          action: ev.action,
          label: ev.label,
          errorFlash: false,
          step: ev.step,
        });
        schedulePointerHide(OVERLAY_POINTER_IDLE_MS);

        if (ev.action === "click" || ev.action === "double_click" || ev.action === "right_click") {
          pushEffect({ kind: ev.action, x: target.x, y: target.y });
        } else if (ev.action === "annotate") {
          pushEffect({ kind: "annotate", x: target.x, y: target.y }, 1100);
        } else if (ev.action === "scroll") {
          pushEffect({
            kind: "scroll",
            x: target.x,
            y: target.y,
            scrollDir: ev.scrollDir || "down",
          });
        } else if (
          ev.action === "drag" &&
          typeof ev.endX === "number" &&
          typeof ev.endY === "number"
        ) {
          const endPt = normToViewportPoint(ev.endX, ev.endY, vw, vh);
          if (endPt) {
            pushEffect(
              { kind: "drag", x: target.x, y: target.y, endX: endPt.x, endY: endPt.y },
              880,
            );
            dragGlideTimerRef.current = window.setTimeout(() => {
              dragGlideTimerRef.current = null;
              setPointer((prev) =>
                prev.visible ? { ...prev, x: endPt.x, y: endPt.y } : prev,
              );
            }, 90);
          }
        }
      }
    },
    [
      clearDragGlideTimer,
      clearErrorFlashTimer,
      pushEffect,
      resetAll,
      schedulePointerHide,
    ],
  );

  useEffect(() => {
    const off = window.myskyDesktop?.onOverlayEvent?.(handleOverlayEvent);
    return () => {
      off?.();
      resetAll();
    };
  }, [handleOverlayEvent, resetAll]);

  const badgeOnLeft = pointer.x > (window.innerWidth || 1280) - 160;
  const badgeAbove = pointer.y > (window.innerHeight || 720) - 72;

  return (
    <div className="ms-ov-root" aria-hidden="true">
      {/* Drag vectors rendered in a lightweight full-viewport SVG layer */}
      <svg className="ms-ov-svg" width="100%" height="100%">
        {effects
          .filter((ef) => ef.kind === "drag" && ef.endX !== undefined && ef.endY !== undefined)
          .map((ef) => (
            <g key={ef.id} className="ms-ov-drag-group">
              <line
                x1={ef.x}
                y1={ef.y}
                x2={ef.endX}
                y2={ef.endY}
                className="ms-ov-drag-line"
              />
              <circle cx={ef.x} cy={ef.y} r="4.5" className="ms-ov-drag-origin" />
              <circle cx={ef.endX} cy={ef.endY} r="5.5" className="ms-ov-drag-target" />
            </g>
          ))}
      </svg>

      {/* Transient click ripples, annotations, and scroll directional cues */}
      {effects.map((ef) => {
        if (ef.kind === "drag") return null;
        if (ef.kind === "scroll") {
          return (
            <div
              key={ef.id}
              className="ms-ov-scroll-cue"
              style={{ transform: `translate3d(${ef.x}px, ${ef.y}px, 0)` }}
            >
              <span className="ms-ov-scroll-arrow">{SCROLL_ARROWS[ef.scrollDir || "down"]}</span>
            </div>
          );
        }
        return (
          <div
            key={ef.id}
            className={`ms-ov-ripple kind-${ef.kind}`}
            style={{ transform: `translate3d(${ef.x}px, ${ef.y}px, 0)` }}
          >
            <span className="ms-ov-ring primary" />
            {ef.kind === "double_click" && <span className="ms-ov-ring secondary" />}
          </div>
        );
      })}

      {/* Smooth auto-following AI virtual pointer */}
      <div
        className={`ms-ov-pointer${pointer.visible ? " visible" : ""}${
          pointer.errorFlash ? " error" : ""
        }`}
        style={{ transform: `translate3d(${pointer.x}px, ${pointer.y}px, 0)` }}
      >
        <svg className="ms-ov-cursor-svg" width="24" height="24" viewBox="0 0 24 24" fill="none">
          <path
            d="M3.2 2.4L19.6 10.6L12.6 12.6L10.2 19.6L3.2 2.4Z"
            className="ms-ov-cursor-fill"
            strokeWidth="1.65"
            strokeLinejoin="round"
          />
        </svg>
        {pointer.label && (
          <div
            className={`ms-ov-pointer-badge${badgeOnLeft ? " left" : ""}${
              badgeAbove ? " above" : ""
            }`}
          >
            <span className="ms-ov-pointer-dot" />
            <span className="ms-ov-pointer-ai">AI</span>
            <span className="ms-ov-pointer-verb">{pointer.label}</span>
          </div>
        )}
      </div>

      {/* Bottom-center live voice & AI subtitle platter */}
      {caption && (
        <div className="ms-ov-caption-anchor">
          <div className={`ms-ov-caption tone-${caption.tone}`}>
            {caption.showWave && (
              <span className="ms-ov-caption-wave">
                <LevelBars level={caption.audioLevel} connecting={caption.connecting} />
              </span>
            )}
            <span className="ms-ov-caption-tag">{caption.tag}</span>
            <span className="ms-ov-caption-text">{caption.text}</span>
          </div>
        </div>
      )}
    </div>
  );
}
