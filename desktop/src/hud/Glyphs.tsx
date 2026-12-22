import { useEffect, useRef, useState } from "react";
import { computeLevelBarScales, smoothAudioLevel } from "./hudHelpers";

export function VoiceGlyph({ size = 14 }: { size?: number }) {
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

export function SubmitGlyph({ size = 13 }: { size?: number }) {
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

export function HaltGlyph({ size = 10 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 12 12" fill="currentColor" aria-hidden="true">
      <rect x="2.2" y="2.2" width="7.6" height="7.6" rx="1.6" />
    </svg>
  );
}

export function DismissGlyph({ size = 11 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" aria-hidden="true">
      <path d="M5 5l10 10M15 5L5 15" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
    </svg>
  );
}

export function MenuGlyph({ size = 14 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="currentColor" aria-hidden="true">
      <circle cx="4.5" cy="10" r="1.4" />
      <circle cx="10" cy="10" r="1.4" />
      <circle cx="15.5" cy="10" r="1.4" />
    </svg>
  );
}

export function TraceGlyph({ size = 14 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" aria-hidden="true">
      <rect x="3" y="4" width="14" height="12" rx="2.4" stroke="currentColor" strokeWidth="1.6" />
      <path
        d="M6.5 8.5 8.7 10.5 6.5 12.5M10.5 12.5h3"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export function LevelBars({ level, connecting }: { level: number; connecting?: boolean }) {
  const [smoothed, setSmoothed] = useState(() => smoothAudioLevel(0, level));
  const currentRef = useRef(smoothed);
  const targetRef = useRef(level);
  const rafRef = useRef<number | null>(null);

  targetRef.current = level;

  useEffect(() => {
    if (connecting) {
      if (rafRef.current !== null) {
        window.cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
      currentRef.current = 0;
      setSmoothed(0);
      return;
    }

    const tick = () => {
      const prev = currentRef.current;
      const next = smoothAudioLevel(prev, targetRef.current);
      currentRef.current = next;
      setSmoothed(next);
      const targetNorm = Math.max(0, Math.min(1, targetRef.current * 5.2));
      const targetShaped = targetNorm <= 0 ? 0 : Math.pow(targetNorm, 0.72);
      if (Math.abs(targetShaped - next) > 0.008) {
        rafRef.current = window.requestAnimationFrame(tick);
      } else {
        rafRef.current = null;
      }
    };

    if (rafRef.current === null) {
      rafRef.current = window.requestAnimationFrame(tick);
    }

    return () => {
      if (rafRef.current !== null) {
        window.cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
    };
  }, [level, connecting]);

  const scales = computeLevelBarScales(smoothed, Boolean(connecting));
  return (
    <span className={`ms-wave ${connecting ? "connecting" : ""}`} aria-hidden="true">
      {scales.map((scale, idx) => (
        <i
          key={idx}
          className="ms-wave-bar"
          style={connecting ? undefined : { transform: `scaleY(${scale})` }}
        />
      ))}
    </span>
  );
}
