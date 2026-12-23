export type WorkMode = "continuous" | "step";
export type VoiceChannel = "local" | "gateway" | "off";
export type SafetyMode = "supervised" | "guide" | "autonomous";
export type EngineState = "idle" | "running" | "waiting_user";
export type ActionFormat = "skydive_17" | "json";

export interface ConfirmRequest {
  request_id: string;
  describe: string;
  reason: string;
}

export interface HudStatus {
  state: EngineState;
  active: boolean;
  goal: string;
  step: number;
  runtime: "desktop" | "virtual";
  gateway_url: string;
  work_mode: WorkMode;
  barge_in?: boolean;
  streaming_init?: boolean;
  stop_epoch?: number;
  confirmation: ConfirmRequest | null;
  run_id?: number;
  status_seq?: number;
  client_req_id?: string | null;
  readonly action_format?: ActionFormat;
  readonly native_audio_stream?: boolean;
  readonly video_stream_fps?: number;
  readonly act_while_speaking?: boolean;
}

export interface UiSettings {
  work_mode: WorkMode;
  voice_channel: VoiceChannel;
  voice_auto_send: boolean;
  act_while_speaking?: boolean;
  voice_tts: boolean;
  safety_mode: SafetyMode;
  takeover_guard: boolean;
  use_ax_tree: boolean;
  record_session: boolean;
  gateway_url: string;
  has_auth_token: boolean;
  max_fps: number;
  max_steps: number;
  protected_titles: string[];
  revision: number;
}

export interface UiSettingsPatch {
  expected_revision: number;
  expected_gateway_url?: string;
  work_mode?: WorkMode;
  voice_channel?: VoiceChannel;
  voice_auto_send?: boolean;
  act_while_speaking?: boolean;
  voice_tts?: boolean;
  safety_mode?: SafetyMode;
  takeover_guard?: boolean;
  use_ax_tree?: boolean;
  record_session?: boolean;
  gateway_url?: string;
  gateway_auth_token?: string;
  clear_auth_token?: boolean;
  max_fps?: number;
  max_steps?: number;
  protected_titles?: string[];
}

export interface GatewayProbeResult {
  ok: boolean;
  latency_ms?: number;
  protocol?: string;
  provider?: string;
  model?: string;
  asr_configured?: boolean;
  duplex_profile?: string;
  duplex_streaming?: boolean;
  live_steering?: boolean;
  readonly action_format?: ActionFormat;
  readonly native_audio_stream?: boolean;
  readonly video_stream_fps?: number;
  readonly act_while_speaking?: boolean;
  error?: string;
}

export interface AudioTranscriptEvent {
  type: "transcript.partial" | "transcript.final";
  text?: string;
  is_stop?: boolean;
  suppressed?: boolean;
  bytes?: number;
  voiced_ms?: number;
  reason?: string;
  chunk_index?: number;
  chunk_truncated?: boolean;
  utterance_id?: string | number;
  audio_incomplete?: boolean;
  native_audio?: boolean;
  applied_steer?: boolean;
  origin_run_id?: number;
  stale_after_stop?: boolean;
  error?: string;
}

export interface NoticeItem {
  id: string;
  kind: "action" | "ask" | "done" | "error";
  text: string;
  ok?: boolean;
  step?: number;
  speculative?: boolean;
}

export interface TraceEvent {
  id: number;
  ts_ms: number;
  kind:
    | "run.start"
    | "run.goal"
    | "step.proposal"
    | "step.result"
    | "step.error"
    | "step.partial_hold"
    | "run.end";
  run_id: number;
  goal?: string;
  work_mode?: WorkMode;
  gateway_url?: string;
  step?: number;
  action_id?: string;
  model?: string;
  model_latency_ms?: number | null;
  exec_latency_ms?: number | null;
  action?: Record<string, unknown>;
  atomic_action?: string;
  window_app?: string;
  window_title?: string;
  ok?: boolean;
  blocked?: boolean;
  denied?: boolean;
  detail?: string;
  raw?: unknown;
  completed?: boolean;
  steps?: number;
  reason?: string;
  elapsed_ms?: number | null;
  speculative?: boolean;
  utterance_id?: string;
}

export interface ShellConfig {
  daemonHttp: string;
  daemonWs: string;
  uiToken?: string;
  runtime?: "desktop" | "virtual";
  platform: string;
  overlayEnabled?: boolean;
}

export interface HudLayout {
  expanded: boolean;
  width: number;
  height: number;
  focus?: boolean;
  releaseFocus?: boolean;
  yieldToExternal?: boolean;
  epoch?: number;
}

export interface HudMenuState {
  recording: boolean;
  active: boolean;
}

export type OverlayActionKind =
  | "click"
  | "double_click"
  | "right_click"
  | "move"
  | "drag"
  | "scroll"
  | "annotate"
  | "type_text"
  | "hotkey";

export type OverlayScrollDirection = "up" | "down" | "left" | "right";

export type OverlayCaptionTone = "speaking" | "barge_in" | "recognized" | "ask" | "done";

export interface OverlayCaptionPayload {
  tone: OverlayCaptionTone;
  tag: string;
  text: string;
  showWave: boolean;
  audioLevel: number;
  connecting: boolean;
}

export type OverlayEvent =
  | {
      type: "pointer.action";
      action: OverlayActionKind;
      label: string;
      x?: number;
      y?: number;
      endX?: number;
      endY?: number;
      scrollDir?: OverlayScrollDirection;
      step?: number;
      speculative?: boolean;
    }
  | {
      type: "pointer.result";
      ok: boolean;
      blocked?: boolean;
      denied?: boolean;
      step?: number;
    }
  | {
      type: "pointer.hide";
      delayMs?: number;
    }
  | {
      type: "caption.update";
      caption: OverlayCaptionPayload;
    }
  | {
      type: "caption.clear";
    }
  | {
      type: "overlay.reset";
    };

export interface MySkyDesktopBridge {
  getConfig: () => Promise<ShellConfig>;
  copyText?: (text: string) => Promise<boolean>;
  setHudLayout: (layout: HudLayout) => boolean;
  setHudLayoutAsync?: (layout: HudLayout) => Promise<boolean>;
  setHudIgnoreMouse?: (ignore: boolean) => void;
  setTracePassthrough?: (ignore: boolean) => void;
  sendOverlayEvent?: (event: OverlayEvent) => void;
  moveHudBy: (dx: number, dy: number) => void;
  showHudMenu: (state: HudMenuState) => void;
  focusHud: (opts?: { epoch?: number }) => void;
  releaseFocus: (opts?: {
    ifCollapsed?: boolean;
    yieldToExternal?: boolean;
    epoch?: number;
  }) => void;
  openTrace: () => void;
  closeSettings: () => void;
  minimizeSettings: () => void;
  closeTrace: () => void;
  minimizeTrace: () => void;
  setTracePinned: (pinned: boolean) => Promise<boolean>;
  onToggleRecording: (cb: () => void) => () => void;
  onToggleVoice?: (cb: () => void) => () => void;
  onEmergencyStop: (cb: (reason?: string) => void) => () => void;
  onSyncMousePassthrough?: (
    cb: (pt: { inside: boolean; clientX: number; clientY: number }) => void,
  ) => () => void;
  onOverlayEvent?: (cb: (event: OverlayEvent) => void) => () => void;
  onOverlayEnabled?: (cb: (enabled: boolean) => void) => () => void;
  onTracePassthrough?: (cb: (passthrough: boolean) => void) => () => void;
  onSettingsRefresh: (cb: () => void) => () => void;
}

declare global {
  interface Window {
    myskyDesktop?: MySkyDesktopBridge;
  }
}
