/**
 * Browser WebAudio microphone PCM16 (16 kHz mono) capture + speech synthesis playback helpers.
 */

const TARGET_SAMPLE_RATE = 16000;
const FRAME_SAMPLES = 512;

export function downsampleToPcm16(input: Float32Array, sourceRate: number): Int16Array {
  if (sourceRate === TARGET_SAMPLE_RATE) {
    const out = new Int16Array(input.length);
    for (let i = 0; i < input.length; i++) {
      const s = Math.max(-1, Math.min(1, input[i]));
      out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    return out;
  }
  const ratio = sourceRate / TARGET_SAMPLE_RATE;
  const outLen = Math.max(1, Math.floor(input.length / ratio));
  const out = new Int16Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(input.length, Math.floor((i + 1) * ratio));
    let acc = 0;
    let count = 0;
    for (let j = start; j < end; j++) {
      acc += input[j];
      count++;
    }
    const avg = count > 0 ? acc / count : input[start] || 0;
    const clamped = Math.max(-1, Math.min(1, avg));
    out[i] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
  }
  return out;
}

export interface MicStreamCaptureOptions {
  onPcmChunk: (chunk: ArrayBuffer) => void;
  onLevel?: (level: number) => void;
  onError?: (message: string) => void;
}

export class MicStreamCapture {
  private stream: MediaStream | null = null;
  private ctx: AudioContext | null = null;
  private source: MediaStreamAudioSourceNode | null = null;
  private processor: ScriptProcessorNode | null = null;
  private sink: GainNode | null = null;
  private tail = new Int16Array(FRAME_SAMPLES);
  private tailLen = 0;
  public active = false;
  private readonly opts: MicStreamCaptureOptions;

  constructor(opts: MicStreamCaptureOptions) {
    this.opts = opts;
  }

  async start(preAcquiredStream?: MediaStream): Promise<void> {
    if (this.active) return;
    try {
      let stream = preAcquiredStream;
      if (!stream) {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          throw new Error("当前环境不支持麦克风采集");
        }
        stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            channelCount: 1,
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: false,
          },
          video: false,
        });
      }
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioCtx({ sampleRate: TARGET_SAMPLE_RATE });
      const source = ctx.createMediaStreamSource(stream);
      const processor = ctx.createScriptProcessor(2048, 1, 1);
      const sink = ctx.createGain();
      sink.gain.value = 0;

      this.stream = stream;
      this.ctx = ctx;
      this.source = source;
      this.processor = processor;
      this.sink = sink;
      this.tailLen = 0;
      this.active = true;

      processor.onaudioprocess = (ev) => {
        if (!this.active) return;
        const input = ev.inputBuffer.getChannelData(0);
        if (this.opts.onLevel) {
          let sumSq = 0;
          for (let i = 0; i < input.length; i++) sumSq += input[i] * input[i];
          this.opts.onLevel(Math.sqrt(sumSq / Math.max(1, input.length)));
        }
        const pcm = downsampleToPcm16(input, ctx.sampleRate);
        let offset = 0;
        while (offset < pcm.length) {
          const take = Math.min(FRAME_SAMPLES - this.tailLen, pcm.length - offset);
          this.tail.set(pcm.subarray(offset, offset + take), this.tailLen);
          this.tailLen += take;
          offset += take;
          if (this.tailLen === FRAME_SAMPLES) {
            const frame = this.tail.slice(0, FRAME_SAMPLES);
            this.tailLen = 0;
            this.opts.onPcmChunk(frame.buffer);
          }
        }
      };

      source.connect(processor);
      processor.connect(sink);
      sink.connect(ctx.destination);
    } catch (err) {
      this.stop();
      this.opts.onError?.(err instanceof Error ? err.message : String(err));
    }
  }

  /**
   * Release microphone tracks and AudioContext. When `flushTail` is true (graceful manual stop),
   * emits any remaining buffered sub-frame PCM16 samples before clearing state so tail audio
   * is not truncated prior to sending `flush`.
   */
  stop(opts?: { flushTail?: boolean }): void {
    const flushTail = Boolean(opts?.flushTail);
    const remaining = flushTail && this.tailLen > 0 ? this.tail.slice(0, this.tailLen) : null;
    this.active = false;
    this.tailLen = 0;
    if (this.processor) {
      this.processor.onaudioprocess = null;
      try {
        this.processor.disconnect();
      } catch {
        // ignore
      }
      this.processor = null;
    }
    if (this.source) {
      try {
        this.source.disconnect();
      } catch {
        // ignore
      }
      this.source = null;
    }
    if (this.sink) {
      try {
        this.sink.disconnect();
      } catch {
        // ignore
      }
      this.sink = null;
    }
    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        try {
          track.stop();
        } catch {
          // ignore
        }
      }
      this.stream = null;
    }
    if (this.ctx) {
      const c = this.ctx;
      this.ctx = null;
      try {
        const res = c.close();
        if (res && typeof (res as Promise<void>).catch === "function") {
          void (res as Promise<void>).catch(() => undefined);
        }
      } catch {
        // ignore
      }
    }
    if (remaining) {
      this.opts.onPcmChunk(remaining.buffer);
    }
  }
}

export function speakText(
  text: string,
  enabled: boolean,
  onSpeakingChange?: (speaking: boolean) => void,
): void {
  if (
    !enabled ||
    !text.trim() ||
    typeof window === "undefined" ||
    !("speechSynthesis" in window) ||
    typeof SpeechSynthesisUtterance === "undefined"
  ) {
    onSpeakingChange?.(false);
    return;
  }
  try {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text.slice(0, 120));
    utter.lang = /[\u4e00-\u9fff]/.test(text) ? "zh-CN" : "en-US";
    utter.rate = 1.08;
    utter.onstart = () => onSpeakingChange?.(true);
    utter.onend = () => onSpeakingChange?.(false);
    utter.onerror = () => onSpeakingChange?.(false);
    window.speechSynthesis.speak(utter);
  } catch {
    onSpeakingChange?.(false);
  }
}

export function cancelSpeech(onSpeakingChange?: (speaking: boolean) => void): void {
  onSpeakingChange?.(false);
  if (typeof window !== "undefined" && "speechSynthesis" in window) {
    try {
      window.speechSynthesis.cancel();
    } catch {
      // ignore
    }
  }
}
