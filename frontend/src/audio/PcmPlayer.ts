import { LipSyncEngine, type MouthFrame } from "./lipSyncEngine.ts";
import { PlaybackEcho } from "./playbackEcho.ts";

const SAMPLE_RATE = 24000;
const FADE_SECONDS = 0.02;
const CONVERSATIONAL_FADE_SECONDS = 0.095;

export interface PlaybackAckPayload {
  mode_epoch: number;
  turn_id: number;
  segment_id: number;
  status: "spoken" | "aborted_partial";
}

interface ActiveSource {
  node: AudioBufferSourceNode;
  gain: GainNode;
  segmentId: number;
  turnId: number;
  epoch: number;
  endTime: number;
}

export class PcmPlayer {
  private ctx: AudioContext | null = null;
  private analyser: AnalyserNode | null = null;
  private mediaDest: MediaStreamAudioDestinationNode | null = null;
  private audioEl: HTMLAudioElement | null = null;
  private echo: { node: AnalyserNode; mute: GainNode; window: Float32Array<ArrayBuffer>; matcher: PlaybackEcho } | null = null;
  private analyserData: Uint8Array<ArrayBuffer> = new Uint8Array(new ArrayBuffer(256));
  private turnGain: GainNode | null = null;

  private readonly lips = new LipSyncEngine();
  private readonly phrases = new Map<number, string>();
  private activeSources: ActiveSource[] = [];
  private nextStartTime = 0;
  private firstStartTime = Infinity;
  private resampleState: { srcRate: number; dstRate: number; phase: number; prev: number; hasPrev: boolean } | null = null;
  private retiring = new Set<{ epoch: number; silence: () => void }>();
  private mouthRelease?: { frame: MouthFrame; at: number; epoch: number };

  private acceptedEpoch = 1;
  private safetyRev = 0;
  private lastFullSegmentId = 0;
  private activeTurnId = 0;
  private minAcceptedTurnId = 0;
  private segmentEndTimes = new Map<number, number>();
  private ackedSegments = new Set<string>();
  private completedSegments = new Set<number>();
  private startedSegments = new Set<string>();
  private pendingStartTimers = new Set<number>();
  private scheduledStarts: Array<{ epoch: number; turnId: number; segmentId: number; startTime: number; fire: () => void }> = [];
  private deferredStarts: Array<() => void> = [];
  private onAck?: (payload: PlaybackAckPayload) => void;
  private onSegmentStart?: (epoch: number, turnId: number, segmentId: number, startTime: number) => void;
  private onAudioBlocked?: (blocked: boolean) => void;

  constructor(
    onAck?: (payload: PlaybackAckPayload) => void,
    onSegmentStart?: (epoch: number, turnId: number, segmentId: number, startTime: number) => void,
    onAudioBlocked?: (blocked: boolean) => void
  ) {
    this.onAck = onAck;
    this.onSegmentStart = onSegmentStart;
    this.onAudioBlocked = onAudioBlocked;
  }

  private clearStartTimers(): void {
    // instantPrivacyCutoff advances the epoch before coming here. A previous
    // conversational fade may still be audible even when activeTurnId is zero.
    for (const tail of this.retiring) if (tail.epoch !== this.acceptedEpoch) tail.silence();
    if (this.mouthRelease?.epoch !== this.acceptedEpoch) this.mouthRelease = undefined;
    for (const id of this.pendingStartTimers) {
      globalThis.clearTimeout(id);
    }
    this.pendingStartTimers.clear();
    this.scheduledStarts = [];
    this.startedSegments.clear();
    this.phrases.clear();
    this.deferredStarts = [];
  }

  private flushDueStarts(nowTime: number): void {
    if (!this.scheduledStarts.length) return;
    const remaining: typeof this.scheduledStarts = [];
    for (const item of this.scheduledStarts) {
      if (item.epoch !== this.acceptedEpoch || item.turnId !== this.activeTurnId) continue;
      if (item.startTime <= nowTime + 0.015) item.fire();
      else remaining.push(item);
    }
    this.scheduledStarts = remaining;
  }

  private resampleContinuous(
    input: Float32Array<ArrayBuffer>,
    srcRate: number,
    dstRate: number,
    discontinuous: boolean
  ): Float32Array<ArrayBuffer> {
    if (srcRate === dstRate || !(dstRate > 0) || !input.length) return input;
    if (discontinuous || !this.resampleState || this.resampleState.srcRate !== srcRate || this.resampleState.dstRate !== dstRate) {
      this.resampleState = { srcRate, dstRate, phase: 0, prev: input[0], hasPrev: false };
    }
    const st = this.resampleState;
    const step = srcRate / dstRate;
    const maxOut = Math.ceil((input.length + 2) / step) + 2;
    const out = new Float32Array(new ArrayBuffer(maxOut * 4));
    let n = 0;
    let pos = st.phase;
    while (pos < input.length - 1e-9 && n < maxOut) {
      if (pos < 0) {
        const frac = pos + 1;
        out[n++] = st.prev + (input[0] - st.prev) * frac;
      } else {
        const idx = Math.floor(pos);
        const frac = pos - idx;
        const a = input[idx];
        const b = idx + 1 < input.length ? input[idx + 1] : a;
        out[n++] = a + (b - a) * frac;
      }
      pos += step;
    }
    st.prev = input[input.length - 1];
    st.hasPrev = true;
    st.phase = pos - input.length;
    return n === out.length ? out : out.subarray(0, n);
  }

  private ensureContext(): AudioContext {
    if (!this.ctx) {
      this.ctx = new AudioContext();
      this.analyser = this.ctx.createAnalyser();
      this.analyser.fftSize = 256;
      this.analyserData = new Uint8Array(new ArrayBuffer(this.analyser.frequencyBinCount));
      // Route browser output via MediaStreamAudioDestinationNode -> <audio> when supported so
      // Chromium WebRTC AEC receives the far-end speaker reference (crbug 687574 mitigation).
      let routedViaElement = false;
      if (typeof document !== "undefined" && typeof Audio === "function"
          && typeof this.ctx.createMediaStreamDestination === "function") {
        try {
          const dest = this.ctx.createMediaStreamDestination();
          const el = new Audio();
          el.autoplay = true;
          el.srcObject = dest.stream;
          this.analyser.connect(dest);
          this.mediaDest = dest;
          this.audioEl = el;
          void el.play().catch(() => {});
          routedViaElement = true;
        } catch {
          this.mediaDest = null;
          this.audioEl = null;
        }
      }
      if (!routedViaElement) {
        this.analyser.connect(this.ctx.destination);
      }
      // Keep the echo reference analyser warm & attached to a 0-gain sink so Web Audio
      // never prunes the branch and the first 260 ms of playback is never all zeros.
      if (typeof this.analyser.getFloatTimeDomainData === "function") {
        const node = this.ctx.createAnalyser();
        node.fftSize = Math.min(32768, 2 ** Math.ceil(Math.log2(this.ctx.sampleRate * 0.48)));
        const mute = this.ctx.createGain();
        mute.gain.value = 0;
        this.analyser.connect(node);
        node.connect(mute);
        mute.connect(this.ctx.destination);
        this.echo = { node, mute, window: new Float32Array(node.fftSize), matcher: new PlaybackEcho() };
      }
    }
    if (this.audioEl?.paused) {
      void this.audioEl.play().catch(() => {});
    }
    if (this.ctx.state === "suspended") {
      this.onAudioBlocked?.(true);
      void this.ctx.resume().then(() => {
        if (this.ctx?.state === "running") {
          this.onAudioBlocked?.(false);
          const pending = this.deferredStarts.splice(0);
          for (const run of pending) run();
        }
      }).catch(() => {
        this.onAudioBlocked?.(true);
      });
    } else if (this.ctx.state === "running") {
      this.onAudioBlocked?.(false);
    }
    return this.ctx;
  }

  private createFreshTurnGain(ctx: AudioContext): GainNode {
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(1.0, ctx.currentTime);
    if (this.analyser) {
      gain.connect(this.analyser);
    }
    this.turnGain = gain;
    return gain;
  }

  public syncEpoch(epoch: number): void {
    if (epoch > this.acceptedEpoch) {
      this.lips.cancel(this.acceptedEpoch);
      this.stopForAccessChange();
      this.acceptedEpoch = epoch;
    }
  }

  public beginSegment(epoch: number, turnId: number, segmentId: number, text = ""): boolean {
    if (epoch !== this.acceptedEpoch || turnId <= this.minAcceptedTurnId || turnId < this.activeTurnId) return false;
    const ctx = this.ensureContext();
    if (turnId !== this.activeTurnId) {
      this.stopTurn(this.activeTurnId);
      this.activeTurnId = turnId;
      this.firstStartTime = Infinity;
      this.lastFullSegmentId = 0;
      this.completedSegments.clear();
      this.segmentEndTimes.clear();
      this.createFreshTurnGain(ctx);
    } else if (!this.turnGain) {
      this.createFreshTurnGain(ctx);
    }
    if (!this.lips.beginTurn(epoch, turnId)) return false;
    if (text) this.phrases.set(segmentId, text);
    return true;
  }

  public enqueuePcmBase64(
    epoch: number,
    turnId: number,
    segmentId: number,
    pcmB64: string,
    sampleRate = SAMPLE_RATE
  ): boolean {
    if (!turnId || epoch !== this.acceptedEpoch || turnId !== this.activeTurnId) {
      return false;
    }
    const ctx = this.ensureContext();
    const gain = this.turnGain ?? this.createFreshTurnGain(ctx);

    const raw = atob(pcmB64);
    const sampleCount = Math.floor(raw.length / 2);
    if (sampleCount === 0) return false;

    const pcm = new Int16Array(sampleCount);
    const floatData = new Float32Array(sampleCount);
    for (let i = 0; i < sampleCount; i++) {
      const lo = raw.charCodeAt(i * 2);
      const hi = raw.charCodeAt(i * 2 + 1);
      let val = (hi << 8) | lo;
      if (val >= 0x8000) val -= 0x10000;
      pcm[i] = val;
      floatData[i] = val / 32768;
    }

    const rate = sampleRate > 0 ? sampleRate : SAMPLE_RATE;
    const targetRate = ctx.sampleRate > 0 ? ctx.sampleRate : rate;
    const hadGap = this.nextStartTime > 0 && ctx.currentTime + 0.015 > this.nextStartTime + 0.002;
    const startSample = Math.ceil(Math.max(ctx.currentTime + 0.015, this.nextStartTime) * rate - 1e-7);
    const startTime = startSample / rate;

    // Continuous stateful resampling to hardware AudioContext sampleRate eliminates
    // per-chunk Web Audio resampler resets and 44.1kHz/32kHz seam clicks.
    const playbackRate = targetRate !== rate ? targetRate : rate;
    const rendered = targetRate !== rate
      ? this.resampleContinuous(floatData, rate, targetRate, hadGap || this.activeSources.length === 0)
      : floatData;
    if (hadGap && rendered.length > 0) {
      // Smooth 2.5 ms micro fade-in after an underrun gap avoids hard zero-step pops.
      const fadeSamples = Math.min(rendered.length, Math.max(8, Math.round(playbackRate * 0.0025)));
      for (let i = 0; i < fadeSamples; i++) {
        rendered[i] *= 0.5 - 0.5 * Math.cos(Math.PI * (i + 1) / fadeSamples);
      }
    }
    const buffer = ctx.createBuffer(1, Math.max(1, rendered.length), playbackRate);
    buffer.copyToChannel(rendered.length ? rendered : floatData.subarray(0, 1), 0);

    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(gain);

    this.firstStartTime = Math.min(this.firstStartTime, startTime);
    const text = this.phrases.get(segmentId);
    this.phrases.delete(segmentId);
    if (rate >= 8000 && rate <= 96000) {
      this.lips.push({ epoch, turnId, sampleRate: rate, startSample, pcm,
        phrase: text ? { text, durationSec: Math.max(0.2, Array.from(text).length / 5) } : undefined });
    }
    const endTime = startTime + buffer.duration;
    this.nextStartTime = endTime;
    this.segmentEndTimes.set(segmentId, endTime);

    const segKey = `${epoch}:${turnId}:${segmentId}`;
    if (!this.startedSegments.has(segKey)) {
      this.startedSegments.add(segKey);
      let emitted = false;
      const emitStart = () => {
        if (emitted || epoch !== this.acceptedEpoch || turnId !== this.activeTurnId) return;
        emitted = true;
        this.onSegmentStart?.(epoch, turnId, segmentId, startTime);
      };
      const scheduleStart = () => {
        if (emitted || epoch !== this.acceptedEpoch || turnId !== this.activeTurnId) return;
        const delayMs = Math.max(0, Math.round((startTime - ctx.currentTime) * 1000));
        if (delayMs <= 20) {
          emitStart();
        } else {
          this.scheduledStarts.push({ epoch, turnId, segmentId, startTime, fire: emitStart });
          const timerId = globalThis.setTimeout(() => {
            this.pendingStartTimers.delete(timerId as unknown as number);
            emitStart();
          }, delayMs) as unknown as number;
          this.pendingStartTimers.add(timerId);
        }
      };
      // Do not falsely show subtitles as "speaking" while AudioContext is suspended
      if (ctx.state === "running") {
        scheduleStart();
      } else {
        this.deferredStarts.push(scheduleStart);
      }
    }

    const entry: ActiveSource = {
      node: source,
      gain,
      segmentId,
      turnId,
      epoch,
      endTime,
    };
    this.activeSources.push(entry);

    source.onended = () => {
      this.activeSources = this.activeSources.filter((s) => s !== entry);
    };
    source.start(startTime);
    return true;
  }

  public markSegmentEnd(epoch: number, turnId: number, segmentId: number): void {
    if (epoch !== this.acceptedEpoch || turnId !== this.activeTurnId) return;
    const ctx = this.ctx;
    const endTime = this.segmentEndTimes.get(segmentId);
    if (!ctx || endTime === undefined) return;
    if (endTime === this.nextStartTime) this.lips.endSegment(epoch, turnId);

    const acknowledge = () => {
      if (epoch !== this.acceptedEpoch || turnId !== this.activeTurnId) return;
      // Ensure short-phrase onSegmentStart always fires before its ended ack removes the segment.
      this.flushDueStarts(endTime);
      const key = `${epoch}:${turnId}:${segmentId}`;
      if (this.ackedSegments.has(key)) return;
      this.ackedSegments.add(key);
      this.completedSegments.add(segmentId);
      while (this.completedSegments.has(this.lastFullSegmentId + 1)) {
        this.lastFullSegmentId += 1;
      }
      this.onAck?.({
        mode_epoch: epoch,
        turn_id: turnId,
        segment_id: segmentId,
        status: "spoken",
      });
    };
    const last = this.activeSources.find(
      (source) => source.turnId === turnId && source.segmentId === segmentId && source.endTime === endTime
    );
    if (!last) {
      acknowledge();
      return;
    }
    last.node.addEventListener("ended", acknowledge, { once: true });
  }

  public stopTurn(turnId: number): void {
    if (turnId > this.minAcceptedTurnId) {
      this.minAcceptedTurnId = turnId;
    }
    if (this.activeTurnId !== turnId || !turnId) return;
    this.stopActive(turnId);
  }

  private fadeRetiredGain(gain: GainNode, sources: ActiveSource[], now: number): void {
    const end = now + CONVERSATIONAL_FADE_SECONDS;
    const level = gain.gain.value;
    gain.gain.cancelScheduledValues(now);
    gain.gain.setValueAtTime(level, now);
    gain.gain.linearRampToValueAtTime(0, end);

    const disconnect = () => {
      if (this.retiring.delete(tail)) gain.disconnect();
    };
    const tail = { epoch: this.acceptedEpoch, silence: () => {
      disconnect(); // Privacy also cuts sources scheduled to start later in this tail.
      for (const { node } of sources) {
        node.onended = null;
        try { node.stop(); } catch { /* already ended */ }
      }
    } };
    this.retiring.add(tail);
    // Let the audio clock finish the ramp even if the JS thread is stalled.
    let remaining = sources.length;
    const ended = () => { if (--remaining === 0) disconnect(); };
    for (const { node } of sources) {
      node.onended = ended;
      try { node.stop(end); } catch { ended(); }
    }
  }

  /** Retire the turn synchronously. Only its detached audio and visual release remain. */
  public stopActive(invalidateThroughTurnId?: number): void {
    const floor = Math.max(this.minAcceptedTurnId, this.activeTurnId, invalidateThroughTurnId ?? 0);
    const gain = this.turnGain, sources = this.activeSources, ctx = this.ctx;
    const canFade = ctx?.state === "running" && gain !== null && sources.length > 0;
    if (canFade) {
      this.mouthRelease = { frame: this.getRenderMouthFrame(), at: ctx.currentTime, epoch: this.acceptedEpoch };
    }
    this.turnGain = null;
    this.activeSources = [];
    this.minAcceptedTurnId = floor;
    this.lips.cancel(this.acceptedEpoch, floor);
    this.activeTurnId = 0;
    this.nextStartTime = 0;
    this.firstStartTime = Infinity;
    this.resampleState = null;
    this.clearEchoReference();
    this.lastFullSegmentId = 0;
    this.completedSegments.clear();
    this.segmentEndTimes.clear();
    this.ackedSegments.clear();
    this.clearStartTimers();
    if (canFade) {
      this.fadeRetiredGain(gain, sources, ctx.currentTime);
    } else {
      gain?.disconnect();
      for (const { node } of sources) {
        try { node.stop(); } catch { /* already ended */ }
      }
    }
  }

  /** A lost controller can remain in the same epoch. Clear its tails without advancing the wire epoch. */
  public stopForAccessChange(floor?: number): void {
    this.stopActive(floor);
    for (const tail of this.retiring) tail.silence();
    this.mouthRelease = undefined;
  }

  /**
   * Immediate local privacy cutoff (does not wait for backend):
   * Isolates the fading GainNode so any subsequent public speech can NEVER cancel the fade-out.
   */
  public instantPrivacyCutoff(): {
    safetyRev: number;
    turnId: number;
    lastFullSegmentId: number;
    localCutMs: number;
  } {
    const t0 = performance.now();
    this.lips.cancel(this.acceptedEpoch);
    this.safetyRev += 1;
    this.acceptedEpoch += 1;

    const dyingGain = this.turnGain;
    const dyingSources = this.activeSources;
    this.turnGain = null;
    this.activeSources = [];
    this.nextStartTime = 0;
    this.resampleState = null;

    if (this.ctx && dyingGain) {
      const now = this.ctx.currentTime;
      dyingGain.gain.cancelScheduledValues(now);
      dyingGain.gain.setValueAtTime(dyingGain.gain.value, now);
      dyingGain.gain.linearRampToValueAtTime(0.0, now + FADE_SECONDS);

      const stopAt = now + FADE_SECONDS + 0.004;
      for (const item of dyingSources) {
        try {
          item.node.stop(stopAt);
        } catch {
          // already stopped
        }
      }
      globalThis.setTimeout(() => {
        try {
          dyingGain.disconnect();
        } catch {
          // already disconnected
        }
      }, 40);
    }

    this.clearStartTimers();
    this.clearEchoReference();
    const lastFull = this.lastFullSegmentId;
    const cutTurnId = this.activeTurnId;
    if (cutTurnId > this.minAcceptedTurnId) {
      this.minAcceptedTurnId = cutTurnId;
    }
    this.activeTurnId = 0;
    this.lastFullSegmentId = 0;
    this.completedSegments.clear();
    this.segmentEndTimes.clear();
    this.ackedSegments.clear();

    const localCutMs = Number((performance.now() - t0).toFixed(2));
    return {
      safetyRev: this.safetyRev,
      turnId: cutTurnId,
      lastFullSegmentId: lastFull,
      localCutMs,
    };
  }

  public unlock(prime = false): void {
    if (this.ctx?.state === "suspended" || (prime && !this.ctx && typeof AudioContext === "function")) {
      this.ensureContext();
    }
  }

  public dispose(): void {
    this.instantPrivacyCutoff();
    if (this.echo) {
      try { this.analyser?.disconnect(this.echo.node); } catch { /* ignore */ }
      try { this.echo.node.disconnect(); } catch { /* ignore */ }
      try { this.echo.mute.disconnect(); } catch { /* ignore */ }
      this.echo.window.fill(0);
      this.echo.matcher.clear();
      this.echo = null;
    }
    if (this.audioEl) {
      this.audioEl.pause();
      this.audioEl.srcObject = null;
      this.audioEl = null;
    }
    this.mediaDest = null;
    const ctx = this.ctx;
    this.ctx = null;
    this.analyser = null;
    if (ctx && typeof ctx.close === "function") {
      void ctx.close().catch(() => {});
    }
  }

  get currentEpoch(): number { return this.acceptedEpoch; }

  get audibleTime(): number {
    const ctx = this.ctx;
    if (!ctx) return 0;
    const latency = [ctx.outputLatency, ctx.baseLatency].find(value => Number.isFinite(value) && value > 0) ?? 0;
    return Math.max(0, ctx.currentTime - latency);
  }

  getMouthFrame(): MouthFrame {
    const rate = this.ctx?.sampleRate || SAMPLE_RATE;
    if (this.ctx?.state === "running") this.flushDueStarts(this.ctx.currentTime);
    const sample = this.ctx?.state === "running" ? Math.round(this.audibleTime * rate) : -1;
    return this.lips.sampleAt(sample, rate);
  }

  /** Sampled by the avatar's render loop. Never feed the visual tail to playback or VAD. */
  getRenderMouthFrame(live = this.getMouthFrame()): MouthFrame {
    const tail = this.mouthRelease, ctx = this.ctx;
    if (!tail) return live;
    if (!ctx || ctx.state !== "running" || tail.epoch !== this.acceptedEpoch ||
        (this.activeTurnId !== 0 && this.audibleTime >= this.firstStartTime)) {
      this.mouthRelease = undefined;
      return live;
    }
    const t = (ctx.currentTime - tail.at) / CONVERSATIONAL_FADE_SECONDS;
    if (t >= 1) { this.mouthRelease = undefined; return live; }
    const weight = 1 - t * t * (3 - 2 * t);
    const frame = { ...live };
    for (const key of ["aa", "ih", "ou", "ee", "oh", "closed", "energy"] as const) {
      frame[key] = tail.frame[key] * weight;
    }
    return frame;
  }

  get currentTurnId(): number {
    return this.activeTurnId;
  }

  get invalidatedThroughTurnId(): number {
    return this.minAcceptedTurnId;
  }

  get isPlaying(): boolean {
    return this.ctx?.state === "running" && this.activeSources.length > 0;
  }

  isPlaybackEcho(input: Float32Array): boolean {
    if (!this.ctx || !this.echo) return false;
    this.echo.node.getFloatTimeDomainData(this.echo.window);
    return this.echo.matcher.matches(input, this.echo.window, this.ctx.sampleRate);
  }

  getPlaybackRms(): number {
    if (!this.isPlaying || !this.ctx) return 0;
    if (this.echo) {
      this.echo.node.getFloatTimeDomainData(this.echo.window);
      const win = this.echo.window;
      const len = Math.min(win.length, Math.max(256, Math.round(this.ctx.sampleRate * 0.04)));
      let sum = 0;
      for (let i = win.length - len; i < win.length; i++) sum += win[i] * win[i];
      return Math.sqrt(sum / len);
    }
    return this.getMouthAmplitude() / 5.2;
  }

  clearEchoReference() {
    if (!this.echo) return;
    this.echo.window.fill(0);
    this.echo.matcher.clear();
  }

  /** Normalized post-gain audio amplitude [0..1] for mouth lip-sync */
  public getMouthAmplitude(): number {
    if (!this.activeTurnId || !this.analyser || !this.ctx || this.ctx.state !== "running") return 0;
    this.analyser.getByteTimeDomainData(this.analyserData);
    let sumSq = 0;
    for (let i = 0; i < this.analyserData.length; i++) {
      const v = (this.analyserData[i] - 128) / 128;
      sumSq += v * v;
    }
    const rms = Math.sqrt(sumSq / this.analyserData.length);
    return Math.min(1, rms * 5.2);
  }
}
