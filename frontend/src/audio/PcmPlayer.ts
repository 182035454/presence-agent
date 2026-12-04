import { LipSyncEngine, type MouthFrame } from "./lipSyncEngine.ts";
import { PlaybackEcho } from "./playbackEcho.ts";
import { StreamingResampler } from "./streamingResampler.ts";

const SAMPLE_RATE = 24000;
const FADE_SECONDS = 0.02;
const CONVERSATIONAL_FADE_SECONDS = 0.095;
const JITTER_BUFFER_SECONDS = 0.045;

export interface PlaybackAckPayload {
  mode_epoch: number;
  turn_id: number;
  segment_id: number;
  status: "spoken" | "aborted_partial";
}

interface ActiveSource {
  node: AudioBufferSourceNode;
  segmentId: number;
  endTime: number;
}

type WorkletOutput = { node: AudioWorkletNode; queued: number };

export class PcmPlayer {
  private ctx: AudioContext | null = null;
  private analyser: AnalyserNode | null = null;
  private mediaDest: MediaStreamAudioDestinationNode | null = null;
  private audioEl: HTMLAudioElement | null = null;
  private elementPlaying = false;
  private elementPlayPending = false;
  private audioBlocked?: boolean;
  private outputQueue: Array<() => void> = [];
  private echo: { node: AnalyserNode; mute: GainNode; window: Float32Array<ArrayBuffer>; matcher: PlaybackEcho } | null = null;
  private analyserData: Uint8Array<ArrayBuffer> = new Uint8Array(new ArrayBuffer(256));
  private turnGain: GainNode | null = null;

  private readonly lips = new LipSyncEngine();
  private readonly phrases = new Map<number, string>();
  private activeSources: ActiveSource[] = [];
  private nextStartTime = 0;
  private firstStartTime = Infinity;
  private resampling?: { segmentId: number; stream: StreamingResampler };
  private playbackPath: "loading" | "worklet" | "buffer" = "buffer";
  private worklet?: WorkletOutput;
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
  private scheduledStarts: Array<{ epoch: number; turnId: number; startTime: number; fire: () => void }> = [];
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
    this.outputQueue = [];
  }

  private flushDueStarts(nowTime: number): void {
    if (!this.outputIsRunning() || !this.scheduledStarts.length) return;
    const remaining: typeof this.scheduledStarts = [];
    for (const item of this.scheduledStarts) {
      if (item.epoch !== this.acceptedEpoch || item.turnId !== this.activeTurnId) continue;
      if (item.startTime <= nowTime + 1e-7) item.fire();
      else remaining.push(item);
    }
    this.scheduledStarts = remaining;
  }

  private outputIsRunning(): boolean {
    return this.ctx?.state === "running" && (!this.audioEl || (this.elementPlaying && !this.audioEl.paused));
  }

  private reportBlocked(blocked: boolean): void {
    if (this.audioBlocked === blocked) return;
    this.audioBlocked = blocked;
    this.onAudioBlocked?.(blocked);
  }

  private canSchedule(): boolean {
    return this.playbackPath !== "loading" && (!this.audioEl || this.outputIsRunning());
  }

  private releaseOutput(ctx: AudioContext): void {
    if (this.ctx !== ctx) return;
    if (this.outputIsRunning()) this.reportBlocked(false);
    if (this.canSchedule()) {
      for (const run of this.outputQueue.splice(0)) run();
    }
    if (this.outputIsRunning()) {
      for (const run of this.deferredStarts.splice(0)) run();
    }
  }

  private activateOutput(ctx: AudioContext): void {
    const el = this.audioEl;
    if (el && (!this.elementPlaying || el.paused) && !this.elementPlayPending) {
      this.elementPlayPending = true;
      const play = async () => el.play();
      void play().then(() => {
        if (this.audioEl !== el) return;
        this.elementPlaying = true;
        this.elementPlayPending = false;
        this.releaseOutput(ctx);
      }, () => {
        if (this.audioEl !== el) return;
        this.elementPlaying = false;
        this.elementPlayPending = false;
        this.reportBlocked(true);
      });
    }
    if (ctx.state === "suspended") {
      this.reportBlocked(true);
      void ctx.resume().then(() => this.releaseOutput(ctx), () => {
        if (this.ctx === ctx && !this.outputIsRunning()) this.reportBlocked(true);
      });
    } else {
      this.releaseOutput(ctx);
    }
  }

  private loadWorklet(ctx: AudioContext): void {
    if (typeof AudioWorkletNode !== "function" || !ctx.audioWorklet) return;
    this.playbackPath = "loading";
    const loaded = (path: "worklet" | "buffer") => {
      if (this.ctx !== ctx) return;
      this.playbackPath = path;
      this.releaseOutput(ctx);
    };
    try {
      void ctx.audioWorklet.addModule(new URL("./pcmPlayback.worklet.js?no-inline", import.meta.url))
        .then(() => loaded("worklet"), () => loaded("buffer"));
    } catch {
      loaded("buffer");
    }
  }

  private ensureContext(retry = false): AudioContext {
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
      this.loadWorklet(this.ctx);
      this.activateOutput(this.ctx);
    } else if (retry) {
      this.activateOutput(this.ctx);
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
    const raw = atob(pcmB64);
    const sampleCount = Math.floor(raw.length / 2);
    if (sampleCount === 0) return false;
    const rate = Number.isSafeInteger(sampleRate) && sampleRate > 0 ? sampleRate : SAMPLE_RATE;
    const target = ctx.sampleRate > 0 ? ctx.sampleRate : rate;
    const enqueue = () => {
      if (epoch !== this.acceptedEpoch || turnId !== this.activeTurnId) return;
      const input = new Float32Array(sampleCount);
      for (let i = 0; i < sampleCount; i++) {
        const sample = raw.charCodeAt(i * 2) | raw.charCodeAt(i * 2 + 1) << 8;
        input[i] = (sample < 0x8000 ? sample : sample - 0x10000) / 32768;
      }
      let stream = this.resampling?.stream;
      if (!stream || this.resampling?.segmentId !== segmentId || stream.sourceRate !== rate || stream.targetRate !== target) {
        this.flushResampler(ctx, epoch, turnId);
        stream = new StreamingResampler(rate, target);
        this.resampling = { segmentId, stream };
      }
      this.queueSamples(ctx, epoch, turnId, segmentId, stream.push(input), target);
    };
    if (this.canSchedule()) enqueue();
    else this.outputQueue.push(enqueue);
    return true;
  }

  private flushResampler(ctx: AudioContext, epoch: number, turnId: number) {
    const resampling = this.resampling;
    this.resampling = undefined;
    if (resampling && this.nextStartTime > ctx.currentTime) {
      this.queueSamples(ctx, epoch, turnId, resampling.segmentId, resampling.stream.end(), resampling.stream.targetRate);
    }
  }

  private getWorklet(ctx: AudioContext, gain: GainNode, epoch: number, turnId: number): WorkletOutput | undefined {
    if (this.playbackPath !== "worklet") return;
    if (this.worklet) return this.worklet;
    try {
      const node = new AudioWorkletNode(ctx, "presence-pcm", { numberOfInputs: 0, outputChannelCount: [1] });
      const output = { node, queued: 0 };
      node.port.onmessage = ({ data }) => {
        if (this.worklet !== output || epoch !== this.acceptedEpoch || turnId !== this.activeTurnId) return;
        if (data.type === "block-played") output.queued--;
        else if (data.type === "segment-started") {
          this.onSegmentStart?.(epoch, turnId, data.segmentId, data.frame / ctx.sampleRate);
        } else if (data.type === "segment-ended") {
          this.acknowledge(epoch, turnId, data.segmentId);
        }
      };
      node.connect(gain);
      this.worklet = output;
      return output;
    } catch {
      this.playbackPath = "buffer";
      return undefined;
    }
  }

  private queueSamples(
    ctx: AudioContext, epoch: number, turnId: number, segmentId: number,
    rendered: Float32Array<ArrayBuffer>, targetRate: number,
  ): void {
    if (!rendered.length) return;
    const gain = this.turnGain ?? this.createFreshTurnGain(ctx);
    const output = this.getWorklet(ctx, gain, epoch, turnId);
    const hadGap = this.nextStartTime > 0 && ctx.currentTime >= this.nextStartTime;
    const next = !this.nextStartTime || hadGap ? ctx.currentTime + JITTER_BUFFER_SECONDS : this.nextStartTime;
    const startSample = Math.ceil(next * targetRate - 1e-7);
    const startTime = startSample / targetRate;
    const endTime = (startSample + rendered.length) / targetRate;
    this.nextStartTime = endTime;
    this.segmentEndTimes.set(segmentId, endTime);
    this.firstStartTime = Math.min(this.firstStartTime, startTime);

    if (!output && hadGap) {
      const fadeSamples = Math.min(rendered.length, Math.max(1, Math.round(targetRate * 0.0025)));
      for (let i = 0; i < fadeSamples; i++) {
        rendered[i] *= 0.5 - 0.5 * Math.cos(Math.PI * (i + 1) / fadeSamples);
      }
    }
    const text = this.phrases.get(segmentId);
    this.phrases.delete(segmentId);
    if (targetRate >= 8000 && targetRate <= 96000) {
      const pcm = Int16Array.from(rendered, sample => Math.round(sample * 32768));
      this.lips.push({ epoch, turnId, sampleRate: targetRate, startSample, pcm,
        phrase: text ? { text, durationSec: Math.max(0.2, Array.from(text).length / 5) } : undefined });
    }
    if (output) {
      output.queued++;
      const samples = rendered.byteLength === rendered.buffer.byteLength ? rendered : rendered.slice();
      output.node.port.postMessage({ type: "pcm", samples, startFrame: startSample, segmentId }, [samples.buffer]);
      return;
    }

    const buffer = ctx.createBuffer(1, rendered.length, targetRate);
    buffer.copyToChannel(rendered, 0);
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(gain);
    const entry = { node: source, segmentId, endTime };
    this.activeSources.push(entry);
    source.onended = () => { this.activeSources = this.activeSources.filter(s => s !== entry); };
    this.armFallbackStart(ctx, epoch, turnId, segmentId, startTime);
    source.start(startTime);
  }

  private armFallbackStart(ctx: AudioContext, epoch: number, turnId: number, segmentId: number, startTime: number) {
    const segKey = `${epoch}:${turnId}:${segmentId}`;
    if (this.startedSegments.has(segKey)) return;
    this.startedSegments.add(segKey);
    let emitted = false;
    const current = () => !emitted && epoch === this.acceptedEpoch && turnId === this.activeTurnId;
    const fire = () => {
      if (!current() || !this.outputIsRunning()) return;
      emitted = true;
      this.onSegmentStart?.(epoch, turnId, segmentId, startTime);
    };
    const schedule = () => {
      if (!current()) return;
      if (!this.outputIsRunning()) {
        this.deferredStarts.push(schedule);
      } else if (ctx.currentTime >= startTime) {
        fire();
      } else {
        const clock = ctx.currentTime;
        const delay = Math.max(1, Math.ceil((startTime - clock) * 1000));
        const id = globalThis.setTimeout(() => {
          this.pendingStartTimers.delete(id);
          if (ctx.currentTime > clock || !this.outputIsRunning()) schedule();
        }, delay);
        this.pendingStartTimers.add(id);
      }
    };
    this.scheduledStarts.push({ epoch, turnId, startTime, fire });
    schedule();
  }

  private acknowledge(epoch: number, turnId: number, segmentId: number): void {
    if (epoch !== this.acceptedEpoch || turnId !== this.activeTurnId) return;
    const key = `${epoch}:${turnId}:${segmentId}`;
    if (this.ackedSegments.has(key)) return;
    this.ackedSegments.add(key);
    this.completedSegments.add(segmentId);
    while (this.completedSegments.has(this.lastFullSegmentId + 1)) this.lastFullSegmentId++;
    this.onAck?.({ mode_epoch: epoch, turn_id: turnId, segment_id: segmentId, status: "spoken" });
  }

  public markSegmentEnd(epoch: number, turnId: number, segmentId: number): void {
    if (epoch !== this.acceptedEpoch || turnId !== this.activeTurnId) return;
    const ctx = this.ctx;
    if (!ctx) return;
    const end = () => {
      if (epoch !== this.acceptedEpoch || turnId !== this.activeTurnId) return;
      if (this.resampling?.segmentId === segmentId) this.flushResampler(ctx, epoch, turnId);
      const endTime = this.segmentEndTimes.get(segmentId);
      if (endTime === undefined) return;
      if (endTime === this.nextStartTime) this.lips.endSegment(epoch, turnId);
      if (this.worklet) {
        this.worklet.node.port.postMessage({ type: "end", segmentId });
        return;
      }
      const last = this.activeSources.find(s => s.segmentId === segmentId && s.endTime === endTime);
      const acknowledge = () => {
        this.flushDueStarts(endTime);
        this.acknowledge(epoch, turnId, segmentId);
      };
      if (last) last.node.addEventListener("ended", acknowledge, { once: true });
      else acknowledge();
    };
    if (this.canSchedule()) end();
    else this.outputQueue.push(end);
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

  private retireWorklet(output: WorkletOutput, gain: GainNode, ctx: AudioContext, epoch: number, seconds: number) {
    const { node } = output;
    const now = ctx.currentTime;
    gain.gain.cancelScheduledValues(now);
    // The render thread clears queued PCM and supplies the fade. The gain caps the
    // deadline on the audio clock even if the port message arrives a quantum late.
    gain.gain.setValueAtTime(0, now + seconds);
    const tail = { epoch, silence: () => {
      if (!this.retiring.delete(tail)) return;
      globalThis.clearTimeout(timer);
      node.port.onmessage = null;
      node.port.close();
      node.disconnect();
      gain.disconnect();
    } };
    const timer = globalThis.setTimeout(tail.silence, Math.ceil(seconds * 1000) + 40);
    this.retiring.add(tail);
    node.port.onmessage = ({ data }) => { if (data.type === "retired") tail.silence(); };
    node.port.postMessage({ type: "cut", frames: Math.round(seconds * ctx.sampleRate) });
  }

  /** Retire the turn synchronously. Only its detached audio and visual release remain. */
  public stopActive(invalidateThroughTurnId?: number): void {
    const floor = Math.max(this.minAcceptedTurnId, this.activeTurnId, invalidateThroughTurnId ?? 0);
    const gain = this.turnGain, sources = this.activeSources, ctx = this.ctx, worklet = this.worklet;
    const canFade = ctx !== null && this.outputIsRunning() && gain !== null && (sources.length > 0 || !!worklet);
    if (canFade) {
      this.mouthRelease = { frame: this.getRenderMouthFrame(), at: ctx.currentTime, epoch: this.acceptedEpoch };
    }
    this.turnGain = null;
    this.worklet = undefined;
    this.activeSources = [];
    this.minAcceptedTurnId = floor;
    this.lips.cancel(this.acceptedEpoch, floor);
    this.activeTurnId = 0;
    this.nextStartTime = 0;
    this.firstStartTime = Infinity;
    this.resampling = undefined;
    this.clearEchoReference();
    this.lastFullSegmentId = 0;
    this.completedSegments.clear();
    this.segmentEndTimes.clear();
    this.ackedSegments.clear();
    this.clearStartTimers();
    if (worklet && gain && ctx) {
      this.retireWorklet(worklet, gain, ctx, this.acceptedEpoch, canFade ? CONVERSATIONAL_FADE_SECONDS : 0);
    } else if (canFade) {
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
    const dyingEpoch = this.acceptedEpoch;
    this.lips.cancel(dyingEpoch);
    this.safetyRev += 1;
    this.acceptedEpoch += 1;

    const dyingGain = this.turnGain;
    const dyingSources = this.activeSources;
    const dyingWorklet = this.worklet;
    this.turnGain = null;
    this.activeSources = [];
    this.worklet = undefined;
    this.nextStartTime = 0;
    this.firstStartTime = Infinity;
    this.resampling = undefined;
    this.clearStartTimers();

    if (this.ctx && dyingGain && dyingWorklet) {
      this.retireWorklet(dyingWorklet, dyingGain, this.ctx, dyingEpoch, FADE_SECONDS);
    } else if (this.ctx && dyingGain) {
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
    if (this.ctx?.state === "suspended" || (this.audioEl && (this.audioEl.paused || !this.elementPlaying))
        || (prime && !this.ctx && typeof AudioContext === "function")) {
      this.ensureContext(true);
    }
  }

  public dispose(): void {
    this.instantPrivacyCutoff();
    for (const tail of this.retiring) tail.silence();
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
    const playing = this.outputIsRunning();
    if (playing && this.ctx) this.flushDueStarts(this.ctx.currentTime);
    const sample = playing ? Math.round(this.audibleTime * rate) : -1;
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
    return this.outputIsRunning() && (this.activeSources.length > 0 || (this.worklet?.queued ?? 0) > 0);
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
    if (!this.activeTurnId || !this.analyser || !this.outputIsRunning()) return 0;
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
