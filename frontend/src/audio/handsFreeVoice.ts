import { canRecordWav, MIC_RATE, postLocalWav, WavRecorder } from "./WavRecorder.ts";
import { FRAME_SAMPLES, SpeechEndpoint, VoiceDetector } from "./handsFreeVad.ts";
import type { TurnPerformance } from "./turnPerformance.ts";

export type VoiceState = "off" | "opening" | "listening" | "speaking" | "transcribing";
type VoiceScope = { mode: "private" | "public"; epoch: number; token: string; controller: boolean; localAsr: boolean };

type VoiceHost = {
  scope(): VoiceScope | null;
  playing(): boolean;
  playbackEcho(frame: Float32Array): boolean;
  performance: TurnPerformance;
  state(value: VoiceState): void;
  error(message: string): void;
  send(text: string, epoch: number): void;
  onset(): void;
};

export class HandsFreeVoice {
  private readonly host: VoiceHost;
  private scope: VoiceScope | null = null;
  private mic: WavRecorder | null = null;
  private endpoint: SpeechEndpoint;
  private detector = new VoiceDetector();
  private partial = new Float32Array(FRAME_SAMPLES);
  private used = 0;
  private queue: ArrayBuffer[] = [];
  private request: { abort: AbortController; wav: ArrayBuffer } | null = null;
  private phase: VoiceState = "off";

  constructor(host: VoiceHost) {
    this.host = host;
    this.endpoint = new SpeechEndpoint(wav => this.enqueue(wav));
  }

  get enabled() { return this.scope !== null; }
  get busy() { return this.endpoint.speaking || this.request !== null; }

  private change(phase: VoiceState) {
    if (this.phase !== phase) { this.phase = phase; this.host.state(phase); }
  }

  private status() {
    if (this.enabled) this.change(this.endpoint.speaking ? "speaking" : this.request ? "transcribing" : "listening");
  }

  private valid(scope: VoiceScope): boolean {
    const live = this.host.scope();
    return this.scope === scope && live?.localAsr === true && live.epoch === scope.epoch && live.mode === scope.mode
      && live.token === scope.token && live.controller === scope.controller;
  }

  start() {
    if (this.enabled) return;
    const scope = this.host.scope();
    if (!scope?.localAsr || !scope.token || (scope.mode === "private" && !scope.controller) || !canRecordWav()) return;
    this.scope = scope;
    const mic = new WavRecorder();
    this.mic = mic;
    this.change("opening");
    void mic.start(() => {
      if (!this.valid(scope)) { if (this.scope === scope) this.stop(); return; }
      this.host.performance.setMicCapabilities(true, scope.localAsr);
      this.status();
    }, reason => {
      if (this.scope !== scope) return;
      this.stop();
      this.host.error(reason === "not-allowed" ? "麦克风权限未开启，免手已关闭。" : "麦克风采集中断，免手已关闭。");
    }, pcm => {
      if (!this.valid(scope)) { if (this.scope === scope) this.stop(); return; }
      let at = 0;
      while (at < pcm.length && this.scope === scope) {
        const amount = Math.min(FRAME_SAMPLES - this.used, pcm.length - at);
        this.partial.set(pcm.subarray(at, at + amount), this.used);
        this.used += amount;
        at += amount;
        if (this.used < FRAME_SAMPLES) continue;
        const wasSpeaking = this.endpoint.speaking;
        const playing = this.host.playing();
        let probability = this.detector.probability(this.partial);
        if (playing && probability >= .55 && this.host.playbackEcho(this.partial)) {
          probability = 0;
          this.detector.suppressEcho();
          this.partial.fill(0); // Keep the timing in pre-roll without replaying a confirmed echo to Whisper.
        }
        const barged = this.host.performance.feedMicFrame(this.partial, MIC_RATE, probability);
        this.endpoint.frame(this.partial, probability, playing, barged);
        this.used = 0;
        if (!wasSpeaking && this.endpoint.speaking) this.host.onset();
        this.status();
      }
      pcm.fill(0);
    });
  }

  /** A typed replacement or explicit stop discards this utterance without reopening the mic. */
  discardUtterance() {
    const old = this.request;
    this.request = null;
    old?.abort.abort();
    if (old) new Uint8Array(old.wav).fill(0);
    for (const wav of this.queue) new Uint8Array(wav).fill(0);
    this.queue = [];
    this.endpoint.clear(this.enabled && this.host.playing());
    this.partial.fill(0);
    this.used = 0;
    this.detector = new VoiceDetector();
    if (this.phase !== "opening") this.status();
  }

  stop() {
    this.scope = null;
    this.host.performance.setMicCapabilities(false, false);
    this.mic?.cancel();
    this.mic = null;
    this.discardUtterance();
    this.change("off");
  }

  private enqueue(wav: ArrayBuffer) {
    if (!this.scope || !this.valid(this.scope) || this.queue.length >= 2) {
      new Uint8Array(wav).fill(0);
      if (this.queue.length >= 2) this.host.error("本机听写暂时跟不上语速，免手已关闭，请稍后重开。");
      this.stop();
      return;
    }
    this.queue.push(wav);
    this.transcribeNext();
  }

  private transcribeNext() {
    const scope = this.scope;
    if (this.request || !scope || !this.queue.length) return;
    if (!this.valid(scope)) { this.stop(); return; }
    const pending = { abort: new AbortController(), wav: this.queue.shift()! };
    this.request = pending;
    this.status();
    const current = () => this.request === pending && this.valid(scope);
    const run = async () => {
      try {
        const response = await postLocalWav(pending.wav, scope.epoch, scope.token, pending.abort.signal, scope.mode);
        if (!current()) return;
        if (!response.ok) throw new Error();
        const result = await response.json();
        if (current() && result?.mode_epoch === scope.epoch && typeof result.text === "string"
            && /\p{Script=Han}/u.test(result.text)) this.host.send(result.text.trim(), scope.epoch);
      } catch {
        if (current()) {
          this.stop();
          this.host.error("本机听写暂时不可用，免手已关闭。");
        }
      } finally {
        new Uint8Array(pending.wav).fill(0);
        if (this.request === pending) {
          this.request = null;
          this.transcribeNext();
          this.status();
        }
      }
    };
    void run();
  }
}
