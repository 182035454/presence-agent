import type { PcmPlayer } from "./PcmPlayer.ts";
import { VadInterruptController, type InterruptEvent, type TurnScope } from "./vadInterruptController.ts";
import { MicroActing, type ActingCue, type Attention } from "../vrm/microActing.ts";
import { normalizePhraseEmotion, recoverySeconds, SentenceFace, type PhraseEmotion } from "../vrm/phraseEmotion.ts";
export { normalizePhraseEmotion, type PhraseEmotion } from "../vrm/phraseEmotion.ts";

export class TurnPerformance {
  waiting = false;
  private onset?: number;
  private actor?: MicroActing;
  private scope?: TurnScope;
  private retired: TurnScope = { mode_epoch: -1, turn_id: -1 };
  private mode: "private" | "public" = "private";
  private clockPlayer?: PcmPlayer;
  private readonly face = new SentenceFace();
  private faceStarts: { at: number; emotion: PhraseEmotion }[] = [];
  private cutAt?: number;
  private ending = false;
  private lastStart = -Infinity;
  private cues: ActingCue[] = [];
  private time = 0;
  private wall = performance.now() / 1000;
  private audio?: number;
  private readonly player: () => PcmPlayer | null;
  private readonly vad: VadInterruptController;
  private localVad = false;
  private localAsr = false;

  constructor(player: () => PcmPlayer | null, onInterrupt: (event: InterruptEvent) => void) {
    this.player = player;
    this.vad = new VadInterruptController(event => {
      if (this.stopTurn(event)) onInterrupt(event);
    });
  }

  bind(actor?: MicroActing) {
    this.actor?.interrupt();
    this.actor = actor;
    if (this.scope) actor?.beginTurn(this.scope.mode_epoch, this.scope.turn_id);
    if (this.waiting) actor?.waitForSpeech();
  }

  setMicCapabilities(localVad: boolean, localAsr: boolean) {
    if (this.localVad === localVad && this.localAsr === localAsr) return;
    this.localVad = localVad;
    this.localAsr = localAsr;
    if (!localVad) this.player()?.clearEchoReference?.();
    if (this.scope) this.vad.begin(this.scope, { mode: this.mode, localVad, localAsr });
  }

  feedMicFrame(samples: Float32Array, sampleRate: number, probability: number): boolean {
    const scope = this.scope;
    if (!this.localVad || !this.localAsr || !scope) return false;
    const player = this.player();
    const playing = player?.isPlaying === true;
    const playbackRms = playing ? (player?.getPlaybackRms?.() ?? 0) : 0;
    // Raise barge-in floor during loud speaker playback so acoustic leakage cannot self-interrupt.
    this.vad.frame({
      ...scope, samples, sampleRate, probability: playing ? probability : 0, playing,
      noiseCalibrated: playbackRms < 0.08,
    });
    return this.scope !== scope; // The scoped cancel callback retires the turn synchronously.
  }

  waitForSpeech() {
    this.cancel();
    this.waiting = true;
    this.actor?.waitForSpeech();
  }

  listen() {
    const now = this.now();
    this.waiting = false;
    this.onset = undefined;
    this.cues = [];
    this.faceStarts = [];
    this.face.transition(this.restEmotion(), now);
    this.actor?.listen(now);
  }

  private playbackSession() {
    const player = this.player();
    if (player && player !== this.clockPlayer) {
      if (this.clockPlayer) {
        if (this.scope) this.finishPhrase(this.now());
        this.retired = { mode_epoch: -1, turn_id: -1 };
        this.actor?.resetTurnScope();
        this.onset = undefined;
      }
      this.clockPlayer = player;
    }
    return player;
  }

  cancel(epoch?: number) {
    this.playbackSession();
    if (epoch !== undefined && (epoch < this.retired.mode_epoch || (this.scope && epoch < this.scope.mode_epoch))) return;
    const now = this.now();
    if (epoch !== undefined) this.retired = { mode_epoch: epoch, turn_id: Infinity };
    else if (this.scope) this.retired = this.scope;
    if (this.scope) this.vad.end(this.scope);
    this.actor?.cancel(epoch, now);
    this.faceStarts = [];
    this.face.transition(this.restEmotion(), now, recoverySeconds);
    this.cutAt = now;
    this.scope = undefined;
    this.audio = undefined;
    this.onset = undefined;
    this.cues = [];
    this.waiting = false;
    this.ending = false;
  }

  private restEmotion() { return this.mode === "public" ? "publicIdle" : "gentle"; }

  // Audio time can pause. Between turns, advance recoil and listening on the monotonic clock.
  private now() {
    const wall = performance.now() / 1000;
    const audio = this.scope ? this.player()?.audibleTime : undefined;
    this.time += Math.max(0, audio !== undefined && this.audio !== undefined
      ? audio - this.audio : wall - this.wall);
    this.wall = wall;
    this.audio = audio;
    return this.time;
  }

  phrase(scope: TurnScope, mode: "private" | "public", text: string, startTime: number, value?: PhraseEmotion) {
    const player = this.playbackSession();
    if (!player || !Number.isFinite(startTime) || scope.mode_epoch !== player.currentEpoch || scope.turn_id !== player.currentTurnId ||
        scope.turn_id <= player.invalidatedThroughTurnId || scope.mode_epoch < this.retired.mode_epoch ||
        (scope.mode_epoch === this.retired.mode_epoch && scope.turn_id <= this.retired.turn_id)) return;
    if (scope.mode_epoch !== this.scope?.mode_epoch || scope.turn_id !== this.scope.turn_id) {
      this.cues = [];
      this.faceStarts = [];
      if (mode !== this.mode) {
        this.mode = mode;
        this.face.transition(this.restEmotion(), this.cutAt ?? this.now(), recoverySeconds);
      }
      this.scope = scope;
      this.lastStart = -Infinity;
      this.vad.begin(scope, { mode, localVad: this.localVad, localAsr: this.localAsr });
      this.actor?.beginTurn(scope.mode_epoch, scope.turn_id);
      if (this.waiting) {
        this.onset = startTime;
        this.actor?.waitForSpeech();
      }
    }
    if (startTime <= this.lastStart) return;
    this.lastStart = startTime;
    this.cutAt = undefined;
    this.ending = false;
    const emotion = normalizePhraseEmotion(value);
    const start = this.now() + startTime - player.audibleTime;
    this.faceStarts.push({ at: start, emotion });
    const emphasis = emotion === "angry" || emotion === "surprised" || /[！!？?]|重点|注意/.test(text);
    const accent = Math.min(emphasis ? 0.34 : 0.46, Math.max(0.10, Array.from(text).length * 0.055));
    this.cues.push({ epoch: scope.mode_epoch, turnId: scope.turn_id, action: emphasis ? "emphasize" : "explain",
      accentSec: start + accent, emotion });
  }

  sample(actor: MicroActing, attention: Attention) {
    const now = this.now();
    if (attention.mode && attention.mode !== this.mode) {
      if (this.scope) this.cancel();
      this.mode = attention.mode;
      this.face.transition(this.restEmotion(), this.cutAt ?? now, recoverySeconds);
    }
    this.cutAt = undefined;
    if (this.ending && !this.player()?.isPlaying) this.finishPhrase(now);
    // Keep sentence boundaries independent of gesture recovery. A short sentence
    // can become audible while the previous shoulder beat is still withdrawing.
    while (this.faceStarts.length && this.faceStarts[0].at <= now) {
      const { at, emotion } = this.faceStarts.shift()!;
      this.face.transition(emotion, at);
    }
    const face = this.face.sample(now);
    if (this.waiting) {
      if (this.onset === undefined || (this.player()?.audibleTime ?? 0) < this.onset) return { ...actor.sample(now, attention), face };
      this.waiting = false;
      this.onset = undefined;
      actor.listen(now);
    }
    while (this.cues.length && this.cues[0].accentSec < now) this.cues.shift();
    if (this.cues.length && actor.cue(this.cues[0])) this.cues.shift();
    return { ...actor.sample(now, attention), face };
  }

  endPhrase(scope: TurnScope) {
    if (this.scope?.mode_epoch !== scope.mode_epoch || this.scope.turn_id !== scope.turn_id) return;
    this.ending = true;
    if (!this.player()?.isPlaying) this.finishPhrase(this.now());
  }

  private finishPhrase(now: number) {
    if (this.scope) this.vad.end(this.scope);
    this.actor?.listen(now);
    this.face.transition(this.restEmotion(), now);
    this.faceStarts = [];
    this.ending = false;
    this.scope = undefined;
    this.audio = undefined;
    this.cues = [];
  }

  manualInterrupt(epoch: number) {
    if (this.scope?.mode_epoch === epoch && this.player()?.isPlaying) this.vad.manualInterrupt(this.scope);
  }

  stopTurn(scope: TurnScope) {
    const player = this.player();
    if (!player || scope.mode_epoch !== player.currentEpoch || !Number.isSafeInteger(scope.turn_id) ||
        scope.turn_id <= player.invalidatedThroughTurnId || (player.currentTurnId && player.currentTurnId !== scope.turn_id)) return false;
    player.stopTurn(scope.turn_id);
    this.cancel();
    return true;
  }
}
