import type { PcmPlayer } from "./PcmPlayer.ts";
import { VadInterruptController, type InterruptEvent, type TurnScope } from "./vadInterruptController.ts";
import { MicroActing, type ActingCue, type Attention } from "../vrm/microActing.ts";

export class TurnPerformance {
  waiting = false;
  private onset?: number;
  private actor?: MicroActing;
  private scope?: TurnScope;
  private cues: ActingCue[] = [];
  private time = 0;
  private wall = performance.now() / 1000;
  private audio?: number;
  private readonly player: () => PcmPlayer | null;
  private readonly vad: VadInterruptController;

  constructor(player: () => PcmPlayer | null, onInterrupt: (event: InterruptEvent) => void) {
    this.player = player;
    this.vad = new VadInterruptController(event => {
      if (this.stopTurn(event)) onInterrupt(event);
    });
  }

  bind(actor?: MicroActing) {
    this.actor?.interrupt();
    this.cues = [];
    this.actor = actor;
    if (this.scope) actor?.beginTurn(this.scope.mode_epoch, this.scope.turn_id);
    if (this.waiting) actor?.waitForSpeech();
  }

  waitForSpeech() {
    this.cancel();
    this.waiting = true;
    this.actor?.waitForSpeech();
  }

  listen() {
    this.waiting = false;
    this.onset = undefined;
    this.cues = [];
    this.actor?.listen();
  }

  cancel(epoch?: number) {
    if (this.scope) this.vad.end(this.scope);
    this.actor?.cancel(epoch);
    this.scope = undefined;
    this.audio = undefined;
    this.onset = undefined;
    this.cues = [];
    this.waiting = false;
  }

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

  phrase(scope: TurnScope, mode: "private" | "public", text: string, startTime: number) {
    const player = this.player();
    if (!player || scope.mode_epoch !== player.currentEpoch || scope.turn_id !== player.currentTurnId) return;
    if (scope.mode_epoch !== this.scope?.mode_epoch || scope.turn_id !== this.scope.turn_id) {
      this.cues = [];
      this.scope = scope;
      this.vad.begin(scope, { mode, localVad: false, localAsr: false });
      this.actor?.beginTurn(scope.mode_epoch, scope.turn_id);
      if (this.waiting) {
        this.onset = startTime;
        this.actor?.waitForSpeech();
      }
    }
    const emphasis = /[！!？?]|重点|注意/.test(text);
    const accent = Math.min(emphasis ? 0.34 : 0.46, Math.max(0.10, Array.from(text).length * 0.055));
    this.cues.push({ epoch: scope.mode_epoch, turnId: scope.turn_id, action: emphasis ? "emphasize" : "explain",
      accentSec: this.now() + startTime - player.audibleTime + accent });
  }

  sample(actor: MicroActing, attention: Attention) {
    const now = this.now();
    if (this.waiting) {
      if (this.onset === undefined || (this.player()?.audibleTime ?? 0) < this.onset) return actor.sample(now, attention);
      this.waiting = false;
      this.onset = undefined;
      actor.listen();
    }
    while (this.cues.length && this.cues[0].accentSec < now) this.cues.shift();
    if (this.cues.length && actor.cue(this.cues[0])) this.cues.shift();
    return actor.sample(now, attention);
  }

  endPhrase(scope: TurnScope) {
    if (this.scope?.mode_epoch !== scope.mode_epoch || this.scope.turn_id !== scope.turn_id || this.player()?.isPlaying) return;
    this.vad.end(scope);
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
