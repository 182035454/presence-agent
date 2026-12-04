export type SpeechWaitPhase = "idle" | "thinking" | "thinking-long" | "preparing";
type PendingRequest = { epoch: number; afterTurn: number; preparing: boolean; cancelledAt?: number };
const STALE_CANCEL_MS = 5000;
type StageMessage = { stage?: string; mode?: string; mode_epoch?: number; turn_id?: number; obs_id?: string };
type WaitScope = { mode: string; epoch: number; controller: boolean; turnFloor: number; lastTurn: number };

// A request can be interrupted before the first server turn ID or PCM packet arrives.
export class FirstSpeechWait {
  private request?: PendingRequest;
  private cancelled: PendingRequest[] = [];
  private timer?: ReturnType<typeof setTimeout>;
  private readonly notify: (phase: SpeechWaitPhase) => void;

  constructor(notify: (phase: SpeechWaitPhase) => void) { this.notify = notify; }

  start(epoch: number, afterTurn: number) {
    this.finish();
    const now = Date.now();
    // Drop expired cancelled entries whose request never produced a server turn_id so they
    // cannot linger indefinitely and kill a much later legitimate turn.
    this.cancelled = this.cancelled.filter(
      r => r.epoch === epoch && (r.cancelledAt === undefined || now - r.cancelledAt < STALE_CANCEL_MS)
    );
    const request = { epoch, afterTurn, preparing: false };
    this.request = request;
    this.notify("thinking");
    this.timer = setTimeout(() => {
      if (this.request === request && !request.preparing) this.notify("thinking-long");
    }, 4500);
  }

  private prepare(request: PendingRequest) {
    if (request.preparing) return;
    clearTimeout(this.timer);
    request.preparing = true;
    this.notify("preparing");
  }

  onStage(msg: StageMessage, scope: WaitScope, stopWaitingTurn: (epoch: number, turn: number) => boolean) {
    const turn = msg.turn_id;
    if (msg.stage !== "synthesizing" || msg.mode !== scope.mode || msg.mode_epoch !== scope.epoch ||
        msg.obs_id !== undefined || (scope.mode === "private" && !scope.controller) ||
        typeof turn !== "number" || !Number.isSafeInteger(turn) || turn <= scope.turnFloor || turn < scope.lastTurn) {
      return false;
    }
    if (stopWaitingTurn(scope.epoch, turn)) return true;
    const request = this.request;
    if (!request || request.epoch !== scope.epoch || turn <= request.afterTurn) return false;
    this.prepare(request);
    return true;
  }

  interrupt(epoch: number) {
    if (!this.request || this.request.epoch !== epoch) return false;
    this.cancelled.push({ ...this.request, cancelledAt: Date.now() });
    this.finish();
    return true;
  }

  takeCancelledTurn(epoch: number, turn: number) {
    const now = Date.now();
    this.cancelled = this.cancelled.filter(
      r => r.cancelledAt === undefined || now - r.cancelledAt < STALE_CANCEL_MS
    );
    const first = this.cancelled[0];
    if (!first || first.epoch !== epoch || !Number.isSafeInteger(turn) || turn <= first.afterTurn) return false;
    this.cancelled.shift();
    // mode.state and segment.begin can describe the same turn.
    for (const next of this.cancelled) next.afterTurn = Math.max(next.afterTurn, turn);
    return true;
  }

  finish() {
    clearTimeout(this.timer);
    if (this.request) this.notify("idle");
    this.request = undefined;
  }

  clear() {
    this.finish();
    this.cancelled = [];
  }
}
