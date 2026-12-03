export type SpeechWaitPhase = "idle" | "thinking" | "preparing";
type PendingRequest = { epoch: number; afterTurn: number };

// A request can be interrupted before the first server turn ID or PCM packet arrives.
export class FirstSpeechWait {
  private request?: PendingRequest;
  private cancelled: PendingRequest[] = [];
  private timer?: ReturnType<typeof setTimeout>;
  private readonly notify: (phase: SpeechWaitPhase) => void;

  constructor(notify: (phase: SpeechWaitPhase) => void) { this.notify = notify; }

  start(epoch: number, afterTurn: number) {
    this.finish();
    this.cancelled = this.cancelled.filter(r => r.epoch === epoch);
    const request = { epoch, afterTurn };
    this.request = request;
    this.notify("thinking");
    this.timer = setTimeout(() => {
      if (this.request === request) this.notify("preparing");
    }, 3000);
  }

  interrupt(epoch: number) {
    if (!this.request || this.request.epoch !== epoch) return false;
    this.cancelled.push(this.request);
    this.finish();
    return true;
  }

  takeCancelledTurn(epoch: number, turn: number) {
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
