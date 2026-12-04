export type SpeechWaitPhase = "idle" | "thinking" | "thinking-long" | "preparing";
type PendingRequest = { epoch: number; afterTurn: number; preparing: boolean; requestId?: string; turn?: number };
type CancelledRequest = PendingRequest & { cancelledAt: number };
const STALE_CANCEL_MS = 5000;
type StageMessage = { stage?: string; mode?: string; mode_epoch?: number; turn_id?: number; obs_id?: string; client_req_id?: string };
type WaitScope = { mode: string; epoch: number; controller: boolean; turnFloor: number; lastTurn: number };

// A request can be interrupted before the first server turn ID or PCM packet arrives.
export class FirstSpeechWait {
  private request?: PendingRequest;
  private cancelled: CancelledRequest[] = [];
  private timer?: ReturnType<typeof setTimeout>;
  private readonly notify: (phase: SpeechWaitPhase) => void;

  constructor(notify: (phase: SpeechWaitPhase) => void) { this.notify = notify; }

  start(epoch: number, afterTurn: number, requestId?: string) {
    this.finish();
    this.cancelled = this.cancelled.filter(r => r.epoch === epoch && this.keepCancellation(r));
    const request = { epoch, afterTurn, preparing: false, requestId };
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

  trackTurn(epoch: number, turn: number, requestId?: string) {
    const request = this.request;
    if (!request || request.epoch !== epoch || !Number.isSafeInteger(turn) || turn <= request.afterTurn ||
        (requestId !== undefined && request.requestId !== requestId) ||
        (request.turn !== undefined && request.turn !== turn)) return false;
    request.turn = turn;
    return true;
  }

  boundTurn(epoch: number) {
    const request = this.request;
    if (request?.epoch === epoch && request.turn !== undefined) return { turn: request.turn, requestId: request.requestId };
  }

  onStage(msg: StageMessage, scope: WaitScope, stopWaitingTurn: (epoch: number, turn: number, requestId?: string) => boolean) {
    const turn = msg.turn_id;
    if (msg.stage !== "synthesizing" || msg.mode !== scope.mode || msg.mode_epoch !== scope.epoch ||
        msg.obs_id !== undefined || (scope.mode === "private" && !scope.controller) ||
        typeof turn !== "number" || !Number.isSafeInteger(turn) || turn <= scope.turnFloor || turn < scope.lastTurn) {
      return false;
    }
    if (stopWaitingTurn(scope.epoch, turn, msg.client_req_id)) return true;
    if (!this.trackTurn(scope.epoch, turn, msg.client_req_id)) return false;
    this.prepare(this.request!);
    return true;
  }

  interrupt(epoch: number) {
    if (!this.request || this.request.epoch !== epoch) return false;
    this.cancelled.push({ ...this.request, cancelledAt: Date.now() });
    if (this.cancelled.length > 128) this.cancelled.shift();
    this.finish();
    return true;
  }

  private keepCancellation(request: CancelledRequest) {
    return request.requestId !== undefined || Date.now() - request.cancelledAt < STALE_CANCEL_MS;
  }

  takeCancelledTurn(epoch: number, turn: number, requestId?: string) {
    if (!Number.isSafeInteger(turn)) return false;
    this.cancelled = this.cancelled.filter(r => this.keepCancellation(r));
    const index = this.cancelled.findIndex(r => r.epoch === epoch && turn > r.afterTurn &&
      (r.turn === undefined || r.turn === turn) &&
      (requestId !== undefined ? r.requestId === requestId : Date.now() - r.cancelledAt < STALE_CANCEL_MS));
    if (index < 0) return false;
    this.cancelled.splice(index, 1);
    // Only legacy replies need a FIFO floor to deduplicate multiple events for one turn.
    if (requestId === undefined) {
      for (const next of this.cancelled) {
        if (next.turn === undefined) next.afterTurn = Math.max(next.afterTurn, turn);
      }
    }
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
