import React, { act } from "react";
import { createRoot } from "react-dom/client";
import App from "../../../src/App.tsx";

globalThis.IS_REACT_ACT_ENVIRONMENT = true;
export const report = window.fetch.bind(window);
export const host = document.getElementById("root");

export function check(condition, message) {
  if (!condition) throw new Error(message);
}

export function state(changes = {}) {
  const provider = changes.provider_mode ?? "local";
  return {
    type: "mode.state", mode: "private", mode_epoch: 1, turn_id: 0,
    provider_mode: provider, is_controller: true, controller_paired: true, controller_online: true,
    has_suspended: false, suspended_preview: null, last_cut_ms: null,
    private_memory_count: 0, public_memory_count: 0, last_public_request_payload: null,
    context_budget: null, recent_events: [],
    endpoints: {
      provider_mode: provider, tts_provider: provider === "replay" ? "synthetic" : "jingjing",
      chat_host: "127.0.0.1", vision_host: "127.0.0.1", tts_host: "127.0.0.1",
    },
    ...changes,
  };
}

export function providerHealth({ replay = false, warming = false } = {}) {
  const providers = {};
  for (const channel of ["chat", "vision", "tts"]) {
    const status = replay ? (channel === "tts" ? "offline_synthetic" : "offline_replay") : "ready";
    providers[channel] = { channel, host: "127.0.0.1", model: "fixture", latency_ms: 1, status };
  }
  if (warming) Object.assign(providers.tts, { backend_ready: false, warming: true });
  return { overall_ready: true, live_ready: !replay && !warming, is_replay: replay, providers };
}

class Wire extends EventTarget {
  static CONNECTING = 0;
  static OPEN = 1;
  static CLOSED = 3;
  readyState = Wire.CONNECTING;
  sent = [];
  constructor(url) {
    super();
    this.url = String(url);
  }
  emit(event) {
    this.dispatchEvent(event);
    this["on" + event.type]?.call(this, event);
  }
  open() {
    this.readyState = Wire.OPEN;
    this.emit(new Event("open"));
  }
  receive(message) {
    check(this.readyState === Wire.OPEN, "Fixture delivered a frame to a closed socket");
    this.emit(new MessageEvent("message", { data: JSON.stringify(message) }));
  }
  send(data) {
    check(this.readyState === Wire.OPEN, "App tried to send on a closed socket");
    this.sent.push(JSON.parse(data));
  }
  close(code = 1000) {
    if (this.readyState === Wire.CLOSED) return;
    this.readyState = Wire.CLOSED;
    this.emit(new CloseEvent("close", { code, wasClean: code === 1000 }));
  }
}

// Browser layout and React effects are real. Only the App's timeout clock is advanced
// by the test, so a busy host cannot move a subtitle across the 499/800 ms boundaries.
function installClock() {
  const original = { setTimeout: window.setTimeout, clearTimeout: window.clearTimeout };
  const pending = new Map();
  let now = 0, id = 0;
  window.setTimeout = (callback, delay = 0, ...args) => {
    const handle = ++id;
    pending.set(handle, { at: now + Math.max(0, Number(delay) || 0), run: () => callback(...args) });
    return handle;
  };
  window.clearTimeout = handle => pending.delete(handle);
  const timeOrigin = Date.now();
  const realDateNow = Date.now;
  Date.now = () => timeOrigin + now;
  Object.defineProperty(performance, "now", { configurable: true, value: () => now });
  return {
    get now() { return now; },
    async advance(ms) {
      const until = now + ms;
      for (let count = 0; ; count++) {
        const next = [...pending].sort((a, b) => a[1].at - b[1].at)[0];
        if (!next || next[1].at > until) break;
        check(count < 1000, "App scheduled an unbounded timeout loop");
        pending.delete(next[0]);
        now = next[1].at;
        await act(async () => next[1].run());
      }
      now = until;
    },
    restore() {
      Object.assign(window, original);
      Date.now = realDateNow;
      delete performance.now;
    },
  };
}

export async function withApp(run, { initial = state(), health = providerHealth() } = {}) {
  const sockets = [], requests = [], audio = [], errors = [];
  const native = {
    WebSocket: window.WebSocket, AudioContext: window.AudioContext, fetch: window.fetch, confirm: window.confirm,
    SpeechRecognition: window.SpeechRecognition, webkitSpeechRecognition: window.webkitSpeechRecognition,
  };
  sessionStorage.clear();
  localStorage.clear();
  const clock = installClock();
  let snapshot = initial ?? state();
  window.WebSocket = class extends Wire {
    constructor(url) { super(url); this.createdAt = clock.now; sockets.push(this); }
  };
  // Native OfflineAudioContext delivers the source's ended event to the real PcmPlayer.
  // It has no output device. Advertise an unlocked context so playback can be driven explicitly.
  window.AudioContext = class extends OfflineAudioContext {
    constructor() { super(1, 4800, 24000); audio.push(this); }
    get state() { return "running"; }
    // Keep event-order cases on BufferSource. The separate native worklet case loads the actual module.
    get audioWorklet() { return undefined; }
  };
  window.confirm = () => true;
  window.SpeechRecognition = window.webkitSpeechRecognition = undefined;
  window.fetch = async resource => {
    const url = new URL(resource instanceof Request ? resource.url : resource, location.href);
    requests.push(url.pathname);
    if (url.origin === location.origin) {
      if (url.pathname === "/mmd/model.pmx") return new Response(null, { status: 404 });
      if (url.pathname === "/health") return Response.json({ ok: true, mode: snapshot.mode, mode_epoch: snapshot.mode_epoch, ...snapshot.endpoints });
      if (url.pathname === "/api/health/providers") return health ? Response.json(health) : new Response(null, { status: 503 });
      if (url.pathname === "/api/inspect") return Response.json({ ...snapshot, public_memories: [] });
    }
    const message = "Unexpected fixture fetch " + url.pathname;
    errors.push(message);
    throw new Error(message);
  };
  const onError = event => errors.push(String(event.error?.message ?? event.reason ?? event.message));
  window.addEventListener("error", onError);
  window.addEventListener("unhandledrejection", onError);
  const root = createRoot(host);
  const app = {
    requests, advance: clock.advance,
    get now() { return clock.now; },
    get ws() { return sockets.at(-1); },
    async open() { await act(async () => app.ws.open()); },
    async receive(...messages) {
      for (const message of messages) {
        if (message.type === "mode.state") snapshot = message;
        await act(async () => app.ws.receive(message));
      }
    },
    async finishAudio() {
      check(audio.length === 1, "Expected the App to schedule PCM on one audio context");
      await act(async () => { await audio[0].startRendering(); });
    },
  };
  try {
    await act(async () => root.render(<React.StrictMode><App /></React.StrictMode>));
    check(app.ws, "App failed to construct a WebSocket");
    if (initial) {
      await app.open();
      await app.receive(initial);
    }
    const detail = await run(app);
    check(!errors.length, errors.join("\n"));
    return detail;
  } finally {
    try { await act(async () => root.unmount()); }
    finally {
      Object.assign(window, native);
      window.removeEventListener("error", onError);
      window.removeEventListener("unhandledrejection", onError);
      clock.restore();
    }
  }
}
