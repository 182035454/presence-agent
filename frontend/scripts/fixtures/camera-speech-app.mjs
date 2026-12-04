import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { registerHooks } from 'node:module';
import { fileURLToPath } from 'node:url';
import { Children, StrictMode, act, createElement, isValidElement, useEffect, useLayoutEffect } from 'react';
import { createRoot } from 'react-dom/client';
import ts from 'typescript';

const source = new URL('../../src/', import.meta.url);

// These are the two hardware/rendering boundaries imported by the real App.
export const FilesetResolver = { isSimdSupported: async () => false };
export const FaceDetector = {
  createFromOptions: async () => ({
    detectForVideo(video) {
      return { detections: video.boxes.map(boundingBox => ({ boundingBox })) };
    },
    close() {},
  }),
};
export const ObjectDetector = {
  createFromOptions: async () => ({ detectForVideo: bitmap => ({ detections: bitmap.detections }) }),
};
export function VrmStage() { throw new Error('The fixture does not render a 3D stage'); }

export async function withSourceModules(load, override = () => undefined) {
  const hooks = registerHooks({
    resolve(specifier, context, next) {
      if (context.parentURL?.startsWith(source.href)) {
        const replacement = override(specifier);
        if (replacement) return { url: replacement, shortCircuit: true };
        if (specifier === '@mediapipe/tasks-vision' || specifier === './vrm/VrmStage') {
          return { url: import.meta.url, shortCircuit: true };
        }
        if (/\?url(?:&no-inline)?$/.test(specifier)) {
          return { url: 'data:text/javascript,export default "offline-asset"', shortCircuit: true };
        }
        if (specifier.startsWith('.') && !/\.\w+$/.test(specifier)) {
          for (const ext of ['.ts', '.tsx']) {
            if (existsSync(new URL(specifier + ext, context.parentURL))) return next(specifier + ext, context);
          }
        }
      }
      return next(specifier, context);
    },
    load(url, context, next) {
      if (!url.startsWith(source.href) || !/\.tsx?$/.test(url)) return next(url, context);
      const { outputText } = ts.transpileModule(readFileSync(new URL(url), 'utf8'), {
        fileName: fileURLToPath(url),
        compilerOptions: {
          module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX,
        },
      });
      return { format: 'module', source: outputText, shortCircuit: true };
    },
  });
  try {
    return await load(source);
  } finally {
    hooks.deregister();
  }
}

export async function loadFlows() {
  return withSourceModules(async source => {
    const [{ default: App }, { useHoldSpeech }, { useFacePresence }] = await Promise.all([
      import(new URL('App.tsx', source)),
      import(new URL('audio/useHoldSpeech.ts', source)),
      import(new URL('vision/useFacePresence.ts', source)),
    ]);
    return { App, useHoldSpeech, useFacePresence };
  });
}

function elements(node) {
  if (!isValidElement(node)) return [];
  return [node, ...Children.toArray(node.props.children).flatMap(elements)];
}

export function renderedText(children) {
  return Children.toArray(children).map(child =>
    isValidElement(child) ? renderedText(child.props.children) : String(child)).join('');
}

function replaceGlobals(values) {
  const originals = new Map();
  for (const [name, value] of Object.entries(values)) {
    originals.set(name, Object.getOwnPropertyDescriptor(globalThis, name));
    Object.defineProperty(globalThis, name, { configurable: true, writable: true, value });
  }
  return () => {
    for (const [name, original] of originals) {
      if (original) Object.defineProperty(globalThis, name, original);
      else delete globalThis[name];
    }
  };
}

export async function renderFlow(t, useFlow, options = {}) {
  const wallStart = 1_700_000_000_000;
  t.mock.timers.enable({ apis: ['Date', 'setInterval', 'setTimeout'], now: wallStart });
  t.mock.method(performance, 'now', () => Date.now() - wallStart);
  const page = await renderTab(t, useFlow, options);
  t.after(page.dispose);
  // Keep the first root mounted and its socket online. The second root has its
  // own window and session store. Restore the first window before driving it again.
  return { ...page, async withSibling(options, run) {
    const sibling = await renderTab(t, useFlow, options);
    try { return await run(sibling); } finally { await sibling.dispose(); }
  } };
}

async function renderTab(t, useFlow, { Recognizer, AudioContext, install, strictMode = false,
  WebSocket: Socket, sessionStorage, localStorage } = {}) {
  const frames = new Map();
  let nextFrame = 0;
  const requestAnimationFrame = callback => { frames.set(++nextFrame, callback); return nextFrame; };
  const cancelAnimationFrame = id => frames.delete(id);
  const video = { videoWidth: 640, videoHeight: 360, currentTime: 0, readyState: 4,
    boxes: [], play: async () => {} };
  const media = { mediaDevices: { getUserMedia: async () => ({ getTracks: () => [{ stop() {} }] }) } };
  const sent = [];
  let socket;
  class MemorySocket {
    static OPEN = 1;
    readyState = 0;
    constructor() { socket = this; }
    send(raw) { sent.push(JSON.parse(raw)); }
    close() { this.readyState = 3; }
  }
  const browser = Object.assign(new EventTarget(), {
    location: { protocol: 'http:', host: 'fixture.invalid' }, HTMLIFrameElement: class {},
    sessionStorage, localStorage, WebSocket: Socket ?? MemorySocket,
    SpeechRecognition: Recognizer, AudioContext, navigator: media, requestAnimationFrame, cancelAnimationFrame,
    setInterval, clearInterval, setTimeout, clearTimeout,
  });
  const document = Object.assign(new EventTarget(), { nodeType: 9, defaultView: browser });
  browser.document = document;
  const host = Object.assign(new EventTarget(), {
    nodeType: 1, tagName: 'DIV', ownerDocument: document, namespaceURI: 'http://www.w3.org/1999/xhtml',
  });
  const restore = replaceGlobals({
    window: browser, document, navigator: media, localStorage, sessionStorage,
    IS_REACT_ACT_ENVIRONMENT: true, requestAnimationFrame, cancelAnimationFrame,
    WebSocket: browser.WebSocket, fetch: async () => ({ ok: false }),
    ...(AudioContext && { AudioContext }),
    Worker: class { postMessage() {} terminate() {} },
  });
  let current;
  const effects = [];
  // A renderHook-style probe runs real React state, layout/passive effects and
  // cleanup. For App, the returned JSX supplies handlers without mounting WebGL.
  function Probe() {
    const value = useFlow();
    useLayoutEffect(() => { current = value; });
    useEffect(() => {
      effects.push('setup');
      return () => { effects.push('cleanup'); };
    }, []);
    return null;
  }
  let root;
  async function dispose() {
    try { if (root) await act(async () => root.unmount()); }
    finally { restore(); }
  }
  try {
    install?.();
    root = createRoot(host);
    const probe = createElement(Probe);
    await act(async () => root.render(strictMode ? createElement(StrictMode, null, probe) : probe));
  } catch (error) {
    await dispose();
    throw error;
  }
  return {
    current: () => current, video, effects, dispose, pendingFrames: () => frames.size,
    open() { socket.readyState = MemorySocket.OPEN; socket.onopen(); },
    disconnect() { socket.close(); socket.onclose(); },
    receive(message) { socket.onmessage({ data: JSON.stringify(message) }); },
    messages: type => sent.filter(message => message.type === type),
    async frame(boxes, ms = 80) {
      await act(() => {
        t.mock.timers.tick(ms);
        // An animation callback can fire while the decoder repeats its last frame.
        if (boxes !== undefined) {
          video.boxes = boxes;
          video.currentTime += ms / 1000;
        }
        assert.ok(frames.size, 'the camera scheduled an animation frame');
        for (const [id, callback] of [...frames]) {
          frames.delete(id);
          callback(performance.now());
        }
      });
    },
    elapse: ms => act(() => { t.mock.timers.tick(ms); }),
  };
}

function appView(page) {
  const find = (predicate, root = page.current()) => elements(root).find(predicate);
  const props = (predicate, description) => {
    const node = find(predicate);
    assert.ok(node, 'App renders ' + description);
    return node.props;
  };
  props(node => node.type === 'video', 'the camera preview').ref.current = page.video;
  return { ...page, find, props, stage: () => props(node => node.type === VrmStage, 'the avatar stage') };
}

export async function mountApp(t, App, { mode = 'private', initialState = {}, ...options } = {}) {
  const page = await renderFlow(t, App, options);
  const app = appView(page);
  if (initialState !== null) await act(async () => {
    page.open();
    page.receive({ type: 'mode.state', mode, mode_epoch: 1, turn_id: 0, is_controller: true,
      provider_mode: 'replay', recent_events: [], last_cut_ms: null, ...initialState });
  });
  return { ...app, withSibling: (options, run) => page.withSibling(options, sibling => run(appView(sibling))) };
}

// Only the Web Audio output is fake. PcmPlayer still schedules each PCM buffer,
// listens for its ended event, and sends its own playback acknowledgment.
export function playbackDevice() {
  const starts = [], stops = [];
  class AudioContext {
    state = 'running';
    sampleRate = 24_000;
    destination = {};
    get currentTime() { return performance.now() / 1000; }
    createAnalyser() { return { frequencyBinCount: 128, connect() {}, disconnect() {} }; }
    createGain() {
      return { connect() {}, disconnect() {}, gain: {
        value: 1, setValueAtTime(value) { this.value = value; }, cancelScheduledValues() {}, linearRampToValueAtTime() {},
      } };
    }
    createBuffer(_channels, length, rate) { return { duration: length / rate, copyToChannel() {} }; }
    createBufferSource() {
      const source = new EventTarget();
      let timer;
      const scheduleEnd = when => {
        clearTimeout(timer);
        timer = setTimeout(() => {
          source.onended?.();
          source.dispatchEvent(new Event('ended'));
        }, Math.max(0, Math.round((when - this.currentTime) * 1000)));
      };
      return Object.assign(source, {
        connect() {},
        start(when) { starts.push(when); scheduleEnd(when + source.buffer.duration); },
        stop: (when = this.currentTime) => { stops.push(when); scheduleEnd(when); },
      });
    }
    async close() { this.state = 'closed'; }
  }
  return { AudioContext, starts, stops };
}

// Browser callbacks are driven by the test, independently of start/stop/abort.
export function audioDevice() {
  const permission = Promise.withResolvers();
  const track = Object.assign(new EventTarget(), { stops: 0, stop() { this.stops++; } });
  const stream = { getTracks: () => [track], getAudioTracks: () => [track] };
  const microphone = { requests: 0, contexts: [], track, stream, permission };
  class Node {
    connect(next) { return next; }
    disconnect() {}
  }
  class AudioContext {
    state = 'running';
    sampleRate = 48000;
    destination = new Node();
    constructor() { microphone.contexts.push(this); }
    createMediaStreamSource(s) { assert.equal(s, stream); return new Node(); }
    createScriptProcessor() { return this.processor = new Node(); }
    createGain() { return Object.assign(new Node(), { gain: { value: 1 } }); }
    async resume() { this.state = 'running'; }
    async close() { this.state = 'closed'; }
    frame(channels) {
      const buffer = {
        length: channels[0].length, numberOfChannels: channels.length, sampleRate: this.sampleRate,
        getChannelData: i => channels[i],
      };
      this.processor.onaudioprocess?.({ inputBuffer: buffer,
        outputBuffer: { getChannelData: () => new Float32Array(buffer.length) } });
    }
  }
  microphone.install = (host = '127.0.0.1') => {
    window.location = new URL('https://' + host + '/');
    window.AudioContext = AudioContext;
    navigator.mediaDevices.getUserMedia = async constraints => {
      assert.ok(constraints.audio);
      microphone.constraints = constraints;
      microphone.requests++;
      return permission.promise;
    };
  };
  return microphone;
}


export function speechDevice({ available = () => 'available', startError } = {}) {
  const starts = [];
  const queries = [];
  class Recognizer extends EventTarget {
    processLocally = false;
    stopRequested = false;
    abortRequested = false;
    onstart = null;
    onresult = null;
    onerror = null;
    onend = null;
    start() {
      starts.push(this);
      if (startError) throw startError;
    }
    stop() { this.stopRequested = true; }
    abort() { this.abortRequested = true; }
    emit(type, data = {}) {
      const event = Object.assign(new Event(type), data);
      this.dispatchEvent(event);
      this['on' + type]?.(event);
    }
    final(text) {
      this.emit('result', { results: [{ 0: { transcript: text }, isFinal: true }] });
    }
  }
  if (available !== null) {
    Recognizer.available = async query => { queries.push(query); return available(query); };
  }
  return { Recognizer, starts, queries };
}
