import assert from 'node:assert/strict';
import test from 'node:test';
import { PcmPlayer } from '../src/audio/PcmPlayer.ts';

const waitForPromises = () => new Promise(resolve => setImmediate(resolve));
const pcm = samples => Buffer.from(Int16Array.from(samples).buffer).toString('base64');

function globals(t, values) {
  const previous = Object.entries(values).map(([key, value]) => {
    const saved = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, { configurable: true, writable: true, value });
    return [key, saved];
  });
  t.after(() => {
    for (const [key, value] of previous) {
      if (value) Object.defineProperty(globalThis, key, value);
      else delete globalThis[key];
    }
  });
}

function context(rate) {
  return {
    currentTime: 0, sampleRate: rate, state: 'running', destination: {}, sources: [],
    createAnalyser() { return { frequencyBinCount: 128, connect() {}, disconnect() {} }; },
    createGain() {
      return { connect() {}, disconnect() {}, gain: {
        value: 1, setValueAtTime() {}, cancelScheduledValues() {}, linearRampToValueAtTime() {},
      } };
    },
    createBuffer(_channels, length, sampleRate) {
      return { sampleRate, duration: length / sampleRate, samples: new Float32Array(length),
        copyToChannel(data) { this.samples.set(data); } };
    },
    createBufferSource() {
      const source = new EventTarget();
      return Object.assign(source, {
        connect() {},
        start: at => { source.at = at; this.sources.push(source); },
        stop() {},
        finish() { this.onended?.(); this.dispatchEvent(new Event('ended')); },
      });
    },
    async close() { this.state = 'closed'; },
  };
}

test('a blocked HTML audio destination buffers the reply and retries play on a running context', async t => {
  const ctx = context(48000);
  const starts = [], acks = [], blocked = [];
  let attempts = 0;
  ctx.createMediaStreamDestination = () => ({ stream: {} });
  globals(t, { AudioContext: class { constructor() { return ctx; } }, document: {}, Audio: class {
    paused = true;
    async play() {
      if (++attempts === 1) throw new DOMException('Autoplay denied', 'NotAllowedError');
      this.paused = false;
    }
    pause() { this.paused = true; }
  } });
  const player = new PcmPlayer(ack => acks.push(ack), (...args) => starts.push(args), value => blocked.push(value));
  t.after(() => player.dispose());
  player.beginSegment(1, 1, 1);
  player.enqueuePcmBase64(1, 1, 1, pcm(new Int16Array(3200).fill(9000)), 32000);
  player.markSegmentEnd(1, 1, 1);
  await waitForPromises();
  assert.equal(attempts, 1);
  assert.deepEqual(blocked, [true]);
  assert.deepEqual(ctx.sources, []);
  assert.deepEqual(starts, []);
  assert.deepEqual(acks, []);
  assert.equal(player.isPlaying, false);
  ctx.currentTime = 2;
  player.unlock(true);
  await waitForPromises();
  assert.equal(attempts, 2);
  assert.deepEqual(blocked, [true, false]);
  assert.ok(ctx.sources[0].at - ctx.currentTime >= .04);
  ctx.currentTime = ctx.sources[0].at;
  player.getMouthFrame();
  assert.equal(starts.length, 1);
  ctx.sources.forEach(source => source.finish());
  assert.deepEqual(acks.map(ack => ack.status), ['spoken']);
});

for (const rate of [48000, 44100]) {
  test(`32kHz to ${rate}Hz fallback keeps sine amplitude, phase and the hardware sample grid across fragments`, t => {
    const ctx = context(rate);
    ctx.currentTime = .073731;
    globals(t, { AudioContext: class { constructor() { return ctx; } } });
    const player = new PcmPlayer();
    t.after(() => player.dispose());
    assert.ok(player.beginSegment(1, 1, 1));
    const sourceRate = 32000, length = 32019, frequency = 440, amplitude = .64;
    const sine = n => amplitude * Math.sin(2 * Math.PI * frequency * n);
    const input = Int16Array.from({ length }, (_, i) => Math.round(32768 * sine(i / sourceRate)));
    for (let i = 0, block = 0; i < length; block++) {
      const end = Math.min(length, i + [137, 1, 921, 13, 404][block % 5]);
      assert.ok(player.enqueuePcmBase64(1, 1, 1, pcm(input.subarray(i, end)), sourceRate));
      i = end;
    }
    const initial = ctx.sources[0].at;
    assert.ok(initial - ctx.currentTime >= .04 && initial - ctx.currentTime <= .06);
    let cursor = 0, maxError = 0;
    for (const { at, buffer } of ctx.sources) {
      assert.ok(Math.abs(at * rate - Math.round(at * rate)) < 1e-6);
      assert.ok(Math.abs((at - initial) * rate - cursor) < 1e-6, 'no gap or drift on the hardware sample grid');
      for (const sample of buffer.samples) {
        maxError = Math.max(maxError, Math.abs(sample - sine(cursor / rate)));
        cursor++;
      }
    }
    assert.equal(cursor, Math.floor((length - 1) * rate / sourceRate) + 1);
    assert.ok(maxError < .00065, `independent sine amplitude and phase bound: ${maxError}`);
    player.markSegmentEnd(1, 1, 1);
    const total = ctx.sources.reduce((size, src) => size + src.buffer.samples.length, 0);
    assert.equal(total, Math.ceil(length * rate / sourceRate));
  });
}

test('during a worklet load failure the BufferSource fallback only starts the current turn', async t => {
  const ctx = context(48000);
  const module = Promise.withResolvers(), acks = [];
  ctx.audioWorklet = { addModule: () => module.promise };
  globals(t, { AudioContext: class { constructor() { return ctx; } }, AudioWorkletNode: class {} });
  const player = new PcmPlayer(ack => acks.push(ack));
  t.after(() => player.dispose());
  for (const [epoch, turn, level] of [[1, 1, .5], [2, 2, .125]]) {
    assert.ok(player.beginSegment(epoch, turn, 1));
    assert.ok(player.enqueuePcmBase64(epoch, turn, 1, pcm(new Int16Array(240).fill(level * 32768)), 48000));
    player.markSegmentEnd(epoch, turn, 1);
    if (epoch === 1) player.instantPrivacyCutoff();
  }
  assert.equal(ctx.sources.length, 0);
  module.reject(new Error('worklet unavailable'));
  await waitForPromises();
  assert.equal(ctx.sources.length, 1);
  assert.ok(ctx.sources[0].buffer.samples.every(sample => sample === .125));
  ctx.sources[0].finish();
  assert.deepEqual(acks.map(ack => ack.turn_id), [2]);
});

test('worklet plays its circular buffer at render-frame boundaries, smooths dropout and retires audio on both cuts', async t => {
  const rate = 48000;
  const ctx = context(rate), acks = [], starts = [], nodes = [], modules = [];
  let Processor;
  ctx.audioWorklet = { async addModule(url) { modules.push(url); await import(url.href.replace(/\?.*$/, '')); } };
  globals(t, { AudioContext: class { constructor() { return ctx; } }, sampleRate: rate, currentFrame: 0,
    registerProcessor(name, ctor) { assert.equal(name, 'presence-pcm'); Processor = ctor; },
    AudioWorkletProcessor: class {
      port = { postMessage() {} };
    },
    AudioWorkletNode: class {
      constructor(_context, name) {
        assert.equal(name, 'presence-pcm');
        const processor = this.processor = new Processor();
        const port = this.port = { close() {}, postMessage(message, transfer) {
          processor.port.onmessage({ data: structuredClone(message, { transfer }) });
        } };
        processor.port.postMessage = data => { this.messages.push(data); };
        this.messages = [];
        nodes.push(this);
        this.deliver = () => {
          for (const data of this.messages.splice(0)) port.onmessage?.({ data });
        };
      }
      connect() {}
      disconnect() {}
    },
  });
  function render(n) {
    const output = new Float32Array(n);
    for (let offset = 0; offset < n; offset += 128) {
      const channel = output.subarray(offset, offset + 128);
      const blockStart = globalThis.currentFrame;
      const mixed = new Float32Array(channel.length);
      for (const node of nodes) {
        mixed.fill(0);
        node.processor.process([], [[mixed]]);
        for (let i = 0; i < mixed.length; i++) channel[i] += mixed[i];
      }
      globalThis.currentFrame = blockStart + channel.length;
      ctx.currentTime = globalThis.currentFrame / rate;
      for (const node of nodes) node.deliver();
    }
    return output;
  }
  const player = new PcmPlayer(ack => acks.push(ack), (...args) => starts.push(args));
  t.after(() => player.dispose());
  function push(epoch, turn, segment, count, level, sourceRate = rate) {
    assert.ok(player.beginSegment(epoch, turn, segment));
    assert.ok(player.enqueuePcmBase64(epoch, turn, segment, pcm(new Int16Array(count).fill(level * 32768)), sourceRate));
  }
  push(1, 1, 1, 1100, .5, 32000);
  assert.ok(player.enqueuePcmBase64(1, 1, 1, pcm(new Int16Array(1500).fill(16384)), 32000));
  player.markSegmentEnd(1, 1, 1);
  await waitForPromises();
  assert.equal(modules.length, 1);
  assert.equal(nodes.length, 1);
  assert.equal(ctx.sources.length, 0);
  const first = Math.round(.045 * rate);
  assert.ok(render(first).every(sample => sample === 0));
  assert.deepEqual(starts, []);
  assert.equal(render(1)[0], .5);
  assert.deepEqual(starts, [[1, 1, 1, first / rate]]);
  assert.equal(acks.length, 0);
  assert.ok(render(3898).every(sample => sample === .5));
  assert.equal(acks.length, 0);
  render(1);
  assert.deepEqual(acks.map(ack => ack.segment_id), [1]);
  const dropout = render(150);
  assert.ok(dropout[0] > .48 && dropout[40] < dropout[0] && dropout.at(-1) === 0);
  push(1, 1, 2, 8000, .25);
  player.markSegmentEnd(1, 1, 2);
  assert.ok(render(first).every(sample => sample === 0));
  const ingress = render(130);
  assert.ok(ingress[0] < .01 && ingress[40] > ingress[0] && ingress.at(-1) === .25);
  player.stopActive();
  assert.ok(nodes[0].processor.ring.every(sample => sample === 0), 'retirement clears queued PCM immediately');
  assert.equal(player.isPlaying, false);
  assert.equal(player.getMouthFrame().energy, 0);
  assert.equal(player.enqueuePcmBase64(1, 1, 2, 'AAA='), false);
  const out = render(4561);
  assert.ok(out[0] > .24 && out[2280] > .12 && out[2280] < .13 && out[4560] === 0);
  assert.deepEqual(acks.map(ack => ack.segment_id), [1]);

  push(1, 2, 1, 8000, .5);
  player.markSegmentEnd(1, 2, 1);
  render(first + 130);
  const cut = player.instantPrivacyCutoff();
  assert.equal(cut.turnId, 2);
  assert.equal(cut.lastFullSegmentId, 0);
  assert.equal(player.getMouthFrame().energy, 0);
  const privateFade = render(961);
  assert.ok(privateFade[0] > .49 && privateFade[480] > .24 && privateFade[480] < .26 && privateFade[960] === 0);
  assert.equal(player.beginSegment(1, 2, 2), false);
  push(2, 3, 1, 320, .125);
  player.markSegmentEnd(2, 3, 1);
  render(first + 321);
  assert.deepEqual(starts.map(([, turn, segment]) => [turn, segment]), [[1, 1], [1, 2], [2, 1], [3, 1]]);
  assert.deepEqual(acks.map(({ turn_id, segment_id }) => [turn_id, segment_id]), [[1, 1], [3, 1]]);
});
