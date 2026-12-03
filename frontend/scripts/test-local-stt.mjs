import assert from 'node:assert/strict';
import test from 'node:test';
import { act } from 'react';
import { loadFlows, mountApp, renderFlow, speechDevice } from './fixtures/camera-speech-app.mjs';

const { App, useHoldSpeech } = await loadFlows();

function audioDevice() {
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
      microphone.requests++;
      return permission.promise;
    };
  };
  return microphone;
}

async function holdFixture(t, { ready = true, device, host } = {}) {
  const mic = audioDevice(), reply = Promise.withResolvers();
  const sent = [], starts = [], uploads = [];
  const page = await renderFlow(t, () => useHoldSpeech((text, epoch) => sent.push([text, epoch]),
    { localSttReady: ready, getControlToken: () => 'fixture-controller' }), {
    ...device, install() {
      mic.install(host);
      globalThis.fetch = async (url, options) => {
        uploads.push({ url, options });
        return reply.promise; // A buffered response can still complete after abort.
      };
    },
  });
  const press = () => act(() => { page.current().start(7, true, () => starts.push(7)); });
  const release = () => act(() => page.current().release());
  const cancel = () => act(() => page.current().cancel());
  const allow = () => act(async () => { mic.permission.resolve(mic.stream); });
  const frame = () => act(() => mic.contexts.at(-1).frame([new Float32Array(480).fill(0.75),
    new Float32Array(480).fill(-0.25)]));
  return { mic, reply, sent, starts, uploads, page, press, release, cancel, allow, frame };
}

test('private hook captures locally without Web Speech, interrupts on the first audio and posts WAV on release', async t => {
  const f = await holdFixture(t);
  assert.equal(f.page.current().localSupport, 'available');
  await f.press();
  assert.equal(f.mic.requests, 1);
  assert.deepEqual(f.starts, []);
  await f.allow();
  assert.deepEqual(f.starts, []);
  await f.frame();
  await f.frame();
  assert.deepEqual(f.starts, [7]);
  assert.equal(f.page.current().holding, true);
  assert.equal(f.uploads.length, 0);
  await f.release();
  await f.release();
  assert.equal(f.page.current().transcribing, true);
  assert.equal(f.mic.track.stops, 1);
  assert.equal(f.mic.contexts[0].state, 'closed');
  assert.equal(f.uploads.length, 1);
  const { url, options } = f.uploads[0];
  assert.equal(url, '/api/stt/transcribe?mode_epoch=7');
  const headers = new Headers(options.headers);
  assert.equal(headers.get('X-Control-Token'), 'fixture-controller');
  assert.equal(headers.has('Authorization'), false);
  assert.equal(headers.get('Content-Type'), 'audio/wav');
  assert.equal(options.redirect, 'error');
  const wav = Buffer.from(await new Response(options.body).arrayBuffer());
  assert.equal(wav.toString('ascii', 0, 4), 'RIFF');
  assert.equal(wav.readUInt32LE(4), wav.length - 8);
  assert.equal(wav.toString('ascii', 8, 16), 'WAVEfmt ');
  assert.equal(wav.readUInt16LE(20), 1);
  assert.equal(wav.readUInt16LE(22), 1);
  assert.equal(wav.readUInt32LE(24), 16000);
  assert.equal(wav.readUInt16LE(34), 16);
  assert.equal(wav.toString('ascii', 36, 40), 'data');
  assert.equal(wav.readUInt32LE(40), 320 * 2);
  assert.ok(Math.abs(wav.readInt16LE(44) - 8192) <= 1, 'both source channels were mixed');
  await act(async () => { f.reply.resolve(Response.json({ text: '  你好  ', mode_epoch: 7 })); });
  assert.deepEqual(f.sent, [['你好', 7]]);
});

test('denied microphone permission keeps the pending turn and never uploads audio', async t => {
  const f = await holdFixture(t);
  await f.press();
  assert.equal(f.mic.requests, 1);
  await act(async () => { f.mic.permission.reject(new DOMException('sensitive device details', 'NotAllowedError')); });
  assert.match(f.page.current().error, /权限/);
  assert.doesNotMatch(f.page.current().error, /sensitive/);
  assert.equal(f.page.current().holding, false);
  assert.deepEqual([f.starts, f.sent, f.uploads], [[], [], []]);
});

test('release during the permission prompt stops late tracks without interrupting or posting', async t => {
  const f = await holdFixture(t);
  await f.press();
  await f.release();
  await f.allow();
  assert.equal(f.mic.track.stops, 1);
  assert.deepEqual([f.starts, f.sent, f.uploads], [[], [], []]);
});

test('privacy cut aborts the upload and discards even a successful late transcript', async t => {
  const f = await holdFixture(t);
  await f.press();
  await f.allow();
  await f.frame();
  await f.release();
  await f.cancel(); // The synchronous cut entry used by App.
  assert.equal(f.uploads[0].options.signal.aborted, true);
  await act(async () => { f.reply.resolve(Response.json({ text: '绝不能进入公开界面', mode_epoch: 7 })); });
  assert.deepEqual(f.sent, []);
  assert.equal(f.page.current().error, '');
});

test('unavailable gate preserves the checked on-device Chinese browser path', async t => {
  const device = speechDevice();
  const f = await holdFixture(t, { ready: false, device });
  await f.press();
  const [recognizer] = device.starts;
  assert.equal(recognizer.processLocally, true);
  await act(() => { recognizer.emit('start'); recognizer.final('浏览器本机'); });
  await f.release();
  await act(() => recognizer.emit('end'));
  assert.deepEqual(f.sent, [['浏览器本机', 7]]);
  assert.equal(f.mic.requests, 0);
});

test('a non-loopback page cannot record or post private audio even if it advertises STT', async t => {
  const f = await holdFixture(t, { host: 'other.invalid' });
  assert.equal(f.page.current().localSupport, 'unavailable');
  await f.press();
  assert.equal(f.mic.requests, 0);
  assert.deepEqual(f.uploads, []);
});

async function appWithPendingTurn(t) {
  const mic = audioDevice(), reply = Promise.withResolvers();
  const uploads = [], healthCalls = [];
  const controller = 'issued-to-this-tab';
  const app = await mountApp(t, App, { install() {
    mic.install();
    globalThis.fetch = async (url, options) => {
      if (url === '/api/health/providers') {
        healthCalls.push(url);
        const row = { status: 'ready' };
        return Response.json({ providers: { chat: row, vision: row, tts: row },
          capabilities: { local_stt: true }, live_ready: true, is_replay: false });
      }
      if (url === '/api/stt/transcribe?mode_epoch=1') {
        uploads.push(options);
        return reply.promise;
      }
      return new Response(null, { status: 404 }); // Optional avatar asset probe.
    };
  } });
  await act(() => app.receive({ type: 'mode.state', mode: 'private', mode_epoch: 1, turn_id: 0,
    is_controller: true, control_token: controller, recent_events: [] }));
  assert.ok(healthCalls.length);
  assert.equal(window.SpeechRecognition, undefined);
  const button = () => app.props(n => n.type === 'button' && n.props.className === 'hold-speech', 'the mic button');
  assert.equal(button().disabled, false, 'local STT enables the private App button without Web Speech');
  const input = app.props(n => n.type === 'input' && 'value' in n.props, 'the chat input');
  await act(() => input.onChange({ target: { value: '上一条' } }));
  await act(() => app.props(n => n.type === 'form', 'the chat form').onSubmit({ preventDefault() {} }));
  await act(() => app.receive({ type: 'turn.stage', stage: 'synthesizing', mode: 'private', mode_epoch: 1, turn_id: 8 }));
  assert.equal(app.stage().waitingForSpeech, true);
  await act(() => button().onPointerDown({ button: 0, isPrimary: true, pointerId: 12,
    currentTarget: { setPointerCapture() {} } }));
  assert.equal(mic.requests, 1);
  assert.equal(button()['aria-pressed'], false);
  assert.deepEqual(app.messages('turn.interrupt'), []);
  await act(async () => { mic.permission.resolve(mic.stream); });
  assert.deepEqual(app.messages('turn.interrupt'), [], 'permission alone must leave the current reply running');
  const frame = () => mic.contexts.at(-1).frame([new Float32Array(480).fill(0.2)]);
  await act(() => { frame(); frame(); });
  assert.equal(button()['aria-pressed'], true);
  assert.deepEqual(app.messages('turn.interrupt'), [{ type: 'turn.interrupt', mode_epoch: 1, turn_id: 8 }]);
  assert.equal(uploads.length, 0);
  await act(() => button().onPointerUp());
  assert.equal(button()['aria-pressed'], false);
  assert.equal(uploads.length, 1);
  assert.equal(new Headers(uploads[0].headers).get('X-Control-Token'), controller);
  assert.equal(mic.track.stops, 1);
  assert.deepEqual(app.messages('user.message').map(m => m.text), ['上一条']);
  return { app, uploads, reply, button };
}

test('App enables the private mic from health, interrupts once at audio, sends the released transcript over WS', async t => {
  const { app, reply } = await appWithPendingTurn(t);
  await act(async () => { reply.resolve(Response.json({ text: '新听写', mode_epoch: 1 })); });
  assert.deepEqual(app.messages('user.message'), [
    { type: 'user.message', text: '上一条', mode_epoch: 1 }, { type: 'user.message', text: '新听写', mode_epoch: 1 },
  ]);
  assert.equal(app.messages('turn.interrupt').length, 1);
});

test('typed replacement in the same private epoch discards an older transcription', async t => {
  const { app, uploads, reply } = await appWithPendingTurn(t);
  const input = app.props(n => n.type === 'input' && 'value' in n.props, 'the chat input');
  await act(() => input.onChange({ target: { value: '我来打字' } }));
  await act(() => app.props(n => n.type === 'form', 'the chat form').onSubmit({ preventDefault() {} }));
  assert.equal(uploads[0].signal.aborted, true);
  await act(async () => reply.resolve(Response.json({ text: '上一段录音', mode_epoch: 1 })));
  assert.deepEqual(app.messages('user.message').map(m => m.text), ['上一条', '我来打字']);
});

test('App switching to public aborts STT and never emits its delayed private words', async t => {
  const { app, uploads, reply, button } = await appWithPendingTurn(t);
  const cut = app.props(n => n.type === 'button' && n.props.children === '切换到公开模式', 'the privacy cut button');
  await act(() => cut.onClick());
  assert.deepEqual(app.messages('privacy.cut').map(m => m.mode_epoch), [1]);
  assert.equal(uploads[0].signal.aborted, true, 'local privacy takes effect before server acknowledgement');
  assert.ok(new Uint8Array(uploads[0].body).every(byte => byte === 0));
  await act(() => app.receive({ type: 'mode.state', mode: 'public', mode_epoch: 2, turn_id: 8,
    is_controller: true, recent_events: [] }));
  assert.equal(button().disabled, true, 'the private server cannot enable the public microphone');
  await act(async () => { reply.resolve(Response.json({ text: '切换前的私聊暗号', mode_epoch: 1 })); });
  assert.deepEqual(app.messages('user.message').map(m => m.text), ['上一条']);
  assert.equal(app.props(n => n.type === 'input' && 'value' in n.props, 'the public chat input').value, '');
});
