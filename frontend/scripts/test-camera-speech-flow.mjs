import test from 'node:test';
import assert from 'node:assert/strict';
import { act } from 'react';
import { CAMERA_STALE_MS, isFreshSingleFace } from '../src/vision/cameraFreshness.ts';
import { loadFlows, mountApp, renderFlow, speechDevice } from './fixtures/camera-speech-app.mjs';

const { App, useFacePresence, useHoldSpeech } = await loadFlows();
const owner = { originX: 120, originY: 100, width: 80, height: 80 };
const visitor = { originX: 416, originY: 76, width: 128, height: 128 };

async function openCamera(app) {
  const camera = app.props(node => node.type === 'button' && node.props.children === '打开摄像头', 'the camera button');
  await act(async () => camera.onClick());
  assert.ok(app.video.srcObject, 'the camera hook attached the media stream');
}

async function enrollOwner(app) {
  await openCamera(app);
  for (let i = 0; i < 6; i++) await app.frame([owner]);
  assert.deepEqual(app.messages('privacy.cut'), [], 'fresh owner-only video stays private');
  assert.equal(app.stage().gazeRef.current.x, 0.5, 'the mirrored camera is tracking the owner');
}

test('manual shutter uses a fresh checked frame even without an object detection', async t => {
  const app = await mountApp(t, App);
  await enrollOwner(app);
  const canvases = [];
  document.createElement = name => {
    assert.equal(name, 'canvas');
    const canvas = {
      boxes: [], width: 0, height: 0,
      getContext: () => ({ drawImage: source => { canvas.boxes = [...source.boxes]; } }),
      toDataURL: () => 'data:image/jpeg;base64,UEhPVE8=',
    };
    canvases.push(canvas);
    return canvas;
  };
  const shutter = () => app.props(node => node.type === 'button' && node.props.children === '给她看一眼', 'manual shutter');
  assert.equal(shutter().disabled, false);
  await act(() => shutter().onClick());
  await app.frame([owner]);
  const [begin] = app.messages('obs.begin');
  assert.ok(begin?.manual && begin.mode_epoch === 1);
  assert.equal(app.messages('obs.frame')[0]?.crop_b64, 'UEhPVE8=');
  assert.ok(canvases.at(-1).width <= 384);
  await act(() => app.receive({ type: 'obs.candidate', mode_epoch: 1, obs_id: begin.obs_id }));
  assert.equal(app.messages('obs.accept').length, 1);
  await act(() => shutter().onClick());
  await app.frame([owner, visitor]);
  assert.equal(app.messages('obs.begin').length, 1, 'a bystander arrived at shutter time');
  assert.equal(app.messages('privacy.cut').length, 1);
});

test('the camera cuts once and looks at the larger visitor, in either detection order', async t => {
  const app = await mountApp(t, App);
  await enrollOwner(app);
  for (const boxes of [[visitor, owner], [owner, visitor]]) {
    await app.frame(boxes);
    assert.deepEqual(app.messages('privacy.cut').map(cut => cut.mode_epoch), [1]);
    assert.equal(app.stage().gazeRef.current.glanceMode, 'bystander');
    assert.equal(app.stage().gazeRef.current.x, -0.5, 'the visitor is on the other side of the preview');
  }
});

const resumeButton = app => app.props(node => node.type === 'button'
  && node.props.className === 'primary-btn' && node.props.onClick && 'disabled' in node.props,
  'the resume-private button');

test('a single stranger replacing the owner sends a cut and cannot unlock private resume', async t => {
  const app = await mountApp(t, App);
  await enrollOwner(app);
  await app.frame([visitor]); // No preceding two-face frame could have triggered a cut.
  assert.deepEqual(app.messages('privacy.cut').map(cut => cut.mode_epoch), [1]);
  for (let i = 0; i < 24; i++) await app.frame([visitor]); // Outlast the old track.
  assert.equal(resumeButton(app).disabled, true);
  await act(() => resumeButton(app).onClick());
  assert.deepEqual(app.messages('resume.private'), []);
  assert.equal(app.messages('privacy.cut').length, 1);
});

test('a fresh frame with nobody in it cuts private mode when the locked owner disappears', async t => {
  const app = await mountApp(t, App);
  await enrollOwner(app);
  await app.frame([]);
  assert.deepEqual(app.messages('privacy.cut').map(cut => cut.mode_epoch), [1]);
  assert.equal(resumeButton(app).disabled, true);
});

test('when the visitor leaves, fresh frames of the same owner allow manual resume', async t => {
  const app = await mountApp(t, App);
  await enrollOwner(app);
  await app.frame([visitor, owner]);
  assert.equal(resumeButton(app).disabled, true);
  for (let i = 0; i < 6; i++) await app.frame([owner]);
  assert.equal(resumeButton(app).disabled, false);
  assert.deepEqual(app.messages('resume.private'), []);
  await act(() => resumeButton(app).onClick());
  assert.deepEqual(app.messages('resume.private'), [{ type: 'resume.private', mode_epoch: 2 }]);
});

for (const frozen of ['repeated video timestamp', 'no animation callbacks']) {
  test('frozen camera sends exactly one cut and blocks resume: ' + frozen, async t => {
    const app = await mountApp(t, App);
    await enrollOwner(app);
    const advance = ms => frozen === 'repeated video timestamp' ? app.frame(undefined, ms) : app.elapse(ms);
    await advance(CAMERA_STALE_MS - 1);
    assert.deepEqual(app.messages('privacy.cut'), [], 'still within the freshness window');
    await advance(501); // Include the watchdog poll when RAF has stopped.
    assert.deepEqual(app.messages('privacy.cut').map(cut => cut.mode_epoch), [1]);
    assert.equal(resumeButton(app).disabled, true);
    await advance(CAMERA_STALE_MS);
    assert.equal(app.messages('privacy.cut').length, 1);
  });
}

test('the watchdog cuts private mode even if the opened camera never delivers its first frame', async t => {
  const app = await mountApp(t, App);
  await openCamera(app);
  await app.elapse(CAMERA_STALE_MS - 1);
  assert.deepEqual(app.messages('privacy.cut'), []);
  await app.elapse(502);
  assert.deepEqual(app.messages('privacy.cut').map(cut => cut.mode_epoch), [1]);
  assert.equal(resumeButton(app).disabled, true);
});

test('useFacePresence preserves primary coordinates and excludes lost or unlocked faces from fresh solo evidence', async t => {
  const cuts = [];
  const options = {
    modeRef: { current: 'private' }, epochRef: { current: 1 }, mirrored: true,
    onBystanderEnter: x => cuts.push(x), onObjectBegin() {}, onObjectEnd() {},
  };
  const camera = await renderFlow(t, () => useFacePresence(options));
  camera.current().videoRef.current = camera.video;
  await act(async () => camera.current().startCamera());
  for (let i = 0; i < 6; i++) await camera.frame([owner]);
  const solo = camera.current().state;
  assert.equal(solo.primaryLocked, true);
  assert.equal(solo.primaryLost, false);
  assert.equal(isFreshSingleFace(solo), true);
  assert.equal(isFreshSingleFace({ ...solo, primaryLost: true }), false);
  assert.equal(isFreshSingleFace({ ...solo, primaryLocked: false }), false);
  await camera.frame([visitor, owner]);
  assert.equal(camera.current().state.primaryX, 0.5);
  assert.equal(camera.current().state.bystanderX, -0.5);
  await camera.frame([visitor]);
  const lost = camera.current().state;
  assert.equal(lost.faceCount, 1);
  assert.equal(lost.primaryLost, true);
  assert.equal(lost.consecutiveSingleFace, 0);
  assert.equal(isFreshSingleFace(lost), false);
  assert.deepEqual(cuts, [-0.5], 'only one cut while the same private epoch is pending');
});

const seed = '第一条消息';
const turnId = 7;
const holdButton = app => app.props(node => node.type === 'button'
  && node.props.className === 'hold-speech', 'the hold-to-talk button');
const texts = app => app.messages('user.message').map(message => message.text);

async function pendingTurn(app, { mode = 'private', epoch = 1, turn = turnId, text = seed } = {}) {
  const input = app.props(node => node.type === 'input' && 'value' in node.props, 'the text field');
  await act(() => input.onChange({ target: { value: text } }));
  await act(() => app.props(node => node.type === 'form', 'the chat form').onSubmit({ preventDefault() {} }));
  assert.deepEqual(app.messages('user.message').at(-1), { type: 'user.message', text, mode_epoch: epoch });
  await act(() => app.receive({ type: 'turn.stage', stage: 'synthesizing', mode, mode_epoch: epoch, turn_id: turn }));
  assert.equal(app.stage().waitingForSpeech, true, 'there is a real, interruptible pending turn');
}

async function press(app) {
  const button = holdButton(app);
  if (!button.disabled) {
    await act(() => button.onPointerDown({
      button: 0, isPrimary: true, pointerId: 1, currentTarget: { setPointerCapture() {} },
    }));
  }
}

function assertStillWaiting(app) {
  assert.deepEqual(app.messages('turn.interrupt'), [], 'the original turn was never interrupted');
  assert.equal(app.stage().waitingForSpeech, true);
  assert.deepEqual(texts(app), [seed], 'no transcript from a failed or cancelled attempt was sent');
}

function assertLocalChineseQuery(device) {
  assert.ok(device.queries.some(q => q?.processLocally === true && q.langs?.length === 1
    && q.langs[0].toLowerCase() === 'zh-cn'), 'queried the on-device zh-CN language pack');
}

test('useHoldSpeech waits for local Chinese availability, then calls onStarted once on the browser start event', async t => {
  const check = Promise.withResolvers();
  const device = speechDevice({ available: () => check.promise });
  const sent = [], started = [];
  const hook = await renderFlow(t, () => useHoldSpeech((text, epoch) => sent.push([text, epoch])), device);
  const start = () => hook.current().start(12, true, () => started.push(12));
  assert.equal(hook.current().supported, true);
  assert.equal(hook.current().localSupport, 'checking');
  await act(start);
  assert.equal(device.starts.length, 0);
  assertLocalChineseQuery(device);
  await act(async () => { check.resolve('available'); });
  assert.equal(hook.current().localSupport, 'available');
  assert.equal(device.starts.length, 0, 'completing a probe does not replay an old press');
  await act(start);
  assert.equal(device.starts.length, 1);
  const [engine] = device.starts;
  assert.equal(engine.lang, 'zh-CN');
  assert.equal(engine.processLocally, true);
  assert.equal(hook.current().holding, false);
  assert.deepEqual(started, []);
  await act(() => { engine.emit('start'); engine.emit('start'); });
  assert.equal(hook.current().holding, true);
  assert.deepEqual(started, [12]);
  await act(() => engine.final('只发一次'));
  assert.deepEqual(sent, []);
  await act(() => hook.current().release());
  await act(() => engine.emit('end'));
  assert.deepEqual(sent, [['只发一次', 12]]);
  assert.equal(hook.current().holding, false);
});

for (const [reason, available] of [
  ['unavailable', () => 'unavailable'], ['downloadable', () => 'downloadable'],
  ['downloading', () => 'downloading'], ['missing available()', null],
  ['rejected probe', () => Promise.reject(new Error('local model unavailable'))],
]) {
  test('private hold cannot disturb a pending turn when Chinese recognition is ' + reason, async t => {
    const device = speechDevice({ available });
    const app = await mountApp(t, App, device);
    await pendingTurn(app);
    await press(app);
    assertStillWaiting(app);
    assert.equal(device.starts.length, 0, 'the recognizer did not start in any mode');
    if (available) assertLocalChineseQuery(device);
  });
}

test('a released press cannot be replayed when a delayed Chinese capability check succeeds', async t => {
  const check = Promise.withResolvers();
  const device = speechDevice({ available: () => check.promise });
  const app = await mountApp(t, App, device);
  await pendingTurn(app);
  await press(app);
  await act(() => holdButton(app).onPointerUp());
  assertStillWaiting(app);
  assert.equal(device.starts.length, 0);
  await act(async () => { check.resolve('available'); });
  assertStillWaiting(app);
  assert.equal(device.starts.length, 0);
  await press(app);
  assert.equal(device.starts.length, 1, 'a new press can start after the successful check');
  assertStillWaiting(app);
});

test('a successful private hold interrupts its pending turn at onstart and submits final Chinese text on release', async t => {
  const device = speechDevice();
  const app = await mountApp(t, App, device);
  await pendingTurn(app);
  await press(app);
  assert.equal(device.starts.length, 1);
  const [engine] = device.starts;
  assert.equal(engine.lang, 'zh-CN');
  assert.equal(engine.processLocally, true);
  await app.elapse(300);
  assertStillWaiting(app);
  await act(() => engine.emit('start'));
  assert.deepEqual(app.messages('turn.interrupt'), [{ type: 'turn.interrupt', mode_epoch: 1, turn_id: turnId }]);
  assert.equal(holdButton(app)['aria-pressed'], true);
  await act(() => engine.final('收到'));
  assert.deepEqual(texts(app), [seed]);
  await act(() => holdButton(app).onPointerUp());
  assert.equal(engine.stopRequested, true, 'release requests the final result from the device');
  await act(() => engine.emit('end'));
  assert.deepEqual(app.messages('user.message').at(-1), { type: 'user.message', text: '收到', mode_epoch: 1 });
  assert.deepEqual(texts(app), [seed, '收到']);
  assert.equal(app.messages('turn.interrupt').length, 1);
});

test('missing available() reports unsupported local Chinese while ordinary public recognition remains usable', async t => {
  const device = speechDevice({ available: null });
  const hook = await renderFlow(t, () => useHoldSpeech(assert.fail), device);
  assert.equal(hook.current().supported, true);
  assert.equal(hook.current().localSupport, 'unavailable');
  await act(() => hook.current().start(4, true, assert.fail));
  assert.equal(device.starts.length, 0);
  const started = [];
  await act(() => hook.current().start(4, false, () => started.push(4)));
  assert.equal(device.starts.length, 1);
  assert.equal(device.starts[0].processLocally, false);
  assert.deepEqual(started, []);
  await act(() => device.starts[0].emit('start'));
  assert.deepEqual(started, [4]);
  await act(() => hook.current().cancel());
});

for (const reason of ['release', 'window blur', 'permission error', 'start() throws']) {
  test('late onstart and final results cannot interrupt or send after ' + reason, async t => {
    const device = speechDevice({ startError: reason === 'start() throws' ? new Error('microphone busy') : undefined });
    const app = await mountApp(t, App, device);
    await pendingTurn(app);
    await press(app);
    const [engine] = device.starts;
    assert.ok(engine, 'the recognizer attempted to start');
    await act(() => {
      if (reason === 'release') holdButton(app).onPointerUp();
      if (reason === 'window blur') window.dispatchEvent(new Event('blur'));
      if (reason === 'permission error') engine.emit('error', { error: 'not-allowed' });
    });
    await act(() => { engine.emit('start'); engine.final('迟到的私聊'); engine.emit('end'); });
    await act(() => holdButton(app).onPointerUp());
    assert.equal(holdButton(app)['aria-pressed'], false);
    assertStillWaiting(app);
  });
}

test('a cancelled recognizer cannot interrupt a new hold waiting for its own onstart', async t => {
  const device = speechDevice();
  const app = await mountApp(t, App, device);
  await pendingTurn(app);
  await press(app);
  const [old] = device.starts;
  await act(() => holdButton(app).onPointerCancel());
  assert.equal(old.abortRequested, true);
  await press(app);
  assert.equal(device.starts.length, 2);
  const next = device.starts[1];
  await act(() => { old.emit('start'); old.final('旧听写'); old.emit('end'); });
  assertStillWaiting(app);
  assert.equal(holdButton(app)['aria-pressed'], false);
  await act(() => { next.emit('start'); next.final('新听写'); });
  assert.deepEqual(app.messages('turn.interrupt'), [{ type: 'turn.interrupt', mode_epoch: 1, turn_id: turnId }]);
  await act(() => holdButton(app).onPointerUp());
  await act(() => next.emit('end'));
  assert.deepEqual(texts(app), [seed, '新听写']);
});

test('a camera cut cancels a pending private hold before its late callbacks reach a public turn', async t => {
  const device = speechDevice();
  const app = await mountApp(t, App, device);
  await enrollOwner(app);
  await pendingTurn(app);
  await press(app);
  const [privateEngine] = device.starts;
  assert.ok(privateEngine);
  await app.frame([visitor, owner]);
  assert.deepEqual(app.messages('privacy.cut').map(cut => cut.mode_epoch), [1]);
  assert.equal(privateEngine.abortRequested, true, 'the cut aborts private recognition at the device');
  await pendingTurn(app, { mode: 'public', epoch: 2, turn: 8, text: '公开问题' });
  await act(() => { privateEngine.emit('start'); privateEngine.final('私密内容'); privateEngine.emit('end'); });
  await act(() => holdButton(app).onPointerUp());
  assert.deepEqual(app.messages('turn.interrupt'), []);
  assert.deepEqual(texts(app), [seed, '公开问题']);
  assert.equal(app.stage().waitingForSpeech, true);
});
