import test from 'node:test';
import assert from 'node:assert/strict';
import { act } from 'react';
import { CAMERA_STALE_MS, isFreshSingleFace } from '../src/vision/cameraFreshness.ts';
import { FaceDetector, loadFlows, mountApp, playbackDevice, renderedText, renderFlow, speechDevice } from './fixtures/camera-speech-app.mjs';

const { App, useFacePresence, useHoldSpeech } = await loadFlows();
const owner = { originX: 120, originY: 100, width: 80, height: 80 };
const visitor = { originX: 416, originY: 76, width: 128, height: 128 };

async function openDrawer(app) {
  const toggle = app.props(node => node.type === 'button' && node.props['aria-controls'] === 'debug-drawer', 'the debug drawer toggle');
  await act(async () => toggle.onClick());
}

for (const durationMs of [5000, 1000]) {
  const name = durationMs > 3200
    ? 'mug demo keeps the replay playing past 3200 ms and ends the manual observation once'
    : 'mug demo ends a short replay naturally before the old 3200 ms deadline';
  test(name, async t => {
    const output = playbackDevice();
    const app = await mountApp(t, App, output);
    await openDrawer(app);
    const mug = app.props(node => node.type === 'button' && node.props.children === '演示：举杯凑近看', 'the mug demo');
    assert.equal(mug.disabled, false);
    await act(() => mug.onClick());
    const [begin] = app.messages('obs.begin');
    assert.ok(begin?.manual && begin.obs_id, 'the replay button opened a manual observation');
    const obs = { obs_id: begin.obs_id, mode_epoch: begin.mode_epoch };
    assert.deepEqual(app.messages('obs.frame').map(frame => frame.obs_id), [obs.obs_id]);
    await act(() => app.receive({ type: 'obs.candidate', ...obs }));
    assert.deepEqual(app.messages('obs.accept'), [{ type: 'obs.accept', ...obs }]);

    const turn = { ...obs, mode: 'private', turn_id: 1 };
    const segment = { ...turn, segment_id: 1 };
    const text = '我看到杯子上的猫了。';
    const rate = 24_000;
    const pcm = Int16Array.from({ length: rate * durationMs / 1000 }, (_, i) => i % 100 < 50 ? 2048 : -2048);
    await act(() => {
      app.receive({ type: 'segment.begin', ...segment, text });
      app.receive({ type: 'audio.chunk', ...segment, sample_rate: rate, pcm_b64: Buffer.from(pcm.buffer).toString('base64') });
      app.receive({ type: 'segment.end', ...segment });
      app.receive({ type: 'turn.done', ...turn }); // The server has finished sending. PCM is still playing locally.
    });
    assert.equal(output.starts.length, 1, 'the real player scheduled the replay audio');
    await app.elapse(44);
    assert.equal(app.stage().subtitle, '', 'PCM alone has not started during the prebuffer');
    await app.elapse(2);
    assert.equal(app.stage().subtitle, text, 'the playback-start callback reached the App');
    const duringPlayback = () => ({
      observationsEnded: app.messages('obs.end').length, playerStops: output.stops.length,
      turnInterrupts: app.messages('turn.interrupt').length, acks: app.messages('playback.ack').length,
    });
    const uninterrupted = { observationsEnded: 0, playerStops: 0, turnInterrupts: 0, acks: 0 };
    if (durationMs > 3200) {
      await app.elapse(3199 - performance.now());
      assert.deepEqual(duringPlayback(), uninterrupted);
      await app.elapse(1);
      assert.deepEqual(duringPlayback(), uninterrupted, '3200 ms is in the middle of the replay');
    }
    const endsAtMs = Math.round(output.starts[0] * 1000) + durationMs;
    await app.elapse(endsAtMs - performance.now() - 1);
    assert.deepEqual(duringPlayback(), uninterrupted, 'the last PCM sample has not played yet');
    await app.elapse(1);
    const end = [{ type: 'obs.end', ...obs }];
    assert.deepEqual(app.messages('playback.ack'), [{
      type: 'playback.ack', mode_epoch: obs.mode_epoch, turn_id: turn.turn_id, segment_id: segment.segment_id, status: 'spoken',
    }]);
    assert.deepEqual(app.messages('obs.end'), end, 'finishing playback releases this manual observation');
    await app.elapse(45_000);
    assert.deepEqual(app.messages('obs.end'), end, 'later timers cannot end it a second time');
    assert.deepEqual(app.messages('turn.interrupt'), []);
    assert.deepEqual(output.stops, []);
  });
}

async function openCamera(app) {
  const camera = app.props(node => node.type === 'button' && node.props.children === '打开摄像头', 'the camera button');
  await act(async () => camera.onClick());
  assert.ok(app.video.srcObject, 'the camera hook attached the media stream');
}

for (const online of [true, undefined]) {
  test('a private spectator gets guidance before trying a disabled control, controller_online=' + online, async t => {
    const app = await mountApp(t, App, { initialState: { is_controller: false, controller_online: online } });
    const submit = app.props(node => node.type === 'button' && node.props.type === 'submit', 'Send');
    assert.equal(submit.disabled, true);
    // The drawer stays closed and the server has not sent a control.denied message.
    const copy = renderedText(app.current());
    assert.match(copy, /(?:标签页|窗口|页面).{0,22}(?:主控|控制)|(?:主控|控制).{0,22}(?:标签页|窗口|页面)/u,
      'the visible page explains why this tab cannot send privately');
    assert.match(copy, /切回|回到|返回|切换到(?:原|主控|另|该|那)|关闭.{0,22}(?:接管|标签页|窗口|页面)|离线.{0,14}接管/u,
      'the spectator can see how to return to the controller or take over');
    assert.deepEqual(app.messages('control.reclaim'), []);
  });
}

test('a camera startup error can be dismissed without reopening the camera, then retried', async t => {
  let requests = 0;
  const app = await mountApp(t, App, { install() {
    const getStream = navigator.mediaDevices.getUserMedia;
    navigator.mediaDevices.getUserMedia = async constraints => {
      if (++requests === 1) throw new DOMException('摄像头权限被拒绝', 'NotAllowedError');
      return getStream(constraints);
    };
  } });
  const open = app.props(node => node.type === 'button' && node.props.children === '打开摄像头', 'the camera button');
  await act(async () => open.onClick());
  const preview = () => app.find(node => node.props.className?.split?.(' ').includes('cam-pip'));
  const error = () => app.find(node => node.props.className === 'cam-error', preview());
  assert.match(renderedText(error()), /权限|无法启动|拒绝/u, 'the failed camera request produced a visible error');
  const dismiss = app.find(node => node.type === 'button' && /关闭|忽略|收起|清除|知道了|×|✕/u.test(
    [node.props['aria-label'], node.props.title, renderedText(node)].join(' ')), preview());
  assert.ok(dismiss, 'the camera error has a dismiss button');
  await act(() => dismiss.props.onClick());
  assert.equal(renderedText(error()), '', 'the dismissed camera error is gone');
  assert.equal(requests, 1, 'dismissal did not ask for camera access again');
  assert.ok(!app.video.srcObject);
  await openCamera(app);
  assert.equal(requests, 2);
  assert.deepEqual(app.messages('privacy.cut'), []);
});

for (const [channel, status, errorCode, meaning] of [
  ['chat', 'misconfigured', 'missing_key', /密钥|秘钥|凭据|凭证|API\s*key/i],
  ['vision', 'degraded', 'auth_rejected', /鉴权|认证|授权|凭据|凭证|权限|验证失败|密钥.{0,10}(?:无效|拒绝|错误)/u],
  ['chat', 'degraded', 'model_not_listed', /模型.{0,18}(?:列表|清单|目录|未|没有|找不到|不存在|不在)|(?:未列出|找不到|未找到|没有|缺少|未提供|不支持).{0,12}模型/u],
  ['vision', 'misconfigured', 'tls_required', /HTTPS|WSS|TLS|加密连接/i],
  ['tts', 'degraded', 'missing_key_synthetic_fallback', /(?=.*(?:密钥|秘钥|凭据|凭证|API\s*key))(?=.*(?:合成|模拟音|节奏音|测试音))/i],
  ['chat', 'misconfigured', 'invalid_endpoint', /网址|地址|端点|接口路径|URL/i],
  ['vision', 'unreachable', 'timeout', /超时|等待过久/u],
  ['chat', 'unreachable', 'connection_failed', /无法连接|连接.{0,10}(?:失败|错误|不上)|连不上|未能连接|无法连通|无法访问/u],
  ['tts', 'degraded', 'health_rejected', /健康|探活|状态检查|就绪检查/u],
]) {
  test('provider health explains ' + errorCode + ' in its Chinese channel row', async t => {
    const providers = { chat: { status: 'ready' }, vision: { status: 'ready' }, tts: { status: 'ready' } };
    providers[channel] = { status, error_code: errorCode };
    const app = await mountApp(t, App, { initialState: { provider_mode: 'cloud' }, install() {
      const offlineFetch = globalThis.fetch;
      globalThis.fetch = async (url, init) => url === '/api/health/providers'
        ? Response.json({ live_ready: false, is_replay: false, providers }) : offlineFetch(url, init);
    } });
    await openDrawer(app);
    const panel = app.find(node => node.props.className === 'provider-health');
    assert.ok(panel, 'the drawer shows provider health');
    const labels = { chat: /^(?:Chat\b|对话)/i, vision: /^(?:Vision\b|视觉|看物)/i, tts: /^(?:TTS\b|语音)/i };
    const row = app.find(node => node !== panel && ['div', 'li', 'tr'].includes(node.type)
      && labels[channel].test(renderedText(node)), panel);
    assert.ok(row, 'health includes the ' + channel + ' row');
    const heading = app.find(node => node.type === 'strong' || node.type === 'th', row);
    const copy = renderedText(row).replace(renderedText(heading), '').replaceAll(errorCode, '');
    assert.match(copy, /\p{Script=Han}/u, errorCode + ' should have a Chinese explanation');
    assert.match(copy, meaning, errorCode + ' should explain its cause in the ' + channel + ' row: ' + copy);
    if (errorCode === 'model_not_listed') assert.match(copy, /部分平台.*仍可能.*可用/u);
  });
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

for (const [interrupt, playing] of [['Escape', false], ['button', false], ['Escape', true]]) {
  test(`automatic observation can be cancelled via ${interrupt} ${playing ? 'during playback' : 'while vision is pending'}`, async t => {
    const workerInputs = [];
    const originalBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
    t.after(() => {
      if (originalBitmap) Object.defineProperty(globalThis, 'createImageBitmap', originalBitmap);
      else delete globalThis.createImageBitmap;
    });
    const output = playbackDevice();
    const app = await mountApp(t, App, { ...output, install() {
      globalThis.createImageBitmap = async () => ({ close() {} });
      globalThis.Worker = class {
        postMessage(input) {
          if (input.init) { this.onmessage({ data: { ready: true } }); return; }
          workerInputs.push(input);
          const box = { originX: 215, originY: 100, width: 60, height: 65 };
          this.onmessage({ data: { time: input.time, epoch: input.epoch,
            hits: [{ label: 'cup', box, cropB64: 'UEhPVE8=' }] } });
        }
        terminate() {}
      };
    } });
    await enrollOwner(app);
    for (let i = 0; i < 26; i++) await app.frame([owner]);
    const [begin] = app.messages('obs.begin');
    assert.ok(begin && !begin.manual && workerInputs.length >= 4);
    assert.equal(workerInputs[0].needCrop, false, 'first detection does not yet need a JPEG');
    assert.ok(workerInputs.some(input => input.needCrop === true), 'request a JPEG near observation start');
    for (let i = 0; i < 10; i++) await app.frame([owner]);
    assert.equal(workerInputs.at(-1).needCrop, false, 'tracking an active observation does not keep asking for JPEGs');
    assert.equal(app.messages('obs.frame')[0]?.obs_id, begin.obs_id);
    assert.deepEqual(app.messages('obs.end'), []);
    const candidate = { type: 'obs.candidate', obs_id: begin.obs_id, mode_epoch: 1, summary: '杯子' };
    if (playing) {
      await act(() => app.receive(candidate));
      assert.equal(app.messages('obs.accept').length, 1);
      const scope = { mode: 'private', mode_epoch: 1, turn_id: 1, segment_id: 1, obs_id: begin.obs_id };
      await act(() => {
        app.receive({ type: 'segment.begin', ...scope, text: '我看到了。' });
        app.receive({ type: 'audio.chunk', ...scope, pcm_b64: Buffer.alloc(48000).toString('base64') });
        app.receive({ type: 'segment.end', ...scope });
      });
      await app.elapse(60);
      assert.equal(app.stage().subtitle, '我看到了。');
    }
    if (interrupt === 'Escape') {
      await act(() => window.dispatchEvent(Object.assign(new Event('keydown'), { key: 'Escape' })));
    } else {
      await act(() => app.props(node => node.type === 'button' && node.props.title === 'Esc', 'the interrupt button').onClick());
    }
    assert.deepEqual(app.messages('obs.end'), [{ type: 'obs.end', obs_id: begin.obs_id, mode_epoch: 1 }]);
    await act(() => app.receive(candidate));
    assert.equal(app.messages('obs.accept').length, playing ? 1 : 0, 'an old candidate cannot restart the cancelled observation');
    if (playing) {
      assert.equal(output.stops.length, 1);
      assert.equal(app.stage().subtitle, '');
      await app.elapse(1000);
      assert.deepEqual(app.messages('playback.ack'), []);
    }
  });
}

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

test('slow detector initialization allows private mode until a ready camera misses its first frame', async t => {
  const ready = Promise.withResolvers();
  const create = FaceDetector.createFromOptions;
  const load = t.mock.method(FaceDetector, 'createFromOptions', async (...args) => {
    await ready.promise;
    return create(...args);
  });
  const cuts = [];
  const options = {
    modeRef: { current: 'private' }, epochRef: { current: 1 }, mirrored: true,
    onBystanderEnter: x => cuts.push(x), onObjectBegin() {}, onObjectEnd() {},
  };
  const camera = await renderFlow(t, () => useFacePresence(options));
  camera.current().videoRef.current = camera.video;
  camera.video.readyState = 0;
  await act(async () => camera.current().startCamera());
  assert.ok(camera.video.srcObject, 'permission succeeded and the camera has a stream');
  assert.equal(load.mock.callCount(), 1, 'createFromOptions is pending');
  await camera.elapse(CAMERA_STALE_MS + 500);
  assert.equal(camera.current().state.cameraOn, false);
  const whileLoading = cuts.splice(0);

  await act(async () => { ready.resolve(); });
  assert.equal(camera.current().state.cameraOn, true);
  await camera.elapse(CAMERA_STALE_MS - 1);
  const withinReadyWindow = cuts.splice(0);
  await camera.elapse(501); // Include the first watchdog poll after the freshness window.
  assert.equal(camera.current().frameRef.current.lastValidFrameAt, 0);
  const afterReadyDeadline = cuts.splice(0);
  await camera.elapse(CAMERA_STALE_MS + 500);
  assert.deepEqual({ whileLoading, withinReadyWindow, afterReadyDeadline, later: cuts },
    { whileLoading: [], withinReadyWindow: [], afterReadyDeadline: [0], later: [] },
    'only the ready camera missing its first frame may trigger privacy protection');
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
  const evidence = () => ({ ...camera.current().state, lastValidFrameAt: camera.current().frameRef.current.lastValidFrameAt });
  const solo = evidence();
  assert.equal(solo.primaryLocked, true);
  assert.equal(solo.primaryLost, false);
  assert.equal(isFreshSingleFace(solo), true);
  assert.equal(isFreshSingleFace({ ...solo, primaryLost: true }), false);
  assert.equal(isFreshSingleFace({ ...solo, primaryLocked: false }), false);
  await camera.frame([visitor, owner]);
  assert.equal(camera.current().frameRef.current.primaryX, 0.5);
  assert.equal(camera.current().frameRef.current.bystanderX, -0.5);
  await camera.frame([visitor]);
  const lost = evidence();
  assert.equal(lost.faceCount, 1);
  assert.equal(lost.primaryLost, true);
  assert.equal(lost.consecutiveSingleFace, 0);
  assert.equal(isFreshSingleFace(lost), false);
  assert.deepEqual(cuts, [-0.5], 'only one cut while the same private epoch is pending');
});

test('fifteen live owner frames update avatar gaze immediately with only occasional App renders', async t => {
  const app = await mountApp(t, App);
  await enrollOwner(app);
  let rendered = app.current(), renders = 0;
  const gaze = app.stage().gazeRef;
  for (let i = 1; i <= 15; i++) {
    await app.frame([{ ...owner, originX: owner.originX + i * 2 }]);
    const raw = -(2 * (owner.originX + i * 2 + owner.width / 2) / 640 - 1);
    assert.equal(gaze.current.x, Number(raw.toFixed(3)), 'latest gaze is available before the next render');
    if (rendered !== app.current()) {
      rendered = app.current();
      renders++;
    }
  }
  assert.ok(renders <= 4, `live coordinates caused ${renders} App renders in 15 frames`);
});

const seed = '第一条消息';
const turnId = 7;
const holdButton = app => app.props(node => node.type === 'button'
  && node.props.className === 'hold-speech', 'the hold-to-talk button');
const texts = app => app.messages('user.message').map(message => message.text);

async function sendChat(app, text, epoch = 1) {
  const input = app.props(node => node.type === 'input' && 'value' in node.props, 'the text field');
  await act(() => input.onChange({ target: { value: text } }));
  await act(() => app.props(node => node.type === 'form', 'the chat form').onSubmit({ preventDefault() {} }));
  const { client_req_id, ...message } = app.messages('user.message').at(-1);
  assert.deepEqual(message, { type: 'user.message', text, mode_epoch: epoch });
  assert.match(client_req_id, /^[a-f0-9-]{36}$/);
  return client_req_id;
}

async function pendingTurn(app, { mode = 'private', epoch = 1, turn = turnId, text = seed } = {}) {
  const client_req_id = await sendChat(app, text, epoch);
  await act(() => app.receive({ type: 'turn.stage', stage: 'synthesizing', mode, mode_epoch: epoch, turn_id: turn, client_req_id }));
  assert.equal(app.stage().waitingForSpeech, true, 'there is a real, interruptible pending turn');
}

for (const lateReply of [false, true]) {
  test(`Esc cancels only its own request when the next reply arrives in 500 ms (old reply: ${lateReply})`, async t => {
    const output = playbackDevice();
    const app = await mountApp(t, App, output);
    const first = await sendChat(app, '旧请求');
    await act(() => window.dispatchEvent(Object.assign(new Event('keydown'), { key: 'Escape' })));
    assert.deepEqual(app.messages('turn.interrupt'), []);
    await app.elapse(500);
    const second = await sendChat(app, '新请求');
    assert.notEqual(second, first);
    const tag = { mode: 'private', mode_epoch: 1 };
    if (lateReply) {
      const old = { ...tag, turn_id: 5, client_req_id: first };
      await act(() => app.receive({ type: 'turn.stage', stage: 'synthesizing', ...old }));
      assert.deepEqual(app.messages('turn.interrupt'), [{ type: 'turn.interrupt', mode_epoch: 1, turn_id: 5 }]);
      await act(() => {
        app.receive({ type: 'segment.text', ...old, segment_id: 1, text: '旧回复不显示。' });
        app.receive({ type: 'turn.interrupted', mode_epoch: 1, turn_id: 5 });
      });
      assert.doesNotMatch(renderedText(app.current()), /旧回复不显示/u);
    }
    const scope = { ...tag, turn_id: 6, client_req_id: second };
    await act(() => {
      app.receive({ type: 'mode.state', ...tag, turn_id: 6, is_controller: true, provider_mode: 'replay' });
      app.receive({ type: 'turn.stage', ...scope, stage: 'synthesizing' });
    });
    assert.equal(app.stage().waitingForSpeech, true);
    assert.match(app.stage().subtitle, /语音准备中/u);
    await act(() => {
      const segment = { ...scope, segment_id: 1 };
      app.receive({ type: 'segment.text', ...segment, text: '新回复。' });
      app.receive({ type: 'segment.begin', ...segment, text: '新回复。' });
      app.receive({ type: 'audio.chunk', ...segment, pcm_b64: Buffer.alloc(24000).toString('base64') });
      app.receive({ type: 'segment.end', ...segment });
    });
    await app.elapse(100);
    assert.equal(output.starts.length, 1);
    assert.equal(app.stage().waitingForSpeech, false);
    assert.deepEqual(app.messages('turn.interrupt').map(m => m.turn_id), lateReply ? [5] : []);
    assert.match(renderedText(app.current()), /新回复。/u);
  });
}

test('a chat error after partial audio retires the player and stage without a turn.done', async t => {
  const output = playbackDevice();
  const app = await mountApp(t, App, output);
  const client_req_id = await sendChat(app, '聊聊今天');
  const scope = { mode: 'private', mode_epoch: 1, turn_id: 1, client_req_id };
  const segment = { ...scope, segment_id: 1, text: '已经传出的回复。' };
  await act(() => {
    app.receive({ type: 'turn.stage', ...scope, stage: 'synthesizing' });
    app.receive({ type: 'segment.text', ...segment });
    app.receive({ type: 'segment.begin', ...segment });
    app.receive({ type: 'audio.chunk', ...segment, pcm_b64: Buffer.alloc(48000).toString('base64') });
  });
  await app.elapse(60);
  assert.equal(app.stage().subtitle, segment.text);
  await act(() => app.receive({ type: 'turn.error', ...scope, source: 'chat' }));
  assert.equal(output.stops.length, 1);
  assert.equal(app.stage().readInteraction().mouth.energy, 0);
  assert.equal(app.stage().waitingForSpeech, false);
  await app.elapse(800);
  assert.equal(app.stage().subtitle, '');
  assert.match(renderedText(app.current()), /已经传出的回复/u);
  assert.deepEqual(app.messages('playback.ack'), []);
});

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
  const { client_req_id, ...message } = app.messages('user.message').at(-1);
  assert.match(client_req_id, /^[a-f0-9-]{36}$/);
  assert.deepEqual(message, { type: 'user.message', text: '收到', mode_epoch: 1 });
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
