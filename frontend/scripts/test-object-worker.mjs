import assert from 'node:assert/strict';
import test from 'node:test';
import { withSourceModules } from './fixtures/camera-speech-app.mjs';

test('a near-face detection is tracked with needCrop=false and encodes only on request', async t => {
  const messages = [], encodes = [];
  const oldSelf = Object.getOwnPropertyDescriptor(globalThis, 'self');
  const oldCanvas = Object.getOwnPropertyDescriptor(globalThis, 'OffscreenCanvas');
  t.after(() => {
    for (const [name, descriptor] of [['self', oldSelf], ['OffscreenCanvas', oldCanvas]]) {
      if (descriptor) Object.defineProperty(globalThis, name, descriptor);
      else delete globalThis[name];
    }
  });
  globalThis.self = { postMessage: message => messages.push(message) };
  globalThis.OffscreenCanvas = class {
    getContext() { return { drawImage() {} }; }
    async convertToBlob(options) {
      encodes.push(options);
      return new Blob(['jpeg-fixture']);
    }
  };
  await withSourceModules(source => import(new URL('vision/object.worker.ts', source)));
  await self.onmessage({ data: { init: true } });
  assert.deepEqual(messages.shift(), { ready: true });
  const face = { originX: 100, originY: 100, width: 80, height: 90 };
  const close = { originX: 210, originY: 105, width: 50, height: 60 };
  const far = { ...close, originX: 535 };
  let closed = 0;
  async function detect(needCrop, box, time) {
    const bitmap = { width: 640, height: 360, close() { closed++; },
      detections: [{ boundingBox: box, categories: [{ categoryName: 'cup' }] }] };
    await self.onmessage({ data: { bitmap, needCrop, epoch: 3, time, face } });
    const result = messages.shift();
    assert.equal(result.time, time);
    assert.equal(result.epoch, 3);
    assert.equal(result.hits[0].label, 'cup');
    return result.hits[0].cropB64;
  }
  assert.equal(await detect(false, close, 0), undefined);
  assert.equal(await detect(true, far, 400), undefined);
  assert.equal(encodes.length, 0);
  assert.equal(await detect(true, close, 800), Buffer.from('jpeg-fixture').toString('base64'));
  assert.deepEqual(encodes, [{ type: 'image/jpeg', quality: .82 }]);
  assert.equal(closed, 3);
});
