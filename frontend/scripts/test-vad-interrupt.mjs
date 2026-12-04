import test from 'node:test'
import assert from 'node:assert/strict'
import { VadInterruptController } from '../src/audio/vadInterruptController.ts'

const tag = {mode_epoch: 2, turn_id: 7}
const ready = {mode: 'private', localVad: true, localAsr: true}
const pcm = new Float32Array(320).fill(0.1)
function frames(c, n, probability, playing = true, scope = tag, samples = pcm) {
  for (let i = 0; i < n; ++i) c.frame({...scope, playing, samples, sampleRate: 16000, probability})
}

test('playback rejects noise and short backchannels, emits one synchronous scoped cancellation', () => {
  const events = []
  const c = new VadInterruptController(e => events.push(e))
  c.begin(tag, ready)
  frames(c, 40, 0.55)
  frames(c, 6, 0.99)
  frames(c, 1, 0.1)
  frames(c, 20, 0.99, true, {...tag, turn_id: 6})
  assert.deepEqual(events, [])
  frames(c, 20, 0.99)
  assert.deepEqual(events, [{type: 'turn.interrupt', ...tag}])
  frames(c, 20, 0.99)
  assert.equal(events.length, 1)
})

test('private mode needs both local models and manual input remains available', () => {
  for (const capability of ['localVad', 'localAsr']) {
    const events = []
    const c = new VadInterruptController(e => events.push(e))
    assert.equal(c.begin(tag, {...ready, [capability]: false}), 'manual')
    frames(c, 50, 1)
    assert.deepEqual(events, [])
    c.manualInterrupt(tag)
    assert.equal(events.length, 1)
  }
})

test('200 ms voice threshold counts neither an 80 ms tolerated gap nor voice across a 100 ms gap', () => {
  const events = [];
  const c = new VadInterruptController(e => events.push(e));
  c.begin(tag, ready);
  const frame = (samples, probability) => c.frame({
    ...tag, samples, probability, playing: true, sampleRate: 16000, noiseCalibrated: true,
  });
  const quiet = new Float32Array(320);
  for (let i = 0; i < 5; i++) frame(pcm, .99);
  for (let i = 0; i < 5; i++) frame(quiet, 0);
  for (let i = 0; i < 5; i++) frame(pcm, .99);
  for (let i = 0; i < 4; i++) frame(quiet, 0);
  for (let i = 0; i < 4; i++) frame(pcm, .99);
  assert.deepEqual(events, []);
  frame(pcm, .99);
  assert.deepEqual(events, [{ type: 'turn.interrupt', ...tag }]);
})

test('energy fallback without a probability, reset at a new epoch, silence and invalid frames', () => {
  const events = []
  const c = new VadInterruptController(e => events.push(e))
  c.begin(tag, {...ready, mode:'public', localVad:false})
  frames(c, 40, undefined, false, tag, new Float32Array(320).fill(0.002))
  assert.equal(events.length, 0)
  frames(c, 30, undefined, false)
  assert.equal(events.length, 1)
  const next = {...tag, mode_epoch:3}
  c.begin(next, ready)
  frames(c, 50, 1)
  frames(c, 50, NaN, true, next)
  assert.equal(events.length, 1)
  frames(c, 30, 0.99, true, next)
  assert.equal(events.length, 2)
})

