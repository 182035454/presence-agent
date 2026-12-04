import assert from 'node:assert/strict';
import test from 'node:test';
import { act } from 'react';
import { Object3D, Vector3 } from 'three';
import { renderFlow, renderedText, withSourceModules } from './fixtures/camera-speech-app.mjs';

export * from 'three';
const renderers = [], avatars = [], players = [];
export class WebGLRenderer {
  domElement = new EventTarget();
  renders = 0;
  disposed = false;
  forceLoss = 0;
  constructor() { renderers.push(this); }
  setPixelRatio() {}
  setSize() {}
  setClearColor() {}
  render() { assert.equal(this.disposed, false); this.renders++; }
  dispose() { this.disposed = true; }
  forceContextLoss() { this.forceLoss++; }
}
export async function loadAvatar(source) {
  const avatar = { source, root: new Object3D(), bones: {}, express() {}, update() {},
    disposed: false, dispose() { this.disposed = true; } };
  avatars.push(avatar);
  return avatar;
}
export function relaxArms() {}
export function framePortrait() { return { head: new Vector3(), orbit: 0, height: 1 }; }
export const portraitFov = 28;
export const VrmaPlayer = { load() {
  const player = { disposed: false, update() {}, dispose() { this.disposed = true; } };
  players.push(player);
  return player;
} };

test('actual stage stops drawing on context loss and recreates a renderer and scene on restoration', async t => {
  const originalObserver = Object.getOwnPropertyDescriptor(globalThis, 'ResizeObserver');
  t.after(() => {
    if (originalObserver) Object.defineProperty(globalThis, 'ResizeObserver', originalObserver);
    else delete globalThis.ResizeObserver;
  });
  globalThis.ResizeObserver = class { observe() {} disconnect() {} };
  const { VrmStage } = await withSourceModules(
    source => import(new URL('vrm/VrmStage.tsx', source)),
    specifier => ['three', './avatarRig', './vrmaPlayer'].includes(specifier) ? import.meta.url : undefined,
  );
  const canvases = new Set();
  const container = {
    clientWidth: 960, clientHeight: 600,
    appendChild(canvas) { canvases.add(canvas); canvas.parentNode = this; },
    removeChild(canvas) { assert.ok(canvases.delete(canvas)); canvas.parentNode = null; },
  };
  const source = { format: 'vrm', url: '/test-avatar.vrm', name: 'Test avatar' };
  const props = {
    source, gazeRef: { current: { x: 0, y: 0, leanIn: 0, glanceMode: 'user' } },
    readInteraction: () => ({ tick: 0, active: false, mouth: 0 }),
    performanceTrack: { bind() {}, sample: actor => ({ ...actor.sample(0), face: undefined }) },
    subtitle: '', waitingForSpeech: false, subtitleScope: 0,
  };
  const page = await renderFlow(t, () => {
    const tree = VrmStage.type(props);
    tree.props.children[0].props.ref.current = container;
    return tree;
  });
  const [old] = renderers;
  assert.equal(avatars.length, 1);
  assert.equal(avatars[0].source, source);
  await page.frame(undefined, 32);
  const before = old.renders;
  assert.ok(before > 1);
  const lost = new Event('webglcontextlost', { cancelable: true });
  await act(() => { old.domElement.dispatchEvent(lost); });
  assert.equal(lost.defaultPrevented, true);
  assert.equal(page.pendingFrames(), 0);
  assert.match(renderedText(page.current()), /上下文丢失/);
  await page.elapse(1000);
  assert.equal(old.renders, before);
  await act(() => { old.domElement.dispatchEvent(new Event('webglcontextrestored')); });
  assert.equal(renderers.length, 2);
  assert.deepEqual(avatars.map(avatar => avatar.source), [source, source]);
  assert.ok(old.disposed && avatars[0].disposed && players[0].disposed);
  assert.equal(old.forceLoss, 0);
  assert.deepEqual([...canvases], [renderers[1].domElement]);
  await page.frame(undefined, 32);
  assert.ok(renderers[1].renders > 1);
  assert.equal(old.renders, before);
});
