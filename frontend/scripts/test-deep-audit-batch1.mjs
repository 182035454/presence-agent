import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import { MMDLoader } from "three/examples/jsm/loaders/MMDLoader.js";
import { FirstSpeechWait } from "../src/audio/firstSpeechWait.ts";
import { VoiceDetector } from "../src/audio/handsFreeVad.ts";
import { PlaybackEcho } from "../src/audio/playbackEcho.ts";
import { loadAvatar } from "../src/vrm/avatarRig.ts";
import { hasLocalPmx, loadLocalPmx, serveAmmo } from "./pmx-node-fixture.mjs";

test("S0-4: compactPmxMorphs prunes unused PMX morph targets before render while keeping bound morphs active", async (t) => {
  serveAmmo(t);
  // Build a synthetic 60-morph PMX mesh where only ~6 morphs are bound
  const geom = new THREE.BufferGeometry();
  const basePos = new Float32Array([0, 1.5, 0, 0.1, 1.5, 0, 0, 1.6, 0]);
  geom.setAttribute("position", new THREE.BufferAttribute(basePos, 3));
  geom.setAttribute("skinIndex", new THREE.Uint16BufferAttribute([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 4));
  geom.setAttribute("skinWeight", new THREE.Float32BufferAttribute([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], 4));
  geom.morphAttributes.position = [];
  const dict = {};
  const names = ["あ", "い", "う", "え", "お", "まばたき", "にこり", ...Array.from({ length: 53 }, (_, i) => `unused_${i}`)];
  names.forEach((name, idx) => {
    dict[name] = idx;
    const arr = new Float32Array(basePos);
    arr[1] += 0.01 * (idx + 1);
    geom.morphAttributes.position.push(new THREE.BufferAttribute(arr, 3));
  });
  const mesh = new THREE.SkinnedMesh(geom, new THREE.MeshBasicMaterial());
  const rootBone = new THREE.Bone();
  rootBone.name = "頭";
  const skeleton = new THREE.Skeleton([rootBone]);
  mesh.add(rootBone);
  mesh.bind(skeleton);
  mesh.morphTargetDictionary = dict;
  mesh.morphTargetInfluences = new Array(names.length).fill(0);

  t.mock.method(MMDLoader.prototype, "loadAsync", async () => mesh);
  const rig = await loadAvatar({ format: "pmx", url: "fixture:morph-prune", name: "prune", profile: "off" }, new THREE.Object3D());
  t.after(() => rig.dispose());

  assert.ok(mesh.morphTargetInfluences.length <= 10, `expected <=10 compacted morphs, got ${mesh.morphTargetInfluences.length}`);
  assert.equal(mesh.geometry.morphAttributes.position.length, mesh.morphTargetInfluences.length);
  rig.express(0.8, 0.5, 0.4);
  assert.ok(mesh.morphTargetInfluences[mesh.morphTargetDictionary["あ"]] > 0.7);
  assert.ok(mesh.morphTargetInfluences[mesh.morphTargetDictionary["まばたき"]] > 0.4);
});

test("S0-4: local PMX model compacts 231 morphs down to <= 20 before first render", { skip: !hasLocalPmx }, async (t) => {
  await serveAmmo(t);
  const rig = await loadLocalPmx(t, "off");
  t.after(() => rig.dispose());
  const mesh = rig.root;

  assert.ok(mesh.morphTargetInfluences.length >= 8 && mesh.morphTargetInfluences.length <= 20,
    `expected 8..20 compacted morphs, got ${mesh.morphTargetInfluences.length}`);
  assert.equal(mesh.geometry.morphAttributes.position.length, mesh.morphTargetInfluences.length);
});

test("S0-5: PlaybackEcho catches 340 ms delayed attenuated echo and VoiceDetector.suppressEcho clears continuation", () => {
  const echo = new PlaybackEcho();
  const sr = 48000;
  const out = new Float32Array(Math.round(sr * 0.48));
  const wave = (t) => t < 0 ? 0 : (0.08 * Math.sin(2 * Math.PI * 160 * t) + 0.05 * Math.sin(2 * Math.PI * 480 * t)) * (0.5 + 0.5 * Math.sin(2 * Math.PI * 45 * t));
  for (let i = 0; i < out.length; i++) out[i] = wave(i / sr);

  // Delayed by 340 ms (beyond old 250 ms lookback) and phase-inverted
  const delaySec = 0.34;
  const tEnd = out.length / sr;
  const mic = new Float32Array(320);
  for (let i = 0; i < 320; i++) {
    mic[i] = -0.35 * wave(tEnd - delaySec - 0.02 + i / 16000);
  }
  assert.equal(echo.matches(mic, out, sr), true, "340 ms delayed echo should be recognized");

  // VoiceDetector.suppressEcho must clear continuation immediately
  const det = new VoiceDetector();
  const voiced = new Float32Array(320);
  for (let i = 0; i < 320; i++) {
    const t = i / 16000;
    voiced[i] = 0.09 * (Math.sin(2 * Math.PI * 180 * t) + 0.6 * Math.sin(2 * Math.PI * 540 * t) + 0.3 * Math.sin(2 * Math.PI * 900 * t));
  }
  for (let k = 0; k < 4; k++) det.probability(voiced);
  det.suppressEcho();
  const quiet = new Float32Array(320).fill(0.004);
  assert.ok(det.probability(quiet) < 0.5, "continuation should be cleared after suppressEcho()");
});

test("S1-24: FirstSpeechWait expires ghost cancelled entries after 5s so they cannot kill a later turn", (t) => {
  const phases = [];
  let now = 1000;
  t.mock.method(Date, "now", () => now);
  const wait = new FirstSpeechWait((p) => phases.push(p));
  wait.start(1, 5);
  assert.equal(wait.interrupt(1), true);
  // Ghost request never got a server turn_id; 6 seconds later user starts a fresh turn
  now += 6000;
  wait.start(1, 5);
  assert.equal(wait.takeCancelledTurn(1, 6), false);
});
