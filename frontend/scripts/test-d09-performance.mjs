import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { runInThisContext } from "node:vm";
import * as jsx from "react/jsx-runtime";
import * as THREE from "three";
import ts from "typescript";
import { TurnPerformance, normalizePhraseEmotion } from "../src/audio/turnPerformance.ts";
import { mouthWeights, PMX_MOUTH, VRM_MOUTH } from "../src/audio/lipSyncEngine.ts";
import * as avatar from "../src/vrm/avatarRig.ts";
import { MicroActing } from "../src/vrm/microActing.ts";
import { hasLocalPmx, loadBundledPlayer, loadLocalPmx, stubVrmTextures } from "./pmx-node-fixture.mjs";
import { IdleBehavior } from "../src/vrm/idleBehavior.ts";

const scope = { mode_epoch: 1, turn_id: 4 };
const neutral = { happy: 0, sad: 0, angry: 0, surprised: 0, relaxed: 0, blush: 0, browLift: 0 };
const emotions = ["happy", "gentle", "surprised", "sad", "angry", "shy", "thinking", "neutral"];
const closed = { aa: 0, ih: 0, ou: 0, ee: 0, oh: 0, closed: 1, energy: 0 };
const close = (a, b, label) => assert.ok(Math.abs(a - b) < 1e-6, `${label}: ${a} vs ${b}`);

function playback(t, format) {
  let wall = 0;
  t.mock.method(performance, "now", () => wall * 1000);
  const player = { currentEpoch: 1, currentTurnId: 4, invalidatedThroughTurnId: 3, audibleTime: 0, isPlaying: true };
  const track = new TurnPerformance(() => player, assert.fail);
  const actor = new MicroActing(format);
  track.bind(actor);
  function advance(time, audible = time) {
    wall = time;
    player.audibleTime = audible;
  }
  return {
    actor, track, player, advance,
    frame(time, mode = "private", audible = time) {
      advance(time, audible);
      return track.sample(actor, { mode });
    },
    phrase(emotion, start, mode = "private") {
      // Identical text forces the wire enum, not punctuation, to drive the face.
      track.phrase(scope, mode, "我们看看。", start, emotion);
    },
  };
}

test("only the eight wire values survive normalization, old and invalid input is neutral", () => {
  for (const emotion of emotions) assert.equal(normalizePhraseEmotion(emotion), emotion);
  for (const invalid of [null, undefined, "", "warm", "curious", "concerned", "alert", "publicIdle", "constructor", {}])
    assert.equal(normalizePhraseEmotion(invalid), "neutral");
});

test("TurnPerformance waits for each audible start and crossfades overlapping sentences", t => {
  const p = playback(t, "vrm");
  const initial = p.frame(0).face;
  assert.ok(initial, "the production playback adapter must supply facial weights");
  p.phrase("happy", 0.3);
  p.phrase("sad", 0.62);
  assert.deepEqual(p.frame(0.29).face, initial);
  const a = p.frame(0.30).face, mid = p.frame(0.36).face, happy = p.frame(0.61).face;
  assert.ok(a.happy < mid.happy && mid.happy < happy.happy && happy.happy > 0.3);
  assert.equal(happy.sad, 0);
  const first = p.frame(0.62).face, mix = p.frame(0.70).face, sad = p.frame(0.95).face;
  close(first.happy, happy.happy, "continuity at sentence boundary");
  assert.ok(mix.happy > 0 && mix.sad > 0 && mix.happy < first.happy && mix.sad < sad.sad);
  assert.ok(sad.sad > 0.3 && sad.happy === 0);
  p.phrase("unrecognized-or-old-server", 1);
  assert.deepEqual(p.frame(1.3).face, neutral);
});

test("natural completion returns to warmth, public completion and privacy cuts return to alert", t => {
  const p = playback(t, "pmx");
  p.frame(0);
  p.phrase("sad", 0);
  assert.ok(p.frame(0.4).face?.sad > 0.3);
  p.player.isPlaying = false;
  p.track.endPhrase(scope);
  const warm = p.frame(0.8).face;
  assert.ok(warm.happy > 0 && warm.sad === 0 && warm.angry === 0);
  p.player.isPlaying = true;
  p.phrase("happy", 0.8);
  assert.ok(p.frame(1.1).face.happy > warm.happy);
  p.track.cancel(1);
  p.phrase("sad", 1.105); // Callback can race the player's epoch update.
  p.frame(1.1, "public", 1.1);
  const alert = p.frame(1.24, "public", 1.1).face;
  assert.ok(alert.angry > 0 && alert.happy === 0 && alert.sad === 0);
  assert.deepEqual(p.frame(2, "public", 1.1).face, alert);
  p.player.currentEpoch = 2;
  const publicScope = { ...scope, mode_epoch: 2 };
  p.track.phrase(publicScope, "public", "我们看看。", 1.1, "surprised");
  assert.ok(p.frame(2.4, "public", 1.5).face.surprised > alert.surprised);
  p.player.isPlaying = false;
  p.track.endPhrase(publicScope);
  assert.deepEqual(p.frame(2.8, "public", 1.5).face, alert);
});

test("reconnecting with a new player can speak in the same server epoch after retiring the disconnected player", t => {
  let clock = 0;
  t.mock.method(performance, "now", () => clock * 1000);
  let player = { currentEpoch: 1, currentTurnId: 4, audibleTime: 0, invalidatedThroughTurnId: 3, isPlaying: true };
  const track = new TurnPerformance(() => player, assert.fail), actor = new MicroActing();
  track.bind(actor);
  track.phrase(scope, "private", "旧句。", 0, "sad");
  track.sample(actor, {});
  track.cancel(1);
  clock = .2;
  track.sample(actor, {});
  player = { ...player, currentTurnId: 5, invalidatedThroughTurnId: 4 };
  track.phrase({ mode_epoch: 1, turn_id: 5 }, "private", "新的一句话。", 0, "happy");
  track.sample(actor, {});
  clock += .33;
  player.audibleTime = .33;
  const result = track.sample(actor, {});
  assert.ok(result.face.happy > .4 && result.face.sad === 0);
  assert.ok(result.upperBody.chestPitch > .04, "reconnected actor must also accept the new beat");
});

async function loadDefaultVrm(t, editExpressions) {
  stubVrmTextures(t);
  let bytes = await readFile(new URL("../public/avatar.vrm", import.meta.url));
  if (editExpressions) {
    // Exercise valid shared bindings and both override modes on an in-memory GLB copy.
    const end = 20 + bytes.readUInt32LE(12);
    const gltf = JSON.parse(bytes.toString("utf8", 20, end));
    editExpressions(gltf.extensions.VRMC_vrm.expressions.preset);
    const json = Buffer.from(JSON.stringify(gltf));
    const padded = Buffer.alloc(Math.ceil(json.length / 4) * 4, 0x20);
    json.copy(padded);
    bytes = Buffer.concat([bytes.subarray(0, 20), padded, bytes.subarray(end)]);
    bytes.writeUInt32LE(bytes.length, 8);
    bytes.writeUInt32LE(padded.length, 12);
  }
  const url = URL.createObjectURL(new Blob([bytes]));
  t.after(() => URL.revokeObjectURL(url));
  return avatar.loadAvatar({ format: "vrm", name: "默认 VRM", url }, new THREE.Object3D());
}

function faceMesh(rig) {
  return rig.vrm ? rig.root.getObjectsByProperty("isSkinnedMesh", true)
    .find(mesh => mesh.morphTargetDictionary?.face_happy !== undefined) : rig.root;
}
function weight(mesh, name) {
  assert.ok(Object.hasOwn(mesh.morphTargetDictionary, name), name);
  return mesh.morphTargetInfluences[mesh.morphTargetDictionary[name]];
}
const vrmVowels = { aa: "lip_a", ih: "lip_i", ou: "lip_u", ee: "lip_e", oh: "lip_o" };

function assertFacialGeometry(rig, format, faceNames, t) {
  const names = rig.vrm ? [...Object.values(vrmVowels), "blink_L", "blink_R"] : [...Object.values(PMX_MOUTH), "まばたき"];
  const sample = [], facial = [], base = new THREE.Vector3(), moved = new THREE.Vector3();
  for (const mesh of rig.root.getObjectsByProperty("isSkinnedMesh", true)) {
    const geometry = mesh.geometry;
    const shapesFor = keys => keys.map(name => geometry.morphAttributes.position?.[mesh.morphTargetDictionary?.[name]]).filter(Boolean);
    const shapes = shapesFor(names), expressionShapes = shapesFor(faceNames);
    if (!shapes.length) continue;
    for (let i = 0; i < geometry.attributes.position.count; i += 7) {
      if (geometry.morphTargetsRelative) base.set(0, 0, 0);
      else base.fromBufferAttribute(geometry.attributes.position, i);
      if (shapes.some(shape => moved.fromBufferAttribute(shape, i).distanceTo(base) > 1e-5)) sample.push({ mesh, i });
      if (expressionShapes.some(shape => moved.fromBufferAttribute(shape, i).distanceTo(base) > 1e-5)) facial.push({ mesh, i });
    }
  }
  assert.ok(sample.length > 50, format);
  const positions = probes => probes.map(({ mesh, i }) => THREE.Mesh.prototype.getVertexPosition.call(mesh, i, new THREE.Vector3()));
  const distance = (a, b) => Math.max(...a.map((v, i) => v.distanceTo(b[i])));
  let maximum = 0;
  for (const mouth of [closed, { ...closed, closed: 0, aa: .5, ih: .2 }]) {
    rig.express(mouth, 1, 0, "neutral");
    rig.update(0);
    const expected = positions(sample), poses = [];
    for (const emotion of emotions) {
      rig.express(mouth, 1, mouth === closed ? 0 : .31, emotion);
      rig.update(0);
      maximum = Math.max(maximum, distance(positions(sample), expected));
      const geometry = positions(facial);
      for (const prior of poses) assert.ok(distance(geometry, prior) > 1e-5, emotion + " must have a distinct deformed face");
      poses.push(geometry);
    }
  }
  assert.ok(maximum < 1e-6, `${format}: emotion displaced a protected lip/lid vertex by ${maximum}`);
  t.diagnostic(`${format}: ${sample.length} protected vertices sampled, maximum deviation ${maximum}`);
}

for (const format of ["vrm", "pmx"]) {
  test(`${format} original mesh keeps five vowels and blink independent of every sentence emotion`,
    { skip: format === "pmx" && !hasLocalPmx }, async t => {
      const rig = format === "pmx" ? await loadLocalPmx(t, "off") : await loadDefaultVrm(t);
      t.after(() => rig.dispose());
      const mesh = faceMesh(rig), p = playback(t, format);
      const vowels = rig.vrm ? vrmVowels : PMX_MOUTH;
      const lids = rig.vrm ? ["blink_L", "blink_R"] : ["まばたき"];
      const brows = rig.vrm ? ["face_happy", "face_sad", "face_angry", "face_surprise", "face_relax", "cheek", "eye_brow_up_R"] :
        ["にこり", "困る", "怒り", "上", "にこり2", "照れ", "怪訝右"];
      p.frame(0);
      const signatures = new Set();
      for (const [i, emotion] of emotions.entries()) {
        p.frame(i);
        p.phrase(emotion, i);
        const { face } = p.frame(i + 0.4);
        const readings = [];
        for (const v of [...Object.keys(vowels), "closed"]) {
          const mouth = v === "closed" ? closed : { ...closed, [v]: 0.4, closed: 0 };
          const expected = mouthWeights(mouth, format), blink = v === "closed" ? 1 : 0.73;
          rig.express(mouth, blink, 0, face);
          rig.update(1 / 60);
          for (const [k, name] of Object.entries(vowels)) {
            close(weight(mesh, name), expected[(rig.vrm ? VRM_MOUTH : PMX_MOUTH)[k]], `${emotion}/${v}/${name}`);
          }
          for (const name of lids) close(weight(mesh, name), blink, `${emotion}/${name}`);
          readings.push(brows.map(name => weight(mesh, name)));
        }
        assert.ok(readings.every(values => values.every(Number.isFinite)));
        assert.deepEqual(readings[0], readings.at(-1));
        if (emotion === "neutral") assert.ok(readings[0].every(w => w === 0));
        else assert.ok(Math.max(...readings[0]) > 0.08, emotion);
        signatures.add(JSON.stringify(readings[0]));
      }
      assert.equal(signatures.size, emotions.length, "all enum values reach distinct morph weights on the loaded mesh");
      rig.express(0.39, 0.67, 0, "sad");
      rig.update(0);
      assert.ok(weight(mesh, rig.vrm ? "face_sad" : "困る") > 0.3, "fourth-argument wire label");
      close(weight(mesh, vowels.aa), 0.39, "mouth with fourth-argument sad");
      for (const name of lids) close(weight(mesh, name), 0.67, "blink with fourth-argument sad");
      rig.express(0.39, 0.67, 0.37);
      rig.update(0);
      close(weight(mesh, rig.vrm ? "face_happy" : "口角上げ"), 0.37, "legacy third-argument smile");
      close(weight(mesh, rig.vrm ? "face_sad" : "困る"), 0, "clear previous fourth-argument mood");
      assertFacialGeometry(rig, format, brows, t);
      t.diagnostic(`${format}: ${signatures.size} facial signatures, 5 vowels + closure, ${lids.length} blink bindings`);
    });
}

test("The default VRM's authored binary blink override cannot suppress a blink at high expression weight", async t => {
  const rig = await loadDefaultVrm(t);
  t.after(() => rig.dispose());
  rig.express(0.5, 0.76, 0.88);
  rig.update(0);
  const mesh = faceMesh(rig);
  close(weight(mesh, "blink_L"), 0.76, "left eyelid");
  close(weight(mesh, "blink_R"), 0.76, "right eyelid");
  close(weight(mesh, "lip_a"), 0.5, "vowel");
  close(weight(mesh, "face_happy"), 0.88, "continuous binary face geometry");
});

test("coincident VRM primitive/index binds and block/blend overrides leave protected outputs exact", async t => {
  const rig = await loadDefaultVrm(t, preset => {
    for (const [name, override] of [["happy", "block"], ["relaxed", "blend"]]) {
      preset[name].overrideMouth = preset[name].overrideBlink = override;
      preset[name].morphTargetBinds.push(...preset.aa.morphTargetBinds, ...preset.blinkLeft.morphTargetBinds);
    }
  });
  t.after(() => rig.dispose());
  const mesh = faceMesh(rig);
  for (const name of ["happy", "relaxed"]) {
    // Zero also matters: a shared emotion bind must never open a closed mouth or idle eyelid.
    for (const value of [0.83, 0.33, 0]) for (const input of [0, 0.51]) {
      rig.express(input, input, 0, { ...neutral, [name]: value });
      rig.update(0);
      close(weight(mesh, "lip_a"), input, name + " vowel");
      close(weight(mesh, "blink_L"), input, name + " eyelid");
      close(weight(mesh, name === "happy" ? "face_happy" : "face_relax"), value, name + " face");
    }
  }
});

test("PMX aliases sharing a physical slot combine once and cannot take eyelids or a vowel", { skip: !hasLocalPmx }, async t => {
  const original = THREE.Mesh.prototype.updateMorphTargets;
  t.mock.method(THREE.Mesh.prototype, "updateMorphTargets", function () {
    original.call(this);
    const dict = this.morphTargetDictionary;
    if (!dict || !Object.hasOwn(dict, "にこり2")) return;
    dict["にこり2"] = dict["にこり"];
    dict["照れ"] = dict["あ"];
    dict["照れ2"] = dict["まばたき"];
  });
  const rig = await loadLocalPmx(t, "off");
  t.after(() => rig.dispose());
  for (const smile of [.21, 0, .32]) {
    rig.express(.63, .76, 0, { ...neutral, happy: smile, relaxed: .24, blush: .8 });
    rig.update(0);
    close(weight(rig.root, "にこり"), .24 + smile, "shared mood slot");
    close(weight(rig.root, "あ"), .63, "aliased vowel");
    close(weight(rig.root, "まばたき"), .76, "aliased blink");
  }
});

// Run the component's actual animation callback. Only React's mount, frame scheduling and
// GPU presentation are supplied by Node. The authored geometry, mixer and VRM update are real.
async function mountStage(t, rig, format, track, draw) {
  const source = await readFile(new URL("../src/vrm/VrmStage.tsx", import.meta.url), "utf8");
  const { outputText } = ts.transpileModule(source, { compilerOptions: {
    module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX,
  } });
  const container = { clientWidth: 960, clientHeight: 720, appendChild() {} };
  let mount, frame;
  const player = await loadBundledPlayer(t, rig.vrm ?? rig.root);
  const motion = player.update(0.5, true); // One fixed real mocap pose for paired measurements.
  const modules = {
    react: { useEffect: fn => { mount = fn; }, useRef: () => ({ current: container }), useState: () => ["", () => {}] },
    "react/jsx-runtime": jsx,
    three: { ...THREE, WebGLRenderer: class {
      domElement = {}; setPixelRatio() {} setSize() {} setClearColor() {} dispose() {}
      render(scene, camera) { if (scene.children.includes(rig.root)) draw(camera); }
    } },
    "./avatarRig": { ...avatar, loadAvatar: async () => rig },
    "./idleBehavior": { IdleBehavior }, "./microActing": { MicroActing },
    "./vrmaPlayer": { VrmaPlayer: { load: () => ({ update: () => motion, dispose() {} }) } },
  };
  const exports = {};
  runInThisContext(`(function(exports, require) { ${outputText}\n})`)(exports, key => {
    assert.ok(Object.hasOwn(modules, key), key);
    return modules[key];
  });
  const previous = new Map();
  for (const [key, value] of Object.entries({
    window: { devicePixelRatio: 1 },
    requestAnimationFrame: fn => { frame = fn; return 1; }, cancelAnimationFrame() {},
    ResizeObserver: class { observe() {} disconnect() {} },
  })) {
    previous.set(key, Object.getOwnPropertyDescriptor(globalThis, key));
    Object.defineProperty(globalThis, key, { configurable: true, writable: true, value });
  }
  let unmount;
  t.after(() => {
    try { unmount?.(); } finally {
      for (const [k, desc] of previous) {
        if (desc) Object.defineProperty(globalThis, k, desc); else delete globalThis[k];
      }
    }
  });
  let mode = "private", renderMouth;
  exports.VrmStage({
    gazeRef: { current: { x: 0, y: 0, leanIn: 0, glanceMode: "user" } },
    readInteraction: () => ({ tick: 0, active: true, mouth: closed, renderMouth, mode }),
    source: { format, name: format }, performanceTrack: track, subtitle: "", waitingForSpeech: false,
  });
  unmount = mount();
  await Promise.resolve();
  return (newMode, visual) => { mode = newMode; renderMouth = visual; frame(); };
}

function skinProbes(rig) {
  const groups = { chest: ["chest", "upperChest"], shoulder: ["rightShoulder", "rightUpperArm"], head: ["head"] };
  const probes = [];
  for (const mesh of rig.root.getObjectsByProperty("isSkinnedMesh", true)) {
    const { skinIndex, skinWeight } = mesh.geometry.attributes;
    for (const [group, joints] of Object.entries(groups)) {
      const indices = joints.map(joint => mesh.skeleton.bones.indexOf(rig.vrm?.humanoid.getRawBoneNode(joint) ?? rig.bones[joint]))
        .filter(i => i >= 0);
      if (!indices.length) continue;
      for (let i = 0; i < skinIndex.count; i += 23) {
        if (indices.includes(skinIndex.getX(i)) && skinWeight.getX(i) > 0.45) probes.push({ mesh, i, group });
      }
    }
  }
  return camera => {
    rig.root.updateMatrixWorld(true);
    return probes.map(({ mesh, i, group }) => ({
      group, point: mesh.getVertexPosition(i, new THREE.Vector3()).applyMatrix4(mesh.matrixWorld).project(camera),
    }));
  };
}

for (const format of ["vrm", "pmx"]) {
  test(`VrmStage draws the ${format} sentence face, visible torso beat and 140 ms withdrawal`,
    { skip: format === "pmx" && !hasLocalPmx }, async t => {
      const rig = format === "pmx" ? await loadLocalPmx(t, "off") : await loadDefaultVrm(t);
      const p = playback(t, format), mesh = faceMesh(rig);
      const faceName = rig.vrm ? "face_happy" : "にこり";
      const headShoulderChest = ["head", "rightShoulder", "chest"];
      const project = skinProbes(rig);
      let camera, angles, drawn, measure = false;
      const render = await mountStage(t, rig, format, p.track, cam => {
        camera = cam;
        angles = headShoulderChest.map(j => rig.bones[j].quaternion.clone());
        if (measure) drawn = project(cam);
      });
      const frame = (time, mode = "private", audible = time) => { p.advance(time, audible); render(mode); };
      // Authored float32 mocap quaternions can be slightly shorter than one. angleTo()
      // assumes unit length and otherwise reports a rotation even against the identical pose.
      const deltas = () => angles.map((q, i) => q.clone().normalize().angleTo(
        rig.bones[headShoulderChest[i]].quaternion.clone().normalize()));
      const lip = rig.vrm ? "lip_a" : "あ";
      render("private", { ...closed, aa: .5, energy: .5, closed: 0 });
      const openLip = weight(mesh, lip);
      render("private", { ...closed, aa: .25, energy: .25, closed: 0 });
      assert.ok(weight(mesh, lip) > 0 && weight(mesh, lip) < openLip, "rendered release drives the actual vowel morph");
      frame(0);
      close(weight(mesh, lip), 0, "no tail on next neutral frame");
      p.phrase("neutral", 0);
      frame(0.4);
      close(weight(mesh, faceName), 0, "neutral speech has no fixed smile");
      frame(1);
      p.track.phrase(scope, "private", "注意！", 1, "happy");
      measure = true;
      frame(1.165);
      measure = false;
      const apex = deltas();
      assert.ok(apex[0] > 0.012 && apex[1] > 0.038 && apex[2] > 0.045, JSON.stringify(apex));
      assert.ok(weight(mesh, faceName) > 0.20, "wire emotion reaches VrmStage.express");
      rig.vrm?.humanoid.update();
      const rest = project(camera), pixels = { chest: 0, shoulder: 0, head: 0 };
      for (const [i, { group, point }] of drawn.entries()) {
        const other = rest[i].point;
        if ([point, other].every(v => Math.abs(v.x) < 1 && Math.abs(v.y) < 1 && Math.abs(v.z) < 1))
          pixels[group] = Math.max(pixels[group], Math.hypot((point.x - other.x) * 480, (point.y - other.y) * 360));
      }
      assert.ok(Object.values(pixels).every(px => px > 1.5), JSON.stringify(pixels));
      p.track.cancel(1);
      frame(1.235, "public", 1.165);
      const half = deltas();
      assert.ok(half.every((a, i) => a > 0 && a < apex[i]), JSON.stringify(half));
      frame(1.305, "public", 1.165);
      const residual = deltas();
      for (const [i, q] of angles.entries()) assert.ok(q.equals(rig.bones[headShoulderChest[i]].quaternion),
        headShoulderChest[i] + " did not return exactly to the authored pose");
      assert.ok(residual.every(v => v < 1e-6), JSON.stringify(residual));
      close(weight(mesh, faceName), 0, "private smile retired");
      assert.ok(weight(mesh, rig.vrm ? "face_angry" : "怒り") > 0.08, "public vigilance");
      t.diagnostic(JSON.stringify({ format, apexRadians: apex, maxProjectedPixels: pixels, residualAt140ms: residual }));
    });
}
