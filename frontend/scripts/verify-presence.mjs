import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { runInNewContext } from "node:vm";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { MMDPhysics } from "three/examples/jsm/animation/MMDPhysics.js";
import { TGALoader } from "three/examples/jsm/loaders/TGALoader.js";
import { VRMAnimationLoaderPlugin } from "@pixiv/three-vrm-animation";
import { HeldObject, cropJpeg, gazePoint, nearFace } from "../src/vision/heldObject.ts";
import { applyIdleArms, framePortrait, loadAvatar, relaxArms } from "../src/vrm/avatarRig.ts";
import { createMmdAnimationClip, VrmaPlayer } from "../src/vrm/vrmaPlayer.ts";
import { IdleBehavior } from "../src/vrm/idleBehavior.ts";
import { HoldSpeech } from "../src/audio/HoldSpeech.ts";
import { PcmPlayer } from "../src/audio/PcmPlayer.ts";
import { summarizeCutLatencies } from "../src/audio/cutMetrics.ts";
import { applyGazeCalibration, isValidCalibration, mirrorCalibration } from "../src/vision/gazeCalibration.ts";
import { isValidPmxHeader, probeLocalPmx } from "../src/vision/pmxProbe.ts";
import { CAMERA_STALE_MS, isCameraFrozen, isFreshSingleFace } from "../src/vision/cameraFreshness.ts";
import {
  CONTROL_TOKEN_STORAGE_KEY,
  readTabControlToken,
  saveTabControlToken,
  shouldDemoteController,
} from "../src/control/tabControlToken.ts";

const hasLocalLiliPmx = existsSync(new URL("../public/mmd/model.pmx", import.meta.url));

test("安静时先移一下视线，5 秒开始小动作，12 秒进入深度待机", () => {
  const idle = new IdleBehavior();
  const step = dt => idle.update(dt, false, () => 0.2);
  const light = ["glance", "tilt", "stretch"];
  assert.equal(step(0).state, "attentive");
  const early = Array.from({ length: 49 }, () => step(0.1));
  assert.ok(early.every(p => p.state === "attentive" && p.label === ""));
  assert.ok(early.some(p => Math.abs(p.eyeX) > 0.01));
  const first = step(0.2), second = step(4);
  assert.ok(light.includes(first.state) && light.includes(second.state));
  assert.notEqual(first.state, second.state);
  assert.ok(["daydream", "sway", "look_hand"].includes(step(3).state));
});

test("发呆、轻晃和看手都能被当帧打断，持续互动后重新计时", () => {
  const seen = new Set();
  for (const roll of [0.05, 0.5, 0.95]) {
    const idle = new IdleBehavior();
    const step = (dt, active) => idle.update(dt, active, () => roll);
    const neutral = step(0, false);
    const pose = step(14, false);
    seen.add(pose.state);
    assert.ok(pose.label);
    if (pose.state === "daydream") assert.ok(pose.eyeY > 0 && pose.blinkFloor >= 0.24);
    if (pose.state === "look_hand") assert.ok(pose.eyeY < 0 && pose.rightArmLift > 0 && pose.rightElbowBend > 0);
    assert.deepEqual(step(1 / 60, true), neutral);
    assert.deepEqual(step(30, true), neutral);
    assert.equal(step(4.9, false).state, "attentive");
  }
  assert.deepEqual(seen, new Set(["daydream", "sway", "look_hand"]));
});

test("安静满 20 秒才可能哈欠，张嘴和合眼有平滑的起落", () => {
  const idle = new IdleBehavior(), yawn = [];
  for (let frame = 1; frame <= 1200; frame++) {
    const p = idle.update(0.05, false, () => 0.99);
    if (p.state === "yawn") {
      assert.ok(frame * 0.05 >= 20);
      yawn.push(p);
    } else if (yawn.length) break;
  }
  assert.ok(yawn.length >= 44 && yawn.length <= 54);
  const peak = yawn.reduce((a, b) => a.mouthAdd > b.mouthAdd ? a : b);
  assert.ok(peak.mouthAdd > 0.3 && peak.blinkFloor > 0.65 && peak.headX < 0);
  assert.ok(yawn[0].mouthAdd < 0.02 && yawn.at(-1).mouthAdd < 0.02);
  assert.ok(yawn.slice(-7).some(p => p.mouthAdd === 0 && p.blinkFloor > 0.4));
});

test("松手只提交最终转写；隐私切断或旧听写回调绝不发送", () => {
  const recording = new HoldSpeech(), sent = [];
  let engine;
  class Speech {
    start() { engine = this; }
    stop() { this.stopped = true; }
    abort() { this.aborted = true; this.onend(); }
    result(text) { this.onresult({ results: [{ 0: { transcript: text }, isFinal: true }] }); }
  }
  const start = () => recording.start(Speech, text => sent.push(text), assert.fail);
  start(); engine.result("提前识别"); engine.onend();
  assert.deepEqual(sent, []);
  recording.release();
  start(); recording.release(); engine.result("松开后的终稿"); engine.onend();
  for (const alreadyReleased of [false, true]) {
    start(); const old = engine; old.result("私密暗号");
    if (alreadyReleased) recording.release();
    recording.cancel(); assert.ok(old.aborted);
    start(); old.result("迟到的私密暗号"); old.onend();
    recording.release(); engine.onend();
  }
  assert.deepEqual(sent, ["提前识别", "松开后的终稿"]);
});

test("举物满一秒才开始，消失六百毫秒结束，镜像不改变视频裁图", () => {
  const face = { originX: 220, originY: 90, width: 85, height: 100 };
  const box = { originX: 330, originY: 100, width: 76, height: 87 };
  const hit = { label: "cup", box };
  assert.ok(nearFace(box, face));
  assert.ok(!nearFace(face, face));
  assert.ok(!nearFace({ ...box, originX: 600 }, face));
  assert.equal(gazePoint(box, 640, 360, true).x, -gazePoint(box, 640, 360, false).x);
  const held = new HeldObject();
  for (const time of [0, 360, 720]) assert.equal(held.update(hit, time), undefined);
  held.update(undefined, 850);
  for (const time of [1000, 1360, 1720]) assert.equal(held.update(hit, time), undefined);
  assert.equal(held.update(hit, 2080), "begin");
  assert.equal(held.update(hit, 2440), undefined);
  assert.equal(held.update(undefined, 2800), undefined);
  assert.equal(held.expire(3039), undefined);
  assert.equal(held.expire(3040), "end");
  assert.ok(!held.active);

  const video = { videoWidth: 640, videoHeight: 360 };
  let drawn;
  const canvas = { getContext: () => ({ drawImage: (...args) => { drawn = args; } }),
    toDataURL: mime => `data:${mime};base64,amF2YQ==` };
  globalThis.document = { createElement: () => canvas };
  try {
    assert.equal(cropJpeg(video, box), "amF2YQ==");
    assert.deepEqual(drawn, [video, 330, 100, 76, 87, 0, 0, 76, 87]);
  } finally { delete globalThis.document; }
});

function pmxFixture() {
  const parts = [];
  const bytes = (...values) => parts.push(Buffer.from(values));
  function uint(value) { const buf = Buffer.alloc(4); buf.writeUInt32LE(value); parts.push(buf); }
  function floats(...values) { for (const value of values) { const buf = Buffer.alloc(4); buf.writeFloatLE(value); parts.push(buf); } }
  function text(value) { const buf = Buffer.from(value, "utf16le"); uint(buf.length); parts.push(buf); }
  parts.push(Buffer.from("PMX "));
  floats(2); bytes(8, 0, 0, 1, 1, 1, 1, 1, 1);
  for (const value of ["人形", "", "", ""]) text(value);
  uint(3);
  for (const vertex of [[-1, 0, 0], [1, 0, 0], [0, 17, 0]]) {
    floats(...vertex, 0, 0, -1, 0, 0); bytes(0, 0); floats(1);
  }
  uint(3); bytes(0, 1, 2); uint(0); uint(0);
  const joints = [["上半身", 255, 0, 0], ["上半身２", 0, 0, 10], ["首", 1, 0, 14], ["头", 2, 0, 15],
    ["左腕", 1, 2, 13], ["左肘", 4, 5, 13], ["右上臂", 1, -2, 13], ["右肘", 6, -5, 13],
    ["左目", 3, 0.3, 16], ["右眼", 3, -0.3, 16]];
  uint(joints.length);
  for (const [name, parent, x, y] of joints) {
    text(name); text(""); floats(x, y, 0); bytes(parent); uint(0); bytes(0, 0); floats(0, 1, 0);
  }
  uint(2);
  for (const name of ["A", "まばたき"]) { text(name); text(""); bytes(1, 1); uint(1); bytes(2); floats(0, 0.1, 0); }
  uint(0); uint(0); uint(0);
  return Buffer.concat(parts);
}

function checkIdleReach(avatar) {
  const { rightUpperArm: arm, rightLowerArm: elbow } = avatar.bones;
  const armRest = arm.quaternion.clone(), elbowRest = elbow.quaternion.clone();
  const before = elbow.getWorldPosition(new THREE.Vector3());
  applyIdleArms(avatar, 0, 0.28, 0.62);
  const raised = elbow.getWorldPosition(new THREE.Vector3());
  assert.ok(raised.z > before.z && raised.y > before.y);
  assert.ok(Math.abs(raised.x - before.x) < 1e-5);
  assert.ok(elbow.quaternion.angleTo(elbowRest) > 0.6);
  applyIdleArms(avatar, 0, 0, 0);
  assert.ok(arm.quaternion.equals(armRest) && elbow.quaternion.equals(elbowRest));
}

test("真实 PMX 字节经过 Three MMDLoader，骨骼、垂手、表情和镜头均可驱动", async () => {
  globalThis.ProgressEvent ??= class extends Event {};
  const url = `data:application/octet-stream;base64,${pmxFixture().toString("base64")}`;
  const avatar = await loadAvatar({ url, name: "测试骨架", format: "pmx" }, new THREE.Object3D());
  assert.equal(Object.keys(avatar.bones).length, 10);
  relaxArms(avatar);
  for (const side of ["left", "right"]) {
    const shoulder = avatar.bones[`${side}UpperArm`].getWorldPosition(new THREE.Vector3());
    const elbow = avatar.bones[`${side}LowerArm`].getWorldPosition(new THREE.Vector3());
    assert.ok(elbow.y < shoulder.y - 2.5);
  }
  avatar.express(0.7, 0.5, 0);
  assert.deepEqual(avatar.root.morphTargetInfluences, [0.7, 0.5]);
  avatar.express(-0.5, 1.2, 2);
  assert.deepEqual(avatar.root.morphTargetInfluences, [0, 1]);
  checkIdleReach(avatar);
  const camera = new THREE.PerspectiveCamera(28, 1.6);
  const portrait = framePortrait(avatar, camera);
  assert.ok(portrait.height >= 17 && portrait.height < 17.3);
  assert.equal(portrait.head.y, 15);
  assert.ok(camera.position.y < portrait.head.y && camera.position.z > 0 && camera.far > camera.position.z);
});

function stubVrmTextures(t) {
  globalThis.ProgressEvent ??= class extends Event {};
  globalThis.self = globalThis;
  globalThis.createImageBitmap = async () => ({ width: 1, height: 1, close() {} });
  t.after(() => { delete globalThis.createImageBitmap; delete globalThis.self; });
}

test("仓库自带的 VRM 1.0 经真实加载器解析、取景和更新骨架（不渲染贴图）", async t => {
  stubVrmTextures(t);
  const file = await readFile(new URL("../public/avatar.vrm", import.meta.url));
  const json = JSON.parse(file.toString("utf8", 20, 20 + file.readUInt32LE(12)));
  assert.equal(json.extensions.VRMC_vrm.specVersion, "1.0");
  const url = `data:model/gltf-binary;base64,${file.toString("base64")}`;
  const avatar = await loadAvatar({ url, name: "Seed-san", format: "vrm" }, new THREE.Object3D());
  relaxArms(avatar);
  assert.ok(avatar.bones.leftShoulder && avatar.bones.rightShoulder);
  checkIdleReach(avatar);
  avatar.express(0.5, 1, 0.12);
  avatar.update(1 / 60);
  const face = avatar.root.getObjectsByProperty("isSkinnedMesh", true)
    .find(mesh => mesh.morphTargetDictionary?.face_happy !== undefined);
  assert.equal(face.morphTargetInfluences[face.morphTargetDictionary.face_happy], 0.12);
  const { height, head } = framePortrait(avatar, new THREE.PerspectiveCamera(28, 1.6));
  assert.ok(height > 1 && height < 2.5 && head.y > height * 0.7);
  const arm = avatar.bones.rightUpperArm, before = arm.quaternion.clone();
  const player = await loadBundledPlayer(t, avatar.vrm);
  assert.equal(player.update(1, true).state, "idle_loop");
  assert.ok(before.angleTo(arm.quaternion) > 0.01);
});

const clipNames = ["idle_loop", "Thinking", "LookAround", "Relax", "Sleepy", "Blush"];
const vrmaFile = name => readFile(new URL(`../public/animations/${name}.vrma`, import.meta.url));

async function loadBundledPlayer(t, target) {
  const urls = new Map();
  for (const name of clipNames) {
    const file = await vrmaFile(name);
    urls.set(`/animations/${name}.vrma`, `data:model/gltf-binary;base64,${file.toString("base64")}`);
  }
  t.mock.method(THREE.DefaultLoadingManager, "resolveURL", url => urls.get(url) ?? url);
  const player = VrmaPlayer.load(target);
  t.after(() => player.dispose());
  await t.waitFor(() => assert.equal(player.mixer.stats.actions.total, clipNames.length), { timeout: 5000 });
  return player;
}

async function loadLili(t) {
  globalThis.ProgressEvent ??= class extends Event {};
  for (const loader of [THREE.TextureLoader, TGALoader]) {
    t.mock.method(loader.prototype, "load", () => new THREE.Texture());
  }
  const file = await readFile(new URL("../public/mmd/model.pmx", import.meta.url));
  const url = URL.createObjectURL(new Blob([file]));
  t.after(() => URL.revokeObjectURL(url));
  return loadAvatar({ url, name: "鸣潮 · 莉莉", format: "pmx" }, new THREE.Object3D());
}

test("莉莉原版 PMX 绑定六段动捕，待机时双臂垂在躯干外，互动当帧打断托腮", { skip: !hasLocalLiliPmx }, async t => {
  const rig = await loadLili(t);
  const mesh = rig.root, { skeleton } = mesh;
  const bone = name => skeleton.getBoneByName(name);
  const position = name => bone(name).getWorldPosition(new THREE.Vector3());
  const feet = ["左足首", "右足首"].map(position);
  relaxArms(rig);
  // The files may finish loading after the stage has already lowered the arms.
  const clips = new Map();
  const loader = new GLTFLoader().register(parser => new VRMAnimationLoaderPlugin(parser));
  for (const name of clipNames) {
    const file = await vrmaFile(name);
    const gltf = await loader.parseAsync(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength), "");
    const clip = createMmdAnimationClip(gltf.userData.vrmAnimations[0], mesh);
    clips.set(name, clip);
    const bound = new Set();
    for (const track of clip.tracks) {
      const binding = THREE.PropertyBinding.create(mesh, track.name);
      binding.bind();
      assert.ok(binding.targetObject?.isBone && binding.resolvedProperty === binding.targetObject.quaternion, track.name);
      bound.add(binding.targetObject.name);
    }
    const names = ["上半身", "上半身2", "首", "左肩", "右肩", "左腕", "右腕", "左ひじ", "右ひじ", "左手首", "右手首"];
    if (name === "idle_loop") names.push("上半身1");
    else {
      names.push("頭");
      for (const side of ["左", "右"]) {
        for (const finger of ["親指", "人指", "中指", "薬指", "小指"]) {
          for (const n of finger === "親指" ? "０１２" : "１２３") names.push(side + finger + n);
        }
      }
    }
    assert.deepEqual(bound, new Set(names), name);
  }
  const idle = clips.get("idle_loop"), thinking = clips.get("Thinking");
  assert.ok(Math.abs(idle.duration - 10.38) < 0.02 && Math.abs(thinking.duration - 3.93) < 0.02);

  const player = new VrmaPlayer(mesh);
  t.after(() => player.dispose());
  player.addClip("Thinking", thinking);
  assert.equal(player.update(0.1, false), undefined);
  player.addClip("idle_loop", idle);
  for (let frame = 0; frame < Math.ceil(idle.duration * 60); frame++) {
    player.update(1 / 60, true);
    for (const [side, sign] of [["左", 1], ["右", -1]]) {
      const shoulder = position(side + "腕"), elbow = position(side + "ひじ"), wrist = position(side + "手首");
      const torso = bone("上半身2");
      assert.ok(shoulder.y - elbow.y > 0.7 * shoulder.distanceTo(elbow), side + "上臂自然下垂");
      assert.ok(elbow.y - wrist.y > 0.6 * elbow.distanceTo(wrist), side + "前臂自然下垂");
      for (const point of [elbow, wrist]) assert.ok(sign * torso.worldToLocal(point).x > 1.05, side + "手臂在躯干外");
    }
  }
  assert.equal(player.update(4.99, false).state, "idle_loop");
  const before = rig.bones.rightUpperArm.quaternion.clone();
  assert.equal(player.update(0.02, false).label, "托腮思考");
  assert.equal(player.update(0.9, false).isHabit, true);
  assert.ok(before.angleTo(rig.bones.rightUpperArm.quaternion) > 0.05);
  assert.ok(bone("右人指１").quaternion.angleTo(new THREE.Quaternion()) > 0.02);
  rig.express(0.4, 0.25, 0.12);
  rig.update(1 / 60);
  assert.equal(player.update(0, true).state, "idle_loop");
  assert.equal(player.update(10, true).isHabit, false);
  assert.equal(player.update(4.99, false).state, "idle_loop");
  assert.deepEqual(["左足首", "右足首"].map(position), feet);
});

async function serveAmmo(t, wasmBytes) {
  const libs = new URL("../public/libs/", import.meta.url);
  const glue = await readFile(new URL("ammo.wasm.js", libs), "utf8");
  const requests = [];
  const fetchAsset = globalThis.fetch;
  t.mock.method(globalThis, "fetch", async (path, options) => {
    if (path !== "/libs/ammo.wasm.wasm") return fetchAsset(path, options);
    requests.push(path);
    const bytes = wasmBytes ?? await readFile(new URL("ammo.wasm.wasm", libs));
    return new Response(bytes, { headers: { "Content-Type": "application/wasm" } });
  });
  globalThis.window = globalThis;
  globalThis.document = {
    createElement: () => ({}),
    head: { appendChild(script) {
      requests.push(script.src);
      globalThis.Ammo = runInNewContext(glue + "\nAmmo", {
        window: {}, document: { currentScript: { src: script.src } }, console, WebAssembly, fetch,
      });
      script.onload();
    } },
  };
  t.after(() => { delete globalThis.window; delete globalThis.document; delete globalThis.Ammo; });
  return requests;
}

test("WASM 文件损坏时莉莉仍能加载并播放待机", { skip: !hasLocalLiliPmx }, async t => {
  await serveAmmo(t, new Uint8Array([0]));
  const rig = await loadLili(t);
  t.after(() => rig.dispose());
  const arm = rig.bones.rightUpperArm, rest = arm.quaternion.clone();
  const player = await loadBundledPlayer(t, rig.root);
  player.update(1, true);
  rig.update(1 / 60);
  assert.ok(rest.angleTo(arm.quaternion) > 0.1);
});

test("莉莉的刚体跟随当帧动捕和转头，头发、纱、袖和裙摆由真实 Ammo WASM 驱动", { skip: !hasLocalLiliPmx }, async t => {
  const requests = await serveAmmo(t);
  let physics;
  const step = MMDPhysics.prototype.update;
  t.mock.method(MMDPhysics.prototype, "update", function (dt) {
    physics = this;
    assert.ok(dt <= 1 / 30);
    return step.call(this, dt);
  });
  const rig = await loadLili(t);
  relaxArms(rig);
  const mesh = rig.root, player = await loadBundledPlayer(t, mesh);
  const cloth = ["Bone_Hair013_L", "头纱_10_3", "左袖AA_0_3", "スカート_0_10"].map(name => mesh.skeleton.getBoneByName(name));
  const bind = cloth.map(bone => bone.quaternion.clone());
  for (let i = 0; i < 30; i++) {
    player.update(1 / 60, true);
    rig.bones.head.rotation.y = 0.25;
    rig.update(i === 0 ? 0.2 : 1 / 60);
  }
  assert.deepEqual(requests, ["/libs/ammo.wasm.js", "/libs/ammo.wasm.wasm"]);
  const mmd = mesh.geometry.userData.MMD;
  assert.equal(physics.bodies.length, mmd.rigidBodies.length);
  assert.equal(physics.constraints.length, mmd.constraints.length);
  const dispatcher = physics.world.getDispatcher();
  const manifolds = Array.from({ length: dispatcher.getNumManifolds() }, (_, i) => dispatcher.getManifoldByIndexInternal(i));
  assert.ok(manifolds.some(pair => pair.getNumContacts() > 0));
  for (const [i, bone] of cloth.entries()) assert.ok(bone.quaternion.angleTo(bind[i]) > 0.005, bone.name);
  for (const name of ["頭", "左腕", "右ひじ"]) {
    const { body, bone, params } = physics.bodies.find(b => b.params.name === name);
    const origin = body.getCenterOfMassTransform().getOrigin();
    const expected = bone.localToWorld(new THREE.Vector3(...params.position));
    assert.ok(expected.distanceTo(new THREE.Vector3(origin.x(), origin.y(), origin.z())) < 1e-4, name);
  }
  rig.dispose();
  for (const type of ["btDiscreteDynamicsWorld", "btRigidBody", "btGeneric6DofSpringConstraint", "btRigidBodyConstructionInfo"]) {
    assert.equal(Object.keys(Ammo.getCache(Ammo[type])).length, 0, type);
  }
});

test("动捕淡入途中唤醒保留当前权重，自主动作之间留出喘息时间且不连播同一动作", () => {
  const root = new THREE.Object3D(), player = new VrmaPlayer(root);
  const step = (dt, active = false) => player.update(dt, active, () => 0);
  for (const [name, x] of [["idle_loop", 0], ["Relax", 1], ["Sleepy", 2]]) {
    player.addClip(name, new THREE.AnimationClip(name, 2, [
      new THREE.NumberKeyframeTrack(".position[x]", [0, 2], [x, x]),
    ]));
  }
  assert.equal(step(4.99).state, "idle_loop");
  assert.ok(step(0.02).happyAdd > 0);
  step(0.22);
  assert.ok(Math.abs(root.position.x - 0.4) < 0.001);
  assert.equal(step(0, true).isHabit, false);
  assert.ok(Math.abs(root.position.x - 0.4) < 0.001);
  step(0.15, true);
  assert.ok(Math.abs(root.position.x - 0.2) < 0.001);
  step(0.16, true);
  assert.equal(root.position.x, 0);
  assert.equal(step(4.99).state, "idle_loop");
  assert.equal(step(0.02).blinkFloor, 0.25);
  assert.equal(step(1.99).state, "Sleepy");
  assert.equal(step(0.02).state, "idle_loop");
  assert.equal(step(1.49).state, "idle_loop");
  assert.equal(step(0.02).state, "Relax");
  player.dispose();
  assert.equal(player.mixer.stats.actions.total, 0);
});

test("左中右三点视线校准支持偏移摄像头分段映射、防错校验与镜像联动", () => {
  const cal = { leftX: -0.1, centerX: 0.25, rightX: 0.6, centerY: 0.18 };
  assert.ok(isValidCalibration(cal));
  assert.ok(!isValidCalibration({ leftX: 0.2, centerX: 0.21, rightX: 0.6, centerY: 0 }));
  assert.ok(!isValidCalibration({ leftX: 0.6, centerX: 0.25, rightX: -0.1, centerY: 0 }));

  assert.deepEqual(applyGazeCalibration(0.25, 0.18, cal), { x: 0, y: 0 });
  assert.deepEqual(applyGazeCalibration(-0.1, 0.18, cal), { x: -0.85, y: 0 });
  assert.deepEqual(applyGazeCalibration(0.6, 0.18, cal), { x: 0.85, y: 0 });
  assert.equal(applyGazeCalibration(1.5, 0.18, cal).x, 1);

  const mirrored = mirrorCalibration(cal);
  assert.ok(isValidCalibration(mirrored));
  assert.deepEqual(applyGazeCalibration(-0.25, 0.18, mirrored), { x: 0, y: 0 });
  assert.deepEqual(applyGazeCalibration(0.1, 0.18, mirrored), { x: 0.85, y: 0 });
  assert.deepEqual(applyGazeCalibration(-0.6, 0.18, mirrored), { x: -0.85, y: 0 });
});

test("停声延迟统计正确计算 30 次采样的 P50/P95 与含淡出上限", () => {
  assert.equal(summarizeCutLatencies([]), null);
  const samples = Array.from({ length: 30 }, (_, i) => Number((0.4 + i * 0.1).toFixed(2)));
  const summary = summarizeCutLatencies(samples);
  assert.ok(summary);
  assert.equal(summary.count, 30);
  assert.equal(summary.min, 0.4);
  assert.equal(summary.p50, 1.8);
  assert.equal(summary.p95, 3.2);
  assert.equal(summary.max, 3.3);
  assert.equal(summary.fadeZeroP95, 23.2);
});

test("PcmPlayer 独立 GainNode 淡出不被后续公开句解除，且乱序完成正确推进前缀、挂起时不假亮字幕", async () => {
  const starts = [], acks = [], sources = [], gains = [];
  let ctxState = "suspended";
  let resolveResume;
  const resumePromise = new Promise(resolve => { resolveResume = resolve; });
  const prevAudio = globalThis.AudioContext;
  globalThis.AudioContext = class {
    currentTime = 0;
    destination = {};
    get state() { return ctxState; }
    resume() { return resumePromise; }
    close() { return Promise.resolve(); }
    createGain() {
      const g = {
        cancelled: false, rampedToZero: false, disconnected: false,
        connect() {},
        disconnect() { this.disconnected = true; },
        gain: {
          value: 1,
          cancelScheduledValues() { g.cancelled = true; },
          setValueAtTime(v) { this.value = v; },
          linearRampToValueAtTime(v) { if (v === 0) g.rampedToZero = true; },
        },
      };
      gains.push(g);
      return g;
    }
    createAnalyser() { return { fftSize: 256, frequencyBinCount: 128, connect() {}, getByteTimeDomainData() {} }; }
    createBuffer(_c, n, s) { return { duration: n / s, copyToChannel() {} }; }
    createBufferSource() {
      const n = {
        handlers: [],
        connect() {}, start() {}, stop() {},
        addEventListener(_k, f) { this.handlers.push(f); },
        finish() { this.onended?.(); this.handlers.forEach(f => f()); },
      };
      sources.push(n);
      return n;
    }
  };
  try {
    const player = new PcmPlayer(a => acks.push(a.segment_id), (_e, _t, seg) => starts.push(seg));
    const pcm = Buffer.alloc(1600).toString("base64");
    for (const [id, hz] of [[1, 32000], [2, 24000]]) {
      player.beginSegment(1, 1, id);
      player.enqueuePcmBase64(1, 1, id, pcm, hz);
      player.markSegmentEnd(1, 1, id);
    }
    // While AudioContext is suspended, subtitles must not falsely fire
    assert.deepEqual(starts, []);
    ctxState = "running";
    resolveResume();
    await Promise.resolve();
    await Promise.resolve();
    assert.ok(starts.includes(1));

    // Out-of-order completion: segment 2 finishes before segment 1 -> contiguous prefix must advance to 2
    sources[1].finish();
    sources[0].finish();
    assert.deepEqual(acks, [2, 1]);
    const privateGain = gains[0];
    const cut = player.instantPrivacyCutoff();
    assert.equal(cut.lastFullSegmentId, 2);
    assert.equal(privateGain.rampedToZero, true);

    // Starting a new public turn immediately must allocate a NEW GainNode and never re-open privateGain
    privateGain.cancelled = false;
    player.beginSegment(2, 2, 1);
    assert.equal(gains.length, 2);
    assert.equal(privateGain.cancelled, false);

    // stopActive() immediately stops ongoing audio on barge-in or turn.error
    player.enqueuePcmBase64(2, 2, 1, pcm, 24000);
    assert.equal(player.isPlaying, true);
    player.stopActive();
    assert.equal(player.isPlaying, false);
    assert.equal(gains[1].disconnected, true);
    player.dispose();
  } finally {
    globalThis.AudioContext = prevAudio;
  }
});

test("本地 PMX 探针拒绝 SPA 200 text/html 回退页，只放行合法 PMX 魔数", async () => {
  const htmlBytes = new TextEncoder().encode("<!doctype html><html></html>");
  const pmxBytes = new Uint8Array([0x50, 0x4d, 0x58, 0x20, 0x00, 0x00]);
  assert.equal(isValidPmxHeader(htmlBytes, "text/html; charset=utf-8"), false);
  assert.equal(isValidPmxHeader(pmxBytes, "text/html"), false);
  assert.equal(isValidPmxHeader(pmxBytes, "application/octet-stream"), true);

  const spaFakeFetch = async () => new Response(htmlBytes, { status: 200, headers: { "Content-Type": "text/html" } });
  const notFoundFetch = async () => new Response("Not Found", { status: 404 });
  const validPmxFetch = async () => new Response(pmxBytes, { status: 200, headers: { "Content-Type": "application/octet-stream" } });

  assert.equal(await probeLocalPmx("/mmd/model.pmx", spaFakeFetch), false);
  assert.equal(await probeLocalPmx("/mmd/model.pmx", notFoundFetch), false);
  assert.equal(await probeLocalPmx("/mmd/model.pmx", validPmxFetch), true);
});

test("PcmPlayer 停轮后保留作废 turn 下界，拦截迟到旧轮 segment/chunk 并放行新轮", async () => {
  const prevAudioCtx = globalThis.AudioContext;
  class TinyCtx {
    state = "running";
    currentTime = 0;
    createAnalyser() { return { fftSize: 256, frequencyBinCount: 128, connect() {}, getByteTimeDomainData() {} }; }
    createGain() { return { gain: { value: 1, setValueAtTime() {}, linearRampToValueAtTime() {}, cancelScheduledValues() {} }, connect() {}, disconnect() {} }; }
    createBuffer(ch, len, rate) { return { duration: len / rate, copyToChannel() {} }; }
    createBufferSource() { return { buffer: null, onended: null, connect() {}, start() {}, stop() {}, addEventListener() {} }; }
    async close() {}
  }
  globalThis.AudioContext = TinyCtx;
  try {
    const player = new PcmPlayer();
    const pcmChunk = Buffer.from(new Int16Array(480).buffer).toString("base64");
    assert.equal(player.beginSegment(1, 5, 1), true);
    assert.equal(player.enqueuePcmBase64(1, 5, 1, pcmChunk, 24000), true);

    // User barges in -> stopActive invalidates through turn 5
    player.stopActive(5);
    assert.equal(player.currentTurnId, 0);
    assert.equal(player.invalidatedThroughTurnId, 5);

    // Late segment.begin / audio.chunk from turn 5 MUST be rejected even before turn 6 arrives
    assert.equal(player.beginSegment(1, 5, 2), false);
    assert.equal(player.enqueuePcmBase64(1, 5, 2, pcmChunk, 24000), false);
    assert.equal(player.beginSegment(1, 4, 1), false);

    // New turn 6 is cleanly accepted
    assert.equal(player.beginSegment(1, 6, 1), true);
    assert.equal(player.enqueuePcmBase64(1, 6, 1, pcmChunk, 24000), true);
    player.dispose();
  } finally {
    globalThis.AudioContext = prevAudioCtx;
  }
});

test("摄像头冻结或未连续单人帧时禁止恢复私聊，连续新鲜单人帧才放行", async () => {
  const now = 10_000;
  // Frozen frame (older than CAMERA_STALE_MS) MUST be rejected even if faceCount stayed 1
  assert.equal(isCameraFrozen(true, now - CAMERA_STALE_MS - 50, now), true);
  assert.equal(
    isFreshSingleFace({
      cameraOn: true,
      faceCount: 1,
      lastValidFrameAt: now - CAMERA_STALE_MS - 50,
      consecutiveSingleFace: 5,
      cameraStale: false,
      nowMs: now,
    }),
    false
  );
  // Fewer than 3 consecutive single-face frames MUST be rejected
  assert.equal(
    isFreshSingleFace({
      cameraOn: true,
      faceCount: 1,
      lastValidFrameAt: now - 100,
      consecutiveSingleFace: 2,
      cameraStale: false,
      nowMs: now,
    }),
    false
  );
  // Fresh >= 3 consecutive single-face frames passes
  assert.equal(
    isFreshSingleFace({
      cameraOn: true,
      faceCount: 1,
      lastValidFrameAt: now - 100,
      consecutiveSingleFace: 3,
      cameraStale: false,
      nowMs: now,
    }),
    true
  );
});

test("同浏览器双页隔离 sessionStorage：新页 B 不认领不挤占在线主控 A，降级立即停声清私密UI，同页刷新可恢复", () => {
  const makeStorage = () => {
    const map = new Map();
    return {
      getItem: (k) => (map.has(k) ? map.get(k) : null),
      setItem: (k, v) => map.set(k, String(v)),
      removeItem: (k) => map.delete(k),
    };
  };

  // Same browser shares localStorage across tabs, while each tab has its own isolated sessionStorage
  const sharedLocal = makeStorage();
  sharedLocal.setItem(CONTROL_TOKEN_STORAGE_KEY, "legacy-leaked-token");
  const tabASession = makeStorage();
  const tabBSession = makeStorage();

  // Tab A pairs and saves control_token -> must ONLY go to tabASession, NEVER sharedLocal
  saveTabControlToken("ctl-tab-a-secret", tabASession, sharedLocal);
  assert.equal(sharedLocal.getItem(CONTROL_TOKEN_STORAGE_KEY), null);
  assert.equal(readTabControlToken(tabASession, sharedLocal), "ctl-tab-a-secret");

  // Sibling Tab B opens in the same browser -> reads empty token, NEVER auto-claims A's token
  assert.equal(readTabControlToken(tabBSession, sharedLocal), "");

  // Same-tab refresh on Tab A keeps tabASession -> recovers token seamlessly
  assert.equal(readTabControlToken(tabASession, sharedLocal), "ctl-tab-a-secret");

  // Demotion (is_controller: true -> false) triggers immediate stop + private UI purge
  assert.equal(
    shouldDemoteController({ prevIsController: true, nextIsController: false, nextMode: "private" }),
    true
  );
  assert.equal(
    shouldDemoteController({ prevIsController: true, nextIsController: false, nextMode: "public" }),
    true
  );
  assert.equal(
    shouldDemoteController({ prevIsController: false, nextIsController: false, nextMode: "public" }),
    false
  );
});
