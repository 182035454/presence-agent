import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { MMDPhysics } from "three/examples/jsm/animation/MMDPhysics.js";
import { VRMAnimationLoaderPlugin } from "@pixiv/three-vrm-animation";
import { HeldObject, cropJpeg, gazePoint, nearFace } from "../src/vision/heldObject.ts";
import { applyIdleArms, framePortrait, loadAvatar, relaxArms } from "../src/vrm/avatarRig.ts";
import { createMmdAnimationClip, VrmaPlayer } from "../src/vrm/vrmaPlayer.ts";
import { FirstSpeechWait } from "../src/audio/firstSpeechWait.ts";
import { selectPortraitBodies } from "../src/vrm/pmxPhysicsProfile.ts";
import { IdleBehavior } from "../src/vrm/idleBehavior.ts";
import { HoldSpeech } from "../src/audio/HoldSpeech.ts";
import { PcmPlayer } from "../src/audio/PcmPlayer.ts";
import { TurnPerformance } from "../src/audio/turnPerformance.ts";
import { MicroActing } from "../src/vrm/microActing.ts";
import { VRM_MOUTH, PMX_MOUTH, mouthWeights } from "../src/audio/lipSyncEngine.ts";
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

import {
  clipNames, vrmaFile, hasLocalPmx, loadLocalPmx, loadBundledPlayer,
  serveAmmo, stubVrmTextures, nativeCounts,
} from "./pmx-node-fixture.mjs";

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

test("举物满一秒才开始，两次推理相隔 900ms 仍连续，超过 1200ms 才过期", () => {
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
  assert.equal(held.expire(3340), undefined);
  assert.equal(held.active, true);
  assert.equal(held.update(hit, 3340), undefined);
  assert.equal(held.expire(4540), undefined);
  assert.equal(held.expire(4541), "end");
  assert.ok(!held.active);
  assert.equal(held.update(hit, 5000), undefined);
  assert.equal(held.update(hit, 5900), undefined);
  assert.equal(held.update(hit, 6800), "begin");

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

test("仓库自带的 VRM 1.0 经真实加载器解析、取景和更新骨架（不渲染贴图）", async t => {
  stubVrmTextures(t);
  const file = await readFile(new URL("../public/avatar.vrm", import.meta.url));
  const json = JSON.parse(file.toString("utf8", 20, 20 + file.readUInt32LE(12)));
  assert.equal(json.extensions.VRMC_vrm.specVersion, "1.0");
  const url = `data:model/gltf-binary;base64,${file.toString("base64")}`;
  const avatar = await loadAvatar({ url, name: "默认 VRM", format: "vrm" }, new THREE.Object3D());
  relaxArms(avatar);
  assert.equal(avatar.physicsStats, undefined);
  const faceManager = avatar.vrm.expressionManager;
  const neutral = { aa: 0, ih: 0, ou: 0, ee: 0, oh: 0, energy: 0.8, closed: 0, activeEpoch: 1, activeTurnId: 1 };
  for (const vowel of Object.values(VRM_MOUTH)) {
    avatar.express({ ...neutral, [vowel]: 0.4 }, 0, 0);
    avatar.update(1 / 60);
    const expression = faceManager.getExpression(vowel);
    assert.equal(expression.weight, 0.52);
    assert.ok(expression.binds.some(bind => bind.primitives?.some(mesh => mesh.morphTargetInfluences[bind.index] > 0.01)), vowel);
  }
  assert.ok(avatar.bones.leftShoulder && avatar.bones.rightShoulder);
  checkIdleReach(avatar);
  avatar.express(0.5, 1, 0.12);
  avatar.update(1 / 60);
  const face = avatar.root.getObjectsByProperty("isSkinnedMesh", true)
    .find(mesh => mesh.morphTargetDictionary?.face_happy !== undefined);
  assert.equal(face.morphTargetInfluences[face.morphTargetDictionary.face_happy], 0.12);
  const vrmCamera = new THREE.PerspectiveCamera(28, 1.6);
  const { height, head, orbit } = framePortrait(avatar, vrmCamera);
  assert.ok(orbit < -0.12 && orbit >= -THREE.MathUtils.degToRad(12));
  const straight = vrmCamera.clone();
  const distance = Math.hypot(vrmCamera.position.x-head.x, vrmCamera.position.z-head.z);
  straight.position.set(head.x,vrmCamera.position.y,head.z+distance);
  straight.lookAt(head.x,straight.position.y,head.z);straight.updateMatrixWorld(true);
  const gear = avatar.root.getObjectByName("robo_arm_1"), probe = new THREE.Vector3();
  function outerEdge(camera) {
    let x = -Infinity;
    for(let i=0;i<gear.geometry.attributes.position.count;i++){
      gear.getVertexPosition(i,probe).applyMatrix4(gear.matrixWorld).project(camera);
      if(Math.abs(probe.y)<1) x=Math.max(x,probe.x);
    }
    return x;
  }
  assert.ok(outerEdge(vrmCamera) < outerEdge(straight)-.08);

  const wrist = avatar.bones.rightHand.getWorldPosition(new THREE.Vector3()).project(vrmCamera);
  assert.ok(wrist.y < -1, "Default VRM forearm attachment stays below the portrait");
  checkRenderedVowels(avatar, "vrm");
  assert.ok(height > 1 && height < 2.5 && head.y > height * 0.7);
  const arm = avatar.bones.rightUpperArm, before = arm.quaternion.clone();
  const player = await loadBundledPlayer(t, avatar.vrm);
  assert.equal(player.update(1, true).state, "idle_loop");
  assert.ok(before.angleTo(arm.quaternion) > 0.01);
});

function checkRenderedVowels(rig, format) {
  const vowels = { aa: "あ", ih: "い", ou: "う", ee: "え", oh: "お" };
  const neutral = { aa:0, ih:0, ou:0, ee:0, oh:0, closed:0, energy:0 };
  for (const key of Object.keys(vowels)) {
    rig.express({ ...neutral, [key]:0.38 }, 0, 0);
    rig.update(0);
    const weights = Object.keys(vowels).map(k => format === "vrm" ? rig.vrm.expressionManager.getValue(k) :
      rig.root.morphTargetInfluences[rig.root.morphTargetDictionary[vowels[k]]]);
    assert.ok(weights[Object.keys(vowels).indexOf(key)] >= (format==="pmx" ? .60 : .48));
    assert.equal(weights.filter(x => x>0).length,1);
  }
  rig.express(neutral, 0, 0);
}

test("本地 PMX 绑定六段动捕，待机时双臂垂在躯干外，互动当帧打断托腮", { skip: !hasLocalPmx }, async t => {
  const rig = await loadLocalPmx(t);
  checkRenderedVowels(rig,"pmx");
  const mesh = rig.root, { skeleton } = mesh;
  const vowels = { aa: 0.1, ih: 0.2, ou: 0.3, ee: 0.15, oh: 0.25, energy: 1, closed: 0, activeEpoch: 1, activeTurnId: 1 };
  rig.express(vowels, 0.25, 0);
  const expected = mouthWeights(vowels, "pmx");
  for (const name of Object.values(PMX_MOUTH)) {
    assert.equal(mesh.morphTargetInfluences[mesh.morphTargetDictionary[name]], expected[name], name);
  }
  rig.express(0.5, 0, 0);
  assert.equal(mesh.morphTargetInfluences[mesh.morphTargetDictionary["あ"]], 0.5);
  assert.equal(mesh.morphTargetInfluences[mesh.morphTargetDictionary["お"]], 0);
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
  assert.equal(player.update(0.02, false).label, "安静思考");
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

test("WASM 文件损坏时本地模型仍能加载并播放待机", { skip: !hasLocalPmx }, async t => {
  const requests = await serveAmmo(t, new Uint8Array([0]));
  const rig = await loadLocalPmx(t);
  t.after(() => rig.dispose());
  assert.deepEqual(requests, ["/libs/ammo.wasm.js", "/libs/ammo.wasm.wasm"]);
  assert.equal(rig.physicsStats.profile, "off");
  const arm = rig.bones.rightUpperArm, rest = arm.quaternion.clone();
  const player = await loadBundledPlayer(t, rig.root);
  player.update(1, true);
  rig.update(1 / 60);
  assert.ok(rest.angleTo(arm.quaternion) > 0.1);
});

test("PMX 关闭物理不请求 Ammo，原版模型仍可播放待机", { skip: !hasLocalPmx }, async t => {
  const requests = await serveAmmo(t);
  const rig = await loadLocalPmx(t, "off");
  t.after(() => rig.dispose());
  const { totalRigidBodies, totalConstraints, ...off } = rig.physicsStats;
  assert.equal(totalRigidBodies, rig.root.geometry.userData.MMD.rigidBodies.length);
  assert.equal(totalConstraints, rig.root.geometry.userData.MMD.constraints.length);
  assert.deepEqual(off, { profile: "off", activeRigidBodies: 0, dynamicRigidBodies: 0, activeConstraints: 0 });
  const rest = rig.bones.rightUpperArm.quaternion.clone();
  const player = await loadBundledPlayer(t, rig.root);
  assert.equal(player.update(1, true).state, "idle_loop");
  rig.update(1 / 60);
  assert.ok(rest.angleTo(rig.bones.rightUpperArm.quaternion) > 0.1);
  assert.deepEqual(requests, []);
});

test("近景裁剪用绑定位置和约束连通性，保留腕部挂件，丢弃悬空链并重排约束索引", () => {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute([0, 0, 0, 0, 20, 0], 3));
  const mesh = new THREE.SkinnedMesh(geometry), bones = [];
  function bone(name, parent, y) {
    const b = new THREE.Bone();
    b.name = name; b.position.y = y; parent.add(b); bones.push(b); return b;
  }
  const root = bone("base", mesh, 0), head = bone("head", root, 17);
  bone("A", head, -1); bone("B", root, 15); bone("C", root, 14.9); bone("D", head, -13);
  const hand = bone("leftHand", root, 10);
  bone("E", hand, -0.5);
  mesh.updateMatrixWorld(true); mesh.bind(new THREE.Skeleton(bones));
  const rigidBodies = [3, 2, 1, 4, 5, 7, 6].map(boneIndex => ({ boneIndex,
    type: [1, 6].includes(boneIndex) ? 0 : 1, position: [0, 0, 0] }));
  const constraints = [[0, 3], [2, 1], [1, 4], [4, 3], [5, 6], [1, 1], [2, 99]]
    .map(([rigidBodyIndex1, rigidBodyIndex2]) => ({ rigidBodyIndex1, rigidBodyIndex2 }));
  const source = { rigidBodies, constraints }, original = structuredClone(source);
  head.position.y -= 8; mesh.scale.setScalar(0.1); mesh.updateMatrixWorld(true);
  const plan = selectPortraitBodies(mesh, source);
  assert.deepEqual(plan.rigidBodies.map(b => b.boneIndex), [2, 1, 7, 6]);
  assert.deepEqual(plan.constraints.map(c => [c.rigidBodyIndex1, c.rigidBodyIndex2]), [[1, 0], [2, 3]]);
  assert.deepEqual(source, original);
  mesh.geometry.dispose(); mesh.material.dispose(); mesh.skeleton.dispose();
});

function assertBodyPose(item, type = 0) {
  assert.equal(item.params.type, type);
  const { body, bone, params } = item, transform = body.getCenterOfMassTransform();
  const p = transform.getOrigin(), q = transform.getRotation();
  const position = bone.localToWorld(new THREE.Vector3(...params.position));
  const rotation = bone.getWorldQuaternion(new THREE.Quaternion())
    .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(...params.rotation)));
  assert.ok(position.distanceTo(new THREE.Vector3(p.x(), p.y(), p.z())) < 1e-4, params.name);
  assert.ok(rotation.angleTo(new THREE.Quaternion(q.x(), q.y(), q.z(), q.w()).normalize()) < 1e-4, params.name);
}

function checkContacts(physics, contacts, height) {
  const d = physics.world.getDispatcher(), bodies = new Map(physics.bodies.map(b => [Ammo.getPointer(b.body), b.params]));
  for (let i = 0; i < d.getNumManifolds(); i++) {
    const m = d.getManifoldByIndexInternal(i), a = bodies.get(Ammo.getPointer(m.getBody0())), b = bodies.get(Ammo.getPointer(m.getBody1()));
    if (!m.getNumContacts() || !a || !b || (a.type === 0) === (b.type === 0)) continue;
    const [anchor, cloth] = a.type === 0 ? [a, b] : [b, a];
    if (!/Hair|头纱/.test(cloth.name)) continue;
    const region = /頭|首/.test(anchor.name) ? "head" : /胸|上半身/.test(anchor.name) ? "torso" : null;
    if (!region) continue;
    contacts.add(region);
    for (let j = 0; j < m.getNumContacts(); j++) {
      assert.ok(m.getContactPoint(j).getDistance() > -height * 0.01, `${anchor.name}/${cloth.name} 深度穿透`);
    }
  }
}

function checkPortraitSkin(mesh, camera) {
  const { skinIndex, skinWeight, position } = mesh.geometry.attributes;
  const source = mesh.geometry.userData.MMD;
  const { rigidBodies } = selectPortraitBodies(mesh, source);
  const active = new Set(rigidBodies.map(body => body.boneIndex));
  const colliders = rigidBodies.filter(body => body.type === 0);
  const originals = new Map(source.rigidBodies.map(body => [body.name, body]));
  const canCollide = (a, b) => Boolean((a.groupTarget & (1 << b.groupIndex)) && (b.groupTarget & (1 << a.groupIndex)));
  for (const cloth of rigidBodies.filter(body => body.type !== 0)) {
    for (const anchor of colliders) {
      assert.equal(canCollide(cloth, anchor), canCollide(originals.get(cloth.name), originals.get(anchor.name)),
        `changed body contact: ${cloth.name}/${anchor.name}`);
    }
  }

  const visible = { veil: 0, cuff: 0, hair: 0 };
  const point = new THREE.Vector3();
  let maxSkirtY = -Infinity;
  for (let i = 0; i < position.count; i++) {
    let slot = 0;
    for (let j = 1; j < 4; j++) {
      if (skinWeight.getComponent(i, j) > skinWeight.getComponent(i, slot)) slot = j;
    }
    const id = skinIndex.getComponent(i, slot);
    const name = mesh.skeleton.bones[id].name;
    const family = /スカート/.test(name) ? "skirt" : /头纱/.test(name) ? "veil"
      : /袖AA/.test(name) ? "cuff" : /Hair/.test(name) ? "hair" : undefined;
    if (!family) continue;
    mesh.getVertexPosition(i, point).applyMatrix4(mesh.matrixWorld).project(camera);
    if (Math.abs(point.x) > 1) continue;
    if (family === "skirt") {
      maxSkirtY = Math.max(maxSkirtY, point.y);
    } else if (Math.abs(point.y) <= 1) {
      assert.ok(active.has(id), "visible cloth lacks physical support: " + name);
      visible[family]++;
    }
  }
  assert.ok(maxSkirtY < -1.04, "skirt reaches portrait, y=" + maxSkirtY);
  assert.ok(Object.values(visible).every(count => count > 0), JSON.stringify(visible));
}

test("本地 PMX 真实 Ammo 物理分档，近景保留头发头纱袖口，全量保留裙摆，销毁后无原生对象", { skip: !hasLocalPmx }, async t => {
  const requests = await serveAmmo(t);
  for (const profile of ["portrait", "full"]) await t.test(profile, async t => {
    let physics, updates = 0;
    const step = MMDPhysics.prototype.update;
    t.mock.method(MMDPhysics.prototype, "update", function (dt) {
      physics = this; updates++;
      assert.ok(dt <= 1 / 30); return step.call(this, dt);
    });
    // Omit the override here to exercise the actual stage default.
    const rig = await loadLocalPmx(t, profile === "full" ? profile : undefined);
    t.after(() => rig.dispose());
    relaxArms(rig);
    const mesh = rig.root, player = await loadBundledPlayer(t, mesh), mmd = mesh.geometry.userData.MMD, stats = rig.physicsStats;
    assert.equal(stats.profile, profile);
    const camera = new THREE.PerspectiveCamera(28, 1.65);
    const { height } = framePortrait(rig, camera);
    if (profile === "portrait") checkPortraitSkin(mesh, camera);
    const actor = new MicroActing("pmx");
    actor.beginTurn(1,1);
    const cloth = ["Bone_Hair013_L", "头纱_10_3", "左袖AA_0_3", "スカート_0_10"].map(name => {
      const b = mesh.skeleton.getBoneByName(name);
      return { b, bind: b.quaternion.clone(), previous: b.quaternion.clone(), pos: b.position.clone(), maxStep: 0, swing: 0, path: 0 };
    });
    const skirt = mmd.rigidBodies.filter(p => /^スカート_/.test(p.name)).map(p => {
      const bone = mesh.skeleton.bones[p.boneIndex]; return [bone, bone.position.clone(), bone.quaternion.clone()];
    });
    const contacts = new Set();
    for (let i = 0; i < (profile === "portrait" ? 300 : 75); i++) {
      player.update(1 / 60, true);
      if (i % 60 === 5) actor.cue({epoch:1,turnId:1,action:i%120===5?"emphasize":"explain",accentSec:i/60+.2});
      const pose = actor.sample(i/60);
      const joints = [rig.bones.rightShoulder,rig.bones.rightUpperArm,rig.bones.rightLowerArm,rig.bones.chest];
      const beforeBeat = joints.map(b => b.quaternion.clone());
      rig.bones.chest.rotateX(pose.upperBody.chestPitch);
      rig.bones.head.rotation.x = pose.eyeHead.headPitch;
      rig.bones.head.rotation.y = i < 30 ? 0.25 : 0.25 * Math.cos((i - 30) * 0.035);
      rig.update(i === 0 ? 0.2 : 1 / 60, pose.upperBody);
      for (const v of cloth) {
        v.swing = Math.max(v.swing, v.b.quaternion.angleTo(v.bind));
        if (i >= 15) {
          const angle = v.b.quaternion.angleTo(v.previous);
          v.maxStep = Math.max(v.maxStep, angle); v.path += angle;
          assert.ok(v.pos.distanceTo(v.b.position) < height * 0.05, v.b.name);
        }
        v.previous.copy(v.b.quaternion);
      }
      if (i > 0 && i % 15 === 0) {
        for (const name of ["頭", "首", "上半身1", "左肩", "左腕", "右ひじ"]) {
          assertBodyPose(physics.bodies.find(b => b.params.name === name));
        }
        if (profile === "portrait") {
          for (const { b } of cloth.slice(0, 3)) assertBodyPose(physics.bodies.find(item => item.bone === b), 1);
          checkContacts(physics, contacts, height);
        }
      }
      for (let j=0;j<joints.length;j++) joints[j].quaternion.copy(beforeBeat[j]);
    }
    assert.equal(stats.totalRigidBodies, mmd.rigidBodies.length);
    assert.equal(stats.totalConstraints, mmd.constraints.length);
    assert.equal(stats.dynamicRigidBodies, physics.bodies.filter(b => b.params.type > 0).length);
    assert.equal(stats.activeRigidBodies, physics.bodies.length);
    assert.equal(stats.activeConstraints, physics.constraints.length);
    assert.deepEqual(nativeCounts(Ammo), [1, stats.activeRigidBodies, stats.activeConstraints, stats.activeRigidBodies]);
    const activeBones = new Set(physics.bodies.map(b => b.bone));
    for (const v of cloth.slice(0, profile === "portrait" ? 3 : 4)) {
      assert.ok(activeBones.has(v.b) && v.swing > 0.005 && v.path > 0.02, v.b.name);
      if (profile === "portrait") assert.ok(v.maxStep < 0.35, `${v.b.name} 单帧跳动 ${v.maxStep}`);
    }
    const dispatcher = physics.world.getDispatcher();
    assert.ok(Array.from({ length: dispatcher.getNumManifolds() }, (_, i) => dispatcher.getManifoldByIndexInternal(i))
      .some(m => m.getNumContacts() > 0));
    if (profile === "full") {
      assert.equal(stats.activeRigidBodies, stats.totalRigidBodies);
      assert.equal(stats.activeConstraints, stats.totalConstraints);
      assert.equal(physics.world.getSolverInfo().get_m_numIterations(), 24);
    } else {
      assert.ok(stats.dynamicRigidBodies < mmd.rigidBodies.filter(b => b.type > 0).length / 2);
      assert.ok(stats.activeConstraints < stats.totalConstraints / 2);
      assert.deepEqual(contacts, new Set(["head", "torso"]));
      assert.ok(skirt.length > 100);
      for (const [b, p, q] of skirt) {
        assert.ok(!activeBones.has(b) && p.equals(b.position) && q.equals(b.quaternion), b.name);
        assert.ok(b.matrixWorld.elements.every(Number.isFinite), b.name);
      }
      // At 120 Hz anchors follow every pose, but the world advances only at its fixed rate.
      const start = updates;
      for (let i = 0; i < 120; i++) {
        player.update(1 / 120, true); rig.bones.head.rotation.y = 0.2 * Math.sin(i * 0.03);
        rig.update(1 / 120); assertBodyPose(physics.bodies.find(b => b.params.name === "頭"));
      }
      assert.equal(updates - start, 60);
    }
    rig.dispose();
    assert.deepEqual(nativeCounts(Ammo), [0, 0, 0, 0]);
  });
  assert.deepEqual(requests, ["/libs/ammo.wasm.js", "/libs/ammo.wasm.wasm"]);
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

test("PcmPlayer 独立 GainNode 淡出不被后续公开句解除，且乱序完成正确推进前缀、挂起时不假亮字幕", async t => {
  const starts = [], acks = [], sources = [], gains = [];
  let ctxState = "suspended";
  let clock = 0;
  let resolveResume;
  const resumePromise = new Promise(resolve => { resolveResume = resolve; });
  const prevAudio = globalThis.AudioContext;
  globalThis.AudioContext = class {
    get currentTime() { return clock; }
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
    t.after(() => player.dispose());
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
    assert.deepEqual(starts, [], "处于首片预缓冲时字幕也不能提前出现");
    clock = .046;
    player.getMouthFrame();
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

    // The retired turn is invalid immediately. Its private gain stays connected until silence.
    player.enqueuePcmBase64(2, 2, 1, pcm, 24000);
    assert.equal(player.isPlaying, true);
    player.stopActive();
    assert.equal(player.isPlaying, false);
    assert.equal(gains[1].disconnected, false);
    assert.equal(gains[1].rampedToZero, true);
    sources.at(-1).finish();
    assert.equal(gains[1].disconnected, true);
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

class TestPlaybackClock {
  state = "running";
  currentTime = 0;
  sampleRate = 48000;
  outputLatency = 0.04;
  baseLatency = 0.09;
  sources = [];
  createAnalyser() { return { fftSize: 256, frequencyBinCount: 128, connect() {}, getByteTimeDomainData() {} }; }
  createGain() { return { gain: { value: 1, setValueAtTime() {}, linearRampToValueAtTime() {}, cancelScheduledValues() {} }, connect() {}, disconnect() {} }; }
  createBuffer(ch, len, rate) { return { duration: len / rate, copyToChannel() {} }; }
  createBufferSource() {
    const node = { buffer: null, startAt: 0, stopped: false, connect() {}, start(time) { this.startAt = time; },
      stop() { this.stopped = true; }, addEventListener() {} };
    this.sources.push(node);
    return node;
  }
  async close() {}
}

test("PcmPlayer 停轮后保留作废 turn 下界，拦截迟到旧轮 segment/chunk 并放行新轮", async () => {
  const prevAudioCtx = globalThis.AudioContext;
  globalThis.AudioContext = TestPlaybackClock;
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

function playbackClock(t) {
  const ctx = new TestPlaybackClock(), previous = globalThis.AudioContext;
  globalThis.AudioContext = class { constructor() { return ctx; } };
  t.after(() => { globalThis.AudioContext = previous; });
  return ctx;
}

function vowelPcm(rate, seconds, f1, f2) {
  const pcm = Int16Array.from({ length: Math.round(rate * seconds) }, (_, i) =>
    Math.round(10000 * Math.sin(2 * Math.PI * f1 * i / rate) + 6500 * Math.sin(2 * Math.PI * f2 * i / rate)));
  return Buffer.from(pcm.buffer).toString("base64");
}
const mouthSilent = frame => Object.keys(VRM_MOUTH).every(k => frame[k] === 0) && frame.energy === 0;

for (const stop of ["stopTurn", "stopActive"]) {
  test(stop + " leaves 95 ms of visual release, bounded by new speech and privacy", t => {
    const ctx = playbackClock(t), player = new PcmPlayer();
    t.after(() => player.dispose());
    ctx.outputLatency = .01;
    const start = id => {
      player.beginSegment(1, id, 1);
      player.enqueuePcmBase64(1, id, 1, vowelPcm(24000, .4, 790, 1260));
      ctx.currentTime = ctx.sources.at(-1).startAt + ctx.outputLatency + .1;
    };
    for (let id = 1; id <= 3; id++) {
      start(id);
      const open = player.getRenderMouthFrame().aa;
      assert.ok(open > .45);
      player[stop](id);
      const at = ctx.currentTime;
      assert.equal(player.isPlaying, false);
      assert.ok(mouthSilent(player.getMouthFrame()));
      assert.equal(player.getRenderMouthFrame().aa, open);
      assert.equal(player.beginSegment(1, id, 2), false);
      ctx.currentTime = at + .0475;
      const mid = player.getRenderMouthFrame().aa;
      assert.ok(mid > open * .4 && mid < open * .6);
      if (id === 1) {
        ctx.currentTime = at + .096;
        assert.ok(mouthSilent(player.getRenderMouthFrame()));
      } else if (id === 2) {
        player.beginSegment(1, 3, 1);
        player.enqueuePcmBase64(1, 3, 1, Buffer.alloc(1200).toString("base64"));
        // A new turn's actual silent/bilabial samples must suppress the old vowel.
        ctx.currentTime = ctx.sources.at(-1).startAt + ctx.outputLatency + .002;
        assert.ok(mouthSilent(player.getRenderMouthFrame()));
      } else {
        player.instantPrivacyCutoff();
        assert.ok(mouthSilent(player.getRenderMouthFrame()));
      }
    }
  });
}

test("PCM16 以 24/32 kHz 入队，在实际输出样本处切换五元音并冲刷不足一帧的段尾", t => {
  const ctx = playbackClock(t), player = new PcmPlayer();
  t.after(() => player.dispose());
  const formants = [[790,1260],[300,2350],[310,820],[490,2020],[510,1030]];
  for (const [idx, rate] of [24000, 32000].entries()) {
    const turn = idx + 1;
    ctx.currentTime = 3 * turn;
    assert.ok(player.beginSegment(1, turn, 1, "啊咿呜诶哦"));
    const firstSource = ctx.sources.length;
    for (const pair of formants) player.enqueuePcmBase64(1, turn, 1, vowelPcm(rate, 0.12, ...pair), rate);
    player.markSegmentEnd(1, turn, 1);
    assert.ok(mouthSilent(player.getMouthFrame()));
    const start = ctx.sources[firstSource].startAt;
    for (const [i, vowel] of Object.keys(VRM_MOUTH).entries()) {
      ctx.currentTime = start + ctx.outputLatency + 0.12 * i + 0.08;
      const frame = player.getMouthFrame();
      assert.equal(frame.activeTurnId, turn);
      assert.ok(frame[vowel] > 0.45, vowel);
    }
    player.stopTurn(turn);
    assert.ok(mouthSilent(player.getMouthFrame()));
  }
  player.beginSegment(1, 3, 1, "啊");
  player.enqueuePcmBase64(1, 3, 1, vowelPcm(24000, 0.012, ...formants[0]), 24000);
  ctx.outputLatency = undefined;
  ctx.currentTime = ctx.sources.at(-1).startAt + ctx.baseLatency + 0.006;
  assert.ok(mouthSilent(player.getMouthFrame()));
  player.markSegmentEnd(1, 3, 1);
  assert.ok(player.getMouthFrame().aa > 0.1);
  player.instantPrivacyCutoff();
  assert.ok(mouthSilent(player.getMouthFrame()));
  assert.equal(player.enqueuePcmBase64(1, 3, 1, "AAA="), false);
});

test("手动抢话同步停声、闭嘴和清字幕，手势在 140 ms 内收回，旧回执不影响新轮", t => {
  const ctx = playbackClock(t), sent = [];
  t.mock.method(performance, "now", () => 1000 * ctx.currentTime);
  let caption = "";
  const player = new PcmPlayer(undefined, (epoch, turn, segment, start) => {
    caption = "请注意重点！";
    track.phrase({ mode_epoch: epoch, turn_id: turn }, "private", caption, start);
  });
  const track = new TurnPerformance(() => player, event => { caption = ""; sent.push(event); });
  const actor = new MicroActing("pmx");
  track.bind(actor);
  t.after(() => player.dispose());
  track.waitForSpeech();
  assert.equal(track.sample(actor, {}).state, "think");
  const speak = (epoch, turn) => {
    assert.ok(player.beginSegment(epoch, turn, 1, "请注意重点！"));
    player.enqueuePcmBase64(epoch, turn, 1, vowelPcm(24000, 0.8, 790, 1260));
  };
  speak(1, 4);
  assert.equal(track.sample(actor, {}).state, "think");
  ctx.currentTime = ctx.sources.at(-1).startAt + ctx.outputLatency + 0.01;
  player.getMouthFrame();
  assert.notEqual(track.sample(actor, {}).state, "think");
  ctx.currentTime = ctx.sources.at(-1).startAt + ctx.outputLatency + 0.33;
  assert.ok(track.sample(actor, {}).upperBody.rightElbowFlex > 0.05);
  assert.ok(player.getMouthFrame().aa > 0.4);
  track.manualInterrupt(1);
  assert.ok(ctx.sources.at(-1).stopped && !player.isPlaying && mouthSilent(player.getMouthFrame()));
  assert.equal(caption, "");
  assert.equal(track.sample(actor, {}).state, "interrupt_recoil");
  ctx.currentTime += 0.141;
  assert.equal(track.sample(actor, {}).upperBody.rightElbowFlex, 0);
  track.manualInterrupt(1);
  assert.deepEqual(sent, [{ type: "turn.interrupt", mode_epoch: 1, turn_id: 4 }]);
  assert.equal(player.beginSegment(1, 4, 2), false);
  speak(1, 5);
  ctx.sources.at(-1).onended();
  track.endPhrase({ mode_epoch: 1, turn_id: 5 });
  assert.ok(player.beginSegment(1, 5, 2, "新短句"));
  player.enqueuePcmBase64(1, 5, 2, vowelPcm(24000, 0.8, 310, 820));
  assert.equal(track.stopTurn({ mode_epoch: 1, turn_id: 4 }), false);
  assert.equal(player.currentTurnId, 5);
  assert.equal(track.stopTurn({ mode_epoch: 1, turn_id: 5 }), true);
  assert.equal(sent.length, 1);
  speak(1, 6);
  track.cancel(1);
  player.syncEpoch(2);
  assert.ok(!player.isPlaying && mouthSilent(player.getMouthFrame()));
  track.phrase({ mode_epoch: 1, turn_id: 6 }, "private", "迟到", 2);
  assert.equal(track.sample(actor, {}).activeGesture, null);
});

test("私聊按住说话只启动设备端识别", () => {
  const recording = new HoldSpeech(), errors = [];
  let starts = 0;
  class Remote { start() { starts++; } abort() {} }
  class Local extends Remote { processLocally = false; start() { assert.ok(this.processLocally); starts++; } }
  assert.equal(recording.start(Remote, assert.fail, e => errors.push(e), undefined, true), false);
  assert.equal(starts, 0);
  assert.equal(errors.length, 1);
  assert.ok(recording.start(Local, assert.fail, assert.fail, undefined, true));
  assert.equal(starts, 1);
  recording.cancel();
});

test("模型静默超过四秒仍显示模型等待，替换、无轮次号打断及跨 epoch 切换均取消旧提示", t => {
  t.mock.timers.enable({apis:["setTimeout"]});
  const states=[], wait=new FirstSpeechWait(phase=>states.push(phase));
  wait.start(1,3);t.mock.timers.tick(2999);assert.equal(states.at(-1),"thinking");
  wait.start(1,4);t.mock.timers.tick(1);assert.equal(states.at(-1),"thinking");
  t.mock.timers.tick(2999);assert.equal(states.at(-1),"thinking");
  t.mock.timers.tick(1500);assert.equal(states.at(-1),"thinking-long");wait.clear();
  assert.equal(states.at(-1),"idle");
  wait.start(1,4);assert.ok(wait.interrupt(1));t.mock.timers.tick(3010);
  assert.equal(states.at(-1),"idle");assert.ok(!wait.takeCancelledTurn(1,4));assert.ok(!wait.takeCancelledTurn(2,5));
  assert.ok(wait.takeCancelledTurn(1,5));assert.ok(!wait.takeCancelledTurn(1,5));
  wait.start(1,5);wait.interrupt(1);wait.start(1,5);wait.interrupt(1);wait.start(1,5);
  assert.ok(wait.takeCancelledTurn(1,6));assert.ok(!wait.takeCancelledTurn(1,6));assert.ok(wait.takeCancelledTurn(1,7));
  assert.equal(states.at(-1),"thinking");t.mock.timers.tick(4500);assert.equal(states.at(-1),"thinking-long");
  wait.clear();wait.start(2,0);assert.ok(!wait.interrupt(1));wait.clear();
  t.mock.timers.tick(5000);assert.equal(states.at(-1),"idle");
});


test("服务端合成阶段即时切换、等待期打断和跨轮隔离", t => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const states = [], stopped = [];
  const wait = new FirstSpeechWait(value => states.push(value));
  const scope = { mode: "private", epoch: 2, controller: true, turnFloor: 3, lastTurn: 3 };
  const event = { stage: "synthesizing", mode: "private", mode_epoch: 2, turn_id: 4 };
  const cancel = (epoch, turn) => {
    if (!wait.takeCancelledTurn(epoch, turn)) return false;
    stopped.push(turn);
    return true;
  };
  wait.start(2, 3);
  for (const bad of [{mode:"public"}, {mode_epoch:1}, {turn_id:3}, {turn_id:4.5},
                     {stage:"other"}, {obs_id:"different request"}]) {
    assert.equal(wait.onStage({...event, ...bad}, scope, cancel), false);
  }
  assert.equal(wait.onStage(event, {...scope, controller:false}, cancel), false);
  assert.equal(wait.onStage(event, {...scope, lastTurn:5}, cancel), false);
  assert.deepEqual(states, ["thinking"]);
  t.mock.timers.tick(64);
  assert.ok(wait.onStage(event, scope, cancel));
  wait.onStage(event, scope, cancel);
  t.mock.timers.tick(3000);
  assert.deepEqual(states, ["thinking","preparing"]);
  wait.clear();
  assert.equal(wait.onStage(event, scope, cancel), false);
  wait.start(2,4);
  assert.ok(wait.interrupt(2)); // old request, still awaiting its turn ID
  wait.start(2,4);
  assert.ok(wait.onStage({...event, turn_id:5}, {...scope,turnFloor:4}, cancel));
  assert.deepEqual(stopped,[5]);
  assert.equal(states.at(-1),"thinking");
  assert.ok(wait.onStage({...event, turn_id:6}, {...scope,turnFloor:5}, cancel));
  assert.equal(states.at(-1),"preparing");
});

test("五秒内连续取消两次后，新请求进入合成，旧请求按自己的标识匹配", t => {
  t.mock.timers.enable({ apis: ["setTimeout", "Date"] });
  const phases = [];
  const wait = new FirstSpeechWait(phase => phases.push(phase));
  wait.start(1, 2, "request-a");
  assert.ok(wait.interrupt(1));
  t.mock.timers.tick(200);
  wait.start(1, 2, "request-b");
  assert.ok(wait.interrupt(1));
  t.mock.timers.tick(300);
  wait.start(1, 2, "request-c");
  const event = { mode: "private", mode_epoch: 1, turn_id: 6, stage: "synthesizing", client_req_id: "request-c" };
  const scope = { mode: "private", epoch: 1, controller: true, turnFloor: 2, lastTurn: 2 };
  const stopped = [];
  assert.ok(wait.onStage(event, scope, (epoch, turn, requestId) => {
    if (!wait.takeCancelledTurn(epoch, turn, requestId)) return false;
    stopped.push(turn);
    return true;
  }));
  assert.equal(phases.at(-1), "preparing");
  assert.deepEqual(stopped, []);
  assert.equal(wait.takeCancelledTurn(1, 5, "request-b"), true);
  assert.equal(wait.takeCancelledTurn(1, 4, "request-a"), true);
  assert.equal(wait.takeCancelledTurn(1, 6, "request-c"), false);
});
