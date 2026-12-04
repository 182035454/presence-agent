import * as THREE from "three";
import { mouthWeights, type MouthFrame } from "../audio/lipSyncEngine.ts";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { VRMLoaderPlugin, VRMUtils, type VRM, type VRMHumanBoneName } from "@pixiv/three-vrm";
import { VRMLookAtQuaternionProxy } from "@pixiv/three-vrm-animation";
import type { MmdPhysicsProfile, PhysicsStats } from "./pmxPhysicsProfile.ts";
import { bindPmxFace, bindVrmFace, unitWeight, type RigEmotion } from "./faceBindings.ts";
import { bindPmxMouth } from "./pmxMouth.ts";
import { garmentForearmDirection, loweredArmDirection, pmxArmSpread } from "./pmxArmClearance.ts";
import type { ActingFrame } from "./microActing.ts";

export interface AvatarSource { format: "vrm" | "pmx"; url: string; name: string; profile?: MmdPhysicsProfile }

const aliases = {
  leftShoulder: ["左肩"], rightShoulder: ["右肩"],
  leftUpperArm: ["左腕", "左臂", "左上臂", "左手臂"], rightUpperArm: ["右腕", "右臂", "右上臂", "右手臂"],
  leftLowerArm: ["左ひじ", "左肘", "左前臂"], rightLowerArm: ["右ひじ", "右肘", "右前臂"],
  leftHand: ["左手首", "左手腕", "左手"], rightHand: ["右手首", "右手腕", "右手"],
  spine: ["上半身", "脊椎", "脊柱"], chest: ["上半身2", "胸", "胸部", "胸椎"],
  upperChest: ["上半身1", "上胸", "上胸部"],
  neck: ["首", "颈", "颈部", "脖子", "頸部"], head: ["頭", "头", "头部", "頭部"],
  leftEye: ["左目", "左眼"], rightEye: ["右目", "右眼"],
};
const mmdAliases: Partial<Record<VRMHumanBoneName, string[]>> = { ...aliases };
const fingers = {
  Thumb: ["親指", "亲指", "拇指"], Index: ["人指", "人差指", "人差し指", "食指"], Middle: ["中指"],
  Ring: ["薬指", "藥指", "无名指", "無名指"], Little: ["小指"],
};
for (const [side, prefix] of [["left", "左"], ["right", "右"]] as const) {
  for (const [finger, names] of Object.entries(fingers)) {
    const parts = finger === "Thumb" ? ["Metacarpal", "Proximal", "Distal"] : ["Proximal", "Intermediate", "Distal"];
    parts.forEach((part, i) => {
      const joint = `${side}${finger}${part}` as VRMHumanBoneName;
      mmdAliases[joint] = names.map(name => prefix + name + (finger === "Thumb" ? i : i + 1));
    });
  }
}

const normalize = (name: string) => name.normalize("NFKC").toLowerCase();

export function getMmdBones(mesh: THREE.SkinnedMesh) {
  const byName = new Map(mesh.skeleton.bones.map(bone => [normalize(bone.name), bone]));
  const bones: Partial<Record<VRMHumanBoneName, THREE.Bone>> = {};
  for (const joint of Object.keys(mmdAliases) as VRMHumanBoneName[]) {
    for (const name of [...mmdAliases[joint]!, joint]) {
      const bone = byName.get(normalize(name));
      if (bone) { bones[joint] = bone; break; }
    }
  }
  return bones;
}

type Joint = keyof typeof aliases;
type Bones = Partial<Record<Joint, THREE.Object3D>>;
type ArmJoint = `${"left" | "right"}${"Shoulder" | "UpperArm" | "LowerArm"}`;
type ArmRest = { bone: THREE.Object3D; rotation: THREE.Quaternion; axis: THREE.Vector3 };
export interface AvatarRig {
  vrm?: VRM;
  readonly physicsStats?: PhysicsStats;
  root: THREE.Object3D;
  bones: Bones;
  rest?: Partial<Record<ArmJoint, ArmRest>>;
  express(mouth: number | MouthFrame, blink: number, happy: number, emotion?: RigEmotion): void;
  update(delta: number, speech?: ActingFrame["upperBody"]): void;
  resetPhysics?(): void;
  dispose(): void;
}

function compactPmxMorphs(mesh: THREE.SkinnedMesh, usedIndices: Iterable<number>): Map<number, number> | null {
  const influences = mesh.morphTargetInfluences;
  if (!influences || !influences.length) return null;
  const kept = Array.from(new Set(
    Array.from(usedIndices).filter(i => Number.isInteger(i) && i >= 0 && i < influences.length)
  )).sort((a, b) => a - b);
  if (!kept.length || kept.length >= influences.length) return null;
  const oldToNew = new Map<number, number>(kept.map((oldIdx, newIdx) => [oldIdx, newIdx]));
  const geom = mesh.geometry;
  const nextAttrs: typeof geom.morphAttributes = {};
  for (const [attrName, list] of Object.entries(geom.morphAttributes)) {
    if (Array.isArray(list) && list.length === influences.length) {
      nextAttrs[attrName] = kept.map(oldIdx => list[oldIdx]);
    } else if (list) {
      nextAttrs[attrName] = list;
    }
  }
  geom.morphAttributes = nextAttrs;
  const nextDict: Record<string, number> = {};
  for (const [name, oldIdx] of Object.entries(mesh.morphTargetDictionary ?? {})) {
    const mapped = oldToNew.get(oldIdx);
    if (mapped !== undefined) nextDict[name] = mapped;
  }
  mesh.morphTargetDictionary = nextDict;
  mesh.morphTargetInfluences = new Array(kept.length).fill(0);
  return oldToNew;
}

async function mmdRig(mesh: THREE.SkinnedMesh, profile: MmdPhysicsProfile = "portrait"): Promise<AvatarRig> {
  const { loadMmdPhysics } = await import("./mmdPhysics.ts");
  let physics: Awaited<ReturnType<typeof loadMmdPhysics>> | undefined = await loadMmdPhysics(mesh, profile);
  const morphs = new Map(Object.entries(mesh.morphTargetDictionary ?? {}).map(([name, index]) => [normalize(name), index]));
  const bones = getMmdBones(mesh);
  const bindPoint = (eye: THREE.Bone) => new THREE.Vector3().setFromMatrixPosition(
    mesh.skeleton.boneInverses[mesh.skeleton.bones.indexOf(eye)].clone().invert());
  const vowels = bindPmxMouth(mesh, morphs, bones.leftEye && bones.rightEye ?
    bindPoint(bones.leftEye).distanceTo(bindPoint(bones.rightEye)) : 0);
  let mouthIndex = vowels.get("あ");
  let usingVowels = false;
  let blinkIndex = morphs.get("まばたき") ?? morphs.get("眨眼") ?? morphs.get("blink");
  const face = bindPmxFace(mesh, morphs, [blinkIndex, ...vowels.values()]);
  // Prune unbound PMX morph targets BEFORE first render so Three.js WebGLMorphtargets
  // does not allocate a ~520 MB DataArrayTexture for ~215 unused morphs.
  const usedMorphs: number[] = [...vowels.values(), ...face.boundIndices(mesh)];
  if (blinkIndex !== undefined) usedMorphs.push(blinkIndex);
  const remapped = compactPmxMorphs(mesh, usedMorphs);
  if (remapped) {
    for (const [key, oldIdx] of Array.from(vowels.entries())) {
      const nextIdx = remapped.get(oldIdx);
      if (nextIdx !== undefined) vowels.set(key, nextIdx);
      else vowels.delete(key);
    }
    mouthIndex = mouthIndex !== undefined ? remapped.get(mouthIndex) : undefined;
    blinkIndex = blinkIndex !== undefined ? remapped.get(blinkIndex) : undefined;
    face.remapMesh(mesh, remapped);
  }
  return {
    root: mesh, bones, physicsStats: physics.stats,
    express(mouth, blink, happy, emotion) {
      if (typeof mouth === "number") {
        if (usingVowels) for (const key of ["い", "う", "え", "お"]) {
          const index = vowels.get(key);
          if (index !== undefined) mesh.morphTargetInfluences![index] = 0;
        }
        if (mouthIndex !== undefined) mesh.morphTargetInfluences![mouthIndex] = unitWeight(mouth);
      } else {
        for (const [key, weight] of Object.entries(mouthWeights(mouth, "pmx"))) {
          const index = vowels.get(key);
          if (index !== undefined) mesh.morphTargetInfluences![index] = weight;
        }
      }
      usingVowels = typeof mouth !== "number";
      if (blinkIndex !== undefined) mesh.morphTargetInfluences![blinkIndex] = unitWeight(blink);
      face.clear();
      face.apply(happy, emotion);
    },
    update(this: AvatarRig, delta, speech) {
      limitPortraitPose(mesh);
      if (speech) applySpeakingArms(this, speech);
      physics?.update(delta);
    },
    resetPhysics() { physics?.reset(); },
    dispose() {
      if (!physics) return;
      physics.dispose();
      physics = undefined;
      VRMUtils.deepDispose(mesh);
    },
  };
}

export async function loadAvatar(source: AvatarSource, lookTarget: THREE.Object3D): Promise<AvatarRig> {
  if (source.format === "pmx") {
    const [{ MMDLoader }, { TGALoader }] = await Promise.all([
      import("three/examples/jsm/loaders/MMDLoader.js"),
      import("three/examples/jsm/loaders/TGALoader.js"),
    ]);
    const manager = new THREE.LoadingManager();
    manager.addHandler(/\.tga$/i, new TGALoader(manager));
    return mmdRig(await new MMDLoader(manager).loadAsync(source.url), source.profile);
  }
  const loader = new GLTFLoader().register(parser => new VRMLoaderPlugin(parser));
  const gltf = await loader.loadAsync(source.url);
  const vrm = gltf.userData.vrm as VRM | undefined;
  if (!vrm) {
    VRMUtils.deepDispose(gltf.scene);
    throw new Error("文件中没有 VRM 角色数据");
  }
  VRMUtils.removeUnnecessaryVertices(vrm.scene);
  VRMUtils.rotateVRM0(vrm);
  const bones: Bones = {};
  for (const joint of Object.keys(aliases) as Joint[]) {
    if (vrm.lookAt && (joint === "leftEye" || joint === "rightEye")) continue;
    const node = vrm.humanoid.getNormalizedBoneNode(joint);
    if (node) bones[joint] = node;
  }
  if (vrm.lookAt) {
    vrm.lookAt.target = lookTarget;
    const proxy = new VRMLookAtQuaternionProxy(vrm.lookAt);
    proxy.name = "VRMLookAtQuaternionProxy";
    vrm.scene.add(proxy);
  }
  const expressions = vrm.expressionManager;
  let usingVowels = false;
  const face = bindVrmFace(vrm);
  let smile = 0;
  let mood: RigEmotion | undefined;
  const blinkBoth = expressions?.getExpression("blink");
  return {
    vrm, root: vrm.scene, bones,
    dispose() { VRMUtils.deepDispose(vrm.scene); },
    express(mouth, blink, happy, emotion) {
      smile = happy;
      mood = emotion;
      if (typeof mouth === "number") {
        const open = unitWeight(mouth);
        expressions?.setValue("aa", open);
        expressions?.setValue("ih", open * 0.25);
        if (usingVowels) for (const key of ["ou", "ee", "oh"]) expressions?.setValue(key, 0);
      } else {
        for (const [key, weight] of Object.entries(mouthWeights(mouth, "vrm"))) expressions?.setValue(key, weight);
      }
      usingVowels = typeof mouth !== "number";
      const lid = unitWeight(blink);
      if (blinkBoth) blinkBoth.weight = lid;
      expressions?.setValue("blinkLeft", blinkBoth ? 0 : lid);
      expressions?.setValue("blinkRight", blinkBoth ? 0 : lid);
    },
    update(this: AvatarRig, delta, speech) {
      limitPortraitPose(vrm.scene);
      if (speech) applySpeakingArms(this, speech);
      face.beforeUpdate();
      vrm.update(delta);
      face.apply(smile, mood);
    },
  };
}

function localAxis(bone: THREE.Object3D, direction: THREE.Vector3) {
  return direction.applyQuaternion(bone.getWorldQuaternion(new THREE.Quaternion()).invert());
}

type JointLimit = { bone: THREE.Object3D; rest: THREE.Quaternion; radians: number };
const portraitLimits = new WeakMap<THREE.Object3D, JointLimit[]>();
function limitPortraitPose(root: THREE.Object3D) {
  const limits = portraitLimits.get(root);
  if (!limits) return;
  // Bound tracking and mocap before adding the small authored speaking beat.
  for (const { bone, rest, radians } of limits) {
    const distance = bone.quaternion.angleTo(rest);
    if (distance > radians) bone.quaternion.rotateTowards(rest, distance - radians);
  }
}

export function relaxArms(rig: AvatarRig) {
  const { bones } = rig;
  const mesh = rig.root as THREE.SkinnedMesh;
  const spread = !rig.vrm && mesh.isSkinnedMesh ? pmxArmSpread(mesh, getMmdBones(mesh)) : .20;
  const rest: NonNullable<AvatarRig["rest"]> = {};
  for (const side of ["left", "right"] as const) {
    const outward = side === "left" ? 1 : -1;
    const arm = bones[`${side}UpperArm`];
    const elbow = bones[`${side}LowerArm`];
    if (arm) {
      const direction = elbow ? arm.worldToLocal(elbow.getWorldPosition(new THREE.Vector3())).normalize()
        : localAxis(arm, new THREE.Vector3(outward, 0, 0));
      const down = localAxis(arm, loweredArmDirection(outward, spread));
      arm.quaternion.multiply(new THREE.Quaternion().setFromUnitVectors(direction, down));
      const hand = bones[`${side}Hand`], forearm = garmentForearmDirection(outward, spread);
      if (elbow && hand && forearm) {
        const localHand = elbow.worldToLocal(hand.getWorldPosition(new THREE.Vector3())).normalize();
        elbow.quaternion.multiply(new THREE.Quaternion().setFromUnitVectors(localHand, localAxis(elbow, forearm)));
      } else if (elbow) elbow.rotation.y = -Math.sign(direction.x) * 0.18;
    }
    for (const part of ["Shoulder", "UpperArm", "LowerArm"] as const) {
      const joint = `${side}${part}` as const;
      const bone = bones[joint];
      if (!bone) continue;
      // The shoulders roll up and slightly forward. Both relaxed arms flex towards the camera.
      const axis = part === "Shoulder" ? new THREE.Vector3(0, -0.18 * outward, outward).normalize()
        : new THREE.Vector3(-1, 0, 0);
      rest[joint] = { bone, rotation: bone.quaternion.clone(), axis: localAxis(bone, axis) };
    }
  }
  rig.rest = rest;
  const limits: JointLimit[] = [];
  for (const [name, degrees] of Object.entries({
    spine: 6, chest: 9, upperChest: 5, neck: 12, head: 16,
    leftShoulder: 4, rightShoulder: 4, leftUpperArm: 9, rightUpperArm: 9,
    leftLowerArm: 12, rightLowerArm: 12,
  })) {
    const bone = bones[name as Joint];
    if (bone) limits.push({ bone, rest: bone.quaternion.clone(), radians: THREE.MathUtils.degToRad(degrees) });
  }
  portraitLimits.set(rig.root, limits);
}

const deltaRotation = new THREE.Quaternion();
function rotateFromRest(rest: ArmRest | undefined, angle: number) {
  if (rest) rest.bone.quaternion.copy(rest.rotation).multiply(deltaRotation.setFromAxisAngle(rest.axis, angle));
}

// Add one speech beat to the current mocap pose. VrmStage restores that pose after drawing.
function applySpeakingArms(rig: AvatarRig, body: ActingFrame["upperBody"]) {
  for (const [joint, angle] of [
    ["rightShoulder", -body.rightShoulderRoll], ["rightUpperArm", body.rightArmPitch], ["rightLowerArm", body.rightElbowFlex],
  ] as const) {
    const rest = rig.rest?.[joint];
    if (rest && angle) rest.bone.quaternion.multiply(deltaRotation.setFromAxisAngle(rest.axis, angle));
  }
}

export function applyIdleArms({ rest }: AvatarRig, shoulderLift: number, rightArmLift: number, rightElbowBend: number) {
  rotateFromRest(rest?.leftShoulder, shoulderLift);
  rotateFromRest(rest?.rightShoulder, shoulderLift);
  rotateFromRest(rest?.rightUpperArm, rightArmLift);
  rotateFromRest(rest?.rightLowerArm, rightElbowBend);
}

function measurePortrait(rig: AvatarRig) {
  rig.root.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(rig.root);
  const height = box.max.y - box.min.y || 1.6;
  const head = rig.bones.head?.getWorldPosition(new THREE.Vector3()) ?? new THREE.Vector3(
    (box.min.x + box.max.x) / 2, box.min.y + height * 0.89, (box.min.z + box.max.z) / 2,
  );
  const chest = rig.bones.upperChest ?? rig.bones.chest;
  const chestY = chest?.getWorldPosition(new THREE.Vector3()).y;
  // A small orbit places asymmetric backpack attachments behind the shoulder.
  const side = (box.max.x + box.min.x - 2 * head.x) / height;
  const rear = (2 * head.z - box.min.z - box.max.z) / height;
  const orbit = rig.vrm ? -Math.sign(side) * THREE.MathUtils.degToRad(12) *
    THREE.MathUtils.smoothstep(Math.abs(side), 0.06, 0.16) * THREE.MathUtils.smoothstep(rear, 0.04, 0.13) : 0;
  return { head, height, crownY: box.max.y, chestY, orbit };
}

// At the head plane. A known upper torso keeps waist-mounted clothing below the shot.
export function portraitBottomY(headY: number, height: number, chestY?: number) {
  const base = headY - height * 0.31;
  return chestY === undefined ? base : Math.max(base, Math.min(headY - height * 0.13, chestY - height * 0.002));
}
export const portraitFov = 28;

export function framePortrait(rig: AvatarRig, camera: THREE.PerspectiveCamera, portrait = measurePortrait(rig)) {
  const { head, height, crownY } = portrait;
  const top = crownY + height * 0.05;
  const bottom = portraitBottomY(head.y, height, portrait.chestY);
  const vertical = (top - bottom) / 2;
  const shoulderRoom = height * 0.17 / Math.max(camera.aspect, 0.1);
  const halfHeight = Math.max(vertical, Math.min(shoulderRoom, vertical * 1.08));
  const centerY = bottom + halfHeight;
  const distance = halfHeight / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
  camera.position.set(head.x + distance * Math.sin(portrait.orbit), centerY, head.z + distance * Math.cos(portrait.orbit));
  camera.near = distance / 100;
  camera.far = distance + height * 5;
  camera.lookAt(head.x, centerY, head.z);
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld(true);
  return portrait;
}
