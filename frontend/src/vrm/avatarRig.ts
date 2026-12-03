import * as THREE from "three";
import { mouthWeights, type MouthFrame } from "../audio/lipSyncEngine.ts";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { VRMExpressionMorphTargetBind, VRMLoaderPlugin, VRMUtils, type VRM, type VRMHumanBoneName } from "@pixiv/three-vrm";
import { VRMLookAtQuaternionProxy } from "@pixiv/three-vrm-animation";
import type { MmdPhysicsProfile, PhysicsStats } from "./pmxPhysicsProfile.ts";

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
  express(mouth: number | MouthFrame, blink: number, happy: number): void;
  update(delta: number): void;
  resetPhysics?(): void;
  dispose(): void;
}

async function mmdRig(mesh: THREE.SkinnedMesh, profile: MmdPhysicsProfile = "portrait"): Promise<AvatarRig> {
  const { loadMmdPhysics } = await import("./mmdPhysics.ts");
  let physics: Awaited<ReturnType<typeof loadMmdPhysics>> | undefined = await loadMmdPhysics(mesh, profile);
  const morphs = new Map(Object.entries(mesh.morphTargetDictionary ?? {}).map(([name, index]) => [normalize(name), index]));
  const mouthIndex = morphs.get("あ") ?? morphs.get("a") ?? morphs.get("啊");
  let usingVowels = false;
  const blinkIndex = morphs.get("まばたき") ?? morphs.get("眨眼") ?? morphs.get("blink");
  const happyIndex = morphs.get("口角上げ") ?? morphs.get("にこり");
  return {
    root: mesh, bones: getMmdBones(mesh), physicsStats: physics.stats,
    express(mouth, blink, happy) {
      if (typeof mouth === "number") {
        if (usingVowels) for (const key of ["い", "う", "え", "お"]) {
          const index = morphs.get(key);
          if (index !== undefined) mesh.morphTargetInfluences![index] = 0;
        }
        if (mouthIndex !== undefined) mesh.morphTargetInfluences![mouthIndex] = THREE.MathUtils.clamp(mouth, 0, 1);
      } else {
        for (const [key, weight] of Object.entries(mouthWeights(mouth, "pmx"))) {
          const index = key === "あ" ? mouthIndex : morphs.get(key);
          if (index !== undefined) mesh.morphTargetInfluences![index] = weight;
        }
      }
      usingVowels = typeof mouth !== "number";
      if (blinkIndex !== undefined) mesh.morphTargetInfluences![blinkIndex] = THREE.MathUtils.clamp(blink, 0, 1);
      if (happyIndex !== undefined) mesh.morphTargetInfluences![happyIndex] = THREE.MathUtils.clamp(happy, 0, 1);
    },
    update(delta) { physics?.update(delta); },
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
  const smile = expressions?.getExpression("happy");
  const smileShapes = smile?.isBinary ? smile.binds.filter(bind => bind instanceof VRMExpressionMorphTargetBind) : [];
  return {
    vrm, root: vrm.scene, bones,
    dispose() { VRMUtils.deepDispose(vrm.scene); },
    express(mouth, blink, happy) {
      if (typeof mouth === "number") {
        expressions?.setValue("aa", mouth);
        expressions?.setValue("ih", mouth * 0.25);
        if (usingVowels) for (const key of ["ou", "ee", "oh"]) expressions?.setValue(key, 0);
      } else {
        for (const [key, weight] of Object.entries(mouthWeights(mouth, "vrm"))) expressions?.setValue(key, weight);
      }
      usingVowels = typeof mouth !== "number";
      expressions?.setValue("blink", blink);
      expressions?.setValue("happy", happy);
    },
    update(delta) {
      vrm.update(delta);
      // Seed-san's binary smile also switches textures. Below its threshold, blend just the face geometry.
      if (smile && smile.weight > 0 && smile.outputWeight === 0) {
        for (const shape of smileShapes) shape.applyWeight(smile.weight);
      }
    },
  };
}

function localAxis(bone: THREE.Object3D, direction: THREE.Vector3) {
  return direction.applyQuaternion(bone.getWorldQuaternion(new THREE.Quaternion()).invert());
}

export function relaxArms(rig: AvatarRig) {
  const { bones } = rig;
  const rest: NonNullable<AvatarRig["rest"]> = {};
  for (const side of ["left", "right"] as const) {
    const outward = side === "left" ? 1 : -1;
    const arm = bones[`${side}UpperArm`];
    const elbow = bones[`${side}LowerArm`];
    if (arm) {
      const direction = elbow ? arm.worldToLocal(elbow.getWorldPosition(new THREE.Vector3())).normalize()
        : localAxis(arm, new THREE.Vector3(outward, 0, 0));
      const down = localAxis(arm, new THREE.Vector3(outward * 0.2, -1, 0.08).normalize());
      arm.quaternion.multiply(new THREE.Quaternion().setFromUnitVectors(direction, down));
      if (elbow) elbow.rotation.y = -Math.sign(direction.x) * 0.18;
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
}

const deltaRotation = new THREE.Quaternion();
function rotateFromRest(rest: ArmRest | undefined, angle: number) {
  if (rest) rest.bone.quaternion.copy(rest.rotation).multiply(deltaRotation.setFromAxisAngle(rest.axis, angle));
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
  return { head, height, crownY: box.max.y };
}

export const portraitBottomY = (headY: number, height: number) => headY - height * 0.49;

export function framePortrait(rig: AvatarRig, camera: THREE.PerspectiveCamera, portrait = measurePortrait(rig)) {
  const { head, height, crownY } = portrait;
  const top = crownY + height * 0.07;
  const bottom = portraitBottomY(head.y, height);
  const centerY = (top + bottom) / 2;
  const halfHeight = Math.max((top - bottom) / 2, height * 0.30 / camera.aspect);
  const distance = halfHeight / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
  camera.position.set(head.x, centerY, head.z + distance);
  camera.near = distance / 100;
  camera.far = distance + height * 5;
  camera.lookAt(head.x, centerY, head.z);
  camera.updateProjectionMatrix();
  return portrait;
}
