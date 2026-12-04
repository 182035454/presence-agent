import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import type { VRM, VRMHumanBoneName } from "@pixiv/three-vrm";
import { createVRMAnimationClip, VRMAnimationLoaderPlugin, VRMAnimation } from "@pixiv/three-vrm-animation";
import { getMmdBones } from "./avatarRig.ts";
import { garmentForearmDirection, loweredArmDirection, pmxArmSpread } from "./pmxArmClearance.ts";

const labels = {
  LookAround: "环顾", Thinking: "安静思考", Relax: "放松舒展", Sleepy: "犯困发呆", Blush: "害羞",
};
type Habit = keyof typeof labels;
type ClipName = "idle_loop" | Habit;
const habits = Object.keys(labels) as Habit[];
const wakeFade = 0.3;
const loader = new GLTFLoader().register(parser => new VRMAnimationLoaderPlugin(parser));

// Apply the same envelope in normalized humanoid space *before* the VRM 0/1
// conversion or the PMX bind-axis conversion. Accessory and position tracks
// are deliberately not targets of seated portrait animation.
function portraitAnimation(source: VRMAnimation, spread?: number) {
  const out = new VRMAnimation();
  out.duration = source.duration;
  out.restHipsPosition.copy(source.restHipsPosition);
  const angle: Partial<Record<VRMHumanBoneName, number>> = {
    spine: 2, chest: 3, upperChest: 2, neck: 4, head: 8,
    leftShoulder: 2, rightShoulder: 2, leftUpperArm: 5.5, rightUpperArm: 5.5,
    leftLowerArm: 7, rightLowerArm: 7, leftHand: 8, rightHand: 8,
  };
  const rest = new THREE.Quaternion(), sample = new THREE.Quaternion(), safe = new THREE.Quaternion();
  for (const [joint, raw] of source.humanoidTracks.rotation) {
    const finger = /^(?:left|right)(?:Thumb|Index|Middle|Ring|Little)/.test(joint);
    const degrees = angle[joint] ?? (finger ? 20 : 0);
    if (!degrees) continue;
    const side = joint.startsWith("left") ? 1 : -1;
    rest.identity();
    if (joint.endsWith("UpperArm")) {
      const down = spread === undefined ? new THREE.Vector3(side * .23, -1, .08).normalize() : loweredArmDirection(side, spread);
      rest.setFromUnitVectors(new THREE.Vector3(side, 0, 0), down);
    } else if (joint.endsWith("LowerArm")) {
      const forearm = spread === undefined ? undefined : garmentForearmDirection(side, spread);
      if (forearm && spread !== undefined) {
        const horizontal = new THREE.Vector3(side, 0, 0);
        const upper = new THREE.Quaternion().setFromUnitVectors(horizontal, loweredArmDirection(side, spread));
        rest.setFromUnitVectors(horizontal, forearm.applyQuaternion(upper.invert()));
      } else rest.setFromAxisAngle(new THREE.Vector3(0, 1, 0), -side * .18);
    }
    const limit = THREE.MathUtils.degToRad(degrees);
    const track = raw.clone();
    for (let i = 0; i < raw.values.length; i += 4) {
      sample.fromArray(raw.values, i).normalize();
      const distance = rest.angleTo(sample);
      // Smooth saturation keeps a small visible change even near an authored extreme.
      const mix = distance > 1e-7 ? limit * Math.tanh(.55 * distance / limit) / distance : .55;
      safe.copy(rest).slerp(sample, mix).normalize().toArray(track.values, i);
    }
    out.humanoidTracks.rotation.set(joint, track);
  }
  return out;
}

export function createMmdAnimationClip(animation: VRMAnimation, mesh: THREE.SkinnedMesh): THREE.AnimationClip {
  const bones = getMmdBones(mesh);
  const { skeleton } = mesh;
  const armBases = new Map<THREE.Object3D, THREE.Quaternion>();
  const identity = new THREE.Quaternion();
  function bindPosition(bone: THREE.Bone) {
    const inverse = skeleton.boneInverses[skeleton.bones.indexOf(bone)];
    return new THREE.Vector3().setFromMatrixPosition(inverse.clone().invert());
  }
  for (const side of ["left", "right"] as const) {
    const horizontal = new THREE.Vector3(side === "left" ? 1 : -1, 0, 0);
    const arm = bones[`${side}UpperArm`], elbow = bones[`${side}LowerArm`], hand = bones[`${side}Hand`];
    for (const [bone, child] of [[arm, elbow ?? hand], [elbow, hand]]) {
      if (!bone || !child) continue;
      const direction = bindPosition(child).sub(bindPosition(bone));
      if (direction.lengthSq() > 0) {
        armBases.set(bone, new THREE.Quaternion().setFromUnitVectors(horizontal, direction.normalize()));
      }
    }
  }
  // Twist bones, hands and fingers inherit the nearest measured arm basis.
  function basis(node: THREE.Object3D | null) {
    for (; node; node = node.parent) {
      const rotation = armBases.get(node);
      if (rotation) return rotation;
    }
    return identity;
  }
  const tracks: THREE.QuaternionKeyframeTrack[] = [];
  const q = new THREE.Quaternion();
  // Portrait motion uses rotation tracks above the pelvis. Feet stay in their bind pose.
  for (const [joint, source] of portraitAnimation(animation, pmxArmSpread(mesh, bones)).humanoidTracks.rotation) {
    const bone = bones[joint];
    if (!bone) continue;
    const parentBasis = basis(bone.parent), inverseBasis = basis(bone).clone().invert();
    const track = source.clone();
    track.name = `${bone.uuid}.quaternion`;
    for (let i = 0; i < track.values.length; i += 4) {
      q.fromArray(track.values, i).premultiply(parentBasis).multiply(inverseBasis).toArray(track.values, i);
    }
    tracks.push(track);
  }
  return new THREE.AnimationClip("VRMA", animation.duration, tracks);
}

type Target = VRM | THREE.SkinnedMesh;
export async function loadVrmaClip(target: Target, url: string) {
  const gltf = await loader.loadAsync(url);
  const animation = gltf.userData.vrmAnimations?.[0];
  if (!animation) throw new Error("文件中没有 VRMA 动作");
  return "humanoid" in target ? createVRMAnimationClip(portraitAnimation(animation), target) : createMmdAnimationClip(animation, target);
}

export class VrmaPlayer {
  readonly mixer: THREE.AnimationMixer;
  private actions = new Map<ClipName, THREE.AnimationAction>();
  private state: ClipName = "idle_loop";
  private lastHabit?: Habit;
  private nextHabitAt = 5;
  private interruptedFade?: { weight: number; end: number };
  private disposed = false;

  constructor(root: THREE.Object3D) {
    this.mixer = new THREE.AnimationMixer(root);
  }

  static load(target: Target) {
    const player = new VrmaPlayer("humanoid" in target ? target.scene : target);
    for (const name of ["idle_loop", ...habits] as const) {
      loadVrmaClip(target, `/animations/${name}.vrma`).then(clip => {
        if (!player.disposed) player.addClip(name, clip);
      }).catch(error => {
        if (!player.disposed) console.warn(`无法加载动作 ${name}`, error);
      });
    }
    return player;
  }

  addClip(name: ClipName, clip: THREE.AnimationClip) {
    const action = this.mixer.clipAction(clip);
    if (name === "idle_loop") action.setLoop(THREE.LoopRepeat, Infinity).play().fadeIn(wakeFade);
    else {
      action.setLoop(THREE.LoopOnce, 1);
      action.clampWhenFinished = true;
    }
    this.actions.set(name, action);
  }

  private returnToIdle(idle: THREE.AnimationAction) {
    const habit = this.actions.get(this.state)!;
    const weight = habit.getEffectiveWeight();
    idle.enabled = true; // Resume the breathing loop at its current phase.
    habit.setEffectiveWeight(weight).crossFadeTo(idle, wakeFade, false);
    if (weight < 1) this.interruptedFade = { weight, end: this.mixer.time + wakeFade };
    this.state = "idle_loop";
  }

  update(dt: number, active: boolean, random = Math.random) {
    const idle = this.actions.get("idle_loop");
    if (!idle) return;
    if (active) {
      this.nextHabitAt = this.mixer.time + dt + 5;
      if (this.state !== "idle_loop") this.returnToIdle(idle);
    }

    // Three starts fadeIn at zero. When reversing mid-fade, retain idle's existing share.
    if (this.interruptedFade) {
      const { weight, end } = this.interruptedFade;
      const remaining = Math.max(0, (end - this.mixer.time - dt) / wakeFade);
      idle.setEffectiveWeight(1 - weight * remaining);
      if (remaining === 0) this.interruptedFade = undefined;
    }
    this.mixer.update(dt);

    if (!active && this.state !== "idle_loop" && this.actions.get(this.state)!.paused) {
      this.returnToIdle(idle);
      this.nextHabitAt = this.mixer.time + 1.5 + random() * 1.5;
    } else if (!active && this.state === "idle_loop" && this.mixer.time >= this.nextHabitAt) {
      const choices = habits.filter(name => name !== this.lastHabit && this.actions.has(name));
      if (choices.length) {
        const name = choices[Math.floor(random() * choices.length)];
        const next = this.actions.get(name)!.reset().setEffectiveWeight(1).play();
        idle.crossFadeTo(next, 0.55, false);
        this.state = this.lastHabit = name;
        this.mixer.update(0); // Evaluate the new weights even if the very next frame interrupts.
      }
    }

    const state = this.state;
    return {
      state, label: state === "idle_loop" ? "" : labels[state], isHabit: state !== "idle_loop",
      blinkFloor: state === "Sleepy" ? 0.25 : 0, happyAdd: state === "Blush" || state === "Relax" ? 0.16 : 0,
    };
  }

  dispose() {
    this.disposed = true;
    this.mixer.stopAllAction();
    this.mixer.uncacheRoot(this.mixer.getRoot());
    this.actions.clear();
  }
}
