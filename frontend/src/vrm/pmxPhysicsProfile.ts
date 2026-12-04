import * as THREE from "three";
import { getMmdBones, portraitBottomY, portraitFov } from "./avatarRig.ts";
import { garmentForearmDirection, loweredArmDirection, pmxArmSpread } from "./pmxArmClearance.ts";

export type MmdPhysicsProfile = "portrait" | "full" | "off";
export interface PhysicsStats {
  readonly profile: MmdPhysicsProfile;
  readonly totalRigidBodies: number;
  readonly activeRigidBodies: number;
  readonly dynamicRigidBodies: number;
  readonly totalConstraints: number;
  readonly activeConstraints: number;
}

interface Body {
  boneIndex: number;
  position: [number, number, number];
  rotation: [number, number, number];
  type: number;
  groupIndex: number;
  groupTarget: number;
  positionDamping: number;
  rotationDamping: number;
  restitution: number;
}
interface Joint { rigidBodyIndex1: number; rigidBodyIndex2: number }
export interface BodyPlan { rigidBodies: Body[]; constraints: Joint[] }
type Region = "head" | "arm" | "chest" | "spine";

// Operate in PMX bind space. The animated mesh can already be posed, scaled or parented.
export function selectPortraitBodies(mesh: THREE.SkinnedMesh, { rigidBodies, constraints }: BodyPlan): BodyPlan {
  const { bones, boneInverses } = mesh.skeleton;
  const bind = boneInverses.map(m => m.clone().invert());
  const frame = getMmdBones(mesh);
  const point = (bone: THREE.Bone | undefined) => bone && new THREE.Vector3().setFromMatrixPosition(bind[bones.indexOf(bone)]);
  if (!mesh.geometry.boundingBox) mesh.geometry.computeBoundingBox();
  const bounds = mesh.geometry.boundingBox!;
  const height = Math.max(bounds.max.y - bounds.min.y, 0.001);
  const head = point(frame.head);
  const headY = head?.y ?? bounds.min.y + height * 0.89;
  const chest = point(frame.upperChest ?? frame.chest);
  const chestY = chest?.y ?? headY - height * 0.16;
  const bottom = portraitBottomY(headY, height, chest?.y);
  const slope = Math.tan(THREE.MathUtils.degToRad(portraitFov / 2));
  const restArms = new Map<THREE.Object3D, { pivot: THREE.Vector3; posed: THREE.Vector3; rotation: THREE.Quaternion }>();
  const regions = new Map<THREE.Object3D, { region: Region; point: THREE.Vector3 }>();
  function mark(bone: THREE.Bone | undefined, region: Region) {
    if (bone) regions.set(bone, { region, point: point(bone)! });
  }
  mark(frame.spine, "spine");
  mark(frame.chest, "chest"); mark(frame.upperChest, "chest");
  mark(frame.head, "head"); mark(frame.neck, "head");
  for (const side of ["left", "right"] as const) {
    const arm = point(frame[`${side}UpperArm`]), elbow = point(frame[`${side}LowerArm`]);
    const sign = side === "left" ? 1 : -1, spread = pmxArmSpread(mesh, frame);
    const down = loweredArmDirection(sign, spread), forearm = garmentForearmDirection(sign, spread);
    const rest = arm && elbow && { pivot: arm, posed: arm, rotation: new THREE.Quaternion()
      .setFromUnitVectors(elbow.clone().sub(arm).normalize(), down) };
    const hand = point(frame[`${side}Hand`]);
    const lowerRest = rest && hand && elbow && forearm ? {
      pivot: elbow, posed: elbow.clone().sub(rest.pivot).applyQuaternion(rest.rotation).add(rest.posed),
      rotation: new THREE.Quaternion().setFromUnitVectors(hand.sub(elbow).normalize(),forearm),
    } : rest;
    for (const part of ["Shoulder", "UpperArm", "LowerArm", "Hand"] as const) {
      const bone = frame[`${side}${part}`];
      mark(bone, "arm");
      const pose = part === "LowerArm" || part === "Hand" ? lowerRest : rest;
      if (bone && pose) restArms.set(bone, pose);
    }
  }

  // Retain the head cloth down to the chest and the proximal part of each sleeve.
  // A wrist-mounted cuff has its own arm anchor, even if it hangs below the chest.
  // The waist often owns an entire skirt lattice despite its first row being on screen.
  const center = new THREE.Vector3(), posed = new THREE.Vector3();
  const eligible = rigidBodies.map(body => {
    center.fromArray(body.position);
    const bone = bones[body.boneIndex];
    if (bone) center.applyMatrix4(bind[body.boneIndex]);
    let anchor: THREE.Object3D | null = bone;
    while (anchor && !regions.has(anchor)) anchor = anchor.parent;
    const attachment = anchor && regions.get(anchor);
    posed.copy(center);
    const armRest = anchor && restArms.get(anchor);
    if (armRest) posed.sub(armRest.pivot).applyQuaternion(armRest.rotation).add(armRest.posed);
    // A rear veil is visible lower than a front sleeve. Pad the frustum for its
    // thickness, breathing and speaking gestures, before pruning disconnected links.
    const padding = attachment?.region === "arm" ? (armRest ? 0.025 : 0.068) : 0.045;
    const softFloor = bottom + (posed.z - (head?.z ?? 0)) * slope - height * padding;
    if (body.type === 0) return !!(bone && regions.has(bone)) ||
      center.y >= (attachment ? bottom : chestY - 0.04 * height);
    if (posed.y < softFloor || !bone) return false;
    if (attachment?.region === "arm" || attachment?.region === "head") return true;
    if (attachment?.region === "spine") return center.y >= chestY + 0.025 * height;
    if (attachment?.region === "chest") return center.y >= chestY && center.distanceToSquared(attachment.point) <= (height * 0.12) ** 2;
    return center.y >= chestY - 0.005 * height;
  });

  // A section cut off from all kinematic anchors would free-fall. Flood only through
  // eligible bodies and rebuild joint indices without modifying the loader's arrays.
  const neighbors = rigidBodies.map((): number[] => []);
  for (const { rigidBodyIndex1: a, rigidBodyIndex2: b } of constraints) {
    if (a === b || !eligible[a] || !eligible[b]) continue;
    neighbors[a].push(b); neighbors[b].push(a);
  }
  const queue = rigidBodies.flatMap((b, i) => b.type === 0 && eligible[i] ? [i] : []);
  const retained = new Set(queue);
  for (let at = 0; at < queue.length; at++) {
    for (const next of neighbors[queue[at]]) {
      if (!retained.has(next)) { retained.add(next); queue.push(next); }
    }
  }
  const remap = new Map<number, number>();
  const bodies = rigidBodies.filter((_, i) => {
    if (!retained.has(i)) return false;
    remap.set(i, remap.size);
    return true;
  });
  const joints = constraints.flatMap(joint => {
    const a = remap.get(joint.rigidBodyIndex1), b = remap.get(joint.rigidBodyIndex2);
    return a === undefined || b === undefined || a === b || (!bodies[a].type && !bodies[b].type)
      ? [] : [{ ...joint, rigidBodyIndex1: a, rigidBodyIndex2: b }];
  });
  return { rigidBodies: portraitCollisionGroups(bodies), constraints: joints };
}

// PMX can share a collision group between cloth and the body. Give each role its
// own Bullet bits so springs govern cloth and every authored body contact survives.
function portraitCollisionGroups(bodies: Body[]): Body[] {
  const anchors = [...new Set(bodies.filter(b => b.type === 0).map(b => b.groupIndex))];
  const cloth = [...new Set(bodies.filter(b => b.type !== 0).map(b => b.groupIndex))];
  if (anchors.length + cloth.length > 16) return bodies;
  function mask(original: number, groups: number[], offset: number) {
    return groups.reduce((bits, group, i) => (original & (1 << group)) ? bits | (1 << (offset + i)) : bits, 0);
  }
  return bodies.map(body => {
    const fixed = body.type === 0;
    return {
      ...body,
      groupIndex: fixed ? anchors.indexOf(body.groupIndex) : anchors.length + cloth.indexOf(body.groupIndex),
      groupTarget: fixed ? mask(body.groupTarget, cloth, anchors.length) : mask(body.groupTarget, anchors, 0),
    };
  });
}
