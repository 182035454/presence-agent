import * as THREE from "three";
import { getMmdBones, portraitBottomY } from "./avatarRig.ts";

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
  const headY = point(frame.head)?.y ?? bounds.min.y + height * 0.89;
  const bottom = portraitBottomY(headY, height);
  const chestY = point(frame.upperChest ?? frame.chest)?.y ?? headY - height * 0.16;
  const regions = new Map<THREE.Object3D, { region: Region; point: THREE.Vector3 }>();
  function mark(bone: THREE.Bone | undefined, region: Region) {
    if (bone) regions.set(bone, { region, point: point(bone)! });
  }
  mark(frame.spine, "spine");
  mark(frame.chest, "chest"); mark(frame.upperChest, "chest");
  mark(frame.head, "head"); mark(frame.neck, "head");
  for (const side of ["left", "right"] as const) {
    for (const part of ["Shoulder", "UpperArm", "LowerArm", "Hand"] as const) mark(frame[`${side}${part}`], "arm");
  }

  // Retain the head cloth down to the chest and the proximal part of each sleeve.
  // A wrist-mounted cuff has its own arm anchor, even if it hangs below the chest.
  // The waist often owns an entire skirt lattice despite its first row being on screen.
  const center = new THREE.Vector3();
  const eligible = rigidBodies.map(body => {
    center.fromArray(body.position);
    const bone = bones[body.boneIndex];
    if (bone) center.applyMatrix4(bind[body.boneIndex]);
    let attachment;
    for (let node: THREE.Object3D | null = bone; node && !attachment; node = node.parent) attachment = regions.get(node);
    if (body.type === 0) return !!(bone && regions.has(bone)) ||
      center.y >= (attachment ? bottom : chestY - 0.04 * height);
    if (center.y < bottom || !bone) return false;
    if (attachment?.region === "arm") return center.distanceToSquared(attachment.point) <= (height * 0.13) ** 2;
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
  return { rigidBodies: bodies, constraints: joints };
}
