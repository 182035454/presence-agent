import { Vector3, type Bone, type Object3D, type SkinnedMesh } from "three";

type Joints = Partial<Record<`${"left"|"right"}${"Shoulder"|"UpperArm"|"LowerArm"|"Hand"}`|"head"|"neck", Bone>>;
const cache = new WeakMap<SkinnedMesh, number>();

/** Estimate the outer surface near a naturally lowered wrist from the bind
 * mesh. Leave a forearm radius and room for the bounded gesture to swing in.
 * Wide cuffs and hair follow their own anchors and must not widen this pose. */
export function pmxArmSpread(mesh: SkinnedMesh, joints: Joints): number {
  const cached = cache.get(mesh);
  if (cached !== undefined) return cached;
  const { bones, boneInverses } = mesh.skeleton, attr = mesh.geometry.attributes;
  const { position, skinWeight, skinIndex } = attr;
  const bind = (b: Bone) => new Vector3().setFromMatrixPosition(boneInverses[bones.indexOf(b)].clone().invert());
  const omit = new Set<Object3D | undefined>([joints.head, joints.neck, joints.leftShoulder, joints.rightShoulder,
    joints.leftUpperArm, joints.rightUpperArm]);
  const excluded = bones.map(b => {
    for (let node: Object3D | null = b; node; node = node.parent) if (omit.has(node)) return true;
    return false;
  });
  let spread = .20;
  if (joints.leftUpperArm && joints.rightUpperArm && position && skinIndex && skinWeight) {
    const center = (bind(joints.leftUpperArm).x + bind(joints.rightUpperArm).x) * .5;
    for (const side of ["left", "right"] as const) {
      const upper = joints[`${side}UpperArm`], lower = joints[`${side}LowerArm`], hand = joints[`${side}Hand`];
      if (!upper || !lower || !hand) continue;
      const s = bind(upper), e = bind(lower), w = bind(hand);
      const reach = s.distanceTo(e) + e.distanceTo(w), sign = Math.sign(s.x - center);
      if (reach < 1e-6 || !sign) continue;
      const bins: number[][] = [[], [], []];
      for (let i = 0; i < position.count; i++) {
        const drop = s.y - position.getY(i), t = drop / reach, z = (position.getZ(i) - s.z) / reach;
        if (t < .66 || t > 1.05 || z < -.04 || z > .40 || sign * (position.getX(i) - center) < 0) continue;
        let attached = false;
        for (let k = 0; k < 4; k++) if (skinWeight.getComponent(i, k) > .2 && excluded[skinIndex.getComponent(i, k)]) attached = true;
        if (attached) continue;
        const lateral = sign * (position.getX(i) - s.x);
        bins[t < .79 ? 0 : t < .92 ? 1 : 2].push((lateral + .15 * reach) / drop);
      }
      for (const bin of bins) if (bin.length >= 12) {
        bin.sort((a,b)=>a-b);
        spread = Math.max(spread, bin[Math.floor((bin.length - 1) * .97)]);
      }
    }
  }
  spread = Math.min(.62, spread);
  cache.set(mesh, spread);
  return spread;
}

export function loweredArmDirection(sign: number, spread: number) {
  const extra = Math.max(0, spread - .20);
  // Leave the upper arm hanging so a shoulder-mounted sleeve does not fan
  // sideways. Most of the clearance comes from a small forward elbow bend.
  return new Vector3(sign * (.20 + extra * .12), -1, .08 + extra * .58).normalize();
}

export function garmentForearmDirection(sign: number, spread: number) {
  const extra = spread - .20;
  return extra > 0 ? new Vector3(sign * (.20 + extra * 1.05), -1, .25 + extra * 1.9).normalize() : undefined;
}
