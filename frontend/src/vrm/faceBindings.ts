import { VRMExpressionMorphTargetBind, type VRM } from "@pixiv/three-vrm";
import type { BufferGeometry, Mesh } from "three";
import { emotionProfiles, faceChannels, normalizePhraseEmotion, type FaceChannel, type FaceWeights, type PhraseEmotion } from "./phraseEmotion.ts";
import { protectFaceVertices } from "./protectFaceVertices.ts";

export type RigEmotion = PhraseEmotion | FaceWeights;
export const unitWeight = (v: number) => Number.isFinite(v) ? Math.max(0, Math.min(1, v)) : 0;
const keyOf = (mesh: Mesh, index: number) => mesh.uuid + ":" + index;
type Channel = FaceChannel | "legacyHappy";
type Target = { mesh: Mesh; influences: number[]; index: number; channels: Map<Channel, number> };

/** Resolve by primitive and index once. Aliases can refer to the same physical
 * target, including across multiple VRM expressions or normalized PMX names. */
class FaceBindings {
  private targets = new Map<string, Target>();
  private protectedKeys: Set<string>;

  constructor(protectedKeys: Set<string>) {
    this.protectedKeys = protectedKeys;
  }

  bind(mesh: Mesh, index: number | undefined, channel: Channel, scale = 1) {
    const influences = mesh.morphTargetInfluences;
    if (index === undefined || !influences || influences[index] === undefined) return false;
    const key = keyOf(mesh, index);
    if (this.protectedKeys.has(key)) return false;
    let target = this.targets.get(key);
    if (!target) {
      target = { mesh, influences, index, channels: new Map() };
      this.targets.set(key, target);
    }
    target.channels.set(channel, Math.max(scale, target.channels.get(channel) ?? 0));
    return true;
  }

  protectVertices(mesh: Mesh, reserved: Iterable<number>, shared = false) {
    const indices = Array.from(this.targets.values())
      .filter(target => target.mesh === mesh && !(target.channels.size === 1 && target.channels.has("legacyHappy")))
      .map(target => target.index);
    protectFaceVertices(mesh, reserved, indices, shared);
  }

  boundIndices(mesh: Mesh): number[] {
    return Array.from(this.targets.values())
      .filter(target => target.mesh === mesh)
      .map(target => target.index);
  }

  remapMesh(mesh: Mesh, indexMap: ReadonlyMap<number, number>): void {
    const influences = mesh.morphTargetInfluences;
    if (!influences) return;
    const remapped = new Map<string, Target>();
    for (const [key, target] of this.targets) {
      if (target.mesh !== mesh) {
        remapped.set(key, target);
        continue;
      }
      const nextIndex = indexMap.get(target.index);
      if (nextIndex === undefined) continue;
      remapped.set(keyOf(mesh, nextIndex), { ...target, influences, index: nextIndex });
    }
    this.targets = remapped;
  }

  clear() {
    for (const { influences, index } of this.targets.values()) influences[index] = 0;
  }

  apply(happy: number, emotion?: RigEmotion) {
    const face = typeof emotion === "object" && emotion ? emotion : emotionProfiles[normalizePhraseEmotion(emotion)].face;
    // Three arguments retain the original mouth-corner smile. With
    // a fourth argument the idle smile joins the protected facial mix instead.
    const smileChannel: Channel = emotion === undefined ? "legacyHappy" : "happy";
    for (const { influences, index, channels } of this.targets.values()) {
      let weight = influences[index];
      for (const [channel, scale] of channels) {
        const expression = channel === "legacyHappy" ? 0 : unitWeight(face[channel]);
        const smile = channel === smileChannel ? unitWeight(happy) : 0;
        weight += (expression + smile) * scale;
      }
      influences[index] = unitWeight(weight);
    }
  }
}

// PMX expression channels use the brows and cheeks. The five vowels and the
// eyelids keep exclusive ownership even if a replacement PMX aliases a slot.
const pmxNames: Record<Channel, string[]> = {
  legacyHappy: ["口角上げ", "にこり"],
  happy: ["にこり", "笑眉", "happy", "口角上げ"],
  relaxed: ["にこり2", "にこり", "relaxed"],
  surprised: ["上", "驚き眉", "surprised"],
  sad: ["困る", "悲しい", "哀眉", "难过", "sad", "brow_sad"],
  angry: ["怒り", "怒り眉", "怒眉", "生气", "angry", "brow_angry"],
  blush: ["照れ", "照れ2", "脸红", "頬染め", "blush", "cheek"],
  browLift: ["怪訝右", "右上", "真面目"],
};

function isolateCheekMorph(mesh: Mesh, morphIndex: number | undefined) {
  if (morphIndex === undefined) return;
  const geom = mesh.geometry;
  const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
  const indexAttr = geom.index;
  if (!indexAttr || !geom.groups.length || mats.length < 2) return;
  const cheekVerts = new Set<number>();
  for (const group of geom.groups) {
    const mat = mats[group.materialIndex ?? 0];
    if (!mat || !/cheek|blush|頬|照れ/i.test(mat.name || "")) continue;
    // MMDLoader leaves diffuse.a=1 decal textures (e.g. 32-bit RGBA TGA cheek overlays) opaque;
    // enable alpha blending without depth writes so transparent eye-adjacent regions stay clear.
    if ("map" in mat && mat.map) {
      mat.transparent = true;
      mat.depthWrite = false;
      mat.needsUpdate = true;
    }
    for (let i = group.start; i < group.start + group.count; i++) cheekVerts.add(indexAttr.getX(i));
  }
  if (!cheekVerts.size) return;
  const morphs = { ...geom.morphAttributes };
  let changed = false;
  for (const kind of ["position", "normal"] as const) {
    const shapes = geom.morphAttributes[kind];
    const original = shapes?.[morphIndex];
    if (!shapes || !original) continue;
    const base = geom.morphTargetsRelative ? undefined : geom.attributes[kind];
    let masked: (typeof shapes)[number] | undefined;
    for (let i = 0; i < original.count; i++) {
      if (cheekVerts.has(i)) continue;
      const bx = base?.getX(i) ?? 0, by = base?.getY(i) ?? 0, bz = base?.getZ(i) ?? 0;
      if (original.getX(i) === bx && original.getY(i) === by && original.getZ(i) === bz) continue;
      masked ??= original.clone();
      masked.setXYZ(i, bx, by, bz);
    }
    if (masked) {
      morphs[kind] = shapes.slice();
      morphs[kind]![morphIndex] = masked;
      changed = true;
    }
  }
  if (changed) geom.morphAttributes = morphs;
}

// A composite brow preset can lower the brows beneath a fringe. Reuse its
// travel only on the independent brow vertices. Keep the inner/outer angle
// readable without applying the composite's eyelid or mouth deformation.
function calibrateBrow(mesh: Mesh, names: ReadonlyMap<string, number>, name: string, index: number, sad: boolean) {
  const geom = mesh.geometry, shapes = geom.morphAttributes.position, base = geom.attributes.position;
  const alt = names.get(name + "a") ?? names.get(name + "b") ?? names.get(name + "2");
  if (geom.morphTargetsRelative || alt === undefined || alt === index || !shapes?.[alt] || !shapes[index]) return;
  const brow = shapes[index], composite = shapes[alt], points: number[] = [];
  let left = Infinity, right = -Infinity, low = Infinity, high = -Infinity;
  for (let i = 0; i < brow.count; i++) {
    if (brow.getY(i) === base.getY(i) && brow.getX(i) === base.getX(i) && brow.getZ(i) === base.getZ(i)) continue;
    const x = base.getX(i), y = base.getY(i);
    left = Math.min(left, x); right = Math.max(right, x); low = Math.min(low, y); high = Math.max(high, y);
    points.push(i);
  }
  const mid = (left + right) / 2, half = (right - left) / 2;
  if (points.length < 8 || !(half > 0) || high - low > .62 * half) return;
  let inner = half;
  for (const i of points) inner = Math.min(inner, Math.abs(base.getX(i) - mid));
  if (inner < half * .09 || inner > half * .8) return; // Not two separate brow arches.
  const width = half - inner, target = brow.clone();
  for (const i of points) {
    const medial = 1 - (Math.abs(base.getX(i) - mid) - inner) / width;
    const travel = Math.max(-width * .28, Math.min(width * .28, composite.getY(i) - brow.getY(i)));
    const tilt = (2 * medial - 1) * width * (sad ? .24 : -.065);
    target.setY(i, brow.getY(i) + (sad ? .48 : .25) * travel + tilt);
  }
  const calibrated = shapes.slice(); calibrated[index] = target;
  geom.morphAttributes.position = calibrated;
}

export function bindPmxFace(mesh: Mesh, names: ReadonlyMap<string, number>, protectedIndices: (number | undefined)[]) {
  const protectedMorphs = new Set(protectedIndices.filter((i): i is number => i !== undefined));
  const reserved = new Set(Array.from(protectedMorphs, i => keyOf(mesh, i)));
  const face = new FaceBindings(reserved);
  // Many cheek decals start behind the skin and emerge only near unit weight.
  const gain: Partial<Record<Channel, number>> = { blush: 2.2, sad: 1.85, angry: 1.65 };
  for (const channel of ["legacyHappy", ...faceChannels] as const) {
    for (const name of pmxNames[channel]) {
      const idx = names.get(name);
      if (face.bind(mesh, idx, channel, gain[channel] ?? 1)) {
        if (channel === "blush") isolateCheekMorph(mesh, idx);
        if ((channel === "sad" || channel === "angry") && idx !== undefined) calibrateBrow(mesh, names, name, idx, channel === "sad");
        break;
      }
    }
  }
  face.protectVertices(mesh, protectedMorphs);
  return face;
}

export function bindVrmFace(vrm: VRM) {
  const manager = vrm.expressionManager;
  const reserved = new Set<string>();
  const lidsAndLips = new Set([...(manager?.mouthExpressionNames ?? []), ...(manager?.blinkExpressionNames ?? [])]);
  const protectedNames = new Set([...lidsAndLips, ...(manager?.lookAtExpressionNames ?? [])]);
  const protectedMorphs = new Map<Mesh, Set<number>>();
  for (const name of protectedNames) {
    for (const bind of manager?.getExpression(name)?.binds ?? []) {
      if (!(bind instanceof VRMExpressionMorphTargetBind)) continue;
      for (const mesh of bind.primitives) {
        reserved.add(keyOf(mesh, bind.index));
        if (lidsAndLips.has(name)) {
          const indices = protectedMorphs.get(mesh) ?? new Set<number>();
          indices.add(bind.index);
          protectedMorphs.set(mesh, indices);
        }
      }
    }
  }
  const face = new FaceBindings(reserved);
  const expressions = faceChannels.flatMap(channel => {
    const expression = manager?.getExpression(channel);
    if (!expression || protectedNames.has(channel)) return [];
    for (const bind of expression.binds) {
      if (bind instanceof VRMExpressionMorphTargetBind) {
        for (const mesh of bind.primitives) {
          face.bind(mesh, bind.index, channel, bind.weight);
          if (channel === "happy") face.bind(mesh, bind.index, "legacyHappy", bind.weight);
        }
      }
    }
    return [expression];
  });
  // Some rigs also have independent, unregistered cheek and brow morphs.
  const geometryUsers = new Map<BufferGeometry, number>();
  vrm.scene.traverse(object => {
    const mesh = object as Mesh;
    if (mesh.isMesh) geometryUsers.set(mesh.geometry, 1 + (geometryUsers.get(mesh.geometry) ?? 0));
    if (!mesh.morphTargetDictionary) return;
    face.bind(mesh, mesh.morphTargetDictionary.cheek, "blush");
    face.bind(mesh, mesh.morphTargetDictionary.eye_brow_up_R, "browLift");
  });
  for (const [mesh, indices] of protectedMorphs) {
    face.protectVertices(mesh, indices, (geometryUsers.get(mesh.geometry) ?? 0) > 1);
  }
  return {
    beforeUpdate() {
      face.clear();
      // A binary preset may switch textures and override the entire mouth or
      // blink group. Sample its safe geometry continuously after vrm.update().
      for (const expression of expressions) expression.weight = 0;
    },
    apply(happy: number, emotion?: RigEmotion) { face.apply(happy, emotion); },
  };
}
