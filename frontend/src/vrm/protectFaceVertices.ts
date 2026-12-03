import type { BufferAttribute, InterleavedBufferAttribute, Mesh } from "three";

type Attribute = BufferAttribute | InterleavedBufferAttribute;

function displaced(target: Attribute, base: Attribute | undefined, i: number) {
  return target.getX(i) !== (base?.getX(i) ?? 0) || target.getY(i) !== (base?.getY(i) ?? 0) ||
    target.getZ(i) !== (base?.getZ(i) ?? 0);
}

/** Composite expressions can deform the lids/lips even when their morph indices
 * differ. Mask the overlapping vertices once, on independent runtime buffers
 * before the first draw. PMX stores absolute positions, glTF stores deltas. */
export function protectFaceVertices(mesh: Mesh, protectedIndices: Iterable<number>, faceIndices: number[], sharedGeometry: boolean) {
  const source = mesh.geometry;
  const positions = source.morphAttributes.position;
  if (!positions?.length || !faceIndices.length) return;
  const rest = source.morphTargetsRelative ? undefined : source.attributes.position;
  const used = new Set<number>();
  for (const index of protectedIndices) {
    const shape = positions[index];
    if (!shape) continue;
    for (let i = 0; i < shape.count; i++) if (displaced(shape, rest, i)) used.add(i);
  }
  if (!used.size) return;
  const morphs = { ...source.morphAttributes };
  let changed = false;
  for (const kind of ["position", "normal"] as const) {
    const shapes = source.morphAttributes[kind];
    if (!shapes?.length) continue;
    const base = source.morphTargetsRelative ? undefined : source.attributes[kind];
    for (const index of faceIndices) {
      const original = shapes[index];
      if (!original) continue;
      let masked: Attribute | undefined;
      for (const i of used) {
        if (!displaced(original, base, i)) continue;
        masked ??= original.clone();
        masked.setXYZ(i, base?.getX(i) ?? 0, base?.getY(i) ?? 0, base?.getZ(i) ?? 0);
      }
      if (masked) {
        if (morphs[kind] === shapes) morphs[kind] = shapes.slice();
        morphs[kind]![index] = masked;
        changed = true;
      }
    }
  }
  if (changed) {
    if (sharedGeometry) mesh.geometry = source.clone();
    mesh.geometry.morphAttributes = morphs;
  }
}
