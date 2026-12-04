import { Vector3, type SkinnedMesh } from "three";
import { PMX_MOUTH } from "../audio/lipSyncEngine.ts";

type Vowel = keyof typeof PMX_MOUTH;
const aliases: Record<Vowel, string[]> = {
  aa: ["あ", "aa", "a", "啊"], ih: ["い", "ih", "i", "咿", "衣"],
  ou: ["う", "ou", "u", "呜", "乌"], ee: ["え", "ee", "e", "诶"],
  oh: ["お", "oh", "o", "哦"],
};

/** Calibrate the authored mouth in bind space. Mixing weights alone cannot
 * open a vowel whose source barely separates the lips. Keep the phoneme's
 * width and protrusion, and borrow only vertical jaw travel from open A. */
export function bindPmxMouth(mesh: SkinnedMesh, names: ReadonlyMap<string, number>, eyeDistance: number) {
  const slots = new Map<string, number>();
  const geometry = mesh.geometry, base = geometry.attributes.position;
  const shapes = geometry.morphAttributes.position;
  for (const [vowel, candidates] of Object.entries(aliases)) {
    for (const name of candidates) {
      const index = names.get(name);
      if (index !== undefined) { slots.set(PMX_MOUTH[vowel as Vowel], index); break; }
    }
  }
  if (!shapes?.length || !base || geometry.morphTargetsRelative) return slots;
  const spans = new Map<number, number>();
  const span = (idx: number) => {
    const cached = spans.get(idx);
    if (cached !== undefined) return cached;
    const attr = shapes[idx];
    let lo = 0, hi = 0;
    if (attr) for (let i = 0; i < attr.count; i++) {
      const y = attr.getY(i) - base.getY(i);
      lo = Math.min(lo, y); hi = Math.max(hi, y);
    }
    spans.set(idx, hi - lo);
    return hi - lo;
  };
  const canonicalA = slots.get("あ");
  if (canonicalA === undefined || !shapes[canonicalA]) return slots;
  const source = new Map<string, number>();
  for (const [kana, index] of slots) {
    // Numbered variants in MMD are common. Use a wider authored vowel only
    // when it is the same phoneme, with comparable extents.
    let best = index;
    const original = span(index);
    for (const name of [kana + "2", kana + "3", kana + kana]) {
      const alt = names.get(name);
      if (alt !== undefined && span(alt) > span(best) && span(alt) <= 3 * original) best = alt;
    }
    source.set(kana, best);
  }
  const open = source.get("あ")!, openSpan = span(open);
  if (!(openSpan > 0)) return slots;
  const extent = new Vector3(), min = new Vector3(Infinity, Infinity, Infinity), max = min.clone().negate();
  for (let i = 0; i < base.count; i++) {
    if (shapes[open].getY(i) === base.getY(i)) continue;
    extent.fromBufferAttribute(base, i); min.min(extent); max.max(extent);
  }
  const scale = eyeDistance > 0 ? eyeDistance : (max.x - min.x) * 1.15;
  if (!(scale > 0 && Number.isFinite(scale))) return slots;
  const jaw: Record<string, number> = { "あ": .40, "い": .15, "う": .21, "え": .32, "お": .36 };
  const calibrated = shapes.slice();
  for (const [kana, index] of slots) {
    const selected = source.get(kana)!, authored = shapes[selected];
    if (!authored) continue;
    const mix = Math.max(0, Math.min(1.25, (scale * jaw[kana] - span(selected)) / openSpan));
    if (!mix && selected === index) continue;
    const target = authored.clone();
    for (let i = 0; i < target.count; i++) {
      target.setY(i, authored.getY(i) + mix * (shapes[open].getY(i) - base.getY(i)));
    }
    target.name = shapes[index].name;
    calibrated[index] = target;
  }
  geometry.morphAttributes.position = calibrated;
  return slots;
}
