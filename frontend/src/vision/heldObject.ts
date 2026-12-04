export interface Box { originX: number; originY: number; width: number; height: number }
export const handheldCategories = [
  "cup", "bottle", "wine glass", "bowl", "book", "cell phone", "remote", "mouse", "keyboard",
  "laptop", "scissors", "teddy bear", "clock", "vase", "apple", "banana", "orange", "donut",
  "cake", "potted plant", "handbag", "backpack", "umbrella", "toothbrush", "sports ball",
] as const;
export interface ObjectHit { label: typeof handheldCategories[number]; box: Box; cropB64?: string }
export const HELD_EXPIRE_MS = 1200;
const HELD_BEGIN_MS = 1000;

export function nearFace(object: Box, face: Box) {
  const dx = Math.abs(object.originX + object.width / 2 - face.originX - face.width / 2);
  const dy = Math.abs(object.originY + object.height / 2 - face.originY - face.height / 2);
  const overlapsFace = object.originX < face.originX + face.width && face.originX < object.originX + object.width
    && object.originY < face.originY + face.height && face.originY < object.originY + object.height;
  return !overlapsFace && dx >= face.width * 0.55 && dx <= face.width * 2.6 && dy <= face.height * 1.3;
}

export function gazePoint(box: Box, width: number, height: number, mirrored: boolean) {
  if (!(Number.isFinite(width) && width > 0 && Number.isFinite(height) && height > 0)
      || ![box.originX, box.originY, box.width, box.height].every(Number.isFinite)) {
    return { x: 0, y: 0 };
  }
  const x = 2 * (box.originX + box.width / 2) / width - 1;
  return { x: mirrored ? -x : x, y: 1 - 2 * (box.originY + box.height / 2) / height };
}

export class HeldObject {
  label: ObjectHit["label"] | null = null;
  since = 0;
  lastSeen = 0;
  active = false;

  needsCrop(now: number): boolean {
    return !this.active && this.label !== null && now - this.since >= HELD_BEGIN_MS
      && now - this.lastSeen <= HELD_EXPIRE_MS;
  }

  update(hit: ObjectHit | undefined, now: number): "begin" | "end" | undefined {
    if (this.expire(now)) return "end";
    if (hit && (hit.label === this.label || !this.active)) {
      if (hit.label !== this.label || now - this.lastSeen > HELD_EXPIRE_MS) this.since = now;
      this.label = hit.label;
      this.lastSeen = now;
      if (this.needsCrop(now)) {
        this.active = true;
        return "begin";
      }
    } else if (!this.active) {
      this.label = null;
    }
  }

  expire(now: number): "end" | undefined {
    if (this.active && now - this.lastSeen > HELD_EXPIRE_MS) {
      this.reset();
      return "end";
    }
  }

  reset() { this.label = null; this.active = false; }
}

export function cropJpeg(video: HTMLVideoElement, box: Box): string | undefined {
  if (!(video.videoWidth > 0 && video.videoHeight > 0)
      || ![box.originX, box.originY, box.width, box.height].every(Number.isFinite)) return;
  const left = Math.max(0, box.originX), top = Math.max(0, box.originY);
  const width = Math.min(video.videoWidth, box.originX + box.width) - left;
  const height = Math.min(video.videoHeight, box.originY + box.height) - top;
  if (width <= 0 || height <= 0) return;
  const scale = Math.min(1, 384 / Math.max(width, height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(width * scale));
  canvas.height = Math.max(1, Math.round(height * scale));
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.drawImage(video, left, top, width, height, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/jpeg", 0.82).split(",")[1];
}
