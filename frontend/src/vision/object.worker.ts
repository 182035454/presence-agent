import { ObjectDetector } from "@mediapipe/tasks-vision";
import { handheldCategories, nearFace, type Box } from "./heldObject";
import loaderUrl from "@mediapipe/tasks-vision/vision_wasm_module_internal.js?url";
import wasmUrl from "@mediapipe/tasks-vision/vision_wasm_module_internal.wasm?url";

let detector: ObjectDetector;

function bytesToBase64(bytes: Uint8Array): string {
  const parts: string[] = [];
  for (let i = 0; i < bytes.length; i += 8192) {
    parts.push(String.fromCharCode(...bytes.subarray(i, Math.min(bytes.length, i + 8192))));
  }
  return btoa(parts.join(""));
}

async function cropBitmapJpeg(
  bitmap: ImageBitmap,
  box: Box
): Promise<string | undefined> {
  if (typeof OffscreenCanvas === "undefined") return undefined;
  if (![box.originX, box.originY, box.width, box.height].every(Number.isFinite)) return undefined;
  const left = Math.max(0, box.originX);
  const top = Math.max(0, box.originY);
  const width = Math.min(bitmap.width, box.originX + box.width) - left;
  const height = Math.min(bitmap.height, box.originY + box.height) - top;
  if (width <= 0 || height <= 0) return undefined;
  const scale = Math.min(1, 384 / Math.max(width, height));
  const canvas = new OffscreenCanvas(Math.max(1, Math.round(width * scale)), Math.max(1, Math.round(height * scale)));
  const ctx = canvas.getContext("2d");
  if (!ctx) return undefined;
  ctx.drawImage(bitmap, left, top, width, height, 0, 0, canvas.width, canvas.height);
  const blob = await canvas.convertToBlob({ type: "image/jpeg", quality: 0.82 });
  return bytesToBase64(new Uint8Array(await blob.arrayBuffer()));
}

self.onmessage = async ({ data }) => {
  const bitmap: ImageBitmap | undefined = data.bitmap;
  try {
    if (!bitmap) {
      detector = await ObjectDetector.createFromOptions({ wasmLoaderPath: loaderUrl, wasmBinaryPath: wasmUrl }, {
        baseOptions: { modelAssetPath: "/vision/efficientdet_lite0.tflite" }, runningMode: "VIDEO",
        categoryAllowlist: [...handheldCategories], scoreThreshold: 0.48, maxResults: 3,
      });
      self.postMessage({ ready: true });
    } else {
      const { detections } = detector.detectForVideo(bitmap, data.time);
      const face: Box | undefined = data.face;
      // Crop ROI only for the near-face target from the exact same ImageBitmap frame,
      // avoiding wasted JPEG encoding on stationary desktop items (laptop/keyboard/mouse).
      const hits = [];
      let croppedOne = false;
      for (const hit of detections) {
        const label = hit.categories?.[0]?.categoryName;
        if (!hit.boundingBox || !label) continue;
        const shouldCrop = data.needCrop !== false && !croppedOne && !!face && nearFace(hit.boundingBox, face);
        const cropB64 = shouldCrop ? await cropBitmapJpeg(bitmap, hit.boundingBox).catch(() => undefined) : undefined;
        if (cropB64) croppedOne = true;
        hits.push({
          label,
          box: hit.boundingBox,
          cropB64,
        });
      }
      self.postMessage({ epoch: data.epoch, time: data.time, hits });
    }
  } catch (error) {
    self.postMessage({ error: String(error) });
  } finally {
    bitmap?.close();
  }
};
