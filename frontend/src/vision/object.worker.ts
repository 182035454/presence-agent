import { ObjectDetector } from "@mediapipe/tasks-vision";
import { handheldCategories } from "./heldObject";
import loaderUrl from "@mediapipe/tasks-vision/vision_wasm_module_internal.js?url";
import wasmUrl from "@mediapipe/tasks-vision/vision_wasm_module_internal.wasm?url";

let detector: ObjectDetector;

async function cropBitmapJpeg(
  bitmap: ImageBitmap,
  box: { originX: number; originY: number; width: number; height: number }
): Promise<string | undefined> {
  if (typeof OffscreenCanvas === "undefined") return undefined;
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
  const bytes = new Uint8Array(await blob.arrayBuffer());
  let binary = "";
  for (let i = 0; i < bytes.length; i++) binary += String.fromCharCode(bytes[i]);
  return btoa(binary);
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
      // Crop ROI from the EXACT same ImageBitmap frame used by detection (eliminates cross-frame crop skew)
      const hits = [];
      for (const hit of detections) {
        if (!hit.boundingBox) continue;
        const cropB64 = await cropBitmapJpeg(bitmap, hit.boundingBox).catch(() => undefined);
        hits.push({
          label: hit.categories[0].categoryName,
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
