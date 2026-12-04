import { useEffect, useRef, useState, type RefObject } from "react";
import { FaceDetector, FilesetResolver } from "@mediapipe/tasks-vision";
import simdLoader from "@mediapipe/tasks-vision/vision_wasm_internal.js?url";
import simdWasm from "@mediapipe/tasks-vision/vision_wasm_internal.wasm?url";
import scalarLoader from "@mediapipe/tasks-vision/vision_wasm_nosimd_internal.js?url";
import scalarWasm from "@mediapipe/tasks-vision/vision_wasm_nosimd_internal.wasm?url";
import { HeldObject, cropJpeg, gazePoint, nearFace, type Box, type ObjectHit } from "./heldObject";
import { CAMERA_STALE_MS, MIN_CONSECUTIVE_SINGLE_FACE } from "./cameraFreshness";
import { FaceTracker } from "./faceTracker";
import type { Mode } from "../types";

interface Options {
  modeRef: RefObject<Mode>;
  epochRef: RefObject<number>;
  mirrored: boolean;
  onBystanderEnter(x: number): void;
  onObjectBegin(label: string, jpeg: string): void;
  onObjectEnd(): void;
  onManualFrame?(jpeg: string): void;
}

const initial = {
  cameraOn: false,
  faceCount: 0,
  primaryX: 0,
  primaryY: 0,
  bystanderX: null as number | null,
  object: null as { x: number; y: number } | null,
  lastValidFrameAt: 0,
  consecutiveSingleFace: 0,
  cameraStale: false,
  primaryLocked: false,
  primaryLost: false,
  error: "",
};

export function useFacePresence(options: Options) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const objectVisible = useRef(false);
  const shutterEpoch = useRef<number | null>(null);
  const resetTrackerRef = useRef<(() => void) | null>(null);
  const current = useRef(options);
  current.current = options;
  const [enabled, setEnabled] = useState(false);
  const [state, setState] = useState(initial);

  useEffect(() => {
    if (!enabled) return;
    const video = videoRef.current!;
    const held = new HeldObject();
    const tracker = new FaceTracker();
    let stream: MediaStream | undefined, detector: FaceDetector | undefined, worker: Worker | undefined;
    let stopped = false, workerReady = false, busy = false, raf = 0;
    let lastFace = -Infinity, lastObject = -Infinity, lastFrame = -1;
    let lastValidWallMs = 0, trackingStartedAt = 0, consecutiveSingle = 0, staleTimer = 0;
    let zeroFaceSince = 0;
    let pendingCutEpoch: number | undefined;
    resetTrackerRef.current = () => {
      tracker.reset();
      consecutiveSingle = 0;
      zeroFaceSince = 0;
      setState(prev => ({ ...prev, primaryLocked: false, primaryLost: false, consecutiveSingleFace: 0, bystanderX: null }));
    };
    let face: Box | undefined, objectBox: Box | undefined;
    let result: { time: number; epoch: number; hits: ObjectHit[] } | undefined;

    function protectPrivate(x: number) {
      const { modeRef, epochRef, onBystanderEnter } = current.current;
      const epoch = epochRef.current;
      if (modeRef.current !== "private" || pendingCutEpoch === epoch) return;
      pendingCutEpoch = epoch;
      onBystanderEnter(x);
      // The App advances the epoch synchronously. A later reconnect may return
      // to the original epoch if the cut never reached the server.
      if (epochRef.current !== epoch) pendingCutEpoch = undefined;
    }

    function markStaleIfNeeded(wallNow: number) {
      if (wallNow - (lastValidWallMs || trackingStartedAt) > CAMERA_STALE_MS) {
        consecutiveSingle = 0;
        protectPrivate(0);
        endObject();
        setState((prev) =>
          prev.cameraStale && prev.consecutiveSingleFace === 0
            ? prev
            : { ...prev, consecutiveSingleFace: 0, cameraStale: true }
        );
      }
    }

    function endObject() {
      if (objectBox) {
        current.current.onObjectEnd();
        setState(prev => ({ ...prev, object: null }));
      }
      objectBox = undefined;
      objectVisible.current = false;
      held.reset();
    }

    function objectError() {
      endObject();
      workerReady = false;
      worker?.terminate();
      worker = undefined;
      setState(prev => ({ ...prev, object: null, error: "举物识别不可用，人脸隐私切换仍在运行。" }));
    }

    function startObjects() {
      worker = new Worker(new URL("./object.worker.ts", import.meta.url), { type: "module" });
      worker.onerror = objectError;
      worker.onmessage = ({ data }) => {
        if (data.error) { objectError(); return; }
        if (data.ready) { workerReady = true; return; }
        busy = false;
        result = data;
      };
      worker.postMessage({ init: true });
    }

    function checkObject(hits: ObjectHit[], faceBox: Box, now: number) {
      const hit = hits.find(item => nearFace(item.box, faceBox));
      const action = held.update(hit, now);
      if (action === "end") endObject();
      if (action === "begin" && hit) {
        const jpeg = hit.cropB64 || cropJpeg(video, hit.box);
        if (!jpeg) { held.reset(); return; }
        current.current.onObjectBegin(hit.label, jpeg);
      }
      objectVisible.current = held.active && !!hit && hit.label === held.label;
      if (objectVisible.current && hit) objectBox = hit.box;
    }

    function tick(now: number) {
      raf = requestAnimationFrame(tick);
      if (now - lastFace < 1000 / 15 || !detector) return;
      lastFace = now;
      if (held.expire(now)) endObject();
      const wallNow = Date.now();
      if (video.readyState < 2 || video.currentTime === lastFrame) {
        markStaleIfNeeded(wallNow);
        return;
      }
      lastFrame = video.currentTime;
      let boxes: Box[];
      let photo: HTMLCanvasElement | undefined;
      const requested = shutterEpoch.current;
      shutterEpoch.current = null;
      try {
        // Verify the exact pixels that may leave the tab. A click between
        // two frames is not proof that the next frame still shows only the owner.
        if (requested === current.current.epochRef.current && current.current.modeRef.current === "private") {
          photo = document.createElement("canvas");
          photo.width = video.videoWidth;
          photo.height = video.videoHeight;
          const ctx = photo.getContext("2d");
          if (ctx) ctx.drawImage(video, 0, 0);
          else photo = undefined;
        }
        boxes = detector.detectForVideo(photo ?? video, now).detections.flatMap(hit => hit.boundingBox ?? []);
      } catch {
        markStaleIfNeeded(wallNow);
        return;
      }
      lastValidWallMs = wallNow;
      const tracked = tracker.update(boxes, now);
      const { modeRef, epochRef, mirrored } = current.current;
      const point = (box: Box) => gazePoint(box, video.videoWidth, video.videoHeight, mirrored);
      const primary = tracked.primaryBox ? point(tracked.primaryBox) : { x: 0, y: 0 };
      const bystanderX = tracked.bystanderBox ? point(tracked.bystanderBox).x : null;
      // Fail-closed privacy: cut immediately if the locked owner is missing or another face appears.
      if (tracked.primaryLost || tracked.faceCount !== 1) protectPrivate(bystanderX ?? 0);
      consecutiveSingle = tracked.faceCount === 1 && !tracked.primaryLost ? Math.min(consecutiveSingle + 1, 60) : 0;
      face = tracked.faceCount === 1 ? tracked.primaryBox ?? undefined : undefined;
      if (photo && face && tracked.primaryLocked && !tracked.primaryLost && consecutiveSingle >= MIN_CONSECUTIVE_SINGLE_FACE
          && modeRef.current === "private" && requested === epochRef.current) {
        const output = document.createElement("canvas");
        const scale = Math.min(1, 384 / Math.max(photo.width, photo.height));
        output.width = Math.max(1, Math.round(photo.width * scale));
        output.height = Math.max(1, Math.round(photo.height * scale));
        const ctx = output.getContext("2d");
        if (ctx) {
          ctx.drawImage(photo, 0, 0, output.width, output.height);
          const jpeg = output.toDataURL("image/jpeg", 0.82).split(",")[1];
          if (jpeg) current.current.onManualFrame?.(jpeg);
        }
      }
      if (result && face && modeRef.current === "private" && result.epoch === epochRef.current && now - result.time < 1200) {
        checkObject(result.hits, face, now);
      }
      result = undefined;
      if (!face || modeRef.current !== "private") endObject();
      else if (workerReady && !busy && now - lastObject >= 360) {
        busy = true;
        lastObject = now;
        const epoch = epochRef.current;
        const faceSnapshot = { ...face };
        createImageBitmap(video).then(bitmap => {
          if (stopped || !worker || modeRef.current !== "private" || epochRef.current !== epoch || !face) {
            bitmap.close(); busy = false; return;
          }
          worker.postMessage({ bitmap, time: now, epoch, face: faceSnapshot }, [bitmap]);
        }).catch(() => { if (!stopped) objectError(); });
      }
      setState(prev => ({
        ...prev,
        faceCount: boxes.length,
        primaryLocked: tracked.primaryLocked,
        primaryLost: tracked.primaryLost,
        primaryX: primary.x,
        primaryY: primary.y,
        bystanderX,
        object: objectBox ? point(objectBox) : null,
        lastValidFrameAt: wallNow,
        consecutiveSingleFace: consecutiveSingle,
        cameraStale: false,
      }));
    }

    async function start() {
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 360, frameRate: 24 }, audio: false });
      if (stopped) { stream.getTracks().forEach(track => track.stop()); return; }
      video.srcObject = stream;
      await video.play();
      const simd = await FilesetResolver.isSimdSupported();
      if (stopped) return;
      detector = await FaceDetector.createFromOptions({ wasmLoaderPath: simd ? simdLoader : scalarLoader,
        wasmBinaryPath: simd ? simdWasm : scalarWasm }, {
        baseOptions: { modelAssetPath: "/vision/blaze_face_short_range.tflite" },
        runningMode: "VIDEO", minDetectionConfidence: 0.55,
      });
      if (stopped) { detector.close(); return; }
      setState({ ...initial, cameraOn: true, cameraStale: true });
      // A ready detector must produce its first frame within the freshness window.
      trackingStartedAt = Date.now();
      staleTimer = window.setInterval(() => markStaleIfNeeded(Date.now()), 500);
      raf = requestAnimationFrame(tick);
      startObjects();
    }
    start().catch(error => {
      if (!stopped) { setState({ ...initial, error: `摄像头或人脸检测无法启动：${error.message}` }); setEnabled(false); }
    });
    return () => {
      stopped = true;
      resetTrackerRef.current = null;
      shutterEpoch.current = null;
      window.clearInterval(staleTimer);
      cancelAnimationFrame(raf);
      worker?.terminate();
      detector?.close();
      stream?.getTracks().forEach(track => track.stop());
      video.srcObject = null;
      endObject();
    };
  }, [enabled]);

  return { videoRef, state, objectVisible, enabled,
    clearCameraError: () => setState(prev => ({ ...prev, error: "" })),
    resetPrimaryLock: () => resetTrackerRef.current?.(),
    captureForReview: () => { if (enabled && options.modeRef.current === "private") shutterEpoch.current = options.epochRef.current; },
    startCamera: () => { setState(initial); setEnabled(true); },
    stopCamera: () => { setEnabled(false); setState(initial); } };
}
