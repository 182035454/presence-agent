export const CAMERA_STALE_MS = 1500;
export const MIN_CONSECUTIVE_SINGLE_FACE = 3;

export interface CameraFreshnessInput {
  cameraOn: boolean;
  faceCount: number;
  lastValidFrameAt: number;
  consecutiveSingleFace: number;
  cameraStale: boolean;
  primaryLost?: boolean;
  primaryLocked?: boolean;
  nowMs?: number;
}

export function isCameraFrozen(
  cameraOn: boolean,
  lastValidFrameAt: number,
  nowMs: number,
  staleMs: number = CAMERA_STALE_MS
): boolean {
  if (!cameraOn) return false;
  if (lastValidFrameAt <= 0) return true;
  return nowMs - lastValidFrameAt > staleMs;
}

export function isFreshSingleFace(input: CameraFreshnessInput): boolean {
  if (!input.cameraOn || input.cameraStale || input.primaryLost || input.primaryLocked === false) return false;
  if (input.faceCount !== 1) return false;
  if (input.consecutiveSingleFace < MIN_CONSECUTIVE_SINGLE_FACE) return false;
  const now = input.nowMs ?? Date.now();
  return !isCameraFrozen(input.cameraOn, input.lastValidFrameAt, now);
}
