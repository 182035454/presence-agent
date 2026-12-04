export interface GazeCalibration {
  leftX: number;
  centerX: number;
  rightX: number;
  centerY: number;
}

export const CALIBRATION_STORAGE_KEY = "presence_agent_gaze_calibration_v1";
export const MIRROR_STORAGE_KEY = "presence_agent_mirrored_v1";
const MIN_SPAN = 0.05;
const TARGET_EDGE = 0.85;

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(min, Math.min(max, value));
}

export function isValidCalibration(cal: GazeCalibration | null | undefined): cal is GazeCalibration {
  if (!cal) return false;
  const { leftX, centerX, rightX, centerY } = cal;
  if (![leftX, centerX, rightX, centerY].every(Number.isFinite)) return false;
  return leftX <= centerX - MIN_SPAN && rightX >= centerX + MIN_SPAN;
}

export function applyGazeCalibration(
  rawX: number,
  rawY: number,
  cal: GazeCalibration | null | undefined
): { x: number; y: number } {
  if (!isValidCalibration(cal)) {
    return { x: Number(clamp(rawX, -1, 1).toFixed(3)), y: Number(clamp(rawY, -1, 1).toFixed(3)) };
  }
  const span = rawX <= cal.centerX ? cal.centerX - cal.leftX : cal.rightX - cal.centerX;
  const x = clamp(((rawX - cal.centerX) / span) * TARGET_EDGE, -1, 1);
  const y = clamp(rawY - cal.centerY, -1, 1);
  return { x: Number(x.toFixed(3)), y: Number(y.toFixed(3)) };
}

export function mirrorCalibration(cal: GazeCalibration): GazeCalibration {
  return {
    leftX: Number((-cal.rightX).toFixed(3)),
    centerX: Number((-cal.centerX).toFixed(3)),
    rightX: Number((-cal.leftX).toFixed(3)),
    centerY: Number(cal.centerY.toFixed(3)),
  };
}

export function loadCalibration(): GazeCalibration | null {
  try {
    const raw = globalThis.localStorage?.getItem(CALIBRATION_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as GazeCalibration;
    return isValidCalibration(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

export function saveCalibration(cal: GazeCalibration): boolean {
  if (!isValidCalibration(cal)) return false;
  try {
    globalThis.localStorage?.setItem(CALIBRATION_STORAGE_KEY, JSON.stringify(cal));
    return true;
  } catch {
    return false;
  }
}

export function clearCalibration(): void {
  try {
    globalThis.localStorage?.removeItem(CALIBRATION_STORAGE_KEY);
  } catch {
    // ignore storage failures in restricted contexts
  }
}

export function loadMirrored(defaultValue = true): boolean {
  try {
    const raw = globalThis.localStorage?.getItem(MIRROR_STORAGE_KEY);
    if (raw === "true") return true;
    if (raw === "false") return false;
    return defaultValue;
  } catch {
    return defaultValue;
  }
}

export function saveMirrored(mirrored: boolean): void {
  try {
    globalThis.localStorage?.setItem(MIRROR_STORAGE_KEY, mirrored ? "true" : "false");
  } catch {
    // ignore storage failures in restricted contexts
  }
}
