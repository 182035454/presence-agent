export interface CutLatencySummary {
  count: number;
  min: number;
  p50: number;
  p95: number;
  max: number;
  fadeZeroP95: number;
}

export const FADE_OUT_MS = 20;

function percentile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil(sorted.length * p) - 1));
  return sorted[idx];
}

export function summarizeCutLatencies(samples: readonly number[]): CutLatencySummary | null {
  const valid = samples.filter((n) => Number.isFinite(n) && n >= 0).sort((a, b) => a - b);
  if (valid.length === 0) return null;
  const p50 = Number(percentile(valid, 0.5).toFixed(2));
  const p95 = Number(percentile(valid, 0.95).toFixed(2));
  return {
    count: valid.length,
    min: Number(valid[0].toFixed(2)),
    p50,
    p95,
    max: Number(valid[valid.length - 1].toFixed(2)),
    fadeZeroP95: Number((p95 + FADE_OUT_MS).toFixed(2)),
  };
}
