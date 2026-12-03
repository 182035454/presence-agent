/** MediaPipe box coordinates, all in the same (unmirrored) coordinate system. */
export interface Box { originX: number; originY: number; width: number; height: number }

export interface FaceTrack {
  trackId: number;
  /** Last observation. Only use this box for gaze when visible is true. */
  box: Box;
  lastSeenMs: number;
  visible: boolean;
}

export interface FaceTrackingResult {
  primaryId: number | null;
  primaryBox: Box | null;
  bystanderBox: Box | null;
  faceCount: number;
  primaryLocked: boolean;
  /** True while the enrolled face is missing. After expiry only reset() clears it. */
  primaryLost: boolean;
  tracks: FaceTrack[];
}

const SOLO_FRAMES = 3;
const MATCH_WINDOW_MS = 400;
const RELEASE_MS = 1500;
const AMBIGUITY_MARGIN = 0.10;

interface Track extends FaceTrack { vx: number; vy: number }
interface Edge { track: Track; index: number; cost: number }
const area = (b: Box) => b.width * b.height;
const cx = (b: Box) => b.originX + b.width / 2;
const cy = (b: Box) => b.originY + b.height / 2;

function valid(b: Box) {
  return Number.isFinite(b.originX) && Number.isFinite(b.originY) &&
    Number.isFinite(b.width) && Number.isFinite(b.height) && b.width > 0 && b.height > 0;
}

function geometryCost(a: Box, b: Box): number {
  const w = Math.max(0, Math.min(a.originX + a.width, b.originX + b.width) - Math.max(a.originX, b.originX));
  const h = Math.max(0, Math.min(a.originY + a.height, b.originY + b.height) - Math.max(a.originY, b.originY));
  const iou = w * h / (area(a) + area(b) - w * h);
  const scale = (Math.hypot(a.width, a.height) + Math.hypot(b.width, b.height)) / 2;
  const distance = Math.hypot(cx(a) - cx(b), cy(a) - cy(b)) / scale;
  return distance > 0.85 ? Infinity : 0.55 * (1 - iou) + 0.65 * distance;
}

function matchCost(track: Track, box: Box, nowMs: number, primaryId: number | null): number {
  const age = nowMs - track.lastSeenMs, last = track.box;
  if (age > MATCH_WINDOW_MS) return Infinity;
  const sizeChange = Math.abs(Math.log(area(box) / area(last)));
  // A sudden scale jump, e.g. a much larger face covering the owner, is unsafe.
  if (sizeChange > Math.log(track.trackId === primaryId ? 1.85 : 3)) return Infinity;
  const horizon = Math.min(age, 200);
  const dx = track.vx * horizon, dy = track.vy * horizon;
  const limit = Math.hypot(last.width, last.height) * 0.85;
  const factor = Math.min(1, limit / (Math.hypot(dx, dy) || 1));
  const predicted = { ...last, originX: last.originX + dx * factor, originY: last.originY + dy * factor };
  // Prefer the predicted trajectory, but allow someone to stop or turn around.
  return Math.min(geometryCost(predicted, box), geometryCost(last, box) + 0.18)
    + 0.28 * sizeChange + (track.visible ? 0 : 0.06);
}

/** Greedy one-to-one assignment over all eligible track/box pairs, lowest cost first. */
function associate(tracks: Track[], boxes: Box[], nowMs: number, primaryId: number | null) {
  const edges: Edge[] = [];
  for (const track of tracks) {
    boxes.forEach((box, index) => {
      const cost = matchCost(track, box, nowMs, primaryId);
      if (Number.isFinite(cost)) edges.push({ track, index, cost });
    });
  }
  edges.sort((a, b) => a.cost - b.cost || a.track.trackId - b.track.trackId || a.index - b.index);
  const ownerEdges = edges.filter(e => e.track.trackId === primaryId);
  const ownerByBox = new Map(ownerEdges.map(e => [e.index, e]));
  const assigned = new Map<number, Track>(), used = new Set<number>(), ambiguous = new Set<number>();
  for (const edge of edges) {
    if (used.has(edge.track.trackId) || assigned.has(edge.index) || ambiguous.has(edge.index)) continue;
    const owner = ownerByBox.get(edge.index);
    if (owner && !used.has(owner.track.trackId) && owner.cost <= edge.cost + AMBIGUITY_MARGIN) {
      const cutoff = owner.cost + AMBIGUITY_MARGIN;
      const alternatives = ownerEdges.filter(e => !assigned.has(e.index) && e.cost <= cutoff);
      // If only one box survived a close encounter, even an exact overlap with
      // the old owner could be the other person stepping into that position.
      const contested = edges.some(e => e.index === owner.index && e.track !== owner.track
        && !used.has(e.track.trackId) && (boxes.length === 1 || e.cost <= cutoff));
      if (alternatives.length > 1 || contested) {
        // An overlap can yield one box for two people. Keep both histories intact
        // so they can match again after separation; report the uncertain detections.
        used.add(owner.track.trackId);
        for (const e of alternatives) ambiguous.add(e.index);
        continue;
      }
    }
    assigned.set(edge.index, edge.track);
    used.add(edge.track.trackId);
  }
  return { assigned, ambiguous };
}

function observe(track: Track, box: Box, nowMs: number) {
  const dt = nowMs - track.lastSeenMs;
  if (dt > 0) {
    track.vx = 0.7 * (cx(box) - cx(track.box)) / dt + 0.3 * track.vx;
    track.vy = 0.7 * (cy(box) - cy(track.box)) / dt + 0.3 * track.vy;
  }
  track.box = box;
  track.lastSeenMs = nowMs;
  track.visible = true;
}

/** Use one instance per camera session. Geometry preserves continuity; it cannot authenticate a person. */
export class FaceTracker {
  private active: Track[] = [];
  private nextId = 1;
  private lockedId: number | null = null;
  private candidateId: number | null = null;
  private soloFrames = 0;
  private needsReset = false;
  private lastUpdateMs = -Infinity;

  reset(): void {
    this.active = [];
    this.nextId = 1;
    this.lockedId = this.candidateId = null;
    this.soloFrames = 0;
    this.needsReset = false;
    this.lastUpdateMs = -Infinity;
  }

  update(detections: readonly Box[], nowMs: number): FaceTrackingResult {
    if (!Number.isFinite(nowMs) || nowMs < this.lastUpdateMs) {
      throw new RangeError("nowMs must be finite and monotonic within a camera session");
    }
    // Expire before matching, including when the camera supplied no intermediate frames.
    this.active = this.active.filter(t => {
      const age = nowMs - t.lastSeenMs;
      if (t.trackId !== this.lockedId) return age <= MATCH_WINDOW_MS;
      if (age <= RELEASE_MS) return true;
      this.lockedId = null;
      this.needsReset = true;
      return false;
    });
    const boxes = detections.filter(valid).map(b => ({ ...b })).sort((a, b) =>
      a.originX - b.originX || a.originY - b.originY || a.width - b.width || a.height - b.height);
    const { assigned, ambiguous } = associate(this.active, boxes, nowMs, this.lockedId);
    const transient: Track[] = [];
    for (const t of this.active) t.visible = false;
    boxes.forEach((box, i) => {
      const track = assigned.get(i);
      if (track) observe(track, box, nowMs);
      else {
        const fresh = { trackId: this.nextId++, box, visible: true, lastSeenMs: nowMs, vx: 0, vy: 0 };
        // A merged/ambiguous box must not steal either person's next clear observation.
        (ambiguous.has(i) ? transient : this.active).push(fresh);
      }
    });

    const tracks = [...this.active, ...transient].map(({ trackId, box, visible, lastSeenMs }) =>
      ({ trackId, box: { ...box }, visible, lastSeenMs }));
    const visible = tracks.filter(t => t.visible);
    const solo = detections.length === 1 && visible.length === 1 ? visible[0] : undefined;
    if (this.lockedId === null && !this.needsReset && solo) {
      if (this.candidateId !== solo.trackId) {
        this.candidateId = solo.trackId;
        this.soloFrames = 1;
      } else if (nowMs > this.lastUpdateMs) {
        this.soloFrames++;
      }
      if (this.soloFrames >= SOLO_FRAMES) this.lockedId = solo.trackId;
    } else {
      this.candidateId = null;
      this.soloFrames = 0;
    }
    this.lastUpdateMs = nowMs;
    const primary = visible.find(t => t.trackId === this.lockedId);
    const primaryLost = this.needsReset || (this.lockedId !== null && !primary);
    let bystander: FaceTrack | undefined;
    if (primaryLost || detections.length > 1) {
      for (const t of visible) {
        if (t !== primary && (!bystander || area(t.box) > area(bystander.box))) bystander = t;
      }
    }
    return { primaryId: this.lockedId, primaryBox: primary?.box ?? null, bystanderBox: bystander?.box ?? null,
      faceCount: detections.length, primaryLocked: this.lockedId !== null, primaryLost, tracks };
  }
}

export const createFaceTracker = () => new FaceTracker();
