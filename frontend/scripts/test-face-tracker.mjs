import test from 'node:test';
import assert from 'node:assert/strict';
import { FaceTracker } from '../src/vision/faceTracker.ts';

const box = (originX, originY = 70, width = 80, height = width) =>
  ({ originX, originY, width, height });
const seenId = (frame, detection) => {
  const track = frame.tracks.find(t => t.visible && t.box.originX === detection.originX
    && t.box.originY === detection.originY && t.box.width === detection.width
    && t.box.height === detection.height);
  assert.ok(track, 'the detection has a visible track');
  return track.trackId;
};

function enroll(tracker, owner, start = 0) {
  assert.equal(tracker.update([owner], start).primaryLocked, false);
  assert.equal(tracker.update([owner], start + 70).primaryLocked, false);
  const locked = tracker.update([owner], start + 140);
  assert.equal(locked.primaryLocked, true);
  assert.deepEqual(locked.primaryBox, owner);
  assert.equal(locked.primaryLost, false);
  assert.equal(locked.bystanderBox, null);
  assert.equal(locked.primaryId, seenId(locked, owner));
  return locked.primaryId;
}

test('a lock requires consecutive solo observations of the same track', () => {
  const tracker = new FaceTracker(), a = box(60), b = box(430);
  tracker.update([a], 0);
  tracker.update([a], 70);
  for (const [i, faces] of [[a, b], [b], [], [b], [b]].entries()) {
    const frame = tracker.update(faces, 140 + i * 70);
    assert.equal(frame.primaryLocked, false);
    assert.equal(frame.primaryBox, null);
  }
  const last = tracker.update([b], 490);
  assert.deepEqual(last.primaryBox, b);
  assert.equal(last.primaryId, seenId(last, b));
});

for (const [side, scale] of [[1, 1], [-1, 1 / 640]]) {
  test(`the approaching bystander reaches twice the owner's area with zero role swaps (side ${side})`, () => {
    const tracker = new FaceTracker();
    const face = (cx, w) => box((320 + side * cx - w / 2) * scale, (120 - w / 2) * scale, w * scale);
    const owner = face(-50, 80), primaryId = enroll(tracker, owner);
    let bystanderId;
    for (const [i, size] of [56, 68, 80, 96, 80 * Math.SQRT2, 120].entries()) {
      const visitor = face(100 - i * 15, size), user = face(-50 - i * 2, 80);
      const detections = Object.freeze(i % 2 ? [user, visitor] : [visitor, user]);
      const frame = tracker.update(detections, 210 + i * 70);
      assert.equal(frame.faceCount, 2);
      assert.equal(frame.primaryId, primaryId);
      assert.equal(frame.primaryLost, false);
      assert.deepEqual(frame.primaryBox, user);
      assert.deepEqual(frame.bystanderBox, visitor);
      assert.equal(seenId(frame, user), primaryId);
      bystanderId ??= seenId(frame, visitor);
      assert.notEqual(bystanderId, primaryId);
      assert.equal(seenId(frame, visitor), bystanderId);
    }
  });
}

test('lateral motion, reversal and a 200 ms occlusion preserve both IDs', () => {
  const tracker = new FaceTracker(), visitor = box(390, 60, 105), primaryId = enroll(tracker, box(90));
  let bystanderId;
  for (const [i, x] of [110, 130, 150, 133, 116].entries()) {
    const owner = box(x);
    const frame = tracker.update(i % 2 ? [visitor, owner] : [owner, visitor], 210 + i * 70);
    assert.deepEqual(frame.primaryBox, owner);
    bystanderId ??= seenId(frame, visitor);
    assert.equal(seenId(frame, visitor), bystanderId);
  }
  const missing = tracker.update([visitor], 560);
  assert.equal(missing.faceCount, 1);
  assert.equal(missing.primaryLocked, true);
  assert.equal(missing.primaryLost, true);
  assert.equal(missing.primaryBox, null);
  assert.deepEqual(missing.bystanderBox, visitor);
  assert.equal(missing.tracks.find(t => t.trackId === primaryId).visible, false);
  const owner = box(85);
  const back = tracker.update([visitor, owner], 690); // last seen at 490
  assert.equal(back.primaryId, primaryId);
  assert.deepEqual(back.primaryBox, owner);
  assert.equal(back.primaryLost, false);
  assert.equal(seenId(back, visitor), bystanderId);
});

test('a remaining bystander cannot inherit the lock, even after moving into the old position', () => {
  const tracker = new FaceTracker(), owner = box(130), primaryId = enroll(tracker, owner);
  const both = tracker.update([owner, box(230)], 210);
  const bystanderId = seenId(both, box(230));
  for (let i = 1; i <= 28; ++i) {
    const visitor = box(Math.max(130, 230 - 16 * i));
    const frame = tracker.update([visitor], 210 + 70 * i);
    assert.equal(frame.primaryLost, true);
    assert.equal(frame.primaryBox, null);
    assert.equal(frame.faceCount, 1);
    assert.deepEqual(frame.bystanderBox, visitor);
    assert.equal(seenId(frame, visitor), bystanderId);
    assert.equal(frame.primaryLocked, i * 70 <= 1500);
    assert.equal(frame.primaryId, frame.primaryLocked ? primaryId : null);
    if (!frame.primaryLocked) assert.ok(!frame.tracks.some(t => t.trackId === primaryId));
  }
  tracker.reset(); // explicit confirmation starts a new enrollment
  enroll(tracker, owner, 0);
});

test('a return at 400 ms can match, a later one cannot and an expired lock never resurrects', () => {
  const owner = box(150);
  for (const gap of [400, 401, 1500, 1501, 5000]) {
    const tracker = new FaceTracker(), id = enroll(tracker, owner);
    tracker.update([], 210);
    const frame = tracker.update([owner], 140 + gap);
    assert.equal(frame.primaryLocked, gap <= 1500);
    assert.equal(frame.primaryId, gap <= 1500 ? id : null);
    assert.deepEqual(frame.primaryBox, gap <= 400 ? owner : null);
    assert.equal(frame.primaryLost, gap > 400);
  }
  const tracker = new FaceTracker();
  enroll(tracker, owner);
  const empty = tracker.update([], 1641);
  assert.equal(empty.primaryId, null);
  assert.equal(empty.primaryLocked, false);
  assert.equal(empty.primaryLost, true);
  assert.equal(empty.bystanderBox, null);
  assert.deepEqual(empty.tracks, []);
});

test('one indistinguishable box between two tracks is unsafe for private use', () => {
  const tracker = new FaceTracker(), owner = box(180), visitor = box(220);
  const id = enroll(tracker, owner);
  tracker.update([owner, visitor], 210);
  const merged = tracker.update([box(200)], 280);
  assert.equal(merged.primaryBox, null);
  assert.equal(merged.primaryId, id);
  assert.equal(merged.primaryLost, true);
  const split = tracker.update([visitor, owner], 350);
  assert.equal(split.primaryId, id);
  assert.deepEqual(split.primaryBox, owner);
});

test('a visitor can step onto the owner’s last spot in the very frame the owner leaves', () => {
  const tracker = new FaceTracker(), owner = box(140), id = enroll(tracker, owner);
  tracker.update([owner, box(185)], 210);
  for (const time of [280, 350, 420]) {
    const remaining = box(141);
    const frame = tracker.update([remaining], time);
    assert.equal(frame.primaryBox, null, 'the better overlap alone cannot prove who stayed');
    assert.equal(frame.primaryId, id);
    assert.equal(frame.primaryLost, true);
    assert.deepEqual(frame.bystanderBox, remaining);
  }
  const separated = tracker.update([box(185), owner], 490);
  assert.deepEqual(separated.primaryBox, owner);
  assert.equal(separated.primaryId, id);
});

test('the sole owner stays identified when a distant bystander leaves', () => {
  const tracker = new FaceTracker(), owner = box(140), id = enroll(tracker, owner);
  tracker.update([owner, box(420)], 210);
  const frame = tracker.update([owner], 280);
  assert.deepEqual(frame.primaryBox, owner);
  assert.equal(frame.primaryId, id);
  assert.equal(frame.primaryLost, false);
  assert.equal(frame.bystanderBox, null);
});

test('three people keep distinct IDs and both visitors remain visitors after the owner leaves', () => {
  const tracker = new FaceTracker(), owner = box(220), near = box(390, 50, 124), far = box(45, 90, 64);
  const id = enroll(tracker, owner);
  const first = tracker.update([far, near, owner], 210);
  const nearId = seenId(first, near), farId = seenId(first, far);
  assert.equal(new Set([id, nearId, farId]).size, 3);
  assert.equal(first.faceCount, 3);
  assert.deepEqual(first.primaryBox, owner);
  assert.deepEqual(first.bystanderBox, near);
  const left = tracker.update([near, far], 280);
  assert.equal(left.faceCount, 2);
  assert.equal(left.primaryLost, true);
  assert.equal(left.primaryBox, null);
  assert.equal(seenId(left, near), nearId);
  assert.equal(seenId(left, far), farId);
});

test('nearby nonoverlapping boxes can match by centroid; a distant new face cannot', () => {
  const tracker = new FaceTracker(), id = enroll(tracker, box(100));
  const moved = tracker.update([box(183)], 210); // width 80, no intersection
  assert.deepEqual(moved.primaryBox, box(183));
  assert.equal(moved.primaryId, id);
  const stranger = tracker.update([box(550)], 280);
  assert.equal(stranger.primaryLost, true);
  assert.equal(stranger.primaryBox, null);
  assert.deepEqual(stranger.bystanderBox, box(550));
});

test('crossing trajectories with changing detection order and an optional missing face never swap roles', () => {
  for (const step of [8, 14, 22]) for (const width of [80, 96, 114]) {
    for (const offset of [0, 7, 15]) for (const occlusion of [false, true]) {
      const tracker = new FaceTracker();
      const at = (cx, size) => box(cx - size / 2, 160 - size / 2, size);
      const id = enroll(tracker, at(110, 80));
      for (let i = 0; i <= Math.floor(290 / step); ++i) {
        const x = 110 + i * step, y = 440 - offset - i * step;
        const owner = at(x, 80), visitor = at(y, width);
        const hidden = occlusion && Math.abs(x - y) < 30;
        const frame = tracker.update(hidden ? [visitor] : i % 2 ? [owner, visitor] : [visitor, owner], (i + 3) * 70);
        assert.equal(frame.primaryId, id);
        if (hidden) assert.equal(frame.primaryBox, null);
        else if (Math.abs(x - y) >= 80 || frame.primaryBox) assert.deepEqual(frame.primaryBox, owner);
      }
    }
  }
});

test('new sessions and previous frame snapshots share no mutable tracking state', () => {
  const tracker = new FaceTracker(), owner = box(110), id = enroll(tracker, owner);
  const frame = tracker.update([owner], 210);
  owner.originX = 700;
  assert.equal(frame.primaryBox.originX, 110);
  frame.tracks[0].box.originX = 900;
  const next = tracker.update([box(115)], 280);
  assert.equal(next.primaryId, id);
  assert.deepEqual(next.primaryBox, box(115));
  tracker.reset();
  const fresh = tracker.update([], 0);
  assert.equal(fresh.primaryLocked, false);
  assert.equal(fresh.primaryLost, false);
  assert.deepEqual(fresh.tracks, []);
});
