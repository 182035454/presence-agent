import assert from 'node:assert/strict';
import test from 'node:test';
import { readFile } from 'node:fs/promises';
import * as THREE from 'three';
import { framePortrait, getMmdBones, loadAvatar, portraitFov, relaxArms } from '../src/vrm/avatarRig.ts';
import { loadVrmaClip, VrmaPlayer } from '../src/vrm/vrmaPlayer.ts';
import { MicroActing } from '../src/vrm/microActing.ts';
import { hasLocalPmx, loadBundledPlayer, loadLocalPmx, stubVrmTextures } from './pmx-node-fixture.mjs';

const idle = 'idle_loop';
const habits = ['LookAround', 'Thinking', 'Relax', 'Sleepy', 'Blush'];
const names = [idle, ...habits];
const sides = ['left', 'right'];
const views = [-30, 0, 30];
const fps = 30, dt = 1 / fps;
const V = () => new THREE.Vector3();
const rad = THREE.MathUtils.degToRad, deg = THREE.MathUtils.radToDeg;
const rounded = n => Math.round(n * 100) / 100;

// Cross-sections in world space distinguish a hidden hand from a forearm
// actually inside the lower garment. The portrait clips do not key skirt bones.
test('PMX forearms keep clearance from the flared lower garment throughout each habit', {skip:!hasLocalPmx},async t=>{
  const rig=await loadRig(t,'pmx'), mesh=rig.root, geom=mesh.geometry, bones=mesh.skeleton.bones;
  t.after(()=>rig.dispose()); relaxArms(rig); mesh.updateMatrixWorld(true);
  const skirt=bones.map(b=>{
    for(let p=b;p;p=p.parent) if(/スカート|裙|skirt|dress/i.test(p.name)) return true;
    return false;
  });
  const verts=new Map(), triangles=[];
  const sk=geom.attributes.skinIndex, wt=geom.attributes.skinWeight, idx=geom.index;
  const cloth=i=>[0,1,2,3].some(k=>wt.getComponent(i,k)>.3 && skirt[sk.getComponent(i,k)]);
  const vertex=i=>{if(!verts.has(i))verts.set(i,mesh.getVertexPosition(i,V()).applyMatrix4(mesh.matrixWorld));return verts.get(i);};
  for(let i=0;i<idx.count;i+=3){
    const ids=[idx.getX(i),idx.getX(i+1),idx.getX(i+2)];
    if(!ids.some(cloth))continue;
    const [a,b,c]=ids.map(vertex);
    triangles.push({a,b,c,low:Math.min(a.y,b.y,c.y),high:Math.max(a.y,b.y,c.y)});
  }
  assert.ok(triangles.length>100);
  const ray=new THREE.Ray(), hit=V(), hand=V(), elbow=V(), p=V(), center=V();
  let hits=0;const closest={};
  for(const name of names){
    const url=URL.createObjectURL(new Blob([await readFile(new URL('../public/animations/'+name+'.vrma',import.meta.url))]));
    let clip; try {clip=await loadVrmaClip(mesh,url);} finally {URL.revokeObjectURL(url);}
    const mixer=new THREE.AnimationMixer(mesh);
    mixer.clipAction(clip).play(); let min=Infinity;
    for(let f=0;f<48;f++){
      mixer.setTime((f+.5)*clip.duration/48); rig.update(0); mesh.updateMatrixWorld(true);
      center.copy(rig.bones.leftUpperArm.getWorldPosition(V())).lerp(rig.bones.rightUpperArm.getWorldPosition(V()),.5);
      for(const side of sides){
        rig.bones[side+'LowerArm'].getWorldPosition(elbow); rig.bones[side+'Hand'].getWorldPosition(hand);
        for(const u of [.22,.40,.57,.73,.88,1]){
          p.copy(elbow).lerp(hand,u);
          ray.origin.set(center.x,p.y,center.z); ray.direction.copy(p).sub(ray.origin).normalize();
          let radius=0;
          for(const tri of triangles) if(p.y>=tri.low && p.y<=tri.high && ray.intersectTriangle(tri.a,tri.b,tri.c,false,hit))
            radius=Math.max(radius,hit.distanceTo(ray.origin));
          if(radius>0){hits++; min=Math.min(min,(p.distanceTo(ray.origin)-radius)/elbow.distanceTo(hand));}
        }
      }
    }
    closest[name]=Math.round(min*1000)/1000; mixer.stopAllAction();mixer.uncacheRoot(mesh);
  }
  t.diagnostic('Minimum radial clearance / forearm length per motion: '+JSON.stringify(closest));
  assert.ok(hits>250 && Object.values(closest).every(x=>Number.isFinite(x)&&x>.08),JSON.stringify(closest));
});

async function loadRig(t, format) {
  // Node's fetch handles only our in-memory assets. A mistaken remote URL must fail closed.
  const fetchAsset = globalThis.fetch;
  t.mock.method(globalThis, 'fetch', (resource, options) => {
    const url = typeof resource === 'string' ? resource : resource.url ?? resource.href;
    assert.match(url, /^(blob:|data:)/, 'no network in portrait tests');
    return fetchAsset(resource, options);
  });
  if (format === 'pmx') return loadLocalPmx(t, 'off'); // Isolate retargeting from secondary physics.
  stubVrmTextures(t);
  const url = URL.createObjectURL(new Blob([await readFile(new URL('../public/avatar.vrm', import.meta.url))]));
  t.after(() => URL.revokeObjectURL(url));
  return loadAvatar({ format, url, name: 'Bundled VRM' }, new THREE.Object3D());
}

// Measure actual lid and mouth vertices in the relaxed mesh. The VRM need not have eye bones.
// The resulting padded ellipse follows the head and is a projection guard, not a mesh collider.
function faceOutline(rig, head) {
  const box = new THREE.Box3(), p = V();
  const bindings = rig.vrm
    ? ['blink', 'aa'].flatMap(key => rig.vrm.expressionManager.getExpression(key).binds
      .flatMap(bind => (bind.primitives ?? []).map(mesh => [mesh, bind.index])))
    : ['まばたき', 'あ'].map(key => [rig.root, rig.root.morphTargetDictionary[key]]);
  for (const [mesh, index] of bindings) {
    const geo = mesh.geometry, shape = geo.morphAttributes.position?.[index];
    if (!shape) continue;
    const base = geo.morphTargetsRelative ? null : geo.attributes.position;
    for (let i = 0; i < shape.count; i++) {
      if (shape.getX(i) === (base?.getX(i) ?? 0) && shape.getY(i) === (base?.getY(i) ?? 0)
          && shape.getZ(i) === (base?.getZ(i) ?? 0)) continue;
      box.expandByPoint(mesh.getVertexPosition(i, p).applyMatrix4(mesh.matrixWorld));
    }
  }
  assert.ok(!box.isEmpty(), 'real blink and mouth vertices define the face');
  const c = box.getCenter(V()), size = box.getSize(V());
  assert.ok(size.x > 0 && size.y > 0);
  return Array.from({ length: 12 }, (_, i) => {
    const a = 2 * Math.PI * i / 12;
    return head.worldToLocal(c.clone().add(new THREE.Vector3(.65 * size.x * Math.cos(a), .75 * size.y * Math.sin(a), 0)));
  });
}

function camerasFor(rig) {
  const template = new THREE.PerspectiveCamera(portraitFov, 960 / 600);
  const { head } = framePortrait(rig, template);
  const distance = Math.hypot(template.position.x - head.x, template.position.z - head.z);
  return views.map(view => {
    const camera = template.clone(), a = rad(view);
    camera.position.set(head.x + distance * Math.sin(a), template.position.y, head.z + distance * Math.cos(a));
    camera.lookAt(head.x, template.position.y, head.z);
    camera.updateMatrixWorld(true);
    return camera;
  });
}

function project(p, camera) {
  const v = p.clone().project(camera);
  assert.ok(Number.isFinite(v.x + v.y + v.z), 'finite portrait projection');
  return new THREE.Vector2(v.x * 480, v.y * 300); // pixels from center of a 960 by 600 portrait
}

function faceDistance(a, b, box) {
  const center = box.getCenter(new THREE.Vector2()), radii = box.getSize(new THREE.Vector2()).multiplyScalar(.5);
  const u = a.clone().sub(center).divide(radii), v = b.clone().sub(center).divide(radii).sub(u);
  const t = THREE.MathUtils.clamp(-u.dot(v) / (v.lengthSq() || 1), 0, 1);
  return u.addScaledVector(v, t).length(); // <= 1 means the projected segment enters the face
}

function syncSkeleton(rig) {
  // Read the bones that actually skin the mesh after normalized VRM rotations are transferred.
  rig.vrm?.humanoid.update();
  rig.root.updateMatrixWorld(true);
}

function makeProbe(rig) {
  syncSkeleton(rig);
  const bones = rig.vrm ? Object.fromEntries(Object.entries(rig.vrm.humanoid.rawHumanBones).map(([k, b]) => [k, b.node]))
    : getMmdBones(rig.root);
  const pos = name => bones[name].getWorldPosition(V());
  const head = bones.head, inverseRest = head.getWorldQuaternion(new THREE.Quaternion()).normalize().invert();
  const halfSpan = pos('leftUpperArm').distanceTo(pos('rightUpperArm')) / 2;
  assert.ok(halfSpan > 0);
  const outline = faceOutline(rig, head), cameras = camerasFor(rig);
  const arms = sides.map(side => {
    const tips = Object.keys(bones).filter(k => k.startsWith(side) && k.endsWith('Distal'));
    assert.ok(tips.length >= 4, 'the real rig has finger landmarks');
    return { side, tips, shoulderRest: bones[side + 'Shoulder'].quaternion.clone().normalize() };
  });
  return () => {
    syncSkeleton(rig);
    const headQ = head.getWorldQuaternion(new THREE.Quaternion()).normalize();
    const forward = V().set(0, 0, 1).applyQuaternion(headQ.clone().multiply(inverseRest));
    const pitch = Math.abs(deg(Math.asin(THREE.MathUtils.clamp(forward.y, -1, 1))));
    const yaw = Math.abs(deg(Math.atan2(forward.x, forward.z)));
    const center = pos('leftUpperArm').lerp(pos('rightUpperArm'), .5);
    const lateral = pos('leftUpperArm').sub(pos('rightUpperArm')); lateral.y = 0; lateral.normalize();
    const outlineWorld = outline.map(v => v.clone().applyMatrix4(head.matrixWorld));
    const landmarks = [pos('neck'), pos('head'), outlineWorld[0], outlineWorld[3]];
    const limbSegments = [], rotations = [headQ];
    let upperDown = 1, lowerDown = 1, outside = Infinity, shoulderAngle = 0;
    for (const { side, tips, shoulderRest } of arms) {
      const s = pos(side + 'UpperArm'), e = pos(side + 'LowerArm'), w = pos(side + 'Hand');
      upperDown = Math.min(upperDown, (s.y - e.y) / s.distanceTo(e));
      lowerDown = Math.min(lowerDown, (e.y - w.y) / e.distanceTo(w));
      const sign = side === 'left' ? 1 : -1;
      for (const p of [e, w]) outside = Math.min(outside, sign * p.clone().sub(center).dot(lateral) / halfSpan);
      shoulderAngle = Math.max(shoulderAngle, deg(shoulderRest.angleTo(bones[side + 'Shoulder'].quaternion.clone().normalize())));
      for (const joint of ['UpperArm', 'LowerArm']) rotations.push(bones[side + joint].getWorldQuaternion(new THREE.Quaternion()).normalize());
      landmarks.push(s, e, w);
      limbSegments.push([s, e], [e, w], ...tips.map(k => [w, pos(k)]));
    }
    const chest = pos('chest');
    const projections = cameras.map(camera => {
      const box = new THREE.Box2().setFromPoints(outlineWorld.map(p => project(p, camera)));
      const clearance = Math.min(...limbSegments.map(([a, b]) => faceDistance(project(a, camera), project(b, camera), box)));
      const origin = project(chest, camera);
      return { clearance, marks: landmarks.map(p => project(p, camera).sub(origin)) };
    });
    return { pitch, yaw, shoulderAngle, upperDown, lowerDown, outside, rotations, projections };
  };
}

// Only real anatomical bones may be driven. Resolve the final clip through Three's property
// binder, so UUID tracks, normalized VRM nodes, and PMX helper/attachment bones are distinguished.
function checkBindings(rig, clip, name) {
  const anatomical = new Set(rig.vrm ? Object.values(rig.vrm.humanoid.normalizedHumanBones).map(b => b.node)
    : Object.values(getMmdBones(rig.root)));
  if (rig.vrm) for (const b of Object.values(rig.vrm.humanoid.rawHumanBones)) anatomical.add(b.node);
  const skeleton = new Set(rig.root.getObjectsByProperty('isSkinnedMesh', true).flatMap(mesh => mesh.skeleton.bones));
  assert.ok([...skeleton].some(b => !anatomical.has(b)), 'the fixture includes accessory bones');
  let skeletalTracks = 0;
  for (const track of clip.tracks) {
    const binding = THREE.PropertyBinding.create(rig.root, track.name);
    binding.bind();
    // For ".bones[...]" the resolved bone differs from the node that owns its skeleton.
    const target = binding.targetObject;
    assert.ok(target, name + ' has an unresolved animation target');
    if (target.isBone || skeleton.has(target) || anatomical.has(target)) {
      assert.ok(anatomical.has(target), name + ' directly animates an accessory bone');
      skeletalTracks++;
    }
  }
  assert.ok(skeletalTracks > 0, name + ' contains a bound skeletal pose');
}

function projectDelta(a, b, view) {
  const other = b.projections[view].marks;
  return Math.max(...a.projections[view].marks.map((p, i) => p.distanceTo(other[i])));
}

// A dot product with world down makes a scale-independent check on both skeletons.
// Neutral-to-head limits keep the face in a conversational portrait, including transitions.
const limits = { pitch: 20, yaw: 32, shoulderAngle: 25, upperDown: .65, lowerDown: .35, outside: .55, clearance: 1, step: 14 };
function bounds(samples) {
  const worst = {};
  const set = (key, value, min, at) => {
    assert.ok(Number.isFinite(value), key + ' must be finite');
    if (!worst[key] || (min ? value < worst[key].value : value > worst[key].value)) worst[key] = { value, at, min };
  };
  for (const [i, s] of samples.entries()) {
    for (const k of ['pitch', 'yaw', 'shoulderAngle', 'upperDown', 'lowerDown', 'outside'])
      set(k, s[k], ['upperDown', 'lowerDown', 'outside'].includes(k), s.at);
    s.projections.forEach((p, v) => set('clearance', p.clearance, true, s.at + ' view=' + views[v]));
    if (i) set('step', Math.max(...s.rotations.map((q, k) => deg(q.angleTo(samples[i - 1].rotations[k])))), false, s.at);
  }
  return worst;
}

function assertSafe(samples) {
  const failures = [];
  for (const [k, { value, at, min }] of Object.entries(bounds(samples))) {
    if (min ? value < limits[k] : value > limits[k]) failures.push(k + '=' + rounded(value) + ' at ' + at);
  }
  assert.deepEqual(failures, [], 'portrait pose exceeded its envelope');
}

function simulate(rig, clips, name, interruptAt, probe) {
  const player = new VrmaPlayer(rig.root);
  try {
    player.addClip(idle, clips.get(idle));
    if (name !== idle) player.addClip(name, clips.get(name)); // Only one eligible habit in this run.
    const samples = [], steady = [];
    let entered, returned, ending = false;
    const duration = clips.get(name).duration;
    const maxFrames = Math.ceil((name === idle ? duration + .7 : 5 + duration + 1.5) * fps);
    for (let frame = 0; frame <= maxFrames; frame++) {
      const elapsed = entered === undefined ? 0 : (frame - entered) * dt;
      if (interruptAt !== undefined && entered !== undefined && elapsed >= interruptAt) ending = true;
      const state = player.update(dt, name === idle || ending, () => .5);
      if (state.isHabit && entered === undefined) {
        assert.equal(state.state, name);
        entered = frame;
      }
      if (entered !== undefined && !state.isHabit && returned === undefined) returned = frame;
      if (ending) assert.equal(state.state, idle, 'interaction returns the player to idle on that frame');
      // The separate idle case samples the entire opening wait. Keep one adjacent frame before entry.
      if (name !== idle && entered === undefined && frame < 5 * fps - 2) continue;
      const pose = probe();
      pose.at = (returned !== undefined ? 'return' : state.state) + '@' + ((frame + 1) * dt).toFixed(2) + 's';
      samples.push(pose);
      if (name === idle ? frame * dt > .65 : state.isHabit && elapsed > .65 && elapsed < duration - .2) steady.push(pose);
      if (returned !== undefined && frame - returned >= Math.ceil(.5 * fps)) break;
    }
    if (name !== idle) assert.ok(entered !== undefined && returned > entered, name + ' entered and left through the real player');
    return { samples, steady };
  } finally {
    player.dispose();
    syncSkeleton(rig);
  }
}

for (const format of ['vrm', 'pmx']) {
  test(format + ' portrait with the six enabled motions', {
    skip: format === 'pmx' && !hasLocalPmx && 'optional local PMX is absent',
  }, async t => {
    const rig = await loadRig(t, format);
    t.after(() => rig.dispose());
    relaxArms(rig);
    const probe = makeProbe(rig);
    const target = rig.vrm ?? rig.root;
    // Check what the shipped loader actually installs, independently of the six files on disk.
    const installed = [], add = VrmaPlayer.prototype.addClip;
    const spy = t.mock.method(VrmaPlayer.prototype, 'addClip', function(name, clip) {
      installed.push(name);
      return add.call(this, name, clip);
    });
    const shipped = await loadBundledPlayer(t, target);
    spy.mock.restore();
    assert.deepEqual(installed.sort(), [...names].sort());
    assert.equal(shipped.update(0, true).state, idle);
    shipped.dispose();

    // Use the public, final retargeted clips. The PMX branch calls createMmdAnimationClip.
    // The fixture resolves these production paths to local bytes for Three's real GLTFLoader.
    const clips = new Map(await Promise.all(names.map(async name =>
      [name, await loadVrmaClip(target, '/animations/' + name + '.vrma')])));
    await t.test('no enabled clip directly keys an accessory', () => {
      for (const [name, clip] of clips) checkBindings(rig, clip, name);
    });
    const motion = new Map();
    for (const name of names) {
      const { samples, steady } = simulate(rig, clips, name, undefined, probe);
      motion.set(name, steady);
      await t.test(name + ' through natural completion at front and both 30 degree views', () => assertSafe(samples));
      if (name !== idle) await t.test(name + ' interrupted while entering and while fully blended', () => {
        for (const at of [.2, 1.6]) assertSafe(simulate(rig, clips, name, at, probe).samples);
      });
    }
    await t.test('idle and every habit visibly move and have distinct projected poses', () => {
      for (const [name, sequence] of motion) {
        assert.ok(sequence.length > 10, name + ' has a fully blended interval');
        for (const [v, degrees] of views.entries()) {
          const travel = Math.max(...sequence.map(s => projectDelta(s, sequence[0], v)));
          assert.ok(travel > 1, name + ' moved only ' + rounded(travel) + ' px at ' + degrees + ' degrees');
          for (const [other, reference] of motion) {
            if (other === name) break;
            const distances = Array.from({ length: 12 }, (_, i) => projectDelta(
              sequence[Math.round(i * (sequence.length - 1) / 11)],
              reference[Math.round(i * (reference.length - 1) / 11)], v));
            assert.ok(Math.max(...distances) > 1, name + ' duplicates ' + other + ' at ' + degrees + ' degrees');
          }
        }
      }
    });

    await t.test('a speaking beat retains its authored arm angles and clears the portrait after rig.update', () => {
      const player = new VrmaPlayer(rig.root);
      player.addClip(idle, clips.get(idle));
      const actor = new MicroActing(format);
      assert.ok(actor.beginTurn(1, 1));
      assert.ok(actor.cue({ epoch: 1, turnId: 1, action: 'emphasize', accentSec: .5, emotion: 'surprised' }));
      const samples = [];
      let apexFlex = 0;
      try {
        for (let i = 0; i <= 30; i++) {
          player.update(dt, true, () => .5);
          rig.update(0);
          const body = actor.sample(i * dt).upperBody;
          apexFlex = Math.max(apexFlex, body.rightElbowFlex);
          const entries = [
            ['rightShoulder', body.rightShoulderRoll], ['rightUpperArm', body.rightArmPitch], ['rightLowerArm', body.rightElbowFlex],
          ].map(([name, angle]) => [rig.bones[name], rig.bones[name].quaternion.clone(), Math.abs(angle)]);
          rig.update(dt, body);
          for (const [bone, base, expected] of entries) {
            const actual = bone.quaternion.clone().normalize().angleTo(base.normalize());
            assert.ok(Math.abs(actual - expected) < 1e-5, `${bone.name}: frame ${i} keeps ${actual}, expected ${expected}`);
          }
          samples.push({ ...probe(), at: 'speaking beat frame ' + i });
          for (const [bone, base] of entries) bone.quaternion.copy(base);
        }
      } finally {
        player.dispose();
      }
      assert.ok(apexFlex > .18, 'the test reached a sustained elbow accent');
      assertSafe(samples);
    });
  });
}
