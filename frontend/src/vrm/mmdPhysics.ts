import * as THREE from "three";
import type { SkinnedMesh } from "three";
import { MMDPhysics } from "three/examples/jsm/animation/MMDPhysics.js";

import { selectPortraitBodies, type BodyPlan, type MmdPhysicsProfile, type PhysicsStats } from "./pmxPhysicsProfile.ts";
import { getMmdBones } from "./avatarRig.ts";

interface PhysicsHandle {
  readonly stats: PhysicsStats;
  reset(): void;
  update(delta: number): void;
  dispose(): void;
}

const settings = {
  full: { unitStep: 1 / 120, maxStepNum: 4, iterations: 24, warmup: 15 },
  portrait: { unitStep: 1 / 60, maxStepNum: 2, iterations: 4, warmup: 10 },
} as const;

type NativeConstructor = new (...args: never[]) => object;
interface AmmoVec3 { length(): number; x(): number; y(): number; z(): number; setValue(x: number, y: number, z: number): void }
interface AmmoQuat { x(): number; y(): number; z(): number; w(): number; setValue(x: number, y: number, z: number, w: number): void }
interface AmmoTransform {
  getOrigin(): AmmoVec3;
  getBasis(): { getRotation(target: AmmoQuat): void };
  setIdentity(): void;
  setRotation(q: AmmoQuat): void;
}
interface AmmoBody {
  getCenterOfMassTransform(): AmmoTransform;
  setCenterOfMassTransform(t: AmmoTransform): void;
  getMotionState(): { setWorldTransform(t: AmmoTransform): void };
  getLinearVelocity(): AmmoVec3;
  setLinearVelocity(v: AmmoVec3): void;
  getAngularVelocity(): AmmoVec3;
  setAngularVelocity(v: AmmoVec3): void;
}
interface AmmoModule {
  destroy(resource: object): void;
  btVector3: new (x: number, y: number, z: number) => AmmoVec3;
  btQuaternion: new (x: number, y: number, z: number, w: number) => AmmoQuat;
  btRigidBody: NativeConstructor;
  btTypedConstraint: NativeConstructor;
  btTransform: new () => AmmoTransform;
  btDiscreteDynamicsWorld: new (...args: never[]) => {
    removeRigidBody(body: object): void;
    removeConstraint(constraint: object): void;
    getSolverInfo?(): { set_m_numIterations?(n: number): void };
  };
}
type AmmoFactory = (options: {
  instantiateWasm(imports: WebAssembly.Imports, ready: (instance: WebAssembly.Instance) => void): object;
}) => Promise<AmmoModule>;
type AmmoWindow = Window & { Ammo?: AmmoModule | AmmoFactory };
let ammoReady: Promise<AmmoModule> | undefined;

async function fetchAmmoWasm(imports: WebAssembly.Imports) {
  const response = await fetch("/libs/ammo.wasm.wasm");
  if (!response.ok) throw new Error(`Ammo WASM HTTP ${response.status}`);
  return WebAssembly.instantiate(await response.arrayBuffer(), imports);
}

async function loadAmmo(host: AmmoWindow) {
  if (!host.Ammo) {
    await new Promise<void>((resolve, reject) => {
      const script = document.createElement("script");
      script.src = "/libs/ammo.wasm.js";
      script.onload = () => resolve();
      script.onerror = () => reject(new Error(`无法加载 ${script.src}`));
      document.head.appendChild(script);
    });
  }
  const factory = host.Ammo;
  if (!factory) throw new Error("Ammo 未初始化");
  if (typeof factory !== "function") return factory;
  // This Ammo build's ready promise never rejects on WASM fetch/compile errors.
  host.Ammo = await new Promise<AmmoModule>((resolve, reject) => {
    factory({
      instantiateWasm(imports, ready) {
        fetchAmmoWasm(imports).then(({ instance }) => ready(instance)).catch(reject);
        return {};
      },
    }).then(resolve, reject);
  });
  return host.Ammo;
}

// r171 reconstructs the same body-to-bone transform twice for each free body,
// expanding both quaternion products to matrices through WASM each time. For type 1,
// boneWorld = bodyWorld * inverse(boneToBody). Read Bullet once, then convert the
// result to the animated parent's local space. Type 2 keeps r171's position correction.
class PortraitPhysics extends MMDPhysics {
  private writers: Array<() => void> = [];
  private anchorWriters: Array<() => void> = [];
  recoverDrapes?: () => void;

  prepareWriteback(ammo: AmmoModule, owned: Set<object>) {
    const nativeQ = new ammo.btQuaternion(0, 0, 0, 1);
    owned.add(nativeQ);
    const anchorForm = new ammo.btTransform();
    owned.add(anchorForm);
    anchorForm.setIdentity();
    const anchorOrigin = anchorForm.getOrigin(), scale = new THREE.Vector3();
    const worldQ = new THREE.Quaternion(), localQ = new THREE.Quaternion();
    const position = new THREE.Vector3(), offset = new THREE.Vector3(), matrix = new THREE.Matrix4();
    const byBone = new Map<THREE.Object3D, Array<() => void>>();
    for (const item of this.bodies) {
      const params = item.params as BodyPlan["rigidBodies"][number];
      if (params.boneIndex < 0) continue;
      const { bone } = item, body = item.body as AmmoBody;
      const rotationOffset = new THREE.Quaternion().setFromEuler(new THREE.Euler(...params.rotation));
      const positionOffset = new THREE.Vector3(...params.position);
      if (params.type === 0) {
        const state = body.getMotionState();
        this.anchorWriters.push(() => {
          bone.matrixWorld.decompose(position, worldQ, scale);
          position.add(offset.copy(positionOffset).applyQuaternion(worldQ));
          worldQ.multiply(rotationOffset);
          anchorOrigin.setValue(position.x, position.y, position.z);
          nativeQ.setValue(worldQ.x, worldQ.y, worldQ.z, worldQ.w);
          anchorForm.setRotation(nativeQ);
          body.setCenterOfMassTransform(anchorForm);
          state.setWorldTransform(anchorForm);
        });
        continue;
      }
      const actions = byBone.get(bone) ?? [];
      byBone.set(bone, actions);
      if (params.type !== 1) { actions.push(() => item.updateBone()); continue; }
      rotationOffset.invert();
      const transform = body.getCenterOfMassTransform();
      const origin = transform.getOrigin(), basis = transform.getBasis();
      actions.push(() => {
        basis.getRotation(nativeQ);
        worldQ.set(nativeQ.x(), nativeQ.y(), nativeQ.z(), nativeQ.w()).multiply(rotationOffset).normalize();
        position.set(origin.x(), origin.y(), origin.z()).sub(offset.copy(positionOffset).applyQuaternion(worldQ));
        const parent = bone.parent;
        if (parent) {
          bone.position.copy(position.applyMatrix4(matrix.copy(parent.matrixWorld).invert()));
          localQ.setFromRotationMatrix(matrix.extractRotation(parent.matrixWorld));
          bone.quaternion.copy(localQ.invert().multiply(worldQ)).normalize();
        } else {
          bone.position.copy(position);
          bone.quaternion.copy(worldQ);
        }
      });
    }
    // Walk affected subtrees once. Refresh intervening unbound bones before a child
    // converts its Bullet world transform to local space. PMX file order can differ.
    const visit = (bone: THREE.Object3D) => {
      const actions = byBone.get(bone);
      if (actions) this.writers.push(...actions);
      this.writers.push(() => bone.updateWorldMatrix(false, false));
      for (const child of bone.children) visit(child);
    };
    for (const bone of byBone.keys()) {
      let parent = bone.parent;
      while (parent && !byBone.has(parent)) parent = parent.parent;
      if (!parent) visit(bone);
    }
  }

  // Hooks used by the pinned Three r171 MMDPhysics.update, including warmup.
  _updateRigidBodies() {
    for (const write of this.anchorWriters) write();
  }

  _updateBones() {
    this.recoverDrapes?.();
    for (const update of this.writers) update();
  }
}

/** Keep a head-attached strand that was authored over the shoulder on the
 * front of the torso. Classify by bind geometry, independent of bone names.
 * Apply the correction to Bullet before its single bone writeback. */
function frontDrapeRecovery(mesh: SkinnedMesh, physics: PortraitPhysics, ammo: AmmoModule, owned: Set<object>) {
  const rig = getMmdBones(mesh);
  const chest = rig.chest ?? rig.upperChest ?? rig.spine, head = rig.head;
  const shoulder = rig.leftUpperArm ?? rig.rightUpperArm;
  if (!chest || !head || !shoulder) return;
  const { bones, boneInverses } = mesh.skeleton;
  const inverse = (bone: THREE.Bone) => boneInverses[bones.indexOf(bone)];
  const chestInverse = inverse(chest);
  const headInverse = inverse(head);
  const toChest = (i: number) => new THREE.Matrix4().multiplyMatrices(chestInverse, boneInverses[i].clone().invert());
  const toHead = (i: number) => new THREE.Matrix4().multiplyMatrices(headInverse, boneInverses[i].clone().invert());
  const restShoulder = new THREE.Vector3().setFromMatrixPosition(toChest(bones.indexOf(shoulder)));
  const restHead = new THREE.Vector3().setFromMatrixPosition(toChest(bones.indexOf(head)));
  const length = restShoulder.distanceTo(restHead);
  if (length < 1e-6) return;
  type Link = {
    body: AmmoBody; state: ReturnType<AmmoBody["getMotionState"]>; origin: AmmoVec3;
    basis: ReturnType<AmmoTransform["getBasis"]>; point: THREE.Vector3; orientation: THREE.Quaternion; depth: number;
  };
  const links: Link[] = [];
  const bangLinks: Link[] = [];
  for (const item of physics.bodies) {
    const p = item.params as BodyPlan["rigidBodies"][number];
    if (p.type !== 1 || p.boneIndex < 0) continue;
    let ancestor: THREE.Object3D | null = bones[p.boneIndex];
    while (ancestor && ancestor !== head) ancestor = ancestor.parent;
    if (!ancestor) continue;
    const relative = toChest(p.boneIndex);
    const point = new THREE.Vector3(...p.position).applyMatrix4(relative);
    const depth = point.z - restShoulder.z;
    const body = item.body as AmmoBody, tr = body.getCenterOfMassTransform();
    if (depth >= .06 * length && point.y <= restShoulder.y + .45 * length) {
      const orientation = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().extractRotation(relative))
        .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(...p.rotation)));
      links.push({ body, state: body.getMotionState(), origin: tr.getOrigin(), basis: tr.getBasis(), point, orientation, depth });
    } else if (point.y > restShoulder.y + .45 * length) {
      const headRel = toHead(p.boneIndex);
      const headPoint = new THREE.Vector3(...p.position).applyMatrix4(headRel);
      // Front forehead/face bangs sit in front of the head bone; prevent sinking into the skull on rapid shakes.
      if (headPoint.z >= .20 * length) {
        const headOrientation = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().extractRotation(headRel))
          .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(...p.rotation)));
        bangLinks.push({
          body, state: body.getMotionState(), origin: tr.getOrigin(), basis: tr.getBasis(),
          point: headPoint, orientation: headOrientation, depth: headPoint.z,
        });
      }
    }
  }
  if (!links.length && !bangLinks.length) return;
  const form = new ammo.btTransform(), q = new ammo.btQuaternion(0, 0, 0, 1), zero = new ammo.btVector3(0, 0, 0);
  owned.add(form); owned.add(q); owned.add(zero);
  form.setIdentity();
  const output = form.getOrigin(), world = new THREE.Vector3(), local = new THREE.Vector3(), target = new THREE.Vector3();
  const chestWorldInverse = new THREE.Matrix4(), headWorldInverse = new THREE.Matrix4();
  const rotation = new THREE.Quaternion(), chestQ = new THREE.Quaternion(), headQ = new THREE.Quaternion();
  const currentQ = new THREE.Quaternion(), rotationMatrix = new THREE.Matrix4();
  const blend = 1 - Math.exp(-7 * settings.portrait.unitStep);
  const bangBlend = 1 - Math.exp(-12 * settings.portrait.unitStep);
  const bangSettle = 1 - Math.exp(-3.2 * settings.portrait.unitStep);
  return () => {
    if (links.length) {
      chestWorldInverse.copy(chest.matrixWorld).invert();
      chestQ.setFromRotationMatrix(rotationMatrix.extractRotation(chest.matrixWorld));
      for (const { body, state, origin, basis, point, orientation, depth } of links) {
        world.set(origin.x(), origin.y(), origin.z());
        const z = local.copy(world).applyMatrix4(chestWorldInverse).z - restShoulder.z;
        if (z >= depth * .45) continue; // normal sway and all rear chains remain unconstrained
        world.lerp(target.copy(point).applyMatrix4(chest.matrixWorld), blend);
        basis.getRotation(q);
        currentQ.set(q.x(), q.y(), q.z(), q.w()).normalize().slerp(rotation.copy(chestQ).multiply(orientation), blend);
        output.setValue(world.x, world.y, world.z);
        q.setValue(currentQ.x, currentQ.y, currentQ.z, currentQ.w); form.setRotation(q);
        body.setCenterOfMassTransform(form); state.setWorldTransform(form);
        body.setLinearVelocity(zero); body.setAngularVelocity(zero);
      }
    }
    if (bangLinks.length) {
      headWorldInverse.copy(head.matrixWorld).invert();
      headQ.setFromRotationMatrix(rotationMatrix.extractRotation(head.matrixWorld));
      const margin = .03 * length;
      const settleTol = .015 * length;
      for (const { body, state, origin, basis, point, orientation, depth } of bangLinks) {
        world.set(origin.x(), origin.y(), origin.z());
        local.copy(world).applyMatrix4(headWorldInverse);
        const sunk = local.z < depth - margin;
        if (!sunk && local.distanceTo(point) <= settleTol) continue;
        const k = sunk ? bangBlend : bangSettle;
        world.lerp(target.copy(point).applyMatrix4(head.matrixWorld), k);
        basis.getRotation(q);
        currentQ.set(q.x(), q.y(), q.z(), q.w()).normalize().slerp(rotation.copy(headQ).multiply(orientation), k);
        output.setValue(world.x, world.y, world.z);
        q.setValue(currentQ.x, currentQ.y, currentQ.z, currentQ.w); form.setRotation(q);
        body.setCenterOfMassTransform(form); state.setWorldTransform(form);
        body.setLinearVelocity(zero); body.setAngularVelocity(zero);
      }
    }
  };
}

function createPhysics(mesh: SkinnedMesh, host: AmmoWindow, ammo: AmmoModule, plan: BodyPlan,
  stats: PhysicsStats, profile: "full" | "portrait"): PhysicsHandle {
  const { unitStep, maxStepNum, iterations, warmup } = settings[profile];
  // r171 has no disposer and drops native handles such as construction info. Record only
  // objects it constructs synchronously, never borrowed pointers returned by Bullet getters.
  const owned = new Set<object>();
  let world: InstanceType<AmmoModule["btDiscreteDynamicsWorld"]>;
  host.Ammo = new Proxy(ammo, {
    get(module, key) {
      const Type = Reflect.get(module, key);
      if (typeof key !== "string" || !key.startsWith("bt") || typeof Type !== "function") return Type;
      return function (...args: unknown[]) {
        const resource = Reflect.construct(Type, args) as object;
        if (Type === ammo.btDiscreteDynamicsWorld) world = resource as typeof world;
        owned.add(resource);
        return resource;
      };
    },
  });
  function release() {
    for (const resource of [...owned].reverse()) {
      if (resource instanceof ammo.btTypedConstraint) world.removeConstraint(resource);
      else if (resource instanceof ammo.btRigidBody) world.removeRigidBody(resource);
      ammo.destroy(resource);
    }
    owned.clear();
  }

  try {
    const { rigidBodies, constraints } = plan;
    // Higher damping and zero bounce prevent dense cloth chains (veil/skirt/sleeves) from jittering.
    const dampedBodies = rigidBodies.map(r => r.type === 0 ? r : {
      ...r,
      positionDamping: Math.max(r.positionDamping ?? 0, 0.9),
      rotationDamping: Math.max(r.rotationDamping ?? 0, 0.96),
      restitution: 0,
    });
    const Physics = profile === "portrait" ? PortraitPhysics : MMDPhysics;
    const physics = new Physics(mesh, dampedBodies, constraints, {
      unitStep, maxStepNum,
      gravity: new THREE.Vector3(0, -35, 0),
    });
    (physics as unknown as { world?: { getSolverInfo?(): { set_m_numIterations?(n: number): void } } })
      .world?.getSolverInfo?.()?.set_m_numIterations?.(iterations);
    const portrait = physics instanceof PortraitPhysics ? physics : undefined;
    portrait?.prepareWriteback(ammo, owned);
    if (portrait) portrait.recoverDrapes = frontDrapeRecovery(mesh, portrait, ammo, owned);
    // Bullet owns these velocity vectors for the body's lifetime.
    const velocities = physics.bodies.filter(item => (item.params as { type: number }).type > 0).map(item => {
      const body = item.body as AmmoBody;
      return { body, linear: body.getLinearVelocity(), angular: body.getAngularVelocity() };
    });
    const clampedVec = new ammo.btVector3(0, 0, 0);
    owned.add(clampedVec);
    function clampVec(v: AmmoVec3, max: number) {
      const speed = v.length();
      if (speed <= max) return false;
      const s = max / speed;
      clampedVec.setValue(v.x() * s, v.y() * s, v.z() * s);
      return true;
    }
    let disposed = false, needsReset = true, remainder = 0;
    return {
      stats,
      reset() { needsReset = true; remainder = 0; },
      update(delta: number) {
        if (disposed || !Number.isFinite(delta) || delta < 0) return;
        mesh.updateMatrixWorld(true);
        if (needsReset) {
          physics.reset();
          physics.warmup(warmup);
          needsReset = false;
        }
        let dt = Math.min(delta, 1 / 30);
        if (portrait) {
          // r171 forces at least one substep per update. Accumulate at >60 Hz so cloth
          // stays on wall time, while collision bodies still follow each rendered pose.
          remainder += dt;
          const steps = Math.min(maxStepNum, Math.floor(remainder / unitStep + 1e-9));
          if (!steps) {
            portrait._updateRigidBodies();
            return;
          }
          dt = steps * unitStep;
          remainder = Math.max(0, remainder - dt);
        }
        physics.update(dt);
        for (const { body, linear, angular } of velocities) {
          if (clampVec(linear, 8)) body.setLinearVelocity(clampedVec);
          if (clampVec(angular, 5)) body.setAngularVelocity(clampedVec);
        }
      },
      dispose() {
        if (disposed) return;
        disposed = true;
        // The scratch pools can grow during simulation.
        const { transforms, quaternions, vector3s } = physics.manager;
        for (const item of [...transforms, ...quaternions, ...vector3s]) owned.add(item);
        release();
      },
    };
  } catch (error) {
    release();
    throw error;
  } finally {
    host.Ammo = ammo;
  }
}

export async function loadMmdPhysics(mesh: SkinnedMesh, profile: MmdPhysicsProfile = "portrait"): Promise<PhysicsHandle> {
  const source: BodyPlan = mesh.geometry.userData.MMD ?? { rigidBodies: [], constraints: [] };
  const totals = { totalRigidBodies: source.rigidBodies.length, totalConstraints: source.constraints.length };
  const off: PhysicsHandle = {
    stats: Object.freeze({ ...totals, profile: "off", activeRigidBodies: 0, dynamicRigidBodies: 0, activeConstraints: 0 }),
    reset() {}, update() {}, dispose() {},
  };
  if (profile === "off" || typeof window === "undefined" || typeof document === "undefined" || !totals.totalRigidBodies) return off;
  try {
    const plan = profile === "portrait" ? selectPortraitBodies(mesh, source) : source;
    if (!plan.rigidBodies.length) return off;
    const stats: PhysicsStats = Object.freeze({
      ...totals, profile, activeRigidBodies: plan.rigidBodies.length,
      dynamicRigidBodies: plan.rigidBodies.filter(body => body.type > 0).length, activeConstraints: plan.constraints.length,
    });
    const host = window as AmmoWindow;
    ammoReady ??= loadAmmo(host).catch(error => { ammoReady = undefined; throw error; });
    return createPhysics(mesh, host, await ammoReady, plan, stats, profile);
  } catch (error) {
    console.warn("MMD 物理未启用", error);
    return off;
  }
}
