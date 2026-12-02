import * as THREE from "three";
import type { SkinnedMesh } from "three";
import { MMDPhysics } from "three/examples/jsm/animation/MMDPhysics.js";

type NativeConstructor = new (...args: never[]) => object;
interface AmmoVec3 { x(): number; y(): number; z(): number; setValue(x: number, y: number, z: number): void }
interface AmmoBody {
  getLinearVelocity(): AmmoVec3;
  setLinearVelocity(v: AmmoVec3): void;
  getAngularVelocity(): AmmoVec3;
  setAngularVelocity(v: AmmoVec3): void;
}
interface AmmoModule {
  destroy(resource: object): void;
  btVector3: new (x: number, y: number, z: number) => AmmoVec3;
  btRigidBody: NativeConstructor;
  btTypedConstraint: NativeConstructor;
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

function createPhysics(mesh: SkinnedMesh, host: AmmoWindow, ammo: AmmoModule) {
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
    const { rigidBodies, constraints } = mesh.geometry.userData.MMD;
    // Higher damping and zero bounce prevent dense cloth chains (veil/skirt/sleeves) from jittering.
    const dampedBodies = rigidBodies.map((r: Record<string, number>) => r.type === 0 ? r : {
      ...r,
      positionDamping: Math.max(r.positionDamping ?? 0, 0.9),
      rotationDamping: Math.max(r.rotationDamping ?? 0, 0.96),
      restitution: 0,
    });
    const physics = new MMDPhysics(mesh, dampedBodies, constraints, {
      unitStep: 1 / 120,
      maxStepNum: 4,
      gravity: new THREE.Vector3(0, -35, 0),
    });
    (physics as unknown as { world?: { getSolverInfo?(): { set_m_numIterations?(n: number): void } } })
      .world?.getSolverInfo?.()?.set_m_numIterations?.(24);
    const dynamicBodies = (physics as unknown as { bodies: Array<{ params: { type: number }; body: AmmoBody }> })
      .bodies.filter(item => item.params.type > 0).map(item => item.body);
    const clampedVec = new ammo.btVector3(0, 0, 0);
    owned.add(clampedVec);
    function clampVec(v: AmmoVec3, max: number) {
      const lenSq = v.x() * v.x() + v.y() * v.y() + v.z() * v.z();
      if (lenSq <= max * max) return false;
      const s = max / Math.sqrt(lenSq);
      clampedVec.setValue(v.x() * s, v.y() * s, v.z() * s);
      return true;
    }
    let needsReset = true;
    return {
      reset() { needsReset = true; },
      update(delta: number) {
        mesh.updateMatrixWorld(true);
        if (needsReset) {
          physics.reset();
          physics.warmup(15);
          needsReset = false;
        }
        physics.update(Math.min(delta, 1 / 30));
        for (const body of dynamicBodies) {
          if (clampVec(body.getLinearVelocity(), 8)) body.setLinearVelocity(clampedVec);
          if (clampVec(body.getAngularVelocity(), 5)) body.setAngularVelocity(clampedVec);
        }
      },
      dispose() {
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

export async function loadMmdPhysics(mesh: SkinnedMesh) {
  if (typeof window === "undefined" || typeof document === "undefined" || !mesh.geometry.userData.MMD?.rigidBodies.length) return;
  try {
    const host = window as AmmoWindow;
    ammoReady ??= loadAmmo(host).catch(error => { ammoReady = undefined; throw error; });
    return createPhysics(mesh, host, await ammoReady);
  } catch (error) {
    console.warn("MMD 物理未启用", error);
  }
}
