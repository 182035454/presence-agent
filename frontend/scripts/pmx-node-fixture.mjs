// Node-only, local original mesh, motions and WASM. Only image decoding is stubbed.
import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { runInNewContext } from "node:vm";
import * as THREE from "three";
import { TGALoader } from "three/examples/jsm/loaders/TGALoader.js";
import { loadAvatar } from "../src/vrm/avatarRig.ts";
import { VrmaPlayer } from "../src/vrm/vrmaPlayer.ts";

const hasLocalLiliPmx = existsSync(new URL("../public/mmd/model.pmx", import.meta.url));

function stubVrmTextures(t) {
  globalThis.ProgressEvent ??= class extends Event {};
  globalThis.self = globalThis;
  globalThis.createImageBitmap = async () => ({ width: 1, height: 1, close() {} });
  t.after(() => { delete globalThis.createImageBitmap; delete globalThis.self; });
}

const clipNames = ["idle_loop", "Thinking", "LookAround", "Relax", "Sleepy", "Blush"];
const vrmaFile = name => readFile(new URL(`../public/animations/${name}.vrma`, import.meta.url));

async function loadBundledPlayer(t, target) {
  const urls = new Map();
  for (const name of clipNames) {
    const file = await vrmaFile(name);
    urls.set(`/animations/${name}.vrma`, `data:model/gltf-binary;base64,${file.toString("base64")}`);
  }
  t.mock.method(THREE.DefaultLoadingManager, "resolveURL", url => urls.get(url) ?? url);
  const player = VrmaPlayer.load(target);
  t.after(() => player.dispose());
  const timeout = performance.now() + 5000;
  while (player.mixer.stats.actions.total !== clipNames.length) {
    if (performance.now() > timeout) assert.fail("Six bundled VRMA clips did not finish loading");
    await new Promise(resolve => setTimeout(resolve, 5));
  }
  return player;
}

async function loadLili(t, profile) {
  globalThis.ProgressEvent ??= class extends Event {};
  for (const loader of [THREE.TextureLoader, TGALoader]) {
    t.mock.method(loader.prototype, "load", () => new THREE.Texture());
  }
  const file = await readFile(new URL("../public/mmd/model.pmx", import.meta.url));
  const url = URL.createObjectURL(new Blob([file]));
  t.after(() => URL.revokeObjectURL(url));
  return loadAvatar({ url, name: "本地 PMX", format: "pmx", profile }, new THREE.Object3D());
}

async function serveAmmo(t, wasmBytes) {
  const libs = new URL("../public/libs/", import.meta.url);
  const glue = await readFile(new URL("ammo.wasm.js", libs), "utf8");
  const requests = [];
  const fetchAsset = globalThis.fetch;
  t.mock.method(globalThis, "fetch", async (path, options) => {
    if (path !== "/libs/ammo.wasm.wasm") return fetchAsset(path, options);
    requests.push(path);
    const bytes = wasmBytes ?? await readFile(new URL("ammo.wasm.wasm", libs));
    return new Response(bytes, { headers: { "Content-Type": "application/wasm" } });
  });
  globalThis.window = globalThis;
  globalThis.document = {
    createElement: () => ({}),
    head: { appendChild(script) {
      requests.push(script.src);
      globalThis.Ammo = runInNewContext(glue + "\nAmmo", {
        window: {}, document: { currentScript: { src: script.src } }, console, WebAssembly, fetch,
      });
      script.onload();
    } },
  };
  t.after(() => { delete globalThis.window; delete globalThis.document; delete globalThis.Ammo; });
  return requests;
}

export const nativeTypes = ["btDiscreteDynamicsWorld", "btRigidBody", "btGeneric6DofSpringConstraint", "btRigidBodyConstructionInfo"];
export function nativeCounts(ammo) {
  return nativeTypes.map(type => ammo ? Object.keys(ammo.getCache(ammo[type])).length : 0);
}
export { clipNames, vrmaFile, hasLocalLiliPmx, loadLili, loadBundledPlayer, serveAmmo, stubVrmTextures };
