// Run from frontend: node scripts/bench-pmx-physics.mjs [--vrm] [--json]
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { readFile } from "node:fs/promises";
import { cpus } from "node:os";
import { mock } from "node:test";
import { fileURLToPath } from "node:url";
import * as THREE from "three";
import { loadAvatar, relaxArms } from "../src/vrm/avatarRig.ts";
import { hasLocalLiliPmx, loadLili, loadBundledPlayer, nativeCounts, serveAmmo, stubVrmTextures } from "./pmx-node-fixture.mjs";

const DT = 1 / 60, WARM = 60, SAMPLES = 240, LIMIT_MS = 4;
const profiles = ["full", "portrait", "off"];
const percentile = (sorted, p) => sorted[Math.ceil(p * sorted.length) - 1];

async function trial(profile) {
  const cleanup = [];
  const t = { mock, after: f => cleanup.push(f) };
  let ammo, row;
  try {
    let rig, requests;
    if (profile === "vrm") {
      stubVrmTextures(t);
      const file = await readFile(new URL("../public/avatar.vrm", import.meta.url));
      const url = URL.createObjectURL(new Blob([file]));
      t.after(() => URL.revokeObjectURL(url));
      rig = await loadAvatar({ format: "vrm", name: "Seed-san", url }, new THREE.Object3D());
      assert.ok(rig.vrm && !rig.physicsStats);
    } else {
      requests = await serveAmmo(t);
      rig = await loadLili(t, profile);
    }
    t.after(() => rig.dispose());
    relaxArms(rig);
    const player = await loadBundledPlayer(t, rig.vrm ?? rig.root);
    const stats = rig.physicsStats ?? { totalRigidBodies: 0, activeRigidBodies: 0, dynamicRigidBodies: 0, totalConstraints: 0, activeConstraints: 0 };
    ammo = globalThis.Ammo;
    if (profile !== "vrm") {
      assert.equal(stats.profile, profile, "Unexpected physics fallback");
      const enabled = profile !== "off";
      assert.deepEqual(requests, enabled ? ["/libs/ammo.wasm.js", "/libs/ammo.wasm.wasm"] : []);
      assert.deepEqual(nativeCounts(ammo), [Number(enabled), stats.activeRigidBodies, stats.activeConstraints, stats.activeRigidBodies]);
    }
    const tick = () => { player.update(DT, true); rig.update(DT); };
    const start = performance.now();
    tick(); // first visible update, includes the rig's internal reset and Bullet warmup
    const first = performance.now() - start;
    const warmStart = performance.now();
    for (let i = 0; i < WARM; i++) tick();
    const warm60 = performance.now() - warmStart;
    const vals = [];
    for (let i = 0; i < SAMPLES; i++) {
      const before = performance.now();
      tick();
      vals.push(performance.now() - before);
    }
    vals.sort((a, b) => a - b);
    row = { profile, ...stats, first, warm60, min: vals[0], p50: percentile(vals, .50), p95: percentile(vals, .95), max: vals.at(-1) };
  } finally {
    try { for (const f of cleanup.reverse()) f(); }
    finally { mock.restoreAll(); }
  }
  assert.deepEqual(nativeCounts(ammo), [0, 0, 0, 0], "Live Bullet objects after dispose");
  return { ...row, nativeAfterDispose: nativeCounts(ammo) };
}

if (process.argv[2] === "--sample") {
  const profile = process.argv[3];
  assert.ok([...profiles, "vrm"].includes(profile));
  console.log(JSON.stringify(await trial(profile)));
} else {
  if (!hasLocalLiliPmx) throw Error("本地 public/mmd/model.pmx 缺失，无法运行真实 PMX 基准");
  if (process.argv.includes("--vrm")) profiles.push("vrm");
  const rows = [];
  for (let round = 1; round <= 3; round++) {
    // A fresh process, mesh, mixer and Ammo heap per cell. Rotate execution order.
    for (let i = 0; i < profiles.length; i++) {
      const p = profiles[(round - 1 + i) % profiles.length];
      const child = spawnSync(process.execPath, [fileURLToPath(import.meta.url), "--sample", p],
        { windowsHide: true, encoding: "utf8", timeout: 180_000 });
      if (child.error || child.status !== 0) throw Error(`Round ${round} ${p}: ${child.error ?? child.stderr ?? child.signal}`);
      rows.push({ round, ...JSON.parse(child.stdout) });
    }
  }
  rows.sort((a, b) => a.round - b.round || profiles.indexOf(a.profile) - profiles.indexOf(b.profile));
  const passed = rows.every(r => r.profile !== "portrait" || r.p95 <= LIMIT_MS);
  const report = { runtime: process.version, cpu: cpus()[0]?.model, platform: process.platform, dt: DT,
    warmup: WARM, samples: SAMPLES, rounds: 3, p95LimitMs: LIMIT_MS, passed, rows };
  if (process.argv.includes("--json")) console.log(JSON.stringify(report, null, 2));
  else {
    console.log(`Node 后台 CPU 模拟（ms） | ${report.runtime} | ${report.cpu}`);
    console.log("真实 loadAvatar / relaxArms / 6 段 VRMA / Ammo WASM，纹理替身，无渲染。每格独立进程。");
    console.log("首帧含内部预热，另 60 步预热后采样 240 步。固定 1/60 秒。Min/P50/P95/Max 仅计 player.update + rig.update。");
    console.log("轮次 档位     刚体(总/活/动)  约束(总/活)   首帧    预热60    Min     P50     P95     Max   销毁后原生对象");
    for (const r of rows) {
      const counts = [r.totalRigidBodies, r.activeRigidBodies, r.dynamicRigidBodies].join("/");
      const cs = [r.totalConstraints, r.activeConstraints].join("/");
      const timings = [r.first, r.warm60, r.min, r.p50, r.p95, r.max].map(x => x.toFixed(3).padStart(8)).join(" ");
      console.log(`${r.round}    ${r.profile.padEnd(8)} ${counts.padEnd(15)} ${cs.padEnd(11)}${timings}   ${r.nativeAfterDispose.join("/")}`);
    }
    console.log(`portrait 每轮 P95 ≤ ${LIMIT_MS.toFixed(1)} ms: ${passed ? "PASS" : "FAIL"}`);
  }
  if (!passed) process.exitCode = 1;
}
