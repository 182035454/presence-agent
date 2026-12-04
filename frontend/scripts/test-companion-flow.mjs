// From the repo root: node --test frontend/scripts/test-companion-flow.mjs
// Standalone Windows integration test: Node 22.18+, installed frontend dependencies,
// Python 3 and Microsoft Edge. Other platforms report an explicit skip.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdtemp, mkdir, readFile, realpath, rm } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { basename, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import test, { describe } from "node:test";

const fixture = new URL("./fixtures/companion-flow/", import.meta.url);
const fixturePath = (name) => fileURLToPath(new URL(name, fixture));
const projectPython = fileURLToPath(new URL("../../backend/.venv/Scripts/python.exe", import.meta.url));
const python = existsSync(projectPython) ? projectPython : "python";

async function bundleApp() {
  // Bundle the real App directly in memory. No Vite config, dotenv, public assets or dev server.
  const { build } = await import("esbuild");
  const [{ outputFiles }, css, micWorklet, pcmWorklet] = await Promise.all([
    build({
      entryPoints: [fixturePath("cases.mjs")], bundle: true, write: false,
      platform: "browser", format: "esm", jsx: "automatic", logLevel: "silent",
      define: { "process.env.NODE_ENV": '"development"' },
      plugins: [{
        name: "unused-camera-urls",
        setup(builder) {
          builder.onResolve({ filter: /\?url$/ }, ({ path }) => ({ path, namespace: "camera-url" }));
          builder.onLoad({ filter: /.*/, namespace: "camera-url" }, () => ({ contents: 'export default "/unused-camera-asset"' }));
        },
      }],
    }),
    readFile(new URL("../src/styles.css", import.meta.url)),
    readFile(new URL("../src/audio/micFrames.worklet.js", import.meta.url)),
    readFile(new URL("../src/audio/pcmPlayback.worklet.js", import.meta.url)),
  ]);
  return { js: outputFiles[0].contents, css, micWorklet, pcmWorklet };
}

async function runInBrowser({ js, css, micWorklet, pcmWorklet }, windowSize) {
  const parent = await realpath(tmpdir());
  const scratch = await mkdtemp(join(parent, "presence-companion-flow-"));
  const data = join(scratch, "data");
  const report = Promise.withResolvers();
  const html = [
    '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
    '<meta name="viewport" content="width=device-width, initial-scale=1.0"><link rel="stylesheet" href="/style.css">',
    '</head><body><div id="root"></div><script type="module" src="/cases.js"></script></body></html>',
  ].join("\n");
  const server = createServer(async (req, res) => {
    // Exact paths only. This listener also rejects, and never forwards, browser proxy requests.
    const headers = {
      "content-security-policy": "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:",
      "permissions-policy": "camera=(), microphone=(), geolocation=()",
    };
    if (req.method === "GET" && req.url === "/") res.writeHead(200, { ...headers, "content-type": "text/html; charset=utf-8" }).end(html);
    else if (req.method === "GET" && req.url === "/style.css") res.writeHead(200, { "content-type": "text/css" }).end(css);
    else if (req.method === "GET" && req.url === "/cases.js") res.writeHead(200, { "content-type": "text/javascript" }).end(js);
    else if (req.method === "GET" && req.url === "/micFrames.worklet.js?no-inline")
      res.writeHead(200, { "content-type": "text/javascript" }).end(micWorklet);
    else if (req.method === "GET" && req.url === "/pcmPlayback.worklet.js?no-inline")
      res.writeHead(200, { "content-type": "text/javascript" }).end(pcmWorklet);
    else if (req.method === "POST" && req.url === "/results") {
      try {
        let body = "";
        req.setEncoding("utf8");
        for await (const chunk of req) {
          body += chunk;
          if (body.length > 128_000) throw new Error("Oversize test report");
        }
        report.resolve(JSON.parse(body));
      } catch (error) { report.reject(error); }
      res.writeHead(204).end();
    } else res.writeHead(404).end();
  });
  server.on("connect", (_req, socket) => socket.destroy());
  let helper, exited, watchdog, reported = false;
  try {
    await mkdir(data);
    await new Promise((resolve, reject) => {
      server.once("error", reject);
      server.listen(0, "127.0.0.1", resolve);
    });
    helper = spawn(python, ["-I", "-B", fixturePath("isolated_edge.py"), String(server.address().port), scratch, windowSize], {
      cwd: scratch, windowsHide: true, stdio: ["pipe", "inherit", "inherit"],
      env: { ...process.env, TEMP: scratch, TMP: scratch, DATA_DIR: data },
    });
    exited = new Promise(resolve => helper.once("close", resolve));
    helper.once("error", error => report.reject(new Error("Cannot run the project or PATH Python for the isolated browser: " + error.message)));
    helper.once("exit", code => report.reject(new Error("Isolated browser helper exited before reporting (" + code + ")")));
    watchdog = setTimeout(() => report.reject(new Error("Timed out waiting for the isolated browser report")), 45_000);
    const result = await report.promise;
    reported = true;
    return result;
  } finally {
    clearTimeout(watchdog);
    helper?.stdin.end();
    const exitCode = exited && await exited;
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
    const target = await realpath(scratch);
    assert.ok(dirname(target) === parent && basename(target).startsWith("presence-companion-flow-"));
    await rm(target, { recursive: true, force: true, maxRetries: 12, retryDelay: 100 });
    if (reported) assert.equal(exitCode, 0, "Edge failed its desktop verification or cleanup");
  }
}

if (process.platform !== "win32") {
  test("companion browser integration", { skip: "Requires Windows with a private window station, Python 3 and Microsoft Edge" }, () => {});
} else {
  const assets = await bundleApp();
  for (const [size, narrow] of [["1280,800", false], ["430,900", true]]) {
    const { results, viewport } = await runInBrowser(assets, size);
    assert.ok(Array.isArray(results) && results.length, "Empty browser report");
    assert.ok(narrow ? viewport.width <= 650 : viewport.width > 1050, "Unexpected CSS viewport: " + JSON.stringify(viewport));
    describe("真实 App · " + viewport.width + " × " + viewport.height + " CSS px", () => {
      for (const { name, error, detail } of results) {
        test(name, t => {
          if (detail) t.diagnostic(detail);
          if (error) assert.fail(error);
        });
      }
    });
  }
}
