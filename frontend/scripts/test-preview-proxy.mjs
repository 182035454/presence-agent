import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdtemp, mkdir, rm } from "node:fs/promises";
import { createServer, get } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { loadConfigFromFile, preview } from "vite";

test("预览与开发共用 HTTP 和 WebSocket 代理，预览能完成真实升级握手", async t => {
  const file = fileURLToPath(new URL("../vite.config.ts", import.meta.url));
  const { config } = await loadConfigFromFile(
    { command: "serve", mode: "test", isPreview: true }, file, undefined, undefined, undefined, "runner",
  );
  const routes = config.preview?.proxy;
  assert.deepEqual(routes, config.server.proxy);
  assert.deepEqual(Object.keys(routes).sort(), ["/api", "/health", "/ws"]);
  const seen = [];
  const upstream = createServer((req, res) => { seen.push(req.url); res.end(req.url); });
  upstream.on("upgrade", (req, socket) => {
    seen.push(req.url);
    const accept = createHash("sha1").update(req.headers["sec-websocket-key"] + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").digest("base64");
    socket.end("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + accept + "\r\n\r\n");
  });
  await new Promise(resolve => upstream.listen(0, "127.0.0.1", resolve));
  t.after(() => new Promise(resolve => { upstream.closeAllConnections(); upstream.close(resolve); }));
  // Exercise the configured routes while keeping every request off workstation service ports.
  const proxy = Object.fromEntries(Object.entries(routes).map(([route, options]) => {
    const target = new URL(options.target);
    assert.equal(target.origin, (route === "/ws" ? "ws" : "http") + "://127.0.0.1:8765");
    if (route === "/ws") assert.equal(options.ws, true);
    target.port = String(upstream.address().port);
    return [route, { ...options, target: target.origin }];
  }));
  const root = await mkdtemp(join(tmpdir(), "presence-preview-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  await mkdir(join(root, "dist"));
  const server = await preview({ root, configFile: false, envFile: false, logLevel: "silent",
    preview: { host: "127.0.0.1", port: 0, open: false, proxy } });
  t.after(() => server.close());
  const url = "http://127.0.0.1:" + server.httpServer.address().port;
  for (const path of ["/health", "/api/health/providers"]) {
    const response = await fetch(url + path, { signal: AbortSignal.timeout(3000) });
    assert.equal(response.status, 200);
    assert.equal(await response.text(), path);
  }
  const code = await new Promise((resolve, reject) => {
    const req = get(url + "/ws", { headers: { Upgrade: "websocket", Connection: "Upgrade",
      "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ==", "Sec-WebSocket-Version": "13" },
      signal: AbortSignal.timeout(3000) });
    req.on("upgrade", (res, socket) => { socket.destroy(); resolve(res.statusCode); });
    req.on("response", res => { res.resume(); resolve(res.statusCode); });
    req.on("error", reject);
  });
  assert.equal(code, 101);
  assert.deepEqual(seen, ["/health", "/api/health/providers", "/ws"]);
});
