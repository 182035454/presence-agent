import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const mimeTypes: Record<string, string> = {
  ".vrm": "model/gltf-binary",
  ".vrma": "model/gltf-binary",
  ".pmx": "application/octet-stream",
  ".tflite": "application/octet-stream",
  ".wasm": "application/wasm",
  ".js": "application/javascript; charset=utf-8",
  ".md": "text/markdown; charset=utf-8",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".bmp": "image/bmp",
  ".tga": "application/octet-stream",
};

// Explicit public-release whitelist: never copies arbitrary or restricted files from public/mmd/
const PUBLIC_FILE_WHITELIST = ["avatar.vrm", "ASSETS_CREDITS.md", "mmd/README.md"];
const PUBLIC_DIR_WHITELIST = ["animations", "libs", "vision"];

function resolveCaseInsensitive(rootDir: string, relPath: string): string | null {
  const segments = relPath.split(/[\\/]+/).filter(Boolean);
  let current = rootDir;
  for (const seg of segments) {
    if (seg === "." || seg === "..") return null;
    if (!fs.existsSync(current) || !fs.statSync(current).isDirectory()) return null;
    const entries = fs.readdirSync(current);
    const match =
      entries.find((entry) => entry === seg) ??
      entries.find((entry) => entry.toLowerCase() === seg.toLowerCase());
    if (!match) return null;
    current = path.join(current, match);
  }
  const relative = path.relative(rootDir, current);
  if (relative.startsWith("..") || path.isAbsolute(relative)) return null;
  return fs.existsSync(current) && fs.statSync(current).isFile() ? current : null;
}

function serveFile(req: any, res: any, filePath: string): void {
  const ext = path.extname(filePath).toLowerCase();
  res.setHeader("Content-Type", mimeTypes[ext] ?? "application/octet-stream");
  if (req.method === "HEAD") {
    res.statusCode = 200;
    res.end();
    return;
  }
  const range = typeof req.headers?.range === "string" ? req.headers.range : "";
  const match = /^bytes=(\d+)-(\d*)$/.exec(range);
  if (match) {
    const stat = fs.statSync(filePath);
    const start = Number(match[1]);
    const end = match[2] ? Math.min(stat.size - 1, Number(match[2])) : stat.size - 1;
    if (start <= end && start < stat.size) {
      res.statusCode = 206;
      res.setHeader("Content-Range", `bytes ${start}-${end}/${stat.size}`);
      res.setHeader("Content-Length", String(end - start + 1));
      fs.createReadStream(filePath, { start, end }).pipe(res);
      return;
    }
  }
  fs.createReadStream(filePath).pipe(res);
}

// Arbitrary --outDir may refer to an existing directory that Vite does not empty.
// Refuse unsafe release contents instead of deleting someone else's files.
function checkReleaseTree(root: string, requireReadme = false) {
  if (!fs.existsSync(root)) return;
  const pending = [root];
  const mmd = path.join(root, "mmd");
  while (pending.length) {
    const dir = pending.pop()!;
    const insideMmd = path.relative(root, dir).toLowerCase() === "mmd";
    for (const item of fs.readdirSync(dir, { withFileTypes: true })) {
      const file = path.join(dir, item.name);
      if (item.isSymbolicLink() || /\.pmx$/i.test(item.name) ||
          (insideMmd && (item.name !== "README.md" || !item.isFile()))) {
        throw new Error(`Unsafe release asset: ${path.relative(root, file)}. Use a clean --outDir.`);
      }
      if (item.isDirectory()) pending.push(file);
    }
  }
  if (requireReadme && !fs.existsSync(path.join(mmd, "README.md"))) throw new Error("Missing release mmd/README.md");
}

function safePublicAssetsPlugin() {
  const publicRoot = fileURLToPath(new URL("./public", import.meta.url));
  const mmdRoot = path.resolve(publicRoot, "mmd");
  let resolvedOutDir = fileURLToPath(new URL("./dist", import.meta.url));

  const attachMmd404Guard = (middlewares: { use: Function }, serveFromDir: string | null) => {
    middlewares.use("/mmd", (req: any, res: any) => {
      const rel = decodeURIComponent((req.url ?? "").split("?")[0]).replace(/^\/+/, "");
      const target = serveFromDir ? resolveCaseInsensitive(serveFromDir, rel) : null;
      if (!target) {
        // Return hard 404 instead of falling through to SPA index.html (200 text/html)
        res.statusCode = 404;
        res.setHeader("Content-Type", "text/plain; charset=utf-8");
        res.end("Not Found");
        return;
      }
      serveFile(req, res, target);
    });
  };

  return {
    name: "safe-public-assets-whitelist",
    configResolved(config: { root: string; build: { outDir: string } }) {
      resolvedOutDir = path.resolve(config.root, config.build.outDir);
    },
    configureServer(server: { middlewares: { use: Function } }) {
      attachMmd404Guard(server.middlewares, mmdRoot);
      server.middlewares.use((req: any, res: any, next: () => void) => {
        const cleanUrl = decodeURIComponent((req.url ?? "").split("?")[0]).replace(/^\/+/, "");
        const allowed =
          PUBLIC_FILE_WHITELIST.includes(cleanUrl) ||
          PUBLIC_DIR_WHITELIST.some((dir) => cleanUrl.startsWith(`${dir}/`));
        if (!allowed) return next();
        const target = path.resolve(publicRoot, cleanUrl);
        const rel = path.relative(publicRoot, target);
        if (rel.startsWith("..") || path.isAbsolute(rel) || !fs.existsSync(target) || !fs.statSync(target).isFile()) {
          return next();
        }
        serveFile(req, res, target);
      });
    },
    configurePreviewServer(server: { middlewares: { use: Function } }) {
      // In preview, only serve built outDir/mmd (which only contains whitelisted README.md); missing PMX -> hard 404
      const previewMmdDir = path.resolve(resolvedOutDir, "mmd");
      attachMmd404Guard(server.middlewares, fs.existsSync(previewMmdDir) ? previewMmdDir : null);
    },
    generateBundle(outputOptions: { dir?: string }) {
      checkReleaseTree(outputOptions.dir ? path.resolve(outputOptions.dir) : resolvedOutDir);
    },
    writeBundle(outputOptions: { dir?: string }) {
      const targetOut = outputOptions.dir ? path.resolve(outputOptions.dir) : resolvedOutDir;
      for (const relFile of PUBLIC_FILE_WHITELIST) {
        const src = path.resolve(publicRoot, relFile);
        if (!fs.existsSync(src)) continue;
        const dst = path.resolve(targetOut, relFile);
        fs.mkdirSync(path.dirname(dst), { recursive: true });
        fs.copyFileSync(src, dst);
      }
      for (const relDir of PUBLIC_DIR_WHITELIST) {
        const srcDir = path.resolve(publicRoot, relDir);
        if (!fs.existsSync(srcDir)) continue;
        const dstDir = path.resolve(targetOut, relDir);
        fs.cpSync(srcDir, dstDir, {
          recursive: true, force: true,
          filter: file => !/\.pmx$/i.test(file) && !fs.lstatSync(file).isSymbolicLink(),
        });
      }
      checkReleaseTree(targetOut, true);
    },
  };
}

const proxy = {
  "/ws": { target: "ws://127.0.0.1:8765", ws: true },
  "/api": { target: "http://127.0.0.1:8765" },
  "/health": { target: "http://127.0.0.1:8765" },
};

export default defineConfig({
  publicDir: false,
  plugins: [react(), safePublicAssetsPlugin()],
  server: { port: 5173, proxy },
  preview: { proxy },
});
