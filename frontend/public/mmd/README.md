# 本地 MMD 模型（可选，不随发布包分发）

把有权使用的模型主文件放在这里，命名为 `model.pmx`，保留模型包中贴图的名称和相对目录。例如：

```
mmd/
  model.pmx
  textures/
    face.png
    body.png
```

- 除本 `README.md` 外，`frontend/public/mmd/` 下的所有文件已被 `.gitignore` 排除，且 Vite 构建采用显式白名单静态拷贝（`publicDir: false`），无论使用默认 `dist` 还是自定义 `--outDir` 均**不会**将本地受限 PMX/贴图打入发布包。
- 本地开发启动时，前端会探测 `/mmd/model.pmx` 的前 4 字节魔数（`PMX `）；若存在合法 PMX 文件，顶栏自动提供「本地 MMD」切换，并使用 Three.js `Ammo.wasm`（`/libs/ammo.wasm.wasm`）驱动刚体物理；若文件不存在（干净公开包），前端自动保持加载开源默认角色 `avatar.vrm`（Seed-san © VirtualCast, Inc.）。
- 推荐 PMX 2.0、UTF-16LE 编码。Three.js r171 自带的 MMDLoader 按 UTF-16 读模型内的骨骼名和贴图路径；UTF-8 编码的模型请先用 PMX 编辑器另存。开发服务器中间件对 `/mmd/` 执行逐段大小写无关匹配，缺失文件直接返回 `404`。
