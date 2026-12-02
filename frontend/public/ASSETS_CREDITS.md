# 第三方静态素材署名与许可正文（Assets Credits & Licenses）

本项目公开构建包仅包含经 Vite 白名单筛选的静态资产；任何放置在 `frontend/public/mmd/` 下的第三方受限 MMD 模型均已被 `.gitignore` 与 Vite 白名单构建排除，不随仓库或发行包分发。

---

## 1. 默认 3D 角色模型（VRM 1.0）
- **文件**：`avatar.vrm`
- **模型名称与版权署名**：**Seed-san © VirtualCast, Inc.**
- **VRM 1.0 嵌入元数据核实**：`allowRedistribution: true`、`creditNotation: required`、`commercialUsage: corporation`
- **许可协议**：[VRM License 1.0](https://vrm.dev/licenses/1.0/)

---

## 2. 3D 动作文件（`.vrma`）与完整 MIT 许可正文

### 2.1 `animations/idle_loop.vrma` — `pixiv/ChatVRM`
- **上游来源**：`https://github.com/pixiv/ChatVRM`（`public/idle_loop.vrma`）

```text
MIT License

Copyright (c) 2023 pixiv Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### 2.2 `animations/{Blush,Goodbye,LookAround,Relax,Sleepy,Surprised,Thinking}.vrma` — `tk256ailab/vrm-viewer`
- **上游来源**：`https://github.com/tk256ailab/vrm-viewer`（`VRMA/*.vrma`）

```text
MIT License

Copyright (c) 2025 TK256

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 3. 物理运行库（`libs/ammo.wasm.js`, `libs/ammo.wasm.wasm`）— Ammo.js / Bullet Physics
- **许可协议**：zlib License（源自 Bullet Physics / Three.js 随附构建）

```text
Bullet Continuous Collision Detection and Physics Library / ammo.js
Copyright (c) 2003-2013 Erwin Coumans and ammo.js contributors

This software is provided 'as-is', without any express or implied warranty.
In no event will the authors be held liable for any damages arising from the use of this software.
Permission is granted to anyone to use this software for any purpose,
including commercial applications, and to alter it and redistribute it freely,
subject to the following restrictions:

1. The origin of this software must not be misrepresented; you must not claim that you wrote the original software. If you use this software in a product, an acknowledgment in the product documentation would be appreciated but is not required.
2. Altered source versions must be plainly marked as such, and must not be misrepresented as being the original software.
3. This notice may not be removed or altered from any source distribution.
```

---

## 4. 端侧视觉模型与运行时（`vision/*.tflite`, `@mediapipe/tasks-vision`）— Google MediaPipe
- **文件**：`vision/blaze_face_short_range.tflite`、`vision/efficientdet_lite0.tflite` 及 `@mediapipe/tasks-vision` WASM 运行时
- **版权与许可**：Copyright Google LLC — Licensed under the Apache License, Version 2.0
- **许可正文链接**：https://www.apache.org/licenses/LICENSE-2.0

```text
Copyright Google LLC

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

---

## 5. 核心前端开源依赖许可摘要
- **Three.js**：MIT License（Copyright © 2010–2025 three.js authors）
- **`@pixiv/three-vrm` & `@pixiv/three-vrm-animation`**：MIT License（Copyright © 2019–2025 pixiv Inc.）
- **React / ReactDOM**：MIT License（Copyright © Meta Platforms, Inc. and affiliates）
