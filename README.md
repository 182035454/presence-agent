# Presence Agent

有真实物理在场感的 3D 数字生命（Three.js + VRM / MMD + MediaPipe + Python FastAPI）。

详细架构与 4 周排期见 [DESIGN.md](./DESIGN.md)。

## 目录结构
- `backend/`：Python FastAPI 后端（单进程状态机、私密/公开双 SQLite 记忆、三层长上下文、模型双轨适配器、自动化测试）
- `frontend/`：Vite + React + TypeScript 前端（双格式 3D 舞台、本地人脸和物体检测、按住说话、Web Audio 24 kHz PCM 播放器）

## 快速启动（默认免密钥 `replay` 模式）

默认首页会标明「离线演示模式」。此模式使用固定台词，真实对话需要配置第 3 节的模型。Windows 安装依赖后可双击 `start.bat`，它会复用已有服务，按需在后台启动本机 Jingjing 门房并预热，等对话服务和网页就绪再打开浏览器。

### 1. 启动后端
```powershell
cd backend
# 使用你的 Python 环境（如 D:\Anaconda\python.exe 或虚拟环境）
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8765 --workers 1
```

### 2. 启动前端
```powershell
cd frontend
npm ci
npm run dev
```

打开浏览器访问 `http://127.0.0.1:5173`，允许摄像头权限即可测试：
- 左右移动头部：角色眼睛先动、头部随后跟上。「镜像翻转」同时改变预览和视线方向，不翻转传去看图的物品；
- 拖入 `.vrm` 可替换默认角色（公开仓库与构建包默认加载开源 `avatar.vrm`，**Seed-san © VirtualCast, Inc.**，遵循 [VRM License 1.0](https://vrm.dev/licenses/1.0/)；完整素材署名见 [frontend/public/ASSETS_CREDITS.md](./frontend/public/ASSETS_CREDITS.md)）。若在本地放置有权使用的 MMD PMX 模型到 `frontend/public/mmd/`（已整目录被 `.gitignore` 与 Vite 白名单构建排除，不随任何 `--outDir` 发布包分发），页面检测到合法 `PMX ` 魔数后会自动识别并提供切换，使用 Three.js `Ammo.wasm` 驱动刚体物理；
- 私聊且只有一张脸时，把杯子或书放在脸侧、不要挡住脸，稳定约 1 秒后角色会看过去。人脸约 15 Hz，独立 Worker 每约 360 ms 检查物品；只发一次最长边不超过 384 像素的物品 JPEG，不发整帧。失去物体约 0.6 秒、关摄像头或进入公开模式都会撤回观察；
- 私聊会先检查设备上的中文识别能力。有可用语言包时，按住底栏按钮说话、松开发送最终转写。其他情况下可打字。公开模式可使用浏览器提供的语音服务；切换模式会丢弃当前听写。
- 在私聊里发消息触发流式语音播报，期间让第二个人入镜（或点击“模拟室友探头”），观察本地毫秒级淡出静音、闭嘴、藏私密字幕并切入隔离公开态；
- 顶部「演示与调试」内提供示例对话、探头模拟、镜头设置、三路服务状态、停声耗时和公开模型请求体。原主控标签页关闭后，可在本机新页点「重新接管主控」；另一主控在线时仍保持旁观。

### 3. 切换真实云端 API（百炼）或本地开源 Qwen
复制 `.env.example` 为 `.env`，修改 `PROVIDER_MODE=cloud` 或 `local` 并填入模型地址与 Key，重启后端即可。

Chat 使用 `/chat/completions` 的 SSE。每句生成后立即显示文字，语音单独合成播放。声音不可用时仍可读完答复，只有实际播完的句子会进入已播记录。避嫌时界面立即清除私密文字并停声。私聊摘要在后台处理，只有原私聊轮次仍有效才写入 `private.db`。

本机 JingjingTTS 使用 `TTS_PROVIDER=jingjing`、`TTS_BASE_URL=http://127.0.0.1:9880/v1` 和 `TTS_VOICE=auto`（也可指定情绪名）。后端向回环地址请求原生 PCM 分块并保留采样率。其他兼容 OpenAI 的语音服务使用 `TTS_PROVIDER=openai` 和各自地址，仅发送标准字段。

`TTS_PROVIDER=synthetic` 播放离线节奏音。使用 CosyVoice 时设置 `TTS_PROVIDER=dashscope` 和 `DASHSCOPE_API_KEY`，可用 `TTS_WS_URL` 指定业务空间端点，例如北京地域的 `wss://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/api-ws/v1/inference`。缺少 Key 时会降级到节奏音。

摄像头模型由前端同源提供，无需运行时访问模型 CDN。`public/vision/` 中的 BlazeFace short-range（float16，第 1 版）与 EfficientDet-Lite0（int8，第 1 版）来自 Google MediaPipe 的 `mediapipe-models` 官方存储；对应 WASM 由已锁定的 npm 包打入构建；MMD 本地模型物理由 `public/libs/ammo.wasm.wasm` 驱动。

## 验证与实测基准
```powershell
cd backend
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\python.exe scripts/run_benchmarks.py
cd ../frontend
npm run build
node --test scripts/verify-presence.mjs
```

实测基准报告见 [BENCHMARKS.md](./BENCHMARKS.md)。后端含固定种子的 200 组乱序回放，每组分别使用两套私密暗号，比较实际送往 HTTP 边界的公开请求体。额外的流式语音测试使用本机协议对端，不调用付费服务。前端后台检查需要 Node 22.18+，不打开浏览器、不启用摄像头或麦克风。
