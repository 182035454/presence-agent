# Presence Agent

一个能跟随视线、观察手中物品，也知道何时停止私聊的 3D 对话角色。最容易体验的一段是让角色讲到猫猫杯时模拟室友入镜，听她停下来，再问她“刚才在聊什么”。默认安装使用离线回放，无需密钥、摄像头或麦克风。

`frontend/` 是 React、TypeScript、Three.js 和 Web Audio 前端，`backend/` 是单 worker 的 FastAPI 服务。消息字段、隐私边界和记忆结构见 [架构设计](DESIGN.md)。

## 快速启动

下面的 PowerShell 命令都从仓库根目录开始。准备好 Python（可使用 3.11 或更新版本）和 Node.js 22.18 或更新版本后，先安装一次依赖。

```powershell
python -m venv backend\.venv
.\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
Push-Location frontend
npm ci
Pop-Location
```

双击仓库根目录的 `start.bat` 即可启动。它检查 Vite 依赖，识别 8765 上的 Presence 后端和 5173 上的网页，能复用的服务会保留，两端都就绪后才打开浏览器。缺少前端依赖会直接提示运行 `npm ci`。如遇端口占用，启动器会指出具体端口。自行启动的子进程把标准错误写入系统临时目录，启动失败时会给出日志路径。

也可以手动启动。在第一个终端运行后端。

```powershell
cd backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8765 --workers 1
```

在第二个终端运行前端，然后访问 `http://127.0.0.1:5173`。

```powershell
cd frontend
npm run dev
```

预览发布版本时，在前端目录执行 `npm run build` 和 `npm run preview`，后端仍用上面的启动方式。开发和预览使用相同的 API、健康检查及 WebSocket 代理，默认都使用 5173，二者择一运行。

## 先试一次避嫌和接续

1. 打开「演示与调试」，点击「演示：聊生日猫猫杯」，或直接在输入框打字。默认 replay 会显示离线提示，文字是固定台词，声音是合成节奏音。想听真人音色或自由问答，可按下节更换服务。
2. 关闭摄像头时，在私聊主控页点击「演示：举杯凑近看」。角色会看向杯子，完整播完后收回视线。播报中点击「模拟室友探头」，可以看到私密字幕消失、听到声音停止，页面切入公开模式。
3. 点击模拟室友追问的按钮，展开调试区查看组装的公开请求。页面区分离线回放、真实 HTTP 响应和传输未确认。确认周围没有旁人后，手动点「接着聊」。第二个标签页在私聊时旁观，原主控关闭后，本机新页才会出现接管按钮。

### 用自己的摄像头、麦克风和模型

- **摄像头。** 点击「打开摄像头」并授权，左右移动头部可看见眼睛与头部跟随。镜像开关同时影响预览与视线方向，上传的物品图保留原方向。私聊主控把杯子、书或手机放在脸侧约一秒，空闲时会触发自动识物，只发送裁图。手动「给她看一眼」会重新检查这一帧是否只有主脸，再把最长边 384 像素的**完整画面**发给视觉服务。使用云端视觉时，画面会离开本机。
- **说话。** 开启「免手对话」需要本机听写服务可用。说完停顿约 720 ms 会提交一句，角色正在播报时持续开口约 300 ms 可以抢话。开始打字会关闭免手并保留草稿，切换模式、断线或失去主控会撤销待发送的录音。「按住说话」也可以独立使用，私聊优先用本机 Whisper，其次检查浏览器设备端中文识别。公开按住说话使用浏览器自己的识别服务。
- **角色。** 默认 VRM 是 **Seed-san © VirtualCast, Inc.**，也可拖入自己的 `.vrm`。使用有权使用的本地 MMD 时，主文件**必须命名为 `model.pmx`**，放到 `frontend/public/mmd/model.pmx` 并保留贴图的文件名和相对目录。开发页验证 `PMX ` 文件头后显示「本地 MMD」。公开构建只保留该目录的说明文件，默认及自定义 `--outDir` 均排除本地 PMX 和贴图。详见 [MMD 放置说明](frontend/public/mmd/README.md) 和 [素材署名与许可](frontend/public/ASSETS_CREDITS.md)。
- **记忆。** 在主控私聊页打开「记忆管理」可逐条查看和撤回事实，也可说“忘掉我的租房预算”。同一段话里的礼物预算和租房预算各自保存在对应主题下。

## 配置对话、看图与语音

离线回放无需创建配置文件。要接入服务，把 [`.env.example`](.env.example) 复制为仓库根目录的 `.env`，按注释替换同名配置，然后重新启动自己的后端。真实密钥仅保留在本机。

| 想使用的服务 | 如何设置 |
| --- | --- |
| 百炼对话、视觉、CosyVoice | `PROVIDER_MODE=cloud`，分别填写 `CHAT_API_KEY` 和 `VISION_API_KEY`。语音另设 `TTS_PROVIDER=dashscope` 和 `DASHSCOPE_API_KEY`。即使同一把密钥有多项权限，也要分别填入对应字段。业务空间可通过 `TTS_WS_URL` 设置自己的 WebSocket 地址，缺少语音密钥时降级为节奏音。 |
| Ollama 或其他本机兼容服务 | `PROVIDER_MODE=local`，示例地址为 `http://127.0.0.1:11434/v1`。对话与视觉分别需要已安装的模型，可以参考 [Ollama 对话模型标签](https://ollama.com/library/qwen2.5:3b) 和 [视觉模型标签](https://ollama.com/library/qwen2.5vl:3b)。模型名应与服务的 `/v1/models` 返回值一致。 |
| Jingjing 本机语音 / Whisper | 在所选对话模式上设置 `TTS_PROVIDER=jingjing`、`TTS_BASE_URL=http://127.0.0.1:9880/v1`、`TTS_VOICE=auto`，也可指定支持的音色。听写默认复用该地址。独立部署听写时，设置 `STT_BASE_URL` 指向提供 `/audio/transcriptions` 的回环服务，有鉴权再填 `STT_API_KEY`。 |
| 其他语音服务 | `TTS_PROVIDER=openai` 对接标准 `/audio/speech`，`TTS_BASE_URL`、`TTS_MODEL`、`TTS_VOICE` 随服务配置。`synthetic` 随包可用。 |

如果希望 `start.bat` 帮忙预热 Jingjing，请在 **Windows 环境变量**中把 `JINGJING_GATE_PATH` 设为本机 `tts_gate.py` 的完整路径。已经运行的门房可直接复用。在启动器中留空或指定无效路径会跳过预热，文字对话仍可用。

「演示与调试」显示对话、视觉、语音各自的健康状态和本机听写能力。缺密钥、鉴权失败、模型不在列表、接口地址无效和超时等有各自提示。人脸和物体检测模型通过网页同源加载，前端提供 BlazeFace、EfficientDet-Lite0 和相应 WASM，运行时无需访问模型 CDN。

## 核心工程亮点

| 工程问题 | 实现与验证入口 |
| --- | --- |
| 私话播到半句时怎么停 | 私聊音轨独立使用 `GainNode`，避嫌触发 20 ms 增益淡出。新轮不会重新放大旧轮。后端同时取消模型和语音任务，按已播回执只记连续完整短句。普通抢话使用约 95 ms 的收声窗。[播放器](frontend/src/audio/PcmPlayer.ts) · [协议与记账](DESIGN.md#一句回复怎样播出来又怎样停下来) |
| 笑起来时嘴为什么还能对上声音 | Goertzel 在每个 20 ms 音频窗测 29 个频点，估算五个元音，按实际播放位置驱动 VRM 或 PMX。运行时屏蔽情绪变形与嘴唇、眼睑重叠的顶点，让眨眼、口型和八种短句情绪共存。[口型分析](frontend/src/audio/lipSyncEngine.ts) · [顶点保护](frontend/src/vrm/protectFaceVertices.ts) |
| 两个人重叠后谁是原来的主脸 | FaceTracker 比较移动轨迹、位置、大小和框重叠。只有一个框但身份有歧义时，它保留原轨迹并触发隐私保护，避免旁人接替主脸。[跟踪器](frontend/src/vision/faceTracker.ts) · [交叉与遮挡测试](frontend/scripts/test-face-tracker.mjs) |
| 怎么避免上一段录音串进下一场对话 | 浏览器执行本机 VAD、回声筛选、抢话和分句。听写只向经过校验的回环地址转发 WAV，收发两端都检查当前轮的模式代数和凭证。取消或结束时清零应用持有的录音缓冲，不写录音文件。[前端录音生命周期](frontend/src/audio/handsFreeVoice.ts) · [后端听写](backend/app/local_stt.py) |
| 忘掉一个预算后，旧摘要会不会又提起来 | 按来源和主题分槽。撤回事件、事实状态和 FTS 索引在同一事务更新，构造提示词时还过滤旧摘要与历史里的失效说法。其他主题保留。[记忆存储](backend/app/memory.py) · [主题记忆测试](backend/tests/test_topic_memory.py) |

## 验证

从仓库根目录运行。后端使用安装步骤里的同一个 `backend/.venv`，pytest 在导入应用前隔离配置，默认把测试数据库放进临时目录。

```powershell
Push-Location backend
$env:PYTHONDONTWRITEBYTECODE = '1'
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -v
Pop-Location

Push-Location frontend
npm run build
$tests = Get-ChildItem scripts -File | Where-Object { $_.Name -like 'test-*.mjs' -or $_.Name -eq 'verify-presence.mjs' }
node --test $tests.FullName
Pop-Location
```

[基准报告](BENCHMARKS.md) 分别列出全量后端 pytest 和隐私回放专项。专项用两套私密暗号逐一比较 200 组乱序回放的公开请求体，并检查状态隔离。专项用例已包含在全量统计中。从仓库根目录执行 `.\backend\.venv\Scripts\python.exe -B backend\scripts\run_benchmarks.py` 可在临时数据库中重跑并刷新报告。

前端既有虚拟时钟和音频输入测试，也有 Windows 下在独立非交互窗口站运行的 Edge 页面测试。真实摄像头识别率和扬声器外录停声时间需另行测量。
