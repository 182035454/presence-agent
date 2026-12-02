# Presence Agent — 架构与 4 周开发计划（定案精简版）

## 1. 一句话定位
面向真实摄像头与扬声器的 **3D 物理在场数字生命**（Web `Three.js + @pixiv/three-vrm` + `Python FastAPI`）：
- **前台活人感**：3D 角色眼神与头颈实时跟随你在空间里的位置，举起杯子/书本时前倾凑近看，旁人探头时眼神立刻瞥过去。
- **后台硬核 Agent 工程**：旁人闯入瞬间本地几十毫秒平滑停掉在播私话、按实际播完短句截断历史、私密与公开记忆分库硬隔离、过期看图观察自动作废、本人确认后无缝接回私聊。

## 2. 核心 2 分钟 Demo 故事
1. **私聊 + 举杯看细节**：私下聊“给室友挑生日猫猫杯”，把杯子举到镜头左侧停约 1 秒 → 角色眼先动、头跟上、胸椎微前倾，按需裁图调用视觉模型，结合历史偏好说出杯身上的真实细节。
2. **室友探头瞬间避嫌**：室友从右侧探头 → 浏览器本地立刻在 20ms 内把在播私话平滑淡出静音、闭嘴、藏起私密字幕并瞥向室友；同时发 `privacy.cut` 通知后端封存私聊现场、升高 `mode_epoch` 并切换彻底隔离的公开会话。
3. **公开防套话**：室友问“你们刚才在聊什么”，后端仅读 `public.db` 与公开临时上下文，自然搭话且守住惊喜；可展开顶部状态条核对发给模型的真实公开请求体。
4. **本人确认恢复**：室友离开，角色视线自动转回你，但必须由你手动点“接着聊”才恢复私聊出声，从“最后一句完整播完的话 + 当前杯子现场”自然接续。
5. **10 秒放书支线**：举书刚凑近又放下继续打字 → 迟到的视觉模型回包因观察过期直接作废，收回目光不打扰，且不写入长期记忆。

## 3. 工程原则（少做过度防御，靠结构保证干净）
- **物理分库代替复杂权限判断**：`data/private.db` 与 `data/public.db` 拆成两个独立 SQLite 文件；公开态代码拿不到私库句柄。
- **单条 WebSocket + 简单版本号**：用 `mode_epoch`（服务端递增）和 `turn_id` / `segment_id` 过滤旧轮次的迟到音频与看图结果；浏览器维护本地 `safety_rev`，第二张脸出现时不等服务端直接本地断声。
- **按真实播完前缀记账**：每个短句单独编号合成，前端 Web Audio 上报 `played_ack`，只有完整播完的整句才记为 `spoken` 并进入历史与记忆；播一半的标 `aborted_partial`，绝不污染上下文。
- **单层挂起现场**：旁人闯入时仅封存当前 1 份私聊现场，重复入镜不叠多层栈。
- **砍掉过度防御**：不做多标签页抢锁、不做本地 PIN 码、不做复杂多版本撤销链。

## 4. 前后端职责切分
| 端 | 职责 |
|---|---|
| **浏览器（React + TS + Three-VRM + MediaPipe）** | 摄像头人脸/手/物体检测、三点镜像校准、四层动作混合（L0 呼吸基调 / L1 眼头空间追踪 / L2 胸椎微反应 / L3 音频包络口型）、24kHz PCM 流式播放与 20ms 淡出静音、`played_ack` 上报、私密 UI 即时隐藏。 |
| **后端（Python FastAPI 单 worker）** | 模式状态机（`private` / `public`）、双 SQLite 记忆读写（FTS5 + 实体别名）、三层长上下文（L0 共享无敏人设 + L1 分域滚动摘要 + L2 活跃轮次 + 单层挂起现场）、过期视觉观察过滤、三适配器统一调用（`Chat` / `Vision` / `Voice`）。 |

## 5. 模型双轨适配（切换 `.env` 的 `PROVIDER_MODE`，不改状态机）
- `replay`（默认免密钥）：离线固定回复 + 测试 PCM 音频流，方便零成本开发和跑 200 次乱序回归。
- `cloud`（正式实拍推荐）：阿里云百炼（OpenAI 兼容接口）`qwen-flash` + `qwen3-vl-flash` + `cosyvoice-v3-flash`（+ `qwen3-asr-flash` 按住说话）。
- `local`（本地开源 Qwen）：任何本地 OpenAI 兼容端点（`llama.cpp` / `Ollama` / `vLLM` 跑 `Qwen2.5-1.5B-Instruct` / `Qwen3-VL-2B`）+ 本地中文语音。

## 6. 核心 WebSocket 协议（`/ws`）
- **上行（前端 → 后端）**：
  - `user.message`：`{ text, mode_epoch }`
  - `privacy.cut`：`{ mode_epoch, safety_rev, last_full_segment_id, local_cut_ms }`
  - `playback.ack`：`{ mode_epoch, turn_id, segment_id, status: "spoken" | "aborted_partial" }`
  - `obs.begin` / `obs.frame` / `obs.end` / `obs.accept`：带 `obs_id`、`label`、`crop_b64`
  - `resume.private`：`{ mode_epoch }`（必须用户手动点击触发）
- **下行（后端 → 前端）**：
  - `mode.state`：`{ mode, mode_epoch, has_suspended, last_public_request_preview }`
  - `segment.begin` / `audio.chunk` / `segment.end`：带 `mode_epoch, turn_id, segment_id, text, pcm_b64, total_samples`
  - `obs.candidate`：`{ obs_id, mode_epoch, summary, suggested_reply }`（前端确认物体仍在且未切模式才发 `obs.accept`）

## 7. 四周里程碑（28 天 × 8 小时）
- **D1–D7（先证明能停）**：跑通 3D VRM 角色、摄像头 1 人眼头跟随 + 2 人入镜触发、带句号 24kHz PCM 播放器与本地 20ms 淡出静音、FastAPI WebSocket 切换骨架。
- **D8–D14（后端可面试）**：双 SQLite 分域记忆（FTS5 + 别名）、播完截断、三层长上下文与分域滚动摘要、单层挂起恢复、接入本地开源 Qwen / 云端百炼、状态条展示真实公开请求体。
- **D15–D21（完整作品成型）**：左中右三点校准、四层动作权重混合、举杯/举书检测与裁图按需看图、放书观察过期作废、按住说话接入，真机连续跑通三遍 2 分钟故事。
- **D22–D28（交实测证据）**：200 组乱序与防泄密回放测试、30 次真实外录停声延迟（检测报警→软件归零 P95 ≤ 50ms；入镜→外录末音 P95 ≤ 250ms）、每秒看图 vs 按需看图调用对比、录制 2 分钟一镜到底原片并干净环境复验。
