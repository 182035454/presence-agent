# Presence Agent 架构设计

Presence Agent 在浏览器里呈现一个能看向人、开口回应的 3D 角色。设计的核心约束是，角色说到一半时，旁人可能入镜。浏览器必须能独立停声，服务端必须知道哪些话确实说完了，后续公开对话也不能取用私聊内容。

## 部署与数据流

| 组件 | 负责的工作 |
| --- | --- |
| React、Three.js 与 Web Audio | 页面持有当前模式、轮次和播放队列。舞台、字幕和口型共用播放器的进度。每个标签页各有一条 `/ws` 连接。 |
| MediaPipe 与本机麦克风 | 浏览器同源加载人脸模型和 WASM，物体检测另在 Worker 中运行。麦克风在用户开启后采集，免手模式在浏览器内判断何时开口、何时成句。 |
| Vite 与 FastAPI | Vite 开发和预览都将 `/ws`、`/api`、`/health` 代理到回环端口 8765。FastAPI 以一个 worker 运行，连接注册表、活跃任务和主控连接归同一进程管理。 |
| SQLite 与模型服务 | `private.db` 和 `public.db` 各自保存本域记忆。对话、看图、合成分别选服务，听写有独立的回环地址限制。默认 replay 使用固定台词和本地合成节奏音。 |

### 一句回复怎样播出来，又怎样停下来

1. 浏览器发送 `user.message`。服务端在当前 `mode_epoch` 开启新 `turn_id`，选择本域的提示词和记忆。在 cloud 或 local 模式中，适配器从 OpenAI 兼容的 `/chat/completions` 读取 SSE。开头的逗号前已有足够可读字符时可以先合成短语，后文按句切分。
2. 每个短句通过 `segment.text` 先送到页面并进入语音队列。合成取得第一块 PCM 后才发 `segment.begin`，随后发 `audio.chunk` 和 `segment.end`。文本生产与语音消费分开，TTS 失败时页面仍可收到后续文字。Jingjing 使用回环语音接口的原生分块，保留返回的采样率，同时最多打开一条 Jingjing 语音流。
3. `PcmPlayer` 为每轮分配独立的 `GainNode`。正常抢话时旧轮用约 95 ms 收声。出现旁人时，浏览器立即作废旧音频，把当前私聊增益在 **20 ms** 内降到零，也处理仍在淡出的旧轮。新公开轮使用自己的增益节点。私密字幕、聊天内容和草稿随切换清除，嘴部表演停止，然后通过 `privacy.cut` 通知服务端。20 ms 是音频图上的淡出时长，麦克风、摄像头和扬声器的端到端延迟要另行测量。
4. 服务端向进行中的模型和语音任务同时发出取消，撤销看图任务，递增模式代数并广播状态。浏览器用代数、轮号和观察编号丢弃迟到的消息。一段音频真正播完才回 `playback.ack`。服务端只提交从第一段起、连续且已经完整下发的已播前缀。半句中断、仅显示了文字或后来一段先到的回执，都不能独自推进这个前缀。切公开时，只有当前主控对当前轮报告的最后完整段号可用于补齐回执。
5. 私库只保存一份挂起现场，包括最后完整播完的回复、用户刚说的话和相关观察摘要。公开提问只读公开历史、公开摘要与公开事实。旁人离开后由主控点击「接着聊」，恢复会再次递增代数。开着摄像头时，页面还要求已锁定主脸、连续单人帧且画面新鲜。

## 角色表演与摄像头

半身舞台启用 `idle_loop`、`LookAround`、`Thinking`、`Relax`、`Sleepy` 和 `Blush`。播放器先在统一的人形骨架上把动作收回到自然垂臂附近，再分别转换到 VRM 与 PMX 的绑定坐标。头、颈、肩、前臂各有限幅，背饰、衣袖和发辫没有动作轨道。语音手势、视线与动画叠加后还会再检查一次关节角。随包的 `Goodbye`、`Surprised` 动作未加入播放列表；短句的惊讶表情独立工作。

PMX 在加载时按眼间距和模型自带的张口变形校准五个元音。它保留每个元音的嘴宽和前突，并用张开元音的垂直位移补足开口。害羞的脸颊贴片和低落、生气的眉形有独立权重。肖像物理使用绑定姿态识别从头部自然垂到胸前的发束。发束滑到肩后时，在刚体写回骨骼前逐步拉回；后垂发束保持原有的碰撞和摆动。

**双舞台。** 同一套视线、口型、情绪和待机动作可以驱动 VRM 或 PMX。默认模型是 Seed-san。用户可以拖入 VRM，也可以在开发环境放入 `frontend/public/mmd/model.pmx` 及其贴图。前端检查 `PMX ` 文件头后才提供「本地 MMD」，PMX 通过 Three.js 的 MMDLoader 和可选 Ammo 物理驱动。公开构建使用静态资产白名单，预览不会从开发目录补发 PMX。

**口型与护脸。** `LipSyncEngine` 对 24/32 kHz PCM 做 20 ms 加窗分析，用 Goertzel 计算 100～2900 Hz 的 29 个频点，再按共振峰模板分配五个元音的权重。能量、闭唇线索和静音参与约束，播放时钟决定显示哪一帧。VRM 对应 `aa / ih / ou / ee / oh`，PMX 对应 `あ / い / う / え / お`。表情加载时先找出眼睑和口型变形涉及的顶点，再在运行时表情缓冲中屏蔽重叠位移。微笑或皱眉仍能改变脸的其他部位，嘴和眼由语音、眨眼各自控制，源模型保持原样。

**八种情绪。** 后端按短句推断 `neutral`、`gentle`、`happy`、`sad`、`surprised`、`shy`、`thinking`、`angry`，分别对应中性、温柔、高兴、低落、惊讶、害羞、思考和生气。前端在该段实际开始播放时，把提示交给 `TurnPerformance` 和 `MicroActing`，在待机动作、视线跟随之上叠加姿态和面部表演。换轮、打断和避嫌会使旧表演退场。

**主脸跟踪。** FaceTracker 用检测框重叠、移动轨迹及面积变化匹配人脸。连续三帧稳定单人才锁定主脸。两人交叉后只剩一个有歧义的框时，保留原轨迹，报告主脸不可确认。第二张脸出现、已锁主脸丢失、无人或画面过期均可触发保护。主脸失踪超时后需要重新开始摄像头会话。这是一种几何连续性判断，不能验证人的身份。

视频播放和人脸检测器初始化完成后，才开始计算首帧时限。动画帧之外另有每 500 ms 运行的看门狗，距就绪或上次有效帧超过 1500 ms 仍无新画面时触发保护。摄像头初次下载或编译模型的时间不计入首帧时限。模型尚未就绪时，页面不能用它确认恢复私聊。

**给角色看物品。** 自动识物要求物品位于主脸一侧、与脸框不重叠且持续约 1 秒。Worker 优先从执行检测的同一张位图裁切 JPEG，最长边 384 像素，物品消失约 600 ms 后结束观察。手动「给她看一眼」改为对待发送的那一帧重新做人脸检查，确认后发送缩小的**整帧**。使用云端视觉时，这张图会发往所配服务。另一条演示路线只在 replay、摄像头关闭时可用，「举杯凑近看」传物品名和空图，使用固定台词。手动观察在回复播完后结束。用户仍然可以打断或切公开。

PMX 肖像还会按绑定网格估算前臂需要的衣物间距。它沿自然垂腕的高度采样身体两侧，排除随头发和手臂移动的顶点。宽裙摆会让垂臂稍向外、向前，自身的内外袖仍随同一只手臂运动。待机、重定向与肖像物理共享这项测量。

## 主控、免手对话与本机听写

开发模式首次挂载可能立即被 React 卸载。前端把创建 WebSocket 放到一个可取消的微任务里，只有仍挂载的页面会打开连接并领取首次配对令牌。

首次未配对连接取得主控。服务端在私库保存令牌的 SHA-256 摘要和运行所需的配对状态，在线连接绑定留在进程中。原始令牌只定向发给取得主控的标签页，前端用 `sessionStorage` 保存，重连时用 `control.auth` 在连接内认证。打开第二个标签页不会挤掉在线主控。原主控离线后，本机用户可明确点选接管，服务端轮换令牌。任意连接都能请求紧急避嫌。私聊发言、恢复、观察和私密记忆管理仅向主控开放。公开态允许旁观页发言并打断自己发起的公开回复。

- **按住说话。** 私聊优先使用本机 Whisper，若不可用则检查浏览器是否具备设备端中文识别能力。麦克风采集成功后才打断角色，松手提交最终文本。公开态按住说话使用浏览器提供的识别服务，服务位置取决于浏览器。
- **免手对话。** 私聊和公开都要求本机听写可用。16 kHz 单声道音频按 20 ms 分帧，本地 VAD 结合噪声估计和播放回声参考识别人声。预留约 400 ms 句首，约 720 ms 安静后收句，单次音频最多约 20 秒。角色播报期间，抢话需要累计约 300 ms 的有效人声，短暂停顿不算作人声。确认后本地停声，同一轮只发送一次打断。等待中的音频有限，听写积压时关闭免手并提示用户。
- **本机清零。** 浏览器向同源 `/api/stt/transcribe` 发送内存中的 WAV。后端校验回环来源、当前连接、令牌、模式和代数，剥去 WAV 附加元数据，只把 16 kHz、单声道 PCM16 转发到允许的本机听写地址。转发禁用环境代理和重定向，结果使用 `Cache-Control: no-store`。换模式、断线、失去控制权限或开始打字会关闭免手并作废旧听写。前端显式清零持有的录音帧、队列及待发送的 WAV。后端释放请求缓冲，不把录音写进 SQLite 或临时文件。这些措施覆盖应用持有的数据，无法据此保证操作系统、浏览器或外部听写进程的所有内存副本均已擦除。
- **服务选择。** `PROVIDER_MODE` 决定 Chat/Vision 使用离线回放、云端还是本机模型。`TTS_PROVIDER` 独立选择节奏音、Jingjing、OpenAI 兼容语音或百炼 CosyVoice。`STT_BASE_URL` 可以指向独立回环听写服务，留空且使用 Jingjing 时复用其地址。三路服务探测只检查接口能力，页面单独显示本机听写是否可用。

听写入口对规范化后的 PCM 按 20 ms 窗口扣除直流偏置，再测峰值和均方能量。静音和极低底噪直接返回空文本，轻声片段单独判断。应用持有的请求和转发缓冲在返回时清零。真实视觉适配器在内存中缩小裁剪图，跳过过暗、纯色或缺少可辨轮廓的画面。视觉模型返回“清晰度不足”“难以辨认”等描述时，服务端也会挡住事实写入。

## 记忆、遗忘与上下文预算

私聊和公开各有独立的 SQLite 文件、事实检索、轮次记录与滚动摘要。公开提示词的构造函数只接收公开库。FTS5 对仍有效的事实建索引。`MAX_INPUT_TOKENS` 默认 2400，服务端按字符加权估算请求大小，界面同时显示预算和估算用量。模型服务商返回的 token 用量需要单独采集。

| 层 | 内容与分配方式 |
| --- | --- |
| L0 | 共享人设及本域指引，先预留空间。 |
| L1 | 按当前问题在本域检索的相关事实。私聊与公开分开检索。 |
| L2 | 本域较早对话的滚动摘要。兼容 Chat API 的摘要请求最多生成 420 个 token，日常回复为 180 个。异步任务保存摘要并按实际覆盖的行号裁剪，事务失败保留原轮次。 |
| L3 | 私聊恢复时才加入的挂起现场。公开请求这一层为空。 |
| L4 | 保留本轮输入所需的空间，再用剩余预算从近到远选取旧对话。超长当前输入尽量保留首尾，并在预算快照标记截断。 |

L0 和本轮输入先占预算，剩余额度才分给事实、摘要、恢复说明和旧轮次。已忘内容在组装提示词时也会被过滤，不能仅靠清理检索索引来阻止旧摘要再次带出它。

**按主题分槽。** 礼物预算与租房预算各自有可独立更新的 `slot_key`。一次输入派生的事实操作连同用户轮次在同一事务提交。新增、更正、撤回按顺序写入 `slot_events`，被替换或撤回的事实从活跃集合、FTS 索引中移除。重建旧数据时按事件顺序处理，避免重新激活已撤回内容。用户可按自然语言遗忘，也可在「记忆管理」中按服务端给出的键删除一项。遗忘影响后续回忆与提示词，数据库仍保留必要的事件和历史记录。

“我喜欢香菜”改成“我讨厌香菜”会撤回同一个人对香菜的旧偏好，室友的偏好保持原样。“不再讨厌香菜”只撤回讨厌记录。礼物计划与礼物预算也可以分别遗忘，“忘掉生日礼物”保留预算，“忘掉生日礼物预算”保留计划。

提取和过滤预算时使用已记录的称呼。滚动摘要即使把人名和“租房预算”连写，重启后仍按已撤销的租房槽过滤。已单独记录的复合主题和自定义预算保留各自的槽位。喜恶变化按人物和物品分别记账；“最近突然讨厌”和“现在不再讨厌”可以连续处理。

## 浏览器与后端的协议

### WebSocket 上行

`/ws` 传 JSON 对象，以 `type` 区分消息。`mode_epoch` 表示产生消息时的模式代数，`turn_id` 表示回复轮次，`segment_id` 是轮内从 1 开始的短句编号。握手检查浏览器 Origin，令牌不放在 URL 中。

| type | 上行字段 | 作用 |
| --- | --- | --- |
| `control.auth` | `control_token` | 用本标签页保存的令牌重新认证。 |
| `control.reclaim` | 无附加字段 | 本机在旧主控离线后请求接管。 |
| `user.message` | `mode_epoch, text` | 向当前域提交非空文本。 |
| `turn.interrupt` | `mode_epoch, turn_id` | 作废指定活跃轮次及其上游任务。 |
| `playback.ack` | `mode_epoch, turn_id, segment_id, status` | `status` 取 `spoken` 或 `aborted_partial`。 |
| `privacy.cut` | `mode_epoch, turn_id, safety_rev, last_full_segment_id, local_cut_ms` | 用切换前的代数上报。`safety_rev` 是前端本地代号，服务端用代数、主控身份和轮号核定可采信的已播段号。 |
| `resume.private` | `mode_epoch` | 在线主控请求从公开恢复私聊。 |
| `obs.begin` | `mode_epoch, obs_id, label, manual` | 建立私聊观察，`manual` 缺省为 false。等待接受时，自动观察限时 15 秒，手动观察限时 45 秒。接受后两者均可继续生成和播报，直至 `obs.end`、切换隐私模式、断线或开始新轮次。 |
| `obs.frame` | `mode_epoch, obs_id, crop_b64` | JPEG 的 Base64 数据，replay 举杯允许空串。前端还附 `label`，服务端使用开始观察时保存的标签。 |
| `obs.accept` | `mode_epoch, obs_id` | 只确认服务端已经保留的候选，过期、换轮或换域就丢弃。只有确定的观察描述才进入私密长期记忆。 |
| `obs.end` | `mode_epoch, obs_id` | 结束观察，取消仍关联的看图或播报。 |
| `memory.list` | `mode_epoch` | 私聊主控获取有效的记忆项。 |
| `memory.delete` | `mode_epoch, slot_key` | 撤回一项，`slot_key` 原样取自 `memory.items`。 |

### WebSocket 下行

下表中的“轮次字段”指 `mode, mode_epoch, turn_id`。看物回复还带 `obs_id`。服务端发送完数据与浏览器播完声音是两个时间点。

| type | 下行字段及含义 |
| --- | --- |
| `mode.state` | `mode, mode_epoch, turn_id, provider_mode, endpoints, controller_paired, controller_online, has_suspended, suspended_preview, last_cut_ms, private_memory_count, public_memory_count, last_public_request_payload, context_budget, recent_events`。按收件连接附 `is_controller`。仅在定向签发时附 `control_token`，公开回环连接可获定向的 `public_stt_token`。 |
| `control.granted` | `mode_epoch, control_token`。本机接管成功，随后广播状态。 |
| `control.denied` | `action, mode_epoch`，视情况附 `reason`（`controller_online`、`invalid_token`、`loopback_required`）和 `controller_online`。 |
| `turn.stage` | 轮次字段、`stage`。第一句进入语音队列时发送 `synthesizing`。 |
| `segment.text` | 轮次字段、`segment_id, text, emotion`。文字可以先于语音显示。 |
| `segment.begin` | 轮次字段、`segment_id, text, emotion, sample_rate`。标识实际有 PCM 的语音段。 |
| `audio.chunk` | 轮次字段、`segment_id, sample_offset, sample_rate, pcm_b64`。偏移单位是采样点，音频为 Base64 编码的单声道 PCM16。 |
| `segment.end` | 轮次字段、`segment_id, total_samples`。表示服务端已下发该段。 |
| `turn.done` | 轮次字段、`segment_count`。表示本轮发送结束，浏览器仍可能有音频在播。 |
| `turn.error` | 轮次字段、`source, error_code, error, message`。`source` 区分 `chat` 和 `tts`，`error` 是异常类型，用户提示取 `message`。 |
| `turn.interrupted` | `mode_epoch, turn_id`，指向刚被作废的旧轮。 |
| `obs.candidate` | `mode_epoch, obs_id, summary, suggested_reply`。客户端核对观察是否仍在进行。接受后由服务端用候选摘要生成回复。 |
| `obs.error` | `mode_epoch, obs_id`。候选生成失败。 |
| `memory.items` | `mode, mode_epoch, items`。每项有 `slot_key, content`。仅向发起请求的私聊主控返回。 |

`mode.state.suspended_preview` 始终为 `null`。公开态的 `has_suspended` 为 false，`private_memory_count` 为 `null`。快照中的复合字段如下。

| 字段 | 内容 |
| --- | --- |
| `endpoints` | `provider_mode, tts_provider, chat_host, vision_host, tts_host`。 |
| `last_public_request_payload` | 初步组装时有 `messages, stage, sent`。适配器还可记录 `provider_mode, url, model, temperature, max_tokens, stream` 及可选的 `http_status, error`。组装、离线回放或传输未确认时 `sent=false`。收到成功响应、收到 HTTP 错误响应或响应流中途出错时 `sent=true`，具体结果看 `stage` 和 `http_status`。 |
| `context_budget` | 未产生本域预算时为 `null`。已产生时有 `domain, estimation_method, limit_units, estimated_units`，兼容字段 `limit_tokens, total_tokens`，分层字段 `l0_persona_tokens, l1_facts_tokens, l1_facts_count, l2_summary_tokens, l3_resume_tokens, l4_history_tokens, l4_history_messages` 及 `current_turn_truncated`。 |
| `recent_events` | 最多 12 条本域事件，含时间、种类、模式和代数，各事件另外只保留允许的诊断字段。 |

### HTTP

| 方法与路径 | 请求、返回及访问范围 |
| --- | --- |
| `GET /health` | 返回 `ok, mode, mode_epoch` 和上述 `endpoints` 的**平铺字段**。启动器据此识别后端及前端代理。 |
| `GET /api/health/providers` | 仅回环访问。返回 `overall_ready, live_ready, is_replay, capabilities.local_stt` 和 `providers.chat/vision/tts`。每路有 `channel, host, model, status, latency_ms`，出错可带 `error_code`。语音另可带 `voice, backend_ready, warming`。回放就绪、门房可达、语音引擎已热是不同状态。 |
| `GET /api/inspect` | 仅允许回环客户端。非回环请求返回 403，错误为 `Localhost access required`。成功时返回状态快照、端点信息、`controller_online` 和最多 5 条有效的 `public_memories`。每项有 `id, fact_key, content, source_type, event_id, created_at, slot_key, status`。不返回私密原文和连接令牌。 |
| `POST /api/stt/transcribe` | 查询 `mode_epoch` 与可选 `mode`。私聊模式可省略，两者均省略时兼容当前私聊代数。公开必须明确提供 `mode=public` 和代数。请求头 `X-Control-Token` 在私聊用主控令牌，在公开用该连接的短期听写令牌。请求体为 `Content-Type: audio/wav` 的原始音频，上限 10 MiB。成功返回 `{text, mode_epoch}`。鉴权或范围变化、音频格式、大小、回环服务故障和超时有分别的错误状态。 |
| `POST /api/control/reset` | 限回环及允许的 Origin。须显式配置 `PRESENCE_ADMIN_RESET_TOKEN`，通过 `X-Presence-Admin-Token` 发送，JSON 体必须有 `confirm: true`，可选 `issue_token: true`。返回 `ok, controller_paired`，仅请求签发时附 `control_token`。此接口供管理员重置配对。日常换标签页用 `control.reclaim`。 |

FastAPI 还提供默认的 `/docs`、`/redoc` 和 `/openapi.json`。网页只代理表中业务接口和 `/ws`。验证入口见 [README](README.md#验证)，历史基准、软件计时和外部实测的范围见 [BENCHMARKS.md](BENCHMARKS.md)。
