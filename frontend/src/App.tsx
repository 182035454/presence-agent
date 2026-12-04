import React, { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { summarizeCutLatencies } from "./audio/cutMetrics";
import { FirstSpeechWait, type SpeechWaitPhase } from "./audio/firstSpeechWait";
import { PcmPlayer } from "./audio/PcmPlayer";
import { TurnPerformance, normalizePhraseEmotion, type PhraseEmotion } from "./audio/turnPerformance";
import { useHoldSpeech } from "./audio/useHoldSpeech";
import { HandsFreeVoice, type VoiceState } from "./audio/handsFreeVoice";
import { canRecordWav } from "./audio/WavRecorder";
import { ChatBubble, GazeTarget, Mode, ModeStateSnapshot } from "./types";
import {
  applyGazeCalibration,
  clearCalibration,
  isValidCalibration,
  loadCalibration,
  loadMirrored,
  mirrorCalibration,
  saveCalibration,
  saveMirrored,
  type GazeCalibration,
} from "./vision/gazeCalibration";
import { probeLocalPmx } from "./vision/pmxProbe";
import { useFacePresence, type FaceFrame } from "./vision/useFacePresence";
import {
  readTabControlToken,
  saveTabControlToken,
  shouldDemoteController,
} from "./control/tabControlToken";
import { VrmStage } from "./vrm/VrmStage";
import type { AvatarSource } from "./vrm/avatarRig";

const defaultVrm: AvatarSource = { format: "vrm", url: "/avatar.vrm", name: "默认 VRM" };
const localMmd: AvatarSource = { format: "pmx", url: "/mmd/model.pmx", name: "本地 MMD" };

type ProviderHealth = {
  live_ready: boolean;
  is_replay: boolean;
  capabilities?: { local_stt?: boolean };
  providers: Record<"chat" | "vision" | "tts", { status: string; error_code?: string; backend_ready?: boolean; warming?: boolean }>;
};

type MemoryItem = { slot_key: string; content: string };

const providerErrors: Record<string, string> = {
  missing_key: "未填写服务密钥",
  auth_rejected: "认证失败，请检查密钥和访问权限",
  model_not_listed: "模型未出现在服务的模型列表中（部分平台如智谱仍可能直接可用）",
  tls_required: "带密钥的远程连接需要 HTTPS 或 WSS",
  missing_key_synthetic_fallback: "未填写百炼语音密钥，已改用离线节奏音",
  invalid_endpoint: "服务地址格式有误",
  timeout: "服务响应超时",
  connection_failed: "连接失败，请检查服务是否启动及地址是否正确",
  health_rejected: "服务拒绝了健康检查",
  invalid_health: "健康检查没有返回有效的就绪状态",
  invalid_mode: "运行模式配置有误",
  invalid_tts_provider: "语音服务类型配置有误",
  invalid_model_or_voice: "模型名或音色配置有误",
  non_loopback: "当前模式只允许连接本机服务",
  redirect_refused: "服务返回了重定向，请检查接口地址",
  endpoint_rejected: "服务拒绝了接口探测，请检查接口路径",
  handshake_rejected: "语音服务拒绝了 WebSocket 握手",
  invalid_handshake: "语音服务的 WebSocket 握手响应无效",
  invalid_catalog: "无法解析服务返回的模型列表",
  catalog_too_large: "服务返回的模型列表过大",
};

function providerLabel(row: ProviderHealth["providers"]["tts"]) {
  if (row.error_code && Object.hasOwn(providerErrors, row.error_code)) return providerErrors[row.error_code];
  if (row.warming) return "语音引擎预热中";
  if (row.backend_ready === false) return "门房已连接，语音引擎待启动";
  const labels: Record<string, string> = {
    ready: "可连接", offline_replay: "离线固定台词", offline_synthetic: "离线合成节奏音",
    degraded: "服务异常", unreachable: "无法连接", misconfigured: "配置有误", blocked_non_loopback: "已阻止非本机连接",
  };
  return labels[row.status] ?? "状态未知";
}

export default function App() {
  const wsRef = useRef<WebSocket | null>(null);
  const playerRef = useRef<PcmPlayer | null>(null);
  const modeRef = useRef<Mode>("private");
  const epochRef = useRef<number>(1);
  const isControllerRef = useRef<boolean>(false);
  const controlToken = useRef("");
  const publicSttToken = useRef("");
  const localSttReady = useRef(false);
  const lastKnownTurnIdRef = useRef<number>(0);
  const minAcceptedTurnIdRef = useRef<number>(0);
  const interactionTick = useRef(0);
  const holdingSpeech = useRef(false);
  const pendingSegmentsRef = useRef<Map<string, { text: string; mode: Mode; emotion: PhraseEmotion }>>(new Map());

  const gazeRef = useRef<GazeTarget>({
    x: 0,
    y: 0,
    leanIn: 0,
    glanceMode: "user",
  });

  const [connected, setConnected] = useState(false);
  const [connectionAttempt, setConnectionAttempt] = useState(0);
  const reconnectDelay = useRef(1000);
  const subtitleTimer = useRef<number | undefined>(undefined);
  const [health, setHealth] = useState<ProviderHealth | null>(null);
  const [voiceState, setVoiceState] = useState<VoiceState>("off");
  const [healthError, setHealthError] = useState(false);
  const healthRequest = useRef<AbortController | null>(null);
  const [snapshot, setSnapshot] = useState<ModeStateSnapshot>({
    mode: "private",
    mode_epoch: 1,
    turn_id: 0,
    has_suspended: false,
    suspended_preview: null,
    last_cut_ms: null,
    private_memory_count: 0,
    public_memory_count: 0,
    last_public_request_payload: null,
    context_budget: null,
    recent_events: [],
  });

  const [messages, setMessages] = useState<ChatBubble[]>([]);
  const [liveSubtitle, setLiveSubtitle] = useState<string>("");
  const [subtitleScope, setSubtitleScope] = useState(0);
  const chatLogRef = useRef<HTMLDivElement>(null);
  const [waitPhase, setWaitPhase] = useState<SpeechWaitPhase>("idle");
  const [firstSpeech] = useState(() => new FirstSpeechWait(setWaitPhase));
  const waitingForSpeech = waitPhase !== "idle";
  const [turnError, setTurnError] = useState<string>("");
  const [audioBlocked, setAudioBlocked] = useState<boolean>(false);
  const [speaking, setSpeaking] = useState(false);
  const [input, setInput] = useState<string>("");
  const [inspectOpen, setInspectOpen] = useState<boolean>(false);
  const [memoryOpen, setMemoryOpen] = useState(false);
  const [vnTheme, setVnTheme] = useState<"dark" | "light">("dark");
  const [sceneBg, setSceneBg] = useState<"room" | "office" | "studio">("room");
  const [logOpen, setLogOpen] = useState(false);
  const [uiHidden, setUiHidden] = useState(false);
  const memoryEpoch = useRef<number | null>(null);
  const [memoryItems, setMemoryItems] = useState<MemoryItem[] | null>(null);
  const refreshHealth = useCallback(async () => {
    healthRequest.current?.abort();
    const request = new AbortController();
    healthRequest.current = request;
    setHealthError(false);
    try {
      const response = await fetch("/api/health/providers", { signal: request.signal, cache: "no-store" });
      if (!response.ok) throw new Error();
      const result: ProviderHealth = await response.json();
      if (!result.providers?.chat || !result.providers.vision || !result.providers.tts) throw new Error();
      if (!request.signal.aborted) setHealth(result);
    } catch {
      if (!request.signal.aborted) { setHealth(null); setHealthError(true); }
    }
  }, []);
  useEffect(() => {
    if (connected) void refreshHealth();
    else { setHealth(null); setHealthError(false); }
    return () => healthRequest.current?.abort();
  }, [connected, refreshHealth]);
  const [hasLocalMmd, setHasLocalMmd] = useState<boolean>(false);
  const [source, setSource] = useState<AvatarSource | null>(null);
  const [turnActive, setTurnActive] = useState<boolean>(false);
  const activeServerTurnRef = useRef<{ epoch: number; turnId: number } | null>(null);
  const [mirrored, setMirrored] = useState<boolean>(() => loadMirrored(true));
  const [calibration, setCalibration] = useState<GazeCalibration | null>(() => loadCalibration());
  const calibrationRef = useRef<GazeCalibration | null>(calibration);
  calibrationRef.current = calibration;

  const [calStep, setCalStep] = useState<null | 0 | 1 | 2>(null);
  const [calDraft, setCalDraft] = useState<{ leftX?: number; centerX?: number; centerY?: number }>({});
  const [calError, setCalError] = useState<string>("");
  const [cutSamples, setCutSamples] = useState<number[]>([]);
  const observation = useRef<{ id: string; epoch: number; manual: boolean; turnId?: number } | null>(null);
  const photoTimer = useRef<number | undefined>(undefined);
  const [looking, setLooking] = useState(false);

  // Auto-detect optional local MMD model by verifying real "PMX " binary magic (rejects SPA 200 text/html).
  // Wait for this quick probe before creating the first WebGLRenderer so we avoid loading VRM then immediately tearing it down.
  useEffect(() => {
    let active = true;
    void probeLocalPmx(localMmd.url).then((valid) => {
      if (!active) return;
      if (valid) setHasLocalMmd(true);
      setSource((prev) => prev ?? (valid ? localMmd : defaultVrm));
    });
    return () => {
      active = false;
    };
  }, []);

  const send = useCallback((message: Record<string, unknown>) => {
    if (wsRef.current?.readyState !== WebSocket.OPEN) return false;
    wsRef.current.send(JSON.stringify(message));
    return true;
  }, []);

  const closeMemory = useCallback(() => {
    memoryEpoch.current = null;
    setMemoryItems(null);
    setMemoryOpen(false);
  }, []);
  const toggleMemory = () => {
    if (memoryEpoch.current !== null) { closeMemory(); return; }
    if (modeRef.current !== "private" || !isControllerRef.current) return;
    if (send({ type: "memory.list", mode_epoch: epochRef.current })) {
      memoryEpoch.current = epochRef.current;
      setMemoryOpen(true);
      setInspectOpen(false);
    }
  };

  const clearPlaybackUi = useCallback((replacingRequest = false) => {
    if (replacingRequest) firstSpeech.finish();
    else firstSpeech.clear();
    pendingSegmentsRef.current.clear();
    activeServerTurnRef.current = null;
    setTurnActive(false);
    window.clearTimeout(subtitleTimer.current);
    setLiveSubtitle("");
    setSpeaking(false);
  }, [firstSpeech]);
  const [performanceTrack] = useState(() => new TurnPerformance(() => playerRef.current, event => {
    minAcceptedTurnIdRef.current = Math.max(minAcceptedTurnIdRef.current, event.turn_id);
    clearPlaybackUi();
    send({ ...event });
  }));
  const stopWaitingTurn = useCallback((epoch: number, turn: number, requestId?: string) => {
    if (!firstSpeech.takeCancelledTurn(epoch, turn, requestId)) return false;
    minAcceptedTurnIdRef.current = Math.max(minAcceptedTurnIdRef.current, turn);
    playerRef.current?.stopTurn(turn);
    send({ type: "turn.interrupt", mode_epoch: epoch, turn_id: turn });
    return true;
  }, [firstSpeech, send]);
  const interrupt = useCallback(() => {
    if (modeRef.current === "private" && !isControllerRef.current) return;
    const epoch = epochRef.current;
    const bound = firstSpeech.boundTurn(epoch);
    if (firstSpeech.interrupt(epoch)) {
      performanceTrack.cancel();
      if (bound) stopWaitingTurn(epoch, bound.turn, bound.requestId);
      activeServerTurnRef.current = null;
      setTurnActive(false);
      window.clearTimeout(subtitleTimer.current);
      setLiveSubtitle("");
    } else if (performanceTrack.manualInterrupt(epoch)) {
      return;
    } else if (activeServerTurnRef.current && activeServerTurnRef.current.epoch === epoch) {
      // Inter-sentence synthesis gap: segment 1 ended before segment 2 PCM arrived and before turn.done.
      const tid = activeServerTurnRef.current.turnId;
      minAcceptedTurnIdRef.current = Math.max(minAcceptedTurnIdRef.current, tid);
      playerRef.current?.stopTurn(tid);
      performanceTrack.cancel();
      clearPlaybackUi();
      send({ type: "turn.interrupt", mode_epoch: epoch, turn_id: tid });
    }
  }, [firstSpeech, stopWaitingTurn, performanceTrack, clearPlaybackUi, send]);

  const purgePrivateUi = useCallback(() => {
    setSubtitleScope(n => n + 1);
    clearPlaybackUi();
    closeMemory();
    setLooking(false);
    setMessages((prev) => prev.filter((m) => m.mode === "public"));
    setInput("");
    setTurnError("");
  }, [clearPlaybackUi, closeMemory]);

  const finishObservation = useCallback(() => {
    const obs = observation.current;
    if (!obs) return;
    window.clearTimeout(photoTimer.current);
    observation.current = null;
    setLooking(false);
    if (gazeRef.current.glanceMode === "object") {
      gazeRef.current = { x: 0, y: 0, leanIn: 0, glanceMode: "user" };
    }
    send({ type: "obs.end", obs_id: obs.id, mode_epoch: obs.epoch });
  }, [send]);

  const sendText = useCallback((value: string, epoch: number) => {
    const text = value.trim();
    if (!text || epoch !== epochRef.current || wsRef.current?.readyState !== WebSocket.OPEN) return false;
    if (modeRef.current === "private" && !isControllerRef.current) {
      setTurnError("当前标签页为旁观连接，仅主控标签页可发送私聊或恢复私聊。");
      return false;
    }
    interactionTick.current++;
    setTurnError("");
    // Invalidate all previous turns up through the highest observed turn_id so late chunks/errors cannot revive old speech
    const invalidatedFloor = Math.max(
      minAcceptedTurnIdRef.current,
      lastKnownTurnIdRef.current,
      playerRef.current?.currentTurnId ?? 0
    );
    interrupt();
    minAcceptedTurnIdRef.current = invalidatedFloor;
    performanceTrack.cancel();
    playerRef.current?.stopActive(invalidatedFloor);
    clearPlaybackUi(true);
    playerRef.current?.unlock(true);
    const client_req_id = crypto.randomUUID();
    if (!send({ type: "user.message", text, mode_epoch: epoch, client_req_id })) return false;
    finishObservation();
    firstSpeech.start(epoch, invalidatedFloor, client_req_id);
    performanceTrack.waitForSpeech();
    const mode = modeRef.current;
    setMessages((prev) => [...prev.slice(-199), { id: crypto.randomUUID(), role: "user", text, mode }]);
    return true;
  }, [send, clearPlaybackUi, interrupt, performanceTrack, firstSpeech, finishObservation]);

  const speech = useHoldSpeech(sendText, {
    localSttReady: health?.capabilities?.local_stt === true,
    getControlToken: () => isControllerRef.current && modeRef.current === "private" ? controlToken.current : "",
  });
  const [handsFree] = useState(() => new HandsFreeVoice({
    scope: () => {
      if (wsRef.current?.readyState !== WebSocket.OPEN) return null;
      const mode = modeRef.current, controller = isControllerRef.current;
      const token = mode === "public" ? publicSttToken.current : controller ? controlToken.current : "";
      return token ? { mode, controller, epoch: epochRef.current, token, localAsr: localSttReady.current } : null;
    },
    playing: () => playerRef.current?.isPlaying === true,
    playbackEcho: frame => playerRef.current?.isPlaybackEcho(frame) === true,
    performance: performanceTrack, state: setVoiceState, error: setTurnError, send: sendText,
    onset: () => {
      interactionTick.current++;
      if (performanceTrack.waiting || activeServerTurnRef.current || observation.current) {
        interrupt();
        if (observation.current) finishObservation();
      }
    },
  }));
  useLayoutEffect(() => {
    localSttReady.current = connected && health?.capabilities?.local_stt === true;
    if (!localSttReady.current) handsFree.stop();
  }, [connected, health, handsFree]);

  const endObject = useCallback(() => {
    const obs = observation.current;
    if (!obs) return;
    if (obs.turnId !== undefined && obs.epoch === epochRef.current && obs.turnId === lastKnownTurnIdRef.current
        && obs.turnId > minAcceptedTurnIdRef.current) {
      performanceTrack.stopTurn({ mode_epoch: obs.epoch, turn_id: obs.turnId });
      minAcceptedTurnIdRef.current = obs.turnId;
      clearPlaybackUi();
    }
    finishObservation();
  }, [performanceTrack, clearPlaybackUi, finishObservation]);

  const manualInterrupt = useCallback(() => {
    handsFree.discardUtterance();
    interrupt();
    endObject();
  }, [handsFree, interrupt, endObject]);
  useEffect(() => {
    const keydown = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !event.repeat && !event.isComposing) manualInterrupt();
    };
    const stop = () => handsFree.stop();
    window.addEventListener("keydown", keydown);
    window.addEventListener("pagehide", stop);
    return () => {
      window.removeEventListener("keydown", keydown);
      window.removeEventListener("pagehide", stop);
      stop();
    };
  }, [manualInterrupt, handsFree]);
  const startSpeech = () => {
    const epoch = epochRef.current, mode = modeRef.current;
    if (handsFree.enabled || !connected || (mode === "private" && !isControllerRef.current)) return;
    speech.start(epoch, mode === "private", () => {
      if (epoch !== epochRef.current || mode !== modeRef.current || (mode === "private" && !isControllerRef.current)) return;
      manualInterrupt();
      performanceTrack.listen();
    });
  };
  useLayoutEffect(() => {
    holdingSpeech.current = speech.holding || speech.transcribing;
    if (speech.holding) interactionTick.current++;
  }, [speech.holding, speech.transcribing]);
  const cancelSpeech = speech.cancel;

  const beginObject = useCallback((label: string, jpeg: string, manual = false) => {
    if (modeRef.current !== "private" || !isControllerRef.current) return;
    if (!manual && (observation.current?.manual || holdingSpeech.current || handsFree.busy || performanceTrack.waiting
        || pendingSegmentsRef.current.size || playerRef.current?.isPlaying)) return;
    endObject();
    const id = crypto.randomUUID();
    const epoch = epochRef.current;
    const tag = { obs_id: id, mode_epoch: epoch, label };
    if (!send({ type: "obs.begin", ...tag, manual })) return;
    setLooking(true);
    if (manual) {
      handsFree.discardUtterance();
      cancelSpeech();
      const previous = Math.max(lastKnownTurnIdRef.current, playerRef.current?.currentTurnId ?? 0);
      minAcceptedTurnIdRef.current = Math.max(minAcceptedTurnIdRef.current, previous);
      playerRef.current?.stopActive(previous);
      clearPlaybackUi();
      performanceTrack.cancel();
      setTurnError("");
      photoTimer.current = window.setTimeout(() => {
        if (observation.current?.id !== id || epoch !== epochRef.current) return;
        endObject();
        setTurnError("这次看图等得太久了，可以再给我看一眼。");
      }, 45_000);
    }
    observation.current = { id, epoch, manual };
    send({ type: "obs.frame", ...tag, crop_b64: jpeg });
    return id;
  }, [send, endObject, clearPlaybackUi, performanceTrack, cancelSpeech, handsFree]);

  const triggerPrivacyCut = useCallback((bystanderX: number) => {
    if (modeRef.current !== "private") return;
    const epoch = epochRef.current;
    modeRef.current = "public";
    epochRef.current = epoch + 1;
    handsFree.stop();
    publicSttToken.current = "";
    cancelSpeech();
    performanceTrack.cancel(epoch);
    const cut = playerRef.current?.instantPrivacyCutoff() ?? {
      safetyRev: 1,
      turnId: 0,
      lastFullSegmentId: 0,
      localCutMs: 0,
    };
    purgePrivateUi();
    setSnapshot((prev) => ({
      ...prev,
      mode: "public",
      mode_epoch: epoch + 1,
      suspended_preview: null,
      private_memory_count: null,
      last_public_request_payload: null,
    }));
    setCutSamples((prev) => [...prev.slice(-99), cut.localCutMs]);

    send({
      type: "privacy.cut",
      mode_epoch: epoch,
      turn_id: cut.turnId,
      safety_rev: cut.safetyRev,
      last_full_segment_id: cut.lastFullSegmentId,
      local_cut_ms: cut.localCutMs,
    });
    endObject();
    const calibrated = applyGazeCalibration(bystanderX, 0.05, calibrationRef.current);
    gazeRef.current = { x: calibrated.x, y: 0.05, leanIn: 0, glanceMode: "bystander" };
  }, [cancelSpeech, endObject, purgePrivateUi, send, performanceTrack, handsFree]);

  const updateGaze = useCallback((frame: FaceFrame) => {
    const calibration = calibrationRef.current;
    if (frame.bystanderX !== null) {
      const mapped = applyGazeCalibration(frame.bystanderX, 0.05, calibration);
      gazeRef.current = { x: mapped.x, y: 0.05, leanIn: 0, glanceMode: "bystander" };
    } else if (frame.object && observation.current && modeRef.current === "private") {
      const mapped = applyGazeCalibration(frame.object.x, frame.object.y, calibration);
      gazeRef.current = { ...mapped, leanIn: 0.85, glanceMode: "object" };
    } else if (!observation.current) {
      const mapped = applyGazeCalibration(frame.primaryX, frame.primaryY, calibration);
      gazeRef.current = { ...mapped, leanIn: 0, glanceMode: "user" };
    }
  }, []);

  const { videoRef, state: faceState, frameRef: faceFrame, objectVisible, enabled: cameraEnabled,
    hasFreshSingleFace, startCamera, stopCamera, clearCameraError, resetPrimaryLock, captureForReview } = useFacePresence({
    modeRef,
    epochRef,
    mirrored,
    onBystanderEnter: triggerPrivacyCut,
    onObjectBegin: beginObject,
    onObjectEnd: () => { if (!observation.current?.manual) endObject(); },
    onManualFrame: jpeg => beginObject("物品", jpeg, true),
    onGazeSample: updateGaze,
  });
  useEffect(() => updateGaze(faceFrame.current), [faceFrame, calibration, updateGaze]);

  // Connect WebSocket & PCM Player
  const openSession = useCallback(() => {
    let firstSnapshot = true;
    let retryTimer: number | undefined;
    let failedVoiceTurn = 0;
    let doneTurn = 0;
    const displaySubtitle = (value: string) => {
      window.clearTimeout(subtitleTimer.current);
      setLiveSubtitle(value);
    };
    const finishSubtitle = (turn: number) => {
      if (turn !== doneTurn || pendingSegmentsRef.current.size > 0) return;
      const obs = observation.current;
      if (obs?.manual && obs.turnId === turn) {
        finishObservation();
      }
      firstSpeech.finish();
      if (performanceTrack.waiting && !playerRef.current?.isPlaying) {
        performanceTrack.cancel();
      }
      if (activeServerTurnRef.current?.turnId === turn) {
        activeServerTurnRef.current = null;
        setTurnActive(false);
      }
      setSpeaking(false);
      window.clearTimeout(subtitleTimer.current);
      subtitleTimer.current = window.setTimeout(() => {
        if (turn === doneTurn && !pendingSegmentsRef.current.size) setLiveSubtitle("");
      }, 600); // 600 ms readable, then 170 ms to fade out.
    };
    const showText = (key: string, text: string, mode: Mode) => {
      setMessages(prev => prev.some(m => m.id === key) ? prev : [...prev.slice(-199), { id: key, role: "assistant", text, mode }]);
    };
    const player = new PcmPlayer(
      (ack) => {
        if (playerRef.current !== player) return;
        send({ type: "playback.ack", ...ack });
        if (ack.status !== "spoken") return;
        const key = `${ack.mode_epoch}-${ack.turn_id}-${ack.segment_id}`;
        const seg = pendingSegmentsRef.current.get(key);
        if (!seg || ack.mode_epoch !== epochRef.current || seg.mode !== modeRef.current) return;
        pendingSegmentsRef.current.delete(key);
        if (!pendingSegmentsRef.current.size) {
          performanceTrack.endPhrase(ack);
          setSpeaking(false);
        }
        finishSubtitle(ack.turn_id);
      },
      (epoch, turnId, segmentId, startTime) => {
        const key = `${epoch}-${turnId}-${segmentId}`;
        const seg = pendingSegmentsRef.current.get(key);
        if (!seg || epoch !== epochRef.current || seg.mode !== modeRef.current) return;
        firstSpeech.clear();
        performanceTrack.phrase({ mode_epoch: epoch, turn_id: turnId }, seg.mode, seg.text, startTime, seg.emotion);
        setSpeaking(true);
        displaySubtitle(seg.text);
      },
      (blocked) => setAudioBlocked(blocked)
    );
    playerRef.current = player;

    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    // Never pass control_token in the WS URL query string; authenticate in-band after connect
    const ws = new WebSocket(`${proto}://${window.location.host}/ws`);
    wsRef.current = ws;

    ws.onopen = () => {
      const savedToken = controlToken.current || readTabControlToken();
      if (savedToken) {
        controlToken.current = savedToken;
        ws.send(JSON.stringify({ type: "control.auth", control_token: savedToken }));
      }
    };
    ws.onclose = () => {
      if (wsRef.current !== ws) return;
      wsRef.current = null;
      isControllerRef.current = false;
      handsFree.stop();
      publicSttToken.current = "";
      cancelSpeech();
      endObject();
      performanceTrack.cancel(epochRef.current);
      player.instantPrivacyCutoff();
      purgePrivateUi();
      setConnected(false);
      setSnapshot(prev => ({ ...prev, is_controller: false, controller_online: undefined }));
      retryTimer = window.setTimeout(() => setConnectionAttempt(n => n + 1), reconnectDelay.current);
      reconnectDelay.current = Math.min(8000, reconnectDelay.current * 2);
    };
    ws.onmessage = (ev) => {
      if (wsRef.current !== ws) return;
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      let msg: any;
      try {
        msg = JSON.parse(ev.data);
      } catch {
        return;
      }
      if (!msg || typeof msg !== "object") return;
      if (msg.type === "control.granted") {
        if (typeof msg.control_token === "string") {
          if (msg.control_token !== controlToken.current) handsFree.stop();
          controlToken.current = msg.control_token;
          saveTabControlToken(msg.control_token);
        }
        setTurnError("");
        return;
      }
      if (msg.type === "mode.state") {
        const prevEpoch = epochRef.current;
        if (firstSnapshot) {
          firstSnapshot = false;
          reconnectDelay.current = 1000;
          if (msg.mode_epoch < epochRef.current || msg.turn_id < lastKnownTurnIdRef.current) setMessages([]);
          lastKnownTurnIdRef.current = msg.turn_id;
          minAcceptedTurnIdRef.current = 0;
          epochRef.current = msg.mode_epoch;
          setConnected(true);
        }
        if (typeof msg.control_token === "string" && msg.control_token) {
          if (msg.control_token !== controlToken.current) handsFree.stop();
          controlToken.current = msg.control_token;
          saveTabControlToken(msg.control_token);
        }
        if (typeof msg.turn_id === "number" && msg.turn_id > lastKnownTurnIdRef.current) {
          lastKnownTurnIdRef.current = msg.turn_id;
        }
        const prevIsCtrl = isControllerRef.current;
        const nextIsCtrl = typeof msg.is_controller === "boolean" ? msg.is_controller : prevIsCtrl;
        if (shouldDemoteController({ prevIsController: prevIsCtrl, nextIsController: nextIsCtrl, nextMode: msg.mode })) {
          handsFree.stop();
          const floor = Math.max(minAcceptedTurnIdRef.current, lastKnownTurnIdRef.current, player.currentTurnId);
          minAcceptedTurnIdRef.current = floor;
          performanceTrack.cancel();
          player.stopForAccessChange(floor);
          cancelSpeech();
          endObject();
          purgePrivateUi();
        }
        isControllerRef.current = nextIsCtrl;
        if (nextIsCtrl && !prevIsCtrl) setTurnError("");
        if (msg.mode_epoch < epochRef.current) {
          setSnapshot((prev) => ({ ...prev, is_controller: nextIsCtrl }));
          return;
        }
        interactionTick.current++;
        const modeChanged = modeRef.current !== msg.mode || prevEpoch !== msg.mode_epoch;
        if (modeChanged || nextIsCtrl !== prevIsCtrl) {
          handsFree.stop();
          publicSttToken.current = "";
        }
        if (msg.mode === "public" && typeof msg.public_stt_token === "string") {
          if (msg.public_stt_token !== publicSttToken.current) handsFree.stop();
          publicSttToken.current = msg.public_stt_token;
        }
        if (modeChanged) {
          closeMemory();
          performanceTrack.cancel(epochRef.current);
          clearPlaybackUi();
          cancelSpeech();
          endObject();
          setInput("");
          setTurnError("");
          if (msg.mode === "public") {
            player.instantPrivacyCutoff();
            purgePrivateUi();
          }
        }
        modeRef.current = msg.mode;
        epochRef.current = msg.mode_epoch;
        player.syncEpoch(msg.mode_epoch);
        // Only the targeted request receipt can bind a turn from a general state snapshot.
        if ((nextIsCtrl || msg.mode === "public") && typeof msg.client_req_id === "string" &&
            !stopWaitingTurn(msg.mode_epoch, msg.turn_id, msg.client_req_id)) {
          firstSpeech.trackTurn(msg.mode_epoch, msg.turn_id, msg.client_req_id);
        }
        if (nextIsCtrl && msg.mode === "private" && memoryEpoch.current === msg.mode_epoch) {
          send({ type: "memory.list", mode_epoch: msg.mode_epoch });
        }
        setSnapshot(msg);
        return;
      }
      if (msg.type === "turn.stage") {
        if (firstSpeech.onStage(msg, {
          epoch: epochRef.current, mode: modeRef.current, controller: isControllerRef.current,
          turnFloor: minAcceptedTurnIdRef.current, lastTurn: lastKnownTurnIdRef.current,
        }, stopWaitingTurn) && msg.turn_id > minAcceptedTurnIdRef.current) {
          lastKnownTurnIdRef.current = msg.turn_id;
          activeServerTurnRef.current = { epoch: msg.mode_epoch, turnId: msg.turn_id };
          setTurnActive(true);
        }
        return;
      }
      if (msg.type === "control.denied") {
        if (msg.action === "control.auth" && isControllerRef.current) return;
        if (typeof msg.controller_online === "boolean") {
          setSnapshot(prev => ({ ...prev, controller_online: msg.controller_online }));
        }
        if (msg.action === "user.message") { firstSpeech.clear(); performanceTrack.listen(); }
        setTurnError(
          msg.reason === "controller_online"
            ? "已有在线主控标签页正在运行，当前标签页保持旁观状态。"
            : msg.reason === "loopback_required" ? "请在这台电脑上打开页面接管主控。"
            : "当前为旁观连接。原主控离线后，可在本机重新接管。"
        );
        return;
      }
      if (msg.type === "turn.interrupted") {
        if (msg.mode_epoch === epochRef.current && msg.turn_id > minAcceptedTurnIdRef.current &&
            msg.turn_id >= lastKnownTurnIdRef.current && performanceTrack.stopTurn(msg)) {
          minAcceptedTurnIdRef.current = Math.max(minAcceptedTurnIdRef.current, msg.turn_id);
          clearPlaybackUi();
        }
        return;
      }
      if (msg.mode_epoch !== epochRef.current || (msg.obs_id && msg.obs_id !== observation.current?.id)) return;
      if (msg.type === "memory.items") {
        if (isControllerRef.current && modeRef.current === "private" && msg.mode === "private"
            && memoryEpoch.current === msg.mode_epoch && Array.isArray(msg.items)) {
          setMemoryItems(msg.items.filter((item: MemoryItem) => item && typeof item.content === "string" && typeof item.slot_key === "string"));
        }
        return;
      }
      let pendingSpeech = false;
      if (["segment.text", "segment.begin", "audio.chunk", "segment.end", "turn.done", "turn.error"].includes(msg.type)) {
        if (observation.current?.manual && !msg.obs_id) return;
        if (msg.mode !== modeRef.current || (msg.mode === "private" && !isControllerRef.current) ||
            !Number.isSafeInteger(msg.turn_id) || msg.turn_id <= minAcceptedTurnIdRef.current ||
            msg.turn_id < lastKnownTurnIdRef.current) return;
        if (!msg.obs_id) {
          if (stopWaitingTurn(msg.mode_epoch, msg.turn_id, msg.client_req_id)) return;
          pendingSpeech = firstSpeech.trackTurn(msg.mode_epoch, msg.turn_id, msg.client_req_id);
        }
        lastKnownTurnIdRef.current = msg.turn_id;
        if (msg.obs_id && observation.current) observation.current.turnId = msg.turn_id;
        if (msg.obs_id) setLooking(false);
      }
      interactionTick.current++;
      if (msg.type === "segment.text") {
        activeServerTurnRef.current = { epoch: msg.mode_epoch, turnId: msg.turn_id };
        setTurnActive(true);
        const key = `${msg.mode_epoch}-${msg.turn_id}-${msg.segment_id}`;
        showText(key, msg.text, msg.mode);
        // Only preview segment.text on the stage subtitle when no earlier segment is actively playing.
        if (!pendingSegmentsRef.current.size && !player.isPlaying) {
          displaySubtitle(msg.text);
        }
      } else if (msg.type === "turn.done") {
        if (pendingSpeech && !pendingSegmentsRef.current.size) {
          firstSpeech.finish();
          performanceTrack.listen();
        }
        doneTurn = msg.turn_id;
        if (activeServerTurnRef.current?.turnId === msg.turn_id) {
          activeServerTurnRef.current = null;
          setTurnActive(false);
        }
        finishSubtitle(doneTurn);
      } else if (msg.type === "turn.error") {
        firstSpeech.finish();
        if (activeServerTurnRef.current?.turnId === msg.turn_id) {
          activeServerTurnRef.current = null;
          setTurnActive(false);
        }
        if (msg.source === "tts") {
          failedVoiceTurn = msg.turn_id;
        } else {
          minAcceptedTurnIdRef.current = Math.max(minAcceptedTurnIdRef.current, msg.turn_id);
        }
        player.stopActive(msg.turn_id);
        pendingSegmentsRef.current.clear();
        setSpeaking(false);
        performanceTrack.cancel();
        setTurnError(msg.message || (msg.source === "tts" ? "语音合成失败，已保留文字回复。" : "对话服务暂时不可用，请稍后再试。"));
        doneTurn = msg.turn_id;
        finishSubtitle(doneTurn);
      } else if (msg.type === "segment.begin") {
        if (msg.turn_id === failedVoiceTurn) return;
        activeServerTurnRef.current = { epoch: msg.mode_epoch, turnId: msg.turn_id };
        setTurnActive(true);
        const ok = player.beginSegment(msg.mode_epoch, msg.turn_id, msg.segment_id, msg.text);
        if (!ok) return;
        const key = `${msg.mode_epoch}-${msg.turn_id}-${msg.segment_id}`;
        pendingSegmentsRef.current.set(key, { text: msg.text, mode: msg.mode, emotion: normalizePhraseEmotion(msg.emotion) });
        showText(key, msg.text, msg.mode);
      } else if (msg.type === "audio.chunk") {
        player.enqueuePcmBase64(
          msg.mode_epoch,
          msg.turn_id,
          msg.segment_id,
          msg.pcm_b64,
          msg.sample_rate
        );
      } else if (msg.type === "segment.end") {
        player.markSegmentEnd(msg.mode_epoch, msg.turn_id, msg.segment_id);
      } else if (msg.type === "obs.candidate") {
        const obs = observation.current;
        if (!obs || obs.id !== msg.obs_id || !isControllerRef.current || modeRef.current !== "private") return;
        if (!obs.manual && (!objectVisible.current || holdingSpeech.current || handsFree.busy || performanceTrack.waiting
            || pendingSegmentsRef.current.size || player.isPlaying)) {
          endObject();
          return;
        }
        window.clearTimeout(photoTimer.current);
        photoTimer.current = window.setTimeout(() => {
          const cur = observation.current;
          if (cur && cur.id === msg.obs_id && cur.turnId === undefined) {
            if (cur.manual) setTurnError("看物回应超时，请再试一次。");
            endObject();
          }
        }, 25000);
        ws.send(
          JSON.stringify({
            type: "obs.accept",
            obs_id: msg.obs_id,
            mode_epoch: msg.mode_epoch,
          })
        );
      } else if (msg.type === "obs.error" && observation.current) {
        if (observation.current.manual) setTurnError("这次没能看清，再给我看一眼吧。");
        endObject();
      }
    };

    return () => {
      window.clearTimeout(retryTimer);
      window.clearTimeout(photoTimer.current);
      window.clearTimeout(subtitleTimer.current);
      if (wsRef.current === ws) wsRef.current = null;
      handsFree.stop();
      publicSttToken.current = "";
      firstSpeech.clear();
      ws.onopen = null;
      ws.onclose = null;
      ws.onmessage = null;
      performanceTrack.cancel();
      playerRef.current = null;
      player.dispose();
      ws.close();
    };
  }, [connectionAttempt, cancelSpeech, endObject, objectVisible, purgePrivateUi, send, performanceTrack, clearPlaybackUi, firstSpeech, stopWaitingTurn, closeMemory, handsFree, finishObservation]);

  useEffect(() => {
    // StrictMode runs setup/cleanup/setup synchronously. Only the surviving
    // mount may create a socket and consume a first-time controller grant.
    let mounted = true;
    let close: (() => void) | undefined;
    queueMicrotask(() => { if (mounted) close = openSession(); });
    return () => { mounted = false; close?.(); };
  }, [openSession]);

  const sendMessage = (textOverride?: string) => {
    if (sendText(textOverride ?? input, epochRef.current)) {
      handsFree.discardUtterance();
      cancelSpeech();
      if (!textOverride) setInput("");
    }
  };

  // When camera is enabled, require fresh consecutive single-face confirmation (rejects frozen frames)
  const isController = connected && snapshot.is_controller === true;
  const canChat = connected && (isController || snapshot.mode === "public");
  const voiceReason = !canChat ? "请先连接并取得对话权限"
    : health?.capabilities?.local_stt !== true ? "免手对话需要可用的本机听写服务"
    : !canRecordWav() ? "请在支持麦克风录音的本机浏览器中打开"
    : !(snapshot.mode === "public" ? publicSttToken.current : controlToken.current) ? "正在等待本机听写授权" : "";
  const voiceStatus = { off: "", opening: "正在打开麦克风…", listening: "免手聆听中",
    speaking: "听到你在说…", transcribing: "正在本机听写…" }[voiceState];
  const toggleHandsFree = () => {
    if (handsFree.enabled) { handsFree.stop(); return; }
    if (voiceReason || speech.holding || speech.transcribing) return;
    speech.cancel();
    setTurnError("");
    playerRef.current?.unlock(true);
    handsFree.start();
  };
  const micReason = snapshot.mode === "private"
    ? speech.localSupport === "checking" ? "正在检查本机中文识别"
      : speech.localSupport === "available" ? "" : "本机听写服务与浏览器离线中文识别均不可用，请使用文字"
    : speech.browserSupported ? "" : "浏览器不支持语音识别，请使用文字";
  const idleVoiceHint = !canChat ? "" : !voiceReason && micReason ? "可开启免手对话，或使用文字。"
    : !micReason ? voiceReason : micReason;
  const freshSingleFace = hasFreshSingleFace();
  const canResumePrivate = connected && isController && (cameraEnabled ? freshSingleFace : true);

  const handleResumePrivate = () => {
    if (!connected || !isControllerRef.current || (cameraEnabled && !hasFreshSingleFace())) return;
    playerRef.current?.unlock(true);
    send({ type: "resume.private", mode_epoch: epochRef.current });
  };

  const handleSimulateMug = () => {
    playerRef.current?.unlock(true);
    if (!beginObject("猫猫杯", "", true)) return;
    gazeRef.current = { x: -0.55, y: -0.05, leanIn: 0.85, glanceMode: "object" };
  };

  const handleVrmFile = (file: File) => {
    if (!file.name.toLowerCase().endsWith(".vrm")) return;
    setSource({ format: "vrm", url: URL.createObjectURL(file), name: file.name });
  };
  useEffect(() => () => { if (source?.url.startsWith("blob:")) URL.revokeObjectURL(source.url); }, [source]);

  const toggleMirrored = () => {
    setMirrored((value) => {
      const nextVal = !value;
      saveMirrored(nextVal);
      return nextVal;
    });
    setCalibration((prev) => {
      if (!prev) return null;
      const next = mirrorCalibration(prev);
      saveCalibration(next);
      return next;
    });
    setCalStep(null);
    setCalDraft({});
    setCalError("");
  };

  const openCalibration = () => {
    if (calStep !== null) {
      setCalStep(null);
      setCalDraft({});
      setCalError("");
      return;
    }
    setCalStep(0);
    setCalDraft({});
    setCalError("");
  };

  const captureCalibrationPoint = () => {
    if (!hasFreshSingleFace()) {
      setCalError("请先打开摄像头，等待主脸稳定锁定后再记录。");
      return;
    }
    const { primaryX, primaryY } = faceFrame.current;
    setCalError("");
    if (calStep === 0) {
      setCalDraft({ leftX: primaryX });
      setCalStep(1);
    } else if (calStep === 1) {
      setCalDraft((prev) => ({ ...prev, centerX: primaryX, centerY: primaryY }));
      setCalStep(2);
    } else if (calStep === 2) {
      const candidate: GazeCalibration = {
        leftX: calDraft.leftX ?? -0.5,
        centerX: calDraft.centerX ?? 0,
        rightX: primaryX,
        centerY: calDraft.centerY ?? 0,
      };
      if (!isValidCalibration(candidate)) {
        setCalError("左、中、右三点顺序或间距不对，请按「左 → 中 → 右」拉开距离重测。");
        setCalDraft({});
        setCalStep(0);
        return;
      }
      saveCalibration(candidate);
      setCalibration(candidate);
      setCalStep(null);
      setCalDraft({});
    }
  };

  const resetCalibration = () => {
    clearCalibration();
    setCalibration(null);
    setCalStep(null);
    setCalDraft({});
    setCalError("");
  };

  const cutSummary = summarizeCutLatencies(cutSamples);
  const calibratedPrimary = applyGazeCalibration(faceState.preview.x, faceState.preview.y, calibration);

  const readInteraction = useCallback(() => {
    const player = playerRef.current, mouth = player?.getMouthFrame();
    return {
      tick: interactionTick.current, mode: modeRef.current,
      active: performanceTrack.waiting || holdingSpeech.current || handsFree.busy || !!observation.current || modeRef.current === "public" || !!player?.isPlaying,
      mouth: mouth ?? 0, renderMouth: player?.getRenderMouthFrame(mouth),
    };
  }, [performanceTrack, handsFree]);

  const visibleMessages = messages.filter((m) =>
    snapshot.mode === "public" || !isController ? m.mode === "public" : true
  );
  const lastVisibleMessage = visibleMessages.at(-1)?.id;
  useLayoutEffect(() => {
    const log = chatLogRef.current;
    if (!log) return;
    const scrollToLatest = () => { log.scrollTop = log.scrollHeight; };
    scrollToLatest();
    const size = new ResizeObserver(scrollToLatest);
    size.observe(log);
    return () => size.disconnect();
  }, [lastVisibleMessage, snapshot.mode_epoch, isController]);

  const localVoice = /jingjing|local/i.test(snapshot.endpoints?.tts_provider ?? "");
  const waitText = waitPhase === "preparing"
    ? localVoice ? "本地语音准备中，请稍候…" : "语音准备中，请稍候…"
    : waitPhase === "thinking-long" ? "模型思考中，请稍候…" : "思考中…";
  const publicReqPayload = snapshot.last_public_request_payload;
  const publicReqStage = String(publicReqPayload?.stage ?? "");
  const publicReqStatus = publicReqPayload?.http_status;
  const publicReqError = String(publicReqPayload?.error ?? "Error");
  const publicReqLabel =
    publicReqStage === "accepted" && Boolean(publicReqPayload?.sent)
      ? `最近一次公开态已由模型端 HTTP 接收的请求体（HTTP ${publicReqStatus ?? 200}）：`
      : publicReqStage === "stream_failed"
        ? `最近一次公开态已收到 HTTP ${publicReqStatus ?? 200} 响应，但流式生成/解析失败（${publicReqError}）：`
        : publicReqStage === "http_error"
          ? `最近一次公开态已收到 HTTP ${publicReqStatus ?? "错误"} 响应但被模型端拒绝（${publicReqError}）：`
          : publicReqStage === "unconfirmed" || publicReqStage === "failed"
            ? `最近一次公开态 HTTP 请求未能确认送达（连接失败/超时：${publicReqError}）：`
            : "最近一次公开态组装预览（Replay 模拟或尚未发网）：";

  return (
    <div
      className={`app-shell theme-${vnTheme} scene-${sceneBg}${uiHidden ? " ui-hidden" : ""}`}
      onPointerDown={() => playerRef.current?.unlock(true)}
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault();
        const file = e.dataTransfer.files?.[0];
        if (file) handleVrmFile(file);
      }}
    >
      <VrmStage
        gazeRef={gazeRef}
        readInteraction={readInteraction}
        performanceTrack={performanceTrack}
        source={source}
        subtitle={liveSubtitle || (waitingForSpeech ? waitText : "")}
        subtitleScope={subtitleScope}
        waitingForSpeech={waitingForSpeech && !liveSubtitle}
      />

      {/* Top minimal bar */}
      <header className="top-bar">
        <div className="pill-group">
          <span className={`mode-pill ${snapshot.mode}`}>
            {snapshot.mode === "private" ? "私聊模式" : "公开保护模式（已清空私密界面）"}
          </span>
          <span className="meta-pill">{connected ? isController ? "已连接" : "旁观中" : "正在连接…"}</span>
          {connected && snapshot.provider_mode === "replay" && (
            <strong className="replay-notice">当前为离线演示模式（固定台词，未接入真实大模型）</strong>
          )}
          {connected && !isController && snapshot.controller_online === false && (
            <button className="primary-btn" onClick={() => send({ type: "control.reclaim" })}>
              原主控已离线 · 重新接管主控
            </button>
          )}
        </div>

        <div className="action-group">
          {!cameraEnabled ? (
            <button onClick={() => void startCamera()}>打开摄像头</button>
          ) : (
            <button onClick={() => { endObject(); stopCamera(); }}>关闭摄像头 ({faceState.faceCount} 人)</button>
          )}
          {isController && snapshot.mode === "private" && cameraEnabled &&
            <button type="button" disabled={!freshSingleFace} title="把当前画面发给已配置的视觉模型" onClick={captureForReview}>给她看一眼</button>}
          {isController && snapshot.mode === "private" &&
            <button type="button" aria-expanded={memoryOpen} aria-controls="private-memory" onClick={toggleMemory}>记忆管理</button>}
          {snapshot.mode === "private" ? (
            <button disabled={!connected} onClick={() => triggerPrivacyCut(0)}>切换到公开模式</button>
          ) : (
            <>
              {isController && cameraEnabled && faceState.primaryLost && !faceState.cameraStale && faceState.faceCount === 1 && (
                <button type="button" onClick={resetPrimaryLock}>确认仅本人 · 重新锁定主脸</button>
              )}
              <button className="primary-btn" disabled={!canResumePrivate} onClick={handleResumePrivate}>
                {cameraEnabled
                  ? freshSingleFace ? "画面仅检测到 1 张脸 · 请人工确认无旁人后点“接着聊”"
                    : faceState.cameraStale ? "摄像头画面未刷新，暂不可恢复"
                    : faceState.primaryLost ? "主脸跟踪已中断，请确认仅本人后重新锁定或重开摄像头"
                    : "等待稳定的单人画面"
                  : "请确认无旁人后点“接着聊”"}
              </button>
            </>
          )}
          <button type="button" className="vn-util-btn" onClick={() => setSceneBg((s) => (s === "room" ? "office" : s === "office" ? "studio" : "room"))}>
            {sceneBg === "room" ? "场景：房间" : sceneBg === "office" ? "场景：办公室" : "场景：柔光"}
          </button>
          <button type="button" className="vn-util-btn" aria-expanded={logOpen} onClick={() => {
            closeMemory();
            setInspectOpen(false);
            setLogOpen(!logOpen);
          }}>回看</button>
          <button type="button" className="vn-util-btn" onClick={() => {
            setLogOpen(false);
            closeMemory();
            setInspectOpen(false);
            setUiHidden(true);
          }}>隐去界面</button>
          <button aria-expanded={inspectOpen} aria-controls="debug-drawer" onClick={() => {
            closeMemory();
            setLogOpen(false);
            if (!inspectOpen && connected) void refreshHealth();
            setInspectOpen(!inspectOpen);
            if (inspectOpen) setCalStep(null);
          }}>演示与调试</button>
        </div>
      </header>

      {uiHidden && (
        <button type="button" className="vn-restore-btn" onClick={() => setUiHidden(false)}>
          ✦ 恢复界面
        </button>
      )}

      {logOpen && (
        <div className="vn-log-backdrop" onClick={() => setLogOpen(false)}>
          <aside className="vn-log-modal" aria-label="对话回看" onClick={(e) => e.stopPropagation()}>
            <div className="vn-log-head">
              <h2>✦ 对话回看 · BACKLOG</h2>
              <button type="button" onClick={() => setLogOpen(false)}>关闭</button>
            </div>
            <div className="vn-log-body">
              {visibleMessages.length === 0 ? (
                <p className="vn-log-empty">还没有可回看的对话记录。</p>
              ) : (
                visibleMessages.map((m) => (
                  <div key={`log-${m.id}`} className={`vn-log-entry ${m.role}`}>
                    <div className="vn-log-speaker">
                      {m.role === "user" ? "你" : snapshot.mode === "private" ? "✦ 鲸鲸" : "✦ 桌面伙伴"}
                    </div>
                    <div className="vn-log-text">{m.text}</div>
                  </div>
                ))
              )}
            </div>
          </aside>
        </div>
      )}

      {memoryOpen && isController && snapshot.mode === "private" && (
        <aside className="inspect-panel memory-panel" id="private-memory" aria-label="记忆管理">
          <h2>她记得的事</h2>
          {memoryItems === null ? <p>正在读取…</p> : !memoryItems.length ? <p>还没有记下的事。</p> :
            <ul>{memoryItems.map(item => <li key={item.slot_key}>
              <span>{item.content}</span>
              <button type="button" aria-label={`删除「${item.content}」`} onClick={() => {
                if (isControllerRef.current && modeRef.current === "private" && memoryEpoch.current === epochRef.current)
                  send({ type: "memory.delete", mode_epoch: epochRef.current, slot_key: item.slot_key });
              }}>删除</button>
            </li>)}</ul>}
        </aside>
      )}

      {/* 3-point gaze calibration guide */}
      {calStep !== null && (
        <div className="calibrate-bar" role="dialog" aria-label="三点视线校准">
          <div className="calibrate-title">
            <strong>
              三点视线校准（第 {calStep + 1}/3 步）：
              {calStep === 0 && "请把头移向画面左侧后点击记录"}
              {calStep === 1 && "请坐正看屏幕中间后点击记录"}
              {calStep === 2 && "请把头移向画面右侧后点击记录"}
            </strong>
            <span className="calibrate-meta">
              {faceState.cameraOn
                ? `当前人脸 ${faceState.faceCount} · raw=(${faceState.preview.x.toFixed(3)}, ${faceState.preview.y.toFixed(3)})`
                : "摄像头未开启"}
            </span>
          </div>
          <div className="calibrate-actions">
            <button
              type="button"
              className="primary-btn"
              disabled={!freshSingleFace}
              onClick={captureCalibrationPoint}
            >
              记录此点
            </button>
            {calibration && (
              <button type="button" onClick={resetCalibration}>重置默认</button>
            )}
            <button type="button" onClick={() => { setCalStep(null); setCalDraft({}); setCalError(""); }}>取消</button>
          </div>
          {calError && <div className="cam-error">{calError}</div>}
        </div>
      )}

      {/* Collapsible diagnostic strip for interview verification */}
      {inspectOpen && (
        <aside className="inspect-panel" id="debug-drawer" aria-label="演示与调试">
          <h2>演示与调试</h2>
          <div className="provider-health" role="status">
            {health ? (["chat", "vision", "tts"] as const).map(channel => (
              <div key={channel}><strong>{{ chat: "Chat · 对话", vision: "Vision · 看物", tts: "TTS · 语音" }[channel]}</strong>
                <span>{providerLabel(health.providers[channel])}</span></div>
            )) : !connected ? "等待后端连接" : healthError ? "无法读取服务状态" : "正在查询服务状态…"}
            {health?.capabilities && <div><strong>STT · 本机听写</strong>
              <span>{health.capabilities.local_stt ? "本机听写接口可用" : "本机听写接口未就绪"}</span></div>}
          </div>
          <fieldset disabled={!isController} className="drawer-actions">
            <legend>演示操作</legend>
            {snapshot.mode === "private" ? <>
              <button disabled={!isController} onClick={() => sendMessage("我想给室友挑个生日杯，她特别喜欢猫，预算200元以内，帮我参谋一下。")}>演示：聊生日猫猫杯</button>
              <button onClick={handleSimulateMug} disabled={!isController || cameraEnabled || snapshot.provider_mode !== "replay"}>演示：举杯凑近看</button>
              <button disabled={!isController} onClick={() => triggerPrivacyCut(0.65)}>模拟室友探头（立刻停声切公开）</button>
            </> : <button disabled={!isController} onClick={() => sendMessage("咦，你们刚才在聊什么呀？")}>模拟室友追问“刚才聊什么”</button>}
          </fieldset>
          <fieldset disabled={!isController} className="drawer-actions">
            <legend>镜头、角色与场景</legend>
              <button type="button" onClick={() => setSceneBg("room")} aria-pressed={sceneBg === "room"}>她的房间</button>
              <button type="button" onClick={() => setSceneBg("office")} aria-pressed={sceneBg === "office"}>办公室</button>
              <button type="button" onClick={() => setSceneBg("studio")} aria-pressed={sceneBg === "studio"}>纯色柔光</button>
              <button type="button" onClick={() => setVnTheme((t) => (t === "dark" ? "light" : "dark"))}>
                台词框：{vnTheme === "dark" ? "月夜磨砂" : "晨光浅色"}
              </button>
              <button aria-pressed={mirrored} onClick={toggleMirrored}>镜像翻转：{mirrored ? "开" : "关"}</button>
              <button aria-pressed={calStep !== null || !!calibration} onClick={openCalibration}>
                {calibration ? "视线已校准" : "视线校准"}
              </button>
              {hasLocalMmd && (
                <button aria-pressed={source === localMmd} onClick={() => setSource(localMmd)}>{localMmd.name}</button>
              )}
              <button aria-pressed={source === defaultVrm} onClick={() => setSource(defaultVrm)}>默认 VRM</button>
              <label className="file-btn">
                加载 VRM
                <input
                  type="file"
                  accept=".vrm"
                  hidden
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) handleVrmFile(f);
                  }}
                />
              </label>
          </fieldset>
          <div className="inspect-row">
            <strong>当前模式：</strong>
            {snapshot.mode} (epoch {snapshot.mode_epoch}) ·{" "}
            {snapshot.private_memory_count === null
              ? "私密库已隔离（公开态未读取）"
              : `私密活跃记忆 ${snapshot.private_memory_count} 条`}{" "}
            · 公开记忆 {snapshot.public_memory_count} 条
          </div>
          {snapshot.endpoints && (
            <div className="inspect-row">
              <strong>当前目标主机：</strong>
              Chat={snapshot.endpoints.chat_host} · Vision={snapshot.endpoints.vision_host} · TTS={snapshot.endpoints.tts_host}
            </div>
          )}
          {snapshot.context_budget && (
            <div className="inspect-row">
              <strong>上下文启发式估算预算（{snapshot.context_budget.domain}，非精确分词计费）：</strong>
              {snapshot.context_budget.estimated_units ?? snapshot.context_budget.total_tokens}/
              {snapshot.context_budget.limit_units ?? snapshot.context_budget.limit_tokens} 估算单位
              （L0人设 {snapshot.context_budget.l0_persona_tokens} · L1事实 {snapshot.context_budget.l1_facts_tokens} [{snapshot.context_budget.l1_facts_count}条] ·
              L2摘要 {snapshot.context_budget.l2_summary_tokens} · L3挂起 {snapshot.context_budget.l3_resume_tokens} ·
              L4历史 {snapshot.context_budget.l4_history_tokens} [{snapshot.context_budget.l4_history_messages}条]
              {snapshot.context_budget.current_turn_truncated ? " · 本轮已头尾裁剪" : ""}）
            </div>
          )}
          <div className="inspect-row">
            <strong>视线校准：</strong>
            {calibration
              ? `已校准 (左 ${calibration.leftX} / 中 ${calibration.centerX} / 右 ${calibration.rightX} · y₀=${calibration.centerY})`
              : "未校准（默认居中映射）"}
          </div>
          <div className="inspect-row">
            <strong>本轮前端切断调度统计：</strong>
            {cutSummary ? (
              <>
                {cutSummary.count} 次 · JS 调度 P50={cutSummary.p50} ms / P95={cutSummary.p95} ms / Max={cutSummary.max} ms
                （含 20ms 淡出窗，软件归零上限≈{cutSummary.fadeZeroP95} ms）{" "}
                <button type="button" className="mini-btn" onClick={() => setCutSamples([])}>清空</button>
              </>
            ) : (
              "0 次（触发探头停声后自动累计）"
            )}
          </div>
          {snapshot.mode === "private" && snapshot.has_suspended && (
            <div className="inspect-row">
              <strong>已封存私聊现场：</strong>
              已保存单层私聊断点（原文仅在服务端私库隔离保存，不经状态广播暴露）
            </div>
          )}
          <div className="inspect-row">
            <strong>{publicReqLabel}</strong>
            <pre>
              {snapshot.last_public_request_payload
                ? JSON.stringify(snapshot.last_public_request_payload, null, 2)
                : "（进入公开模式并提问后显示）"}
            </pre>
          </div>
          <div className="credit-line">
            <span>默认 VRM 模型：Seed-san © VirtualCast, Inc.</span>
            <a href="https://vrm.dev/licenses/1.0/" target="_blank" rel="noreferrer">VRM License 1.0</a>
            <a href="/ASSETS_CREDITS.md" target="_blank" rel="noreferrer">素材许可说明</a>
          </div>
        </aside>
      )}

      {/* Webcam PiP preview */}
      <div className={`cam-pip ${faceState.cameraOn || faceState.error ? "active" : ""}`}>
        <video ref={videoRef} muted playsInline hidden={!faceState.cameraOn} className={mirrored ? "mirrored" : undefined} />
        {faceState.cameraOn && (
          <div className="cam-caption">
            人脸：{faceState.faceCount} · x={calibratedPrimary.x}
          </div>
        )}
        {faceState.error && <div className="cam-error">
          <span>{faceState.error}</span>
          <button type="button" aria-label="关闭摄像头错误提示" onClick={clearCameraError}>关闭提示</button>
        </div>}
      </div>

      {/* Bottom Galgame / Otome dialogue frame + independent sleek input bar */}
      <footer className={`chat-dock mode-${snapshot.mode}`}>
        <div className="vn-card">
          <div className="vn-corner vn-corner-tl" aria-hidden="true" />
          <div className="vn-corner vn-corner-br" aria-hidden="true" />
          <div className="vn-header" aria-hidden="true">
            <div className="vn-nameplate">
              <span className="vn-diamond">✦</span>
              <span className="vn-name">{snapshot.mode === "private" ? "鲸鲸" : "桌面伙伴"}</span>
              <span className="vn-subname">{snapshot.mode === "private" ? "JINGJING" : "PUBLIC"}</span>
            </div>
            <div className="vn-rule" />
          </div>
          <div className="chat-log" ref={chatLogRef} role="log" aria-label="聊天记录">
            {visibleMessages.map((m) => (
              <div key={m.id} className={`bubble ${m.role}`}>
                <span className="bubble-role">
                  {m.role === "user" ? "你" : snapshot.mode === "private" ? "鲸鲸" : "伙伴"}
                </span>
                <span className="bubble-text">{m.text}</span>
              </div>
            ))}
          </div>
          <span className="vn-caret" aria-hidden="true">▼</span>
        </div>

        <div className="vn-input-strip">
          <form
            className="chat-form"
            onSubmit={(e) => {
              e.preventDefault();
              sendMessage();
            }}
          >
          <input
            disabled={!canChat}
            value={input}
            onChange={(e) => {
              if (handsFree.enabled) handsFree.stop();
              if (!waitingForSpeech) performanceTrack.listen();
              interactionTick.current++;
              setInput(e.target.value);
            }}
            onCompositionStart={() => { if (handsFree.enabled) handsFree.stop(); }}
            onCompositionUpdate={() => { if (!waitingForSpeech) performanceTrack.listen(); interactionTick.current++; }}
            placeholder={
              snapshot.mode === "private"
                ? "私聊输入，回车发送"
                : "公开输入，回车发送"
            }
          />
          {(speaking || waitingForSpeech || turnActive || looking) && canChat && <button type="button" className="warn-btn" onClick={manualInterrupt} title="Esc">打断</button>}
          <button
            type="button"
            className="hold-speech"
            disabled={voiceState !== "off" || !canChat || !!micReason}
            aria-pressed={speech.holding}
            title={micReason || (snapshot.mode === "private" ? "使用设备上的中文语音识别" : "按住录音，松开发送")}
            onPointerDown={(event) => {
              if (event.button === 0 && event.isPrimary) {
                event.currentTarget.setPointerCapture(event.pointerId);
                startSpeech();
              }
            }}
            onPointerUp={speech.release}
            onPointerCancel={speech.cancel}
            onKeyDown={(event) => {
              if (event.key === " ") {
                event.preventDefault();
                if (!event.repeat) startSpeech();
              }
            }}
            onKeyUp={(event) => {
              if (event.key === " ") {
                event.preventDefault();
                speech.release();
              }
            }}
          >
            {speech.holding ? "松开发送" : "按住说话"}
          </button>
          <button type="button" className="hands-free" aria-pressed={voiceState !== "off"}
            disabled={voiceState === "off" && (!!voiceReason || speech.holding || speech.transcribing)}
            title={voiceReason || "使用本机麦克风和听写，开口可打断播报"} onClick={toggleHandsFree}>
            {voiceState === "off" ? "免手对话" : "关闭免手"}
          </button>
            <button type="submit" className="primary-btn" disabled={!canChat}>
              发送
            </button>
          </form>
          <div className="conversation-status" role={turnError ? "alert" : "status"}>
            {turnError || speech.error || (connected && !isController && snapshot.mode === "private" && snapshot.controller_online !== false
              ? (snapshot.controller_online ? "另一标签页正在主控私聊。请切回原标签页，或关闭它后在这里接管。" : "正在确认主控状态。可先切回原标签页，原主控离线后可在这里接管。")
              : audioBlocked ? "浏览器暂停了声音，点击页面即可继续播放。"
              : voiceStatus || (speech.transcribing ? "正在本机听写…" : looking ? "正在看你展示的东西…"
              : waitPhase === "preparing" && liveSubtitle ? waitText : idleVoiceHint))}
          </div>
        </div>
      </footer>
    </div>
  );
}
