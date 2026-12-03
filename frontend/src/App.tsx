import React, { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { summarizeCutLatencies } from "./audio/cutMetrics";
import { FirstSpeechWait, type SpeechWaitPhase } from "./audio/firstSpeechWait";
import { PcmPlayer } from "./audio/PcmPlayer";
import { TurnPerformance } from "./audio/turnPerformance";
import { useHoldSpeech } from "./audio/useHoldSpeech";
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
import { isFreshSingleFace } from "./vision/cameraFreshness";
import { useFacePresence } from "./vision/useFacePresence";
import {
  readTabControlToken,
  saveTabControlToken,
  shouldDemoteController,
} from "./control/tabControlToken";
import { VrmStage } from "./vrm/VrmStage";
import type { AvatarSource } from "./vrm/avatarRig";

const defaultVrm: AvatarSource = { format: "vrm", url: "/avatar.vrm", name: "默认 VRM" };
const localMmd: AvatarSource = { format: "pmx", url: "/mmd/model.pmx", name: "鸣潮 · 莉莉" };

export default function App() {
  const wsRef = useRef<WebSocket | null>(null);
  const playerRef = useRef<PcmPlayer | null>(null);
  const modeRef = useRef<Mode>("private");
  const epochRef = useRef<number>(1);
  const isControllerRef = useRef<boolean>(false);
  const lastKnownTurnIdRef = useRef<number>(0);
  const minAcceptedTurnIdRef = useRef<number>(0);
  const interactionTick = useRef(0);
  const holdingSpeech = useRef(false);
  const pendingSegmentsRef = useRef<Map<string, { text: string; mode: Mode }>>(new Map());

  const gazeRef = useRef<GazeTarget>({
    x: 0,
    y: 0,
    leanIn: 0,
    glanceMode: "user",
  });

  const [connected, setConnected] = useState(false);
  const [snapshot, setSnapshot] = useState<ModeStateSnapshot>({
    mode: "private",
    mode_epoch: 1,
    turn_id: 0,
    provider_mode: "replay",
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
  const chatLogRef = useRef<HTMLDivElement>(null);
  const [waitPhase, setWaitPhase] = useState<SpeechWaitPhase>("idle");
  const [firstSpeech] = useState(() => new FirstSpeechWait(setWaitPhase));
  const waitingForSpeech = waitPhase !== "idle";
  const [turnError, setTurnError] = useState<string>("");
  const [audioBlocked, setAudioBlocked] = useState<boolean>(false);
  const [speaking, setSpeaking] = useState(false);
  const [input, setInput] = useState<string>("");
  const [inspectOpen, setInspectOpen] = useState<boolean>(false);
  const [hasLocalMmd, setHasLocalMmd] = useState<boolean>(false);
  const [source, setSource] = useState<AvatarSource>(defaultVrm);
  const [mirrored, setMirrored] = useState<boolean>(() => loadMirrored(true));
  const [calibration, setCalibration] = useState<GazeCalibration | null>(() => loadCalibration());
  const calibrationRef = useRef<GazeCalibration | null>(calibration);
  calibrationRef.current = calibration;

  const [calStep, setCalStep] = useState<null | 0 | 1 | 2>(null);
  const [calDraft, setCalDraft] = useState<{ leftX?: number; centerX?: number; centerY?: number }>({});
  const [calError, setCalError] = useState<string>("");
  const [cutSamples, setCutSamples] = useState<number[]>([]);
  const observation = useRef<{ id: string; epoch: number; fromCamera: boolean; turnId?: number } | null>(null);

  // Auto-detect optional local MMD model by verifying real "PMX " binary magic (rejects SPA 200 text/html)
  useEffect(() => {
    let active = true;
    void probeLocalPmx(localMmd.url).then((valid) => {
      if (!active || !valid) return;
      setHasLocalMmd(true);
      setSource((prev) => (prev === defaultVrm ? localMmd : prev));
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

  const clearPlaybackUi = useCallback((replacingRequest = false) => {
    if (replacingRequest) firstSpeech.finish();
    else firstSpeech.clear();
    pendingSegmentsRef.current.clear();
    setLiveSubtitle("");
    setSpeaking(false);
  }, [firstSpeech]);
  const [performanceTrack] = useState(() => new TurnPerformance(() => playerRef.current, event => {
    minAcceptedTurnIdRef.current = Math.max(minAcceptedTurnIdRef.current, event.turn_id);
    clearPlaybackUi();
    send({ ...event });
  }));
  const stopWaitingTurn = useCallback((epoch: number, turn: number) => {
    if (!firstSpeech.takeCancelledTurn(epoch, turn)) return false;
    minAcceptedTurnIdRef.current = Math.max(minAcceptedTurnIdRef.current, turn);
    playerRef.current?.stopTurn(turn);
    send({ type: "turn.interrupt", mode_epoch: epoch, turn_id: turn });
    return true;
  }, [firstSpeech, send]);
  const interrupt = useCallback(() => {
    if (!isControllerRef.current) return;
    const epoch = epochRef.current;
    if (firstSpeech.interrupt(epoch)) {
      performanceTrack.cancel();
      stopWaitingTurn(epoch, Math.max(lastKnownTurnIdRef.current, playerRef.current?.currentTurnId ?? 0));
    } else {
      performanceTrack.manualInterrupt(epoch);
    }
  }, [firstSpeech, stopWaitingTurn, performanceTrack]);
  useEffect(() => {
    const keydown = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !event.repeat && !event.isComposing) interrupt();
    };
    window.addEventListener("keydown", keydown);
    return () => window.removeEventListener("keydown", keydown);
  }, [interrupt]);

  const purgePrivateUi = useCallback(() => {
    clearPlaybackUi();
    setMessages((prev) => prev.filter((m) => m.mode === "public"));
    setInput("");
    setTurnError("");
  }, [clearPlaybackUi]);

  const sendText = useCallback((value: string, epoch: number) => {
    const text = value.trim();
    if (!text || epoch !== epochRef.current) return false;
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
    playerRef.current?.unlock();
    if (!send({ type: "user.message", text, mode_epoch: epoch })) return false;
    firstSpeech.start(epoch, invalidatedFloor);
    performanceTrack.waitForSpeech();
    const mode = modeRef.current;
    setMessages((prev) => [...prev, { id: crypto.randomUUID(), role: "user", text, mode }]);
    return true;
  }, [send, clearPlaybackUi, interrupt, performanceTrack, firstSpeech]);

  const speech = useHoldSpeech(sendText);
  const startSpeech = () => {
    if (modeRef.current === "private" && !isControllerRef.current) return;
    interrupt();
    performanceTrack.listen();
    speech.start(epochRef.current, modeRef.current === "private");
  };
  useLayoutEffect(() => {
    holdingSpeech.current = speech.holding;
    if (speech.holding) interactionTick.current++;
  }, [speech.holding]);
  const cancelSpeech = speech.cancel;

  const endObject = useCallback(() => {
    const obs = observation.current;
    if (!obs) return;
    observation.current = null;
    if (obs.turnId !== undefined && performanceTrack.stopTurn({ mode_epoch: obs.epoch, turn_id: obs.turnId })) {
      clearPlaybackUi();
    }
    send({ type: "obs.end", mode_epoch: obs.epoch, obs_id: obs.id });
    gazeRef.current = { x: 0, y: 0, leanIn: 0, glanceMode: "user" };
  }, [send, performanceTrack, clearPlaybackUi]);

  const beginObject = useCallback((label: string, jpeg: string) => {
    if (modeRef.current !== "private") return;
    endObject();
    const id = crypto.randomUUID();
    const epoch = epochRef.current;
    const tag = { obs_id: id, mode_epoch: epoch, label };
    if (!send({ type: "obs.begin", ...tag })) return;
    observation.current = { id, epoch, fromCamera: !!jpeg };
    send({ type: "obs.frame", ...tag, crop_b64: jpeg });
    return id;
  }, [send, endObject]);

  const triggerPrivacyCut = useCallback((bystanderX: number) => {
    if (modeRef.current !== "private") return;
    const epoch = epochRef.current;
    modeRef.current = "public";
    epochRef.current = epoch + 1;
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
  }, [cancelSpeech, endObject, purgePrivateUi, send, performanceTrack]);

  const { videoRef, state: faceState, objectVisible, enabled: cameraEnabled, startCamera, stopCamera } = useFacePresence({
    modeRef,
    epochRef,
    mirrored,
    onBystanderEnter: triggerPrivacyCut,
    onObjectBegin: beginObject,
    onObjectEnd: endObject,
  });

  // Update gaze target smoothly from live webcam face coordinates (with optional 3-point calibration)
  useEffect(() => {
    if (faceState.bystanderX !== null) {
      const mapped = applyGazeCalibration(faceState.bystanderX, 0.05, calibration);
      gazeRef.current = {
        ...gazeRef.current,
        x: mapped.x,
        y: 0.05,
        leanIn: 0,
        glanceMode: "bystander",
      };
    } else if (faceState.object && modeRef.current === "private") {
      const mapped = applyGazeCalibration(faceState.object.x, faceState.object.y, calibration);
      gazeRef.current = { ...mapped, leanIn: 0.85, glanceMode: "object" };
    } else if (!observation.current) {
      const mapped = applyGazeCalibration(faceState.primaryX, faceState.primaryY, calibration);
      gazeRef.current = {
        ...gazeRef.current,
        x: mapped.x,
        y: mapped.y,
        leanIn: 0,
        glanceMode: "user",
      };
    }
  }, [faceState, calibration]);

  // Connect WebSocket & PCM Player
  useEffect(() => {
    const player = new PcmPlayer(
      (ack) => {
        send({ type: "playback.ack", ...ack });
        // Only commit assistant sentence to chat log AFTER full playback is confirmed (matches backend spoken ledger)
        if (ack.status !== "spoken") return;
        const key = `${ack.mode_epoch}-${ack.turn_id}-${ack.segment_id}`;
        const seg = pendingSegmentsRef.current.get(key);
        if (!seg || ack.mode_epoch !== epochRef.current || seg.mode !== modeRef.current) return;
        pendingSegmentsRef.current.delete(key);
        if (!player.isPlaying) {
          performanceTrack.endPhrase(ack);
          setSpeaking(false);
        }
        setMessages((prev) =>
          prev.some((m) => m.id === key)
            ? prev
            : [...prev, { id: key, role: "assistant", text: seg.text, mode: seg.mode }]
        );
      },
      (epoch, turnId, segmentId, startTime) => {
        // Live subtitle tracks the currently speaking segment, without prematurely committing to chat log
        const key = `${epoch}-${turnId}-${segmentId}`;
        const seg = pendingSegmentsRef.current.get(key);
        if (!seg || epoch !== epochRef.current || seg.mode !== modeRef.current) return;
        firstSpeech.clear();
        performanceTrack.phrase({ mode_epoch: epoch, turn_id: turnId }, seg.mode, seg.text, startTime);
        setSpeaking(true);
        setLiveSubtitle(seg.text);
      },
      (blocked) => setAudioBlocked(blocked)
    );
    playerRef.current = player;

    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    // Never pass control_token in the WS URL query string; authenticate in-band after connect
    const ws = new WebSocket(`${proto}://${window.location.host}/ws`);
    wsRef.current = ws;

    ws.onopen = () => {
      setConnected(true);
      const savedToken = readTabControlToken();
      if (savedToken) {
        ws.send(JSON.stringify({ type: "control.auth", control_token: savedToken }));
      }
    };
    ws.onclose = () => {
      isControllerRef.current = false;
      cancelSpeech();
      endObject();
      performanceTrack.cancel(epochRef.current);
      player.instantPrivacyCutoff();
      purgePrivateUi();
      setConnected(false);
    };
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "mode.state") {
        if (typeof msg.control_token === "string" && msg.control_token) {
          saveTabControlToken(msg.control_token);
        }
        if (typeof msg.turn_id === "number" && msg.turn_id > lastKnownTurnIdRef.current) {
          lastKnownTurnIdRef.current = msg.turn_id;
        }
        const prevIsCtrl = isControllerRef.current;
        const nextIsCtrl = typeof msg.is_controller === "boolean" ? msg.is_controller : prevIsCtrl;
        if (shouldDemoteController({ prevIsController: prevIsCtrl, nextIsController: nextIsCtrl, nextMode: msg.mode })) {
          const floor = Math.max(minAcceptedTurnIdRef.current, lastKnownTurnIdRef.current, player.currentTurnId);
          minAcceptedTurnIdRef.current = floor;
          performanceTrack.cancel();
          player.stopActive(floor);
          cancelSpeech();
          endObject();
          purgePrivateUi();
        }
        isControllerRef.current = nextIsCtrl;
        if (msg.mode_epoch < epochRef.current) {
          setSnapshot((prev) => ({ ...prev, is_controller: nextIsCtrl }));
          return;
        }
        interactionTick.current++;
        const modeChanged = modeRef.current !== msg.mode || epochRef.current !== msg.mode_epoch;
        if (modeChanged) {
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
        if (nextIsCtrl) stopWaitingTurn(msg.mode_epoch, msg.turn_id);
        setSnapshot(msg);
        return;
      }
      if (msg.type === "turn.stage") {
        if (firstSpeech.onStage(msg, {
          epoch: epochRef.current, mode: modeRef.current, controller: isControllerRef.current,
          turnFloor: minAcceptedTurnIdRef.current, lastTurn: lastKnownTurnIdRef.current,
        }, stopWaitingTurn)) lastKnownTurnIdRef.current = msg.turn_id;
        return;
      }
      if (msg.type === "control.denied") {
        if (msg.action === "user.message") { firstSpeech.clear(); performanceTrack.listen(); }
        setTurnError(
          msg.reason === "controller_online"
            ? "已有在线主控标签页正在运行，当前标签页保持旁观状态。"
            : "当前标签页为非主控连接，仅支持观看公开对话或触发紧急避嫌切公开。"
        );
        return;
      }
      if (msg.type === "turn.interrupted") {
        if (msg.mode_epoch === epochRef.current && performanceTrack.stopTurn(msg)) {
          minAcceptedTurnIdRef.current = Math.max(minAcceptedTurnIdRef.current, msg.turn_id);
          clearPlaybackUi();
        }
        return;
      }
      if (msg.type === "turn.error") {
        const errTurnId = typeof msg.turn_id === "number" ? msg.turn_id : 0;
        const activeTurnId = player.currentTurnId;
        if (
          msg.mode_epoch !== epochRef.current ||
          (errTurnId > 0 && errTurnId <= minAcceptedTurnIdRef.current) ||
          (errTurnId > 0 && activeTurnId > errTurnId)
        ) {
          return;
        }
        const floor = Math.max(minAcceptedTurnIdRef.current, errTurnId, activeTurnId);
        minAcceptedTurnIdRef.current = floor;
        performanceTrack.cancel();
        player.stopActive(floor);
        clearPlaybackUi();
        setTurnError(`模型或语音调用失败：${msg.error}`);
        return;
      }
      if (msg.mode_epoch !== epochRef.current || (msg.obs_id && msg.obs_id !== observation.current?.id)) return;
      if (
        (msg.type === "segment.begin" || msg.type === "audio.chunk" || msg.type === "segment.end") &&
        ((modeRef.current === "private" && !isControllerRef.current) ||
          (typeof msg.turn_id === "number" && msg.turn_id <= minAcceptedTurnIdRef.current))
      ) {
        return;
      }
      interactionTick.current++;
      if (msg.type === "segment.begin") {
        if (msg.mode !== modeRef.current) return;
        if (!msg.obs_id && stopWaitingTurn(msg.mode_epoch, msg.turn_id)) return;
        if (typeof msg.turn_id === "number" && msg.turn_id > lastKnownTurnIdRef.current) {
          lastKnownTurnIdRef.current = msg.turn_id;
        }
        if (msg.obs_id && observation.current) observation.current.turnId = msg.turn_id;
        const ok = player.beginSegment(msg.mode_epoch, msg.turn_id, msg.segment_id, msg.text);
        if (!ok) return;
        const key = `${msg.mode_epoch}-${msg.turn_id}-${msg.segment_id}`;
        pendingSegmentsRef.current.set(key, { text: msg.text, mode: msg.mode });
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
        if (!obs || obs.id !== msg.obs_id || modeRef.current !== "private" || (obs.fromCamera && !objectVisible.current)) return;
        ws.send(
          JSON.stringify({
            type: "obs.accept",
            obs_id: msg.obs_id,
            mode_epoch: msg.mode_epoch,
          })
        );
      }
    };

    return () => {
      firstSpeech.clear();
      ws.onclose = null;
      ws.onmessage = null;
      performanceTrack.cancel();
      player.dispose();
      playerRef.current = null;
      ws.close();
    };
  }, [cancelSpeech, endObject, objectVisible, purgePrivateUi, send, performanceTrack, clearPlaybackUi, firstSpeech, stopWaitingTurn]);

  const sendMessage = (textOverride?: string) => {
    if (sendText(textOverride ?? input, epochRef.current) && !textOverride) setInput("");
  };

  // When camera is enabled, require fresh consecutive single-face confirmation (rejects frozen frames)
  const isController = snapshot.is_controller !== false;
  const freshSingleFace = isFreshSingleFace(faceState);
  const canResumePrivate = connected && isController && (cameraEnabled ? freshSingleFace : true);

  const handleResumePrivate = () => {
    if (!canResumePrivate) return;
    playerRef.current?.unlock();
    send({ type: "resume.private", mode_epoch: epochRef.current });
  };

  const handleSimulateMug = () => {
    playerRef.current?.unlock();
    const obsId = beginObject("猫猫杯", "");
    if (!obsId) return;
    gazeRef.current = { x: -0.55, y: -0.05, leanIn: 0.85, glanceMode: "object" };
    window.setTimeout(() => {
      if (observation.current?.id === obsId) endObject();
    }, 3200);
  };

  const handleVrmFile = (file: File) => {
    if (!file.name.toLowerCase().endsWith(".vrm")) return;
    setSource({ format: "vrm", url: URL.createObjectURL(file), name: file.name });
  };
  useEffect(() => () => { if (source.url.startsWith("blob:")) URL.revokeObjectURL(source.url); }, [source]);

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
    if (!faceState.cameraOn || faceState.faceCount !== 1) {
      setCalError("请先打开摄像头，并确保画面中只有你 1 张脸。");
      return;
    }
    setCalError("");
    if (calStep === 0) {
      setCalDraft({ leftX: faceState.primaryX });
      setCalStep(1);
    } else if (calStep === 1) {
      setCalDraft((prev) => ({ ...prev, centerX: faceState.primaryX, centerY: faceState.primaryY }));
      setCalStep(2);
    } else if (calStep === 2) {
      const candidate: GazeCalibration = {
        leftX: calDraft.leftX ?? -0.5,
        centerX: calDraft.centerX ?? 0,
        rightX: faceState.primaryX,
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
  const calibratedPrimary = applyGazeCalibration(faceState.primaryX, faceState.primaryY, calibration);

  const readInteraction = useCallback(() => ({
    tick: interactionTick.current,
    active: performanceTrack.waiting || holdingSpeech.current || !!observation.current || modeRef.current === "public" || !!playerRef.current?.isPlaying,
    mouth: playerRef.current?.getMouthFrame() ?? 0,
  }), [performanceTrack]);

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
    : "思考中…";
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
      className="app-shell"
      onPointerDown={() => playerRef.current?.unlock()}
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
        waitingForSpeech={waitingForSpeech}
      />

      {/* Top minimal bar */}
      <header className="top-bar">
        <div className="pill-group">
          <span className={`mode-pill ${snapshot.mode}`}>
            {snapshot.mode === "private" ? "私聊模式" : "公开保护模式（已清空私密界面）"}
          </span>
          <span className="meta-pill">
            {connected ? "已连后端" : "未连接"} · epoch #{snapshot.mode_epoch} ·{" "}
            {snapshot.provider_mode}
          </span>
          {snapshot.last_cut_ms !== null && (
            <span className="meta-pill">本地调度：{snapshot.last_cut_ms} ms</span>
          )}
          {connected && !isController && (
            <span className="meta-pill">旁观连接（仅主控可私聊/恢复）</span>
          )}
        </div>

        <div className="action-group">
          {!cameraEnabled ? (
            <button onClick={() => void startCamera()}>打开摄像头</button>
          ) : (
            <button onClick={stopCamera}>关闭摄像头 ({faceState.faceCount} 人)</button>
          )}
          <button aria-pressed={mirrored} onClick={toggleMirrored}>镜像翻转：{mirrored ? "开" : "关"}</button>
          <button aria-pressed={calStep !== null || !!calibration} onClick={openCalibration}>
            {calibration ? "视线已校准" : "视线校准"}
          </button>
          {hasLocalMmd && (
            <button aria-pressed={source === localMmd} onClick={() => setSource(localMmd)}>鸣潮 · 莉莉</button>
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
          <button onClick={() => setInspectOpen((v) => !v)}>
            {inspectOpen ? "收起状态条" : "展开状态条"}
          </button>
        </div>
      </header>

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
                ? `当前人脸 ${faceState.faceCount} · raw=(${faceState.primaryX}, ${faceState.primaryY})`
                : "摄像头未开启"}
            </span>
          </div>
          <div className="calibrate-actions">
            <button
              type="button"
              className="primary-btn"
              disabled={!faceState.cameraOn || faceState.faceCount !== 1}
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
        <aside className="inspect-panel">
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
        </aside>
      )}

      {/* Webcam PiP preview */}
      <div className={`cam-pip ${faceState.cameraOn || faceState.error ? "active" : ""}`}>
        <video ref={videoRef} muted playsInline className={mirrored ? "mirrored" : undefined} />
        {faceState.cameraOn && (
          <div className="cam-caption">
            人脸：{faceState.faceCount} · x={calibratedPrimary.x}
          </div>
        )}
        {faceState.error && <div className="cam-error">{faceState.error}</div>}
      </div>

      {/* Bottom interaction dock */}
      <footer className="chat-dock">
        <div className="quick-actions">
          {snapshot.mode === "private" ? (
            <>
              <button
                onClick={() =>
                  sendMessage("我想给室友挑个生日杯，她特别喜欢猫，预算200元以内，帮我参谋一下。")
                }
              >
                演示：聊生日猫猫杯
              </button>
              <button onClick={handleSimulateMug} disabled={cameraEnabled || snapshot.provider_mode !== "replay"}>
                演示：举杯凑近看
              </button>
              <button className="warn-btn" onClick={() => triggerPrivacyCut(0.65)}>
                模拟室友探头（立刻停声切公开）
              </button>
            </>
          ) : (
            <>
              <button onClick={() => sendMessage("咦，你们刚才在聊什么呀？")}>
                模拟室友追问“刚才聊什么”
              </button>
              <button
                className="primary-btn"
                disabled={!canResumePrivate}
                title={
                  cameraEnabled && !freshSingleFace
                    ? faceState.cameraStale
                      ? "摄像头画面已冻结或无新鲜帧，请检查画面或关闭摄像头后手动确认"
                      : "摄像头开启时需连续检测到仅本人 1 张脸才可恢复私聊"
                    : undefined
                }
                onClick={handleResumePrivate}
              >
                {cameraEnabled
                  ? faceState.cameraStale
                    ? "摄像头画面未刷新 · 暂不可恢复"
                    : freshSingleFace
                      ? "已连续确认仅你 1 人 · 点“接着聊”"
                      : faceState.faceCount === 1
                        ? "正在连续确认单人画面..."
                        : `需仅本人 1 人入镜才可恢复（当前 ${faceState.faceCount} 人）`
                  : "手动演示 · 确认无人后点“接着聊”"}
              </button>
            </>
          )}
        </div>

        <div className="chat-log" ref={chatLogRef} role="log" aria-label="聊天记录">
          {visibleMessages.map((m) => (
            <div key={m.id} className={`bubble ${m.role}`}>
              <span className="bubble-role">{m.role === "user" ? "你" : "她"}</span>
              <span>{m.text}</span>
            </div>
          ))}
        </div>

        <form
          className="chat-form"
          onSubmit={(e) => {
            e.preventDefault();
            sendMessage();
          }}
        >
          <input
            value={input}
            onChange={(e) => { if (!waitingForSpeech) performanceTrack.listen(); interactionTick.current++; setInput(e.target.value); }}
            onCompositionUpdate={() => { if (!waitingForSpeech) performanceTrack.listen(); interactionTick.current++; }}
            placeholder={
              snapshot.mode === "private"
                ? "私聊输入（按回车发送，播报中探头会立刻停声）..."
                : "公开模式输入（私密记忆已隔离）..."
            }
          />
          {(speaking || waitingForSpeech) && isController && <button type="button" className="warn-btn" onClick={interrupt} title="Esc">打断</button>}
          <button
            type="button"
            className="hold-speech"
            disabled={!speech.supported || !connected || (snapshot.mode === "private" && !isController)}
            aria-pressed={speech.holding}
            title={speech.supported ? (snapshot.mode === "private" ? "使用设备上的中文语音识别" : "按住录音，松开发送") : "浏览器不支持语音识别，请使用文字"}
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
          <button type="submit" className="primary-btn" disabled={!connected || (snapshot.mode === "private" && !isController)}>
            发送
          </button>
        </form>
        {audioBlocked && (
          <div role="status" className="cam-error">
            浏览器暂停了音频播放，请点击页面任意位置解锁声音后同步出声与字幕。
          </div>
        )}
        {turnError && <div role="alert" className="cam-error">{turnError}</div>}
        {speech.error && <div role="status" className="cam-error">{speech.error}</div>}
        <div className="credit-line">
          <span>默认 VRM 模型：Seed-san © VirtualCast, Inc.</span>
          <a href="https://vrm.dev/licenses/1.0/" target="_blank" rel="noreferrer">VRM License 1.0</a>
          <a href="/ASSETS_CREDITS.md" target="_blank" rel="noreferrer">素材许可说明</a>
        </div>
      </footer>
    </div>
  );
}
