import { useCallback, useEffect, useRef, useState } from "react";
import { hasLocalChinese, HoldSpeech, speechRecognizer } from "./HoldSpeech";
import { canRecordWav, WavRecorder } from "./WavRecorder";

export interface LocalSttOptions {
  localSttReady: boolean;
  getControlToken: () => string;
}

interface LocalPress {
  recorder: WavRecorder;
  abort: AbortController;
  epoch: number;
  token: string;
  getControlToken: () => string;
  audio: ArrayBuffer | null;
}

export function useHoldSpeech(onSend: (text: string, epoch: number) => void, localStt?: LocalSttOptions) {
  const [recording] = useState(() => new HoldSpeech());
  const local = useRef<LocalPress | null>(null);
  const browserNextPress = useRef(false);
  const Recognizer = speechRecognizer();
  const serverReady = localStt?.localSttReady === true && canRecordWav();
  const [browserLocal, setBrowserLocal] = useState<"checking" | "available" | "unavailable">("checking");
  useEffect(() => {
    let active = true;
    let latest = 0;
    const check = async () => {
      const request = ++latest;
      const ok = await hasLocalChinese(Recognizer);
      if (active && request === latest) setBrowserLocal(ok ? "available" : "unavailable");
    };
    check();
    window.addEventListener("focus", check);
    return () => { active = false; window.removeEventListener("focus", check); };
  }, [Recognizer]);
  const [holding, setHolding] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [error, setError] = useState("");
  const discardLocal = useCallback(() => {
    const press = local.current;
    local.current = null;
    if (!press) return;
    setTranscribing(false);
    press.abort.abort();
    press.recorder.cancel();
    if (press.audio) new Uint8Array(press.audio).fill(0);
    press.audio = null;
    press.token = "";
  }, []);
  const cancel = useCallback(() => {
    discardLocal();
    recording.cancel();
    browserNextPress.current = false;
    setHolding(false);
    setError("");
  }, [recording, discardLocal]);
  useEffect(() => {
    if (!serverReady && local.current) cancel();
  }, [serverReady, cancel]);
  useEffect(() => {
    window.addEventListener("blur", cancel);
    return () => { window.removeEventListener("blur", cancel); cancel(); };
  }, [cancel]);

  function start(epoch: number, localOnly = false, onStarted?: () => void) {
    if (recording.busy || (local.current && !local.current.audio)) return;
    if (local.current) discardLocal(); // A new press supersedes a pending transcription.
    setError("");
    const preferBrowser = browserNextPress.current && browserLocal === "available";
    browserNextPress.current = false;
    if (localOnly && serverReady && localStt && !preferBrowser) {
      const token = localStt.getControlToken();
      if (token) {
        const press: LocalPress = { recorder: new WavRecorder(), abort: new AbortController(),
          token, epoch, getControlToken: localStt.getControlToken, audio: null };
        local.current = press;
        void press.recorder.start(() => {
          if (local.current !== press) return;
          if (press.getControlToken() !== press.token) { cancel(); return; }
          setHolding(true);
          onStarted?.();
        }, reason => {
          if (local.current !== press) return;
          discardLocal();
          setHolding(false);
          setError(reason === "not-allowed" ? "麦克风权限未开启，可改用文字。"
            : reason === "audio-too-large" ? "录音超过 10 MiB，请分段重录。" : "录音未能完成，可改用文字。");
        });
        return;
      }
    }
    if (!Recognizer || (localOnly && browserLocal !== "available")) return;
    recording.start(
      Recognizer,
      text => onSend(text, epoch),
      reason => {
        setHolding(false);
        const reasonText = reason === "not-allowed" || reason === "service-not-allowed" ? "麦克风权限未开启"
          : reason === "no-speech" ? "没有听到声音" : "语音识别未能完成";
        setError(`${reasonText}，可改用文字。`);
      },
      () => {
        setHolding(false);
        setError("浏览器语音识别已提前结束，松开即可发送已转写内容。");
      },
      localOnly,
      () => { setHolding(true); onStarted?.(); }
    );
  }

  async function transcribe(press: LocalPress) {
    try {
      const response = await fetch(`/api/stt/transcribe?mode_epoch=${press.epoch}`, {
        method: "POST", headers: { "Content-Type": "audio/wav", "X-Control-Token": press.token },
        body: press.audio, signal: press.abort.signal, credentials: "omit",
        mode: "same-origin", redirect: "error", cache: "no-store",
      });
      if (local.current !== press) return;
      if (!response.ok) throw new Error();
      const result = await response.json();
      if (local.current === press && press.getControlToken() === press.token && result?.mode_epoch === press.epoch
          && typeof result.text === "string" && result.text.trim()) {
        onSend(result.text.trim(), press.epoch);
      }
    } catch {
      if (local.current === press) {
        browserNextPress.current = browserLocal === "available";
        setError(browserNextPress.current ? "本机转写失败，再按一次可用浏览器本机识别。" : "本机转写失败，可改用文字。");
      }
    } finally {
      if (local.current === press) discardLocal();
    }
  }

  function release() {
    setHolding(false);
    const press = local.current;
    if (!press) { recording.release(); return; }
    if (press.audio) return;
    if (press.getControlToken() !== press.token) { cancel(); return; }
    press.audio = press.recorder.finish();
    if (!press.audio) { discardLocal(); return; }
    setTranscribing(true);
    void transcribe(press);
  }

  return {
    supported: !!Recognizer || serverReady,
    browserSupported: !!Recognizer,
    localSupport: serverReady ? "available" as const : browserLocal,
    holding,
    transcribing,
    error,
    start,
    release,
    cancel,
  };
}
