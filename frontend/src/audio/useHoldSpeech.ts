import { useCallback, useEffect, useState } from "react";
import { hasLocalChinese, HoldSpeech, speechRecognizer } from "./HoldSpeech";

export function useHoldSpeech(onSend: (text: string, epoch: number) => void) {
  const [recording] = useState(() => new HoldSpeech());
  const Recognizer = speechRecognizer();
  const [localSupport, setLocalSupport] = useState<"checking" | "available" | "unavailable">("checking");
  useEffect(() => {
    let active = true;
    let latest = 0;
    const check = async () => {
      const request = ++latest;
      const ok = await hasLocalChinese(Recognizer);
      if (active && request === latest) setLocalSupport(ok ? "available" : "unavailable");
    };
    check();
    window.addEventListener("focus", check);
    return () => { active = false; window.removeEventListener("focus", check); };
  }, [Recognizer]);
  const [holding, setHolding] = useState(false);
  const [error, setError] = useState("");
  const cancel = useCallback(() => {
    recording.cancel();
    setHolding(false);
    setError("");
  }, [recording]);
  useEffect(() => {
    window.addEventListener("blur", cancel);
    return () => { window.removeEventListener("blur", cancel); cancel(); };
  }, [cancel]);

  function start(epoch: number, localOnly = false, onStarted?: () => void) {
    if (!Recognizer || (localOnly && localSupport !== "available")) return;
    setError("");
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
  return {
    supported: !!Recognizer,
    localSupport,
    holding,
    error,
    start,
    release: () => { recording.release(); setHolding(false); },
    cancel,
  };
}
