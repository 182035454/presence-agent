import { useCallback, useEffect, useState } from "react";
import { HoldSpeech, speechRecognizer } from "./HoldSpeech";

export function useHoldSpeech(onSend: (text: string, epoch: number) => void) {
  const [recording] = useState(() => new HoldSpeech());
  const Recognizer = speechRecognizer();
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

  function start(epoch: number, localOnly = false) {
    if (!Recognizer) return;
    setError("");
    if (
      recording.start(
        Recognizer,
        text => onSend(text, epoch),
        reason => {
          setHolding(false);
          setError(`语音识别未完成（${reason}），可改用文字。`);
        },
        () => {
          setHolding(false);
          setError("浏览器语音识别已提前结束，松开即可发送已转写内容。");
        },
        localOnly
      )
    ) {
      setHolding(true);
    }
  }
  return {
    supported: !!Recognizer,
    holding,
    error,
    start,
    release: () => { recording.release(); setHolding(false); },
    cancel,
  };
}
