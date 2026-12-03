interface Recognition {
  lang: string; continuous: boolean; interimResults: boolean; processLocally?: boolean;
  onresult: ((event: { results: ArrayLike<{ 0: { transcript: string }; isFinal: boolean }> }) => void) | null;
  onend: (() => void) | null;
  onerror: ((event: { error: string }) => void) | null;
  start(): void; stop(): void; abort(): void;
}
type Recognizer = new () => Recognition;

export function speechRecognizer(): Recognizer | undefined {
  const browser = window as Window & { SpeechRecognition?: Recognizer; webkitSpeechRecognition?: Recognizer };
  return browser.SpeechRecognition ?? browser.webkitSpeechRecognition;
}

export class HoldSpeech {
  private active: { engine: Recognition; release(): void; clearTimer(): void } | null = null;

  start(
    Recognizer: Recognizer,
    send: (text: string) => void,
    fail: (reason: string) => void,
    onEndedEarly?: () => void,
    localOnly = false
  ) {
    if (this.active) return false;
    const engine = new Recognizer();
    if (localOnly) {
      if (!("processLocally" in engine)) { fail("缺少本地中文识别，请使用文字"); return false; }
      engine.processLocally = true;
    }
    let released = false, ended = false, text = "";
    let releaseTimer: ReturnType<typeof setTimeout> | null = null;
    const clearTimer = () => {
      if (releaseTimer !== null) {
        clearTimeout(releaseTimer);
        releaseTimer = null;
      }
    };
    const finish = () => {
      if (this.active?.engine !== engine || !released || !ended) return;
      clearTimer();
      this.active = null;
      if (text.trim()) send(text.trim());
    };
    this.active = {
      engine,
      clearTimer,
      release() {
        if (released) return;
        released = true;
        if (ended) {
          finish();
        } else {
          engine.stop();
          // Guard against browser engines that never emit onend after stop()
          releaseTimer = setTimeout(() => {
            if (this.engine !== engine) return;
            ended = true;
            finish();
          }, 1500);
        }
      },
    };
    engine.lang = "zh-CN";
    engine.continuous = true;
    engine.interimResults = false;
    engine.onresult = event => {
      if (this.active?.engine === engine) {
        text = Array.from(event.results).filter(r => r.isFinal).map(r => r[0].transcript).join("");
      }
    };
    engine.onend = () => {
      ended = true;
      if (!released && this.active?.engine === engine) {
        onEndedEarly?.();
      }
      finish();
    };
    engine.onerror = event => {
      if (this.active?.engine !== engine) return;
      clearTimer();
      this.active = null;
      fail(event.error);
    };
    try { engine.start(); return true; }
    catch { clearTimer(); this.active = null; fail("无法启动麦克风"); return false; }
  }

  release() { this.active?.release(); }

  cancel() {
    const active = this.active;
    this.active = null;
    active?.clearTimer();
    active?.engine.abort();
  }
}
