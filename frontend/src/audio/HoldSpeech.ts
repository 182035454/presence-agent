interface Recognition {
  lang: string; continuous: boolean; interimResults: boolean; processLocally?: boolean;
  onresult: ((event: { results: ArrayLike<{ 0: { transcript: string }; isFinal: boolean }> }) => void) | null;
  onstart: (() => void) | null;
  onend: (() => void) | null;
  onerror: ((event: { error: string }) => void) | null;
  start(): void; stop(): void; abort(): void;
}
type Recognizer = {
  new (): Recognition;
  available?(options: { langs: string[]; processLocally: boolean }): Promise<string>;
};

export async function hasLocalChinese(Recognizer?: Recognizer): Promise<boolean> {
  if (!Recognizer?.available) return false;
  try {
    return await Recognizer.available({ langs: ["zh-CN"], processLocally: true }) === "available"
      && "processLocally" in new Recognizer();
  } catch {
    return false;
  }
}

export function speechRecognizer(): Recognizer | undefined {
  const browser = window as Window & { SpeechRecognition?: Recognizer; webkitSpeechRecognition?: Recognizer };
  return browser.SpeechRecognition ?? browser.webkitSpeechRecognition;
}

export class HoldSpeech {
  private active: { engine: Recognition; release(): void; discard(): void } | null = null;

  get busy() { return this.active !== null; }

  start(
    Recognizer: Recognizer,
    send: (text: string) => void,
    fail: (reason: string) => void,
    onEndedEarly?: () => void,
    localOnly = false,
    onStarted?: () => void
  ) {
    if (this.active) return false;
    let engine: Recognition;
    try { engine = new Recognizer(); }
    catch { fail("无法打开语音识别"); return false; }
    if (localOnly) {
      if (!("processLocally" in engine)) { fail("缺少本地中文识别，请使用文字"); return false; }
      engine.processLocally = true;
    }
    let released = false, ended = false, started = false, text = "";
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
      const final = text.trim();
      text = "";
      if ((!onStarted || started) && final) send(final);
    };
    this.active = {
      engine,
      discard() { clearTimer(); text = ""; },
      release() {
        if (released) return;
        released = true;
        if (ended) {
          finish();
        } else {
          try { engine.stop(); } catch { ended = true; finish(); return; }
          if (ended) return;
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
    engine.onstart = () => {
      if (this.active?.engine !== engine || started || released || ended) return;
      started = true;
      onStarted?.();
    };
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
      this.active.discard();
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
    active?.discard();
    try { active?.engine.abort(); } catch { /* The browser may already have closed the recognizer. */ }
  }
}
