const TARGET_RATE = 16000;
const HEADER_BYTES = 44;
const MAX_SAMPLES = (10 * 1024 * 1024 - HEADER_BYTES) / 2;

export function canRecordWav(): boolean {
  const { hostname, protocol } = window.location;
  return (protocol === "http:" || protocol === "https:") && ["localhost", "127.0.0.1", "[::1]"].includes(hostname)
    && typeof window.AudioContext === "function" && typeof navigator.mediaDevices?.getUserMedia === "function";
}

/** One press owns its microphone, audio graph and PCM until release or cancellation. */
export class WavRecorder {
  private closed = false;
  private context: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private source: MediaStreamAudioSourceNode | null = null;
  private processor: ScriptProcessorNode | null = null;
  private mute: GainNode | null = null;
  private chunks: Int16Array[] = [];
  private samples = 0;
  // Fraction of one output sample accumulated across native-rate callback boundaries.
  private weight = 0;
  private sum = 0;

  async start(onStarted: () => void, onError: (reason: string) => void) {
    const fail = (reason: string) => {
      if (this.closed) return;
      this.cancel();
      onError(reason);
    };
    try {
      const context = new window.AudioContext();
      this.context = context;
      // Resume during the original user gesture; permission can resolve much later.
      const running = context.state === "running" ? Promise.resolve() : context.resume();
      const access = navigator.mediaDevices.getUserMedia({ audio: { channelCount: { ideal: 1 } }, video: false })
        .then(stream => {
          if (this.closed) {
            for (const track of stream.getTracks()) track.stop();
          } else {
            this.stream = stream;
            for (const track of stream.getAudioTracks()) track.onended = () => fail("audio-ended");
          }
        });
      await Promise.all([running, access]);
      if (this.closed || !this.stream) return;
      this.source = context.createMediaStreamSource(this.stream);
      this.processor = context.createScriptProcessor(2048, 1, 1);
      this.mute = context.createGain();
      this.mute.gain.value = 0;
      this.processor.onaudioprocess = event => {
        if (this.closed || context.state !== "running") return;
        const first = this.samples === 0;
        if (!this.append(event.inputBuffer)) { fail("audio-too-large"); return; }
        if (first && this.samples > 0) onStarted();
      };
      this.source.connect(this.processor);
      this.processor.connect(this.mute);
      this.mute.connect(context.destination);
    } catch (error) {
      const name = error instanceof Error ? error.name : "";
      fail(name === "NotAllowedError" || name === "SecurityError" ? "not-allowed" : "audio-failed");
    }
  }

  private append(buffer: AudioBuffer): boolean {
    const rate = buffer.sampleRate;
    if (!Number.isFinite(rate) || rate <= 0 || !buffer.numberOfChannels) return false;
    const count = Math.floor((this.weight + buffer.length * TARGET_RATE) / rate);
    if (this.samples + count > MAX_SAMPLES) return false;
    const channels = Array.from({ length: buffer.numberOfChannels }, (_, i) => buffer.getChannelData(i));
    const output = new Int16Array(count);
    let cursor = 0;
    // Average over each 16 kHz sample interval, including intervals split across callbacks.
    for (let i = 0; i < buffer.length; i++) {
      let mono = 0;
      for (const channel of channels) mono += channel[i];
      mono /= channels.length;
      let remaining = TARGET_RATE;
      while (remaining > 0) {
        const part = Math.min(remaining, rate - this.weight);
        this.sum += mono * part;
        this.weight += part;
        remaining -= part;
        if (this.weight === rate) {
          const sample = Math.max(-1, Math.min(1, this.sum / rate));
          output[cursor++] = Math.round(sample * (sample < 0 ? 32768 : 32767));
          this.sum = 0;
          this.weight = 0;
        }
      }
    }
    if (count) this.chunks.push(output);
    this.samples += count;
    return true;
  }

  finish(): ArrayBuffer | null {
    try {
      if (this.closed || !this.samples) return null;
      const wav = new ArrayBuffer(HEADER_BYTES + this.samples * 2);
      const data = new DataView(wav);
      const tag = (pos: number, name: string) => {
        for (let i = 0; i < name.length; i++) data.setUint8(pos + i, name.charCodeAt(i));
      };
      tag(0, "RIFF");
      data.setUint32(4, wav.byteLength - 8, true);
      tag(8, "WAVEfmt ");
      data.setUint32(16, 16, true);
      data.setUint16(20, 1, true);
      data.setUint16(22, 1, true);
      data.setUint32(24, TARGET_RATE, true);
      data.setUint32(28, TARGET_RATE * 2, true);
      data.setUint16(32, 2, true);
      data.setUint16(34, 16, true);
      tag(36, "data");
      data.setUint32(40, this.samples * 2, true);
      let offset = HEADER_BYTES;
      for (const chunk of this.chunks) {
        for (const sample of chunk) {
          data.setInt16(offset, sample, true);
          offset += 2;
        }
      }
      return wav;
    } finally {
      this.cancel();
    }
  }

  cancel() {
    if (this.closed) return;
    this.closed = true;
    if (this.processor) this.processor.onaudioprocess = null;
    for (const node of [this.source, this.processor, this.mute]) node?.disconnect();
    for (const track of this.stream?.getTracks() ?? []) { track.onended = null; track.stop(); }
    if (this.context && this.context.state !== "closed") void this.context.close().catch(() => {});
    this.stream = this.context = this.source = this.processor = this.mute = null;
    for (const chunk of this.chunks) chunk.fill(0);
    this.chunks = [];
    this.samples = this.sum = this.weight = 0;
  }
}
