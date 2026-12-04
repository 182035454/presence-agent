export const MIC_RATE = 16000;
const HEADER_BYTES = 44;
const MAX_SAMPLES = (10 * 1024 * 1024 - HEADER_BYTES) / 2;

export function canRecordWav(): boolean {
  const { hostname, protocol } = window.location;
  return (protocol === "http:" || protocol === "https:") && ["localhost", "127.0.0.1", "[::1]"].includes(hostname)
    && typeof window.AudioContext === "function" && typeof navigator.mediaDevices?.getUserMedia === "function";
}

export function postLocalWav(audio: ArrayBuffer, epoch: number, token: string, signal: AbortSignal, mode: "private" | "public" = "private") {
  const url = "/api/stt/transcribe?mode_epoch=" + epoch + (mode === "public" ? "&mode=public" : "");
  return fetch(url, {
    method: "POST", headers: { "Content-Type": "audio/wav", "X-Control-Token": token },
    body: audio, signal, credentials: "omit", mode: "same-origin", redirect: "error", cache: "no-store",
  });
}

export function encodePcm16Wav(chunks: readonly Float32Array[]): ArrayBuffer {
  const count = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
  const wav = new ArrayBuffer(HEADER_BYTES + count * 2);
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
  data.setUint32(24, MIC_RATE, true);
  data.setUint32(28, MIC_RATE * 2, true);
  data.setUint16(32, 2, true);
  data.setUint16(34, 16, true);
  tag(36, "data");
  data.setUint32(40, count * 2, true);
  let offset = HEADER_BYTES;
  for (const chunk of chunks) {
    for (const sample of chunk) {
      const x = Math.max(-1, Math.min(1, sample));
      data.setInt16(offset, Math.round(x * (x < 0 ? 32768 : 32767)), true);
      offset += 2;
    }
  }
  return wav;
}

/** A press stores bounded PCM; a continuous listener consumes it as it arrives. */
export class WavRecorder {
  private closed = false;
  private context: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private source: MediaStreamAudioSourceNode | null = null;
  private processor: ScriptProcessorNode | null = null;
  private worklet: AudioWorkletNode | null = null;
  private mute: GainNode | null = null;
  private chunks: Float32Array[] = [];
  private samples = 0;
  // Fraction of one output sample accumulated across native-rate callback boundaries.
  private weight = 0;
  private sum = 0;

  async start(onStarted: () => void, onError: (reason: string) => void, onSamples?: (pcm: Float32Array) => void) {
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
      const access = navigator.mediaDevices.getUserMedia({ audio: {
        channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true,
      }, video: false })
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
      let started = false;
      const consume = (channels: readonly Float32Array[], rate: number) => {
        if (this.closed || context.state !== "running") return;
        const pcm = this.resample(channels, rate);
        if (!pcm.length) return;
        if (!onSamples) {
          if (this.samples + pcm.length > MAX_SAMPLES) { fail("audio-too-large"); return; }
          this.chunks.push(pcm);
          this.samples += pcm.length;
        }
        if (!started) { started = true; onStarted(); }
        if (!this.closed) onSamples?.(pcm);
      };
      this.source = context.createMediaStreamSource(this.stream);
      this.mute = context.createGain();
      this.mute.gain.value = 0;
      let input: AudioNode | null = null;
      if (onSamples && context.audioWorklet && typeof AudioWorkletNode !== "undefined") {
        try {
          await context.audioWorklet.addModule(new URL("./micFrames.worklet.js?no-inline", import.meta.url));
          if (this.closed) return;
          this.worklet = new AudioWorkletNode(context, "presence-mic", {
            channelCount: 1, channelCountMode: "explicit", outputChannelCount: [1],
          });
          this.worklet.port.onmessage = ({ data }) => consume([data], context.sampleRate);
          this.worklet.onprocessorerror = () => fail("audio-failed");
          input = this.worklet;
        } catch { if (this.closed) return; }
      }
      if (!input) {
        this.processor = context.createScriptProcessor(onSamples ? 512 : 2048, 1, 1);
        this.processor.onaudioprocess = ({ inputBuffer: b }) =>
          consume(Array.from({ length: b.numberOfChannels }, (_, i) => b.getChannelData(i)), b.sampleRate);
        input = this.processor;
      }
      this.source.connect(input);
      input.connect(this.mute);
      this.mute.connect(context.destination);
    } catch (error) {
      const name = error instanceof Error ? error.name : "";
      fail(name === "NotAllowedError" || name === "SecurityError" ? "not-allowed" : "audio-failed");
    }
  }

  private resample(channels: readonly Float32Array[], rate: number): Float32Array {
    if (!Number.isFinite(rate) || rate <= 0 || !channels.length) return new Float32Array(0);
    const count = Math.floor((this.weight + channels[0].length * MIC_RATE) / rate);
    const output = new Float32Array(count);
    let cursor = 0;
    // Average over each 16 kHz sample interval, including intervals split across callbacks.
    for (let i = 0; i < channels[0].length; i++) {
      let mono = 0;
      for (const channel of channels) mono += channel[i];
      mono /= channels.length;
      let remaining = MIC_RATE;
      while (remaining > 0) {
        const part = Math.min(remaining, rate - this.weight);
        this.sum += mono * part;
        this.weight += part;
        remaining -= part;
        if (this.weight === rate) {
          const sample = Math.max(-1, Math.min(1, this.sum / rate));
          output[cursor++] = Number.isFinite(sample) ? sample : 0;
          this.sum = 0;
          this.weight = 0;
        }
      }
    }
    return output;
  }

  finish(): ArrayBuffer | null {
    try {
      if (this.closed || !this.samples) return null;
      return encodePcm16Wav(this.chunks);
    } finally {
      this.cancel();
    }
  }

  cancel() {
    if (this.closed) return;
    this.closed = true;
    if (this.processor) this.processor.onaudioprocess = null;
    if (this.worklet) {
      this.worklet.port.onmessage = this.worklet.onprocessorerror = null;
      this.worklet.port.close();
    }
    for (const node of [this.source, this.processor, this.worklet, this.mute]) node?.disconnect();
    for (const track of this.stream?.getTracks() ?? []) { track.onended = null; track.stop(); }
    if (this.context && this.context.state !== "closed") void this.context.close().catch(() => {});
    this.stream = this.context = this.source = this.processor = this.worklet = this.mute = null;
    for (const chunk of this.chunks) chunk.fill(0);
    this.chunks = [];
    this.samples = this.sum = this.weight = 0;
  }
}
