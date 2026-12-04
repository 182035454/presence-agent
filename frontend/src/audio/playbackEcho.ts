// Compare 20 ms of post-AEC microphone audio with the recent speaker waveform.
// A common pitch alone is insufficient: the aligned waveform must match strongly.
const RATE = 4000;
const FRAME = RATE / 50;
const LOOKBACK = RATE / 4;

export class PlaybackEcho {
  private readonly reference = new Float32Array(LOOKBACK);
  private readonly mic = new Float32Array(FRAME);

  matches(input: Float32Array, output: Float32Array, outputRate: number): boolean {
    if (input.length !== FRAME * 4 || !Number.isFinite(outputRate) || outputRate < RATE) return false;
    const size = Math.min(LOOKBACK, Math.floor(output.length * RATE / outputRate));
    if (size < FRAME) return false;
    const start = output.length - Math.floor(size * outputRate / RATE);
    let mean = 0, power = 0;
    for (let i = 0; i < FRAME; i++) {
      const j = i * 4;
      this.mic[i] = (input[j] + input[j + 1] + input[j + 2] + input[j + 3]) / 4;
      mean += this.mic[i] / FRAME;
    }
    for (let i = 0; i < FRAME; i++) {
      this.mic[i] -= mean;
      power += this.mic[i] ** 2;
    }
    if (power < FRAME * .003 ** 2) return false;
    let sum = 0, squared = 0;
    for (let i = 0; i < size; i++) {
      const lo = start + Math.floor(i * outputRate / RATE), hi = start + Math.floor((i + 1) * outputRate / RATE);
      let sample = 0;
      for (let j = lo; j < hi; j++) sample += output[j];
      sample /= hi - lo;
      this.reference[i] = sample;
      sum += sample;
      squared += sample * sample;
      if (i >= FRAME) {
        const old = this.reference[i - FRAME];
        sum -= old;
        squared -= old * old;
      }
      if (i < FRAME - 1) continue;
      const energy = squared - sum * sum / FRAME;
      if (energy < FRAME * .003 ** 2) continue;
      let dot = 0;
      for (let j = 0; j < FRAME; j++) dot += this.mic[j] * this.reference[i + 1 - FRAME + j];
      if (dot * dot > .82 * power * energy) return true;
    }
    return false;
  }

  clear() { this.reference.fill(0); this.mic.fill(0); }
}
