// Compare 20 ms of post-AEC microphone audio with the recent speaker waveform & energy envelope.
// Combines phase-aligned correlation with phase-invariant sub-frame envelope matching for real rooms.
const RATE = 4000;
const FRAME = RATE / 50; // 80 samples (20 ms)
const LOOKBACK = Math.round(RATE * 0.45); // 450 ms covers speaker/USB/Bluetooth round-trip latency
const SUB_LEN = 8; // 2 ms envelope sub-frames
const SUB_COUNT = FRAME / SUB_LEN; // 10 sub-frames per 20 ms

export class PlaybackEcho {
  private readonly reference = new Float32Array(LOOKBACK);
  private readonly mic = new Float32Array(FRAME);
  private readonly micEnv = new Float32Array(SUB_COUNT);
  private readonly refEnv = new Float32Array(Math.floor(LOOKBACK / SUB_LEN));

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
    const micRms = Math.sqrt(power / FRAME);
    let sum = 0, squared = 0, maxRefEnergy = 0;
    for (let i = 0; i < size; i++) {
      const lo = start + Math.floor(i * outputRate / RATE), hi = start + Math.floor((i + 1) * outputRate / RATE);
      let sample = 0;
      for (let j = lo; j < hi; j++) sample += output[j];
      sample /= Math.max(1, hi - lo);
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
      if (energy > maxRefEnergy) maxRefEnergy = energy;
      if (energy < FRAME * .003 ** 2) continue;
      let dot = 0;
      for (let j = 0; j < FRAME; j++) dot += this.mic[j] * this.reference[i + 1 - FRAME + j];
      if (dot * dot > .72 * power * energy) return true;
    }
    // Phase-invariant energy-envelope correlation for room reverberation & speaker phase distortion.
    // Only applies when mic signal is quieter than the dry speaker reference (attenuated echo, not close-talking barge-in).
    const refRms = Math.sqrt(maxRefEnergy / FRAME);
    if (refRms < 0.008 || micRms > refRms * 0.65) return false;
    let micEnvMean = 0;
    for (let s = 0; s < SUB_COUNT; s++) {
      let e = 0;
      for (let k = 0; k < SUB_LEN; k++) e += Math.abs(this.mic[s * SUB_LEN + k]);
      this.micEnv[s] = e / SUB_LEN;
      micEnvMean += this.micEnv[s] / SUB_COUNT;
    }
    let micEnvVar = 0;
    for (let s = 0; s < SUB_COUNT; s++) {
      this.micEnv[s] -= micEnvMean;
      micEnvVar += this.micEnv[s] * this.micEnv[s];
    }
    if (micEnvVar < 1e-9) return false;
    const refSubCount = Math.floor(size / SUB_LEN);
    for (let s = 0; s < refSubCount; s++) {
      let e = 0;
      for (let k = 0; k < SUB_LEN; k++) e += Math.abs(this.reference[s * SUB_LEN + k]);
      this.refEnv[s] = e / SUB_LEN;
    }
    for (let offset = 0; offset + SUB_COUNT <= refSubCount; offset++) {
      let rMean = 0;
      for (let s = 0; s < SUB_COUNT; s++) rMean += this.refEnv[offset + s] / SUB_COUNT;
      let rVar = 0, envDot = 0;
      for (let s = 0; s < SUB_COUNT; s++) {
        const d = this.refEnv[offset + s] - rMean;
        rVar += d * d;
        envDot += this.micEnv[s] * d;
      }
      if (rVar > 1e-9 && envDot > 0 && envDot * envDot > 0.85 * micEnvVar * rVar) return true;
    }
    return false;
  }

  clear() { this.reference.fill(0); this.mic.fill(0); this.micEnv.fill(0); this.refEnv.fill(0); }
}
