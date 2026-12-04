/** Linear interpolation on an integer time grid shared by both playback paths. */
export class StreamingResampler {
  readonly sourceRate: number;
  readonly targetRate: number;
  private previous = 0;
  private phase = 0; // Source sample position, in 1/targetRate units, relative to the next block.

  constructor(sourceRate: number, targetRate: number) {
    this.sourceRate = sourceRate;
    this.targetRate = targetRate;
  }

  push(input: Float32Array<ArrayBuffer>): Float32Array<ArrayBuffer> {
    if (this.sourceRate === this.targetRate || !input.length) return input;
    const step = this.sourceRate, scale = this.targetRate;
    const limit = (input.length - 1) * scale;
    const length = Math.max(0, Math.floor((limit - this.phase) / step) + 1);
    const result = new Float32Array(length);
    let time = this.phase;
    for (let i = 0; i < length; i++, time += step) {
      const left = Math.floor(time / scale);
      const remainder = time - left * scale;
      const a = left < 0 ? this.previous : input[left];
      result[i] = remainder ? a + (input[left + 1] - a) * remainder / scale : a;
    }
    this.phase = time - input.length * scale;
    this.previous = input[input.length - 1];
    return result;
  }

  end(): Float32Array<ArrayBuffer> {
    // Only the actual end marker can close the final sample interval.
    const tail = new Float32Array(Math.max(0, Math.ceil(-this.phase / this.sourceRate)));
    tail.fill(this.previous);
    this.phase = 0;
    this.previous = 0;
    return tail;
  }
}
