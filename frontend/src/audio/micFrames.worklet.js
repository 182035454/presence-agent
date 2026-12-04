// Audio render thread. Batch native-rate mono samples in 20 ms transferables.
// Outputs stay silent, so connecting the graph never monitors the microphone.
class PresenceMic extends AudioWorkletProcessor {
  constructor() {
    super();
    this.block = new Float32Array(Math.round(sampleRate * .020));
    this.used = 0;
  }
  process(inputs) {
    const channel = inputs[0]?.[0];
    if (!channel) return true;
    let offset = 0;
    while (offset < channel.length) {
      const count = Math.min(channel.length - offset, this.block.length - this.used);
      this.block.set(channel.subarray(offset, offset + count), this.used);
      this.used += count;
      offset += count;
      if (this.used === this.block.length) {
        const nextSize = this.block.length;
        this.port.postMessage(this.block, [this.block.buffer]);
        this.block = new Float32Array(nextSize);
        this.used = 0;
      }
    }
    return true;
  }
}
registerProcessor("presence-mic", PresenceMic);
