/* global AudioWorkletProcessor, registerProcessor, currentFrame, sampleRate */

class PcmPlayback extends AudioWorkletProcessor {
  ring = new Float32Array(4096);
  head = 0;
  length = 0;
  blocks = [];
  segments = new Map();
  edgeFrames = Math.max(1, Math.round(sampleRate * .0025));
  last = 0;
  lastOutput = 0;
  played = false;
  gap = 0;
  fadeIn = 0;
  retired = false;
  fadeLength = 0;
  fadeLeft = 0;

  constructor() {
    super();
    this.port.onmessage = ({ data }) => {
      if (this.retired) return;
      if (data.type === "pcm") {
        const { samples, startFrame, segmentId } = data;
        if (!samples.length) return;
        this.append(samples);
        const segment = this.segments.get(segmentId) ?? { id: segmentId, blocks: 0, started: false, ended: false };
        this.segments.set(segmentId, segment);
        segment.blocks++;
        this.blocks.push({ startFrame, left: samples.length, segment });
      } else if (data.type === "end") {
        const segment = this.segments.get(data.segmentId);
        if (segment) {
          segment.ended = true;
          this.acknowledge(segment);
        }
      } else if (data.type === "cut") {
        this.retired = true;
        this.fadeLeft = this.fadeLength = data.frames;
        this.ring.fill(0);
        this.head = this.length = 0;
        this.blocks.length = 0;
        this.segments.clear();
      }
    };
  }

  append(samples) {
    if (this.length + samples.length > this.ring.length) {
      const size = Math.max(this.ring.length * 2, this.length + samples.length);
      const next = new Float32Array(size);
      const first = Math.min(this.length, this.ring.length - this.head);
      next.set(this.ring.subarray(this.head, this.head + first));
      next.set(this.ring.subarray(0, this.length - first), first);
      this.ring = next;
      this.head = 0;
    }
    const end = (this.head + this.length) % this.ring.length;
    const first = Math.min(samples.length, this.ring.length - end);
    this.ring.set(samples.subarray(0, first), end);
    this.ring.set(samples.subarray(first), 0);
    this.length += samples.length;
  }

  acknowledge(segment) {
    if (!segment.ended || segment.blocks) return;
    this.segments.delete(segment.id);
    this.port.postMessage({ type: "segment-ended", segmentId: segment.id });
  }

  process(_inputs, outputs) {
    const output = outputs[0]?.[0];
    if (!output) return !this.retired;
    if (this.retired) {
      output.fill(0);
      for (let i = 0; i < output.length && this.fadeLeft > 0; i++) {
        output[i] = this.lastOutput * this.fadeLeft-- / this.fadeLength;
      }
      if (!this.fadeLeft) this.port.postMessage({ type: "retired" });
      return this.fadeLeft > 0;
    }
    for (let i = 0; i < output.length; i++) {
      const frame = currentFrame + i;
      const block = this.blocks[0];
      if (!block || frame < block.startFrame) {
        if (this.played) this.gap = Math.min(this.edgeFrames, this.gap + 1);
        output[i] = this.last * (1 - this.gap / this.edgeFrames);
      } else {
        const segment = block.segment;
        if (this.gap) {
          this.fadeIn = this.edgeFrames;
          this.gap = 0;
        }
        if (!segment.started) {
          segment.started = true;
          this.port.postMessage({ type: "segment-started", segmentId: segment.id, frame });
        }
        const input = this.ring[this.head];
        this.head = (this.head + 1) % this.ring.length;
        this.length--;
        this.played = true;
        output[i] = this.last = this.fadeIn ? input * (1 - --this.fadeIn / this.edgeFrames) : input;
        if (--block.left === 0) {
          this.blocks.shift();
          segment.blocks--;
          this.port.postMessage({ type: "block-played" });
          this.acknowledge(segment);
        }
      }
      this.lastOutput = output[i];
    }
    return true;
  }
}

registerProcessor("presence-pcm", PcmPlayback);
