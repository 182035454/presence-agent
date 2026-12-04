import assert from "node:assert/strict";
import test from "node:test";
import { VoiceDetector } from "../src/audio/handsFreeVad.ts";
import { LipSyncEngine } from "../src/audio/lipSyncEngine.ts";
import { PcmPlayer } from "../src/audio/PcmPlayer.ts";
import { VadInterruptController } from "../src/audio/vadInterruptController.ts";
import { applyGazeCalibration } from "../src/vision/gazeCalibration.ts";
import { cropJpeg, gazePoint } from "../src/vision/heldObject.ts";

test("S1-14: PcmPlayer continuously resamples 32kHz -> 48kHz across chunk seams without hard clicks", (t) => {
  const renderedChunks = [];
  const origAC = globalThis.AudioContext;
  t.after(() => { globalThis.AudioContext = origAC; });
  globalThis.AudioContext = class FakeAudioContext {
    sampleRate = 48000;
    currentTime = 0;
    state = "running";
    destination = {};
    createAnalyser() {
      return { fftSize: 256, frequencyBinCount: 128, connect() {}, disconnect() {}, getByteTimeDomainData() {}, getFloatTimeDomainData() {} };
    }
    createGain() {
      return { gain: { value: 1, setValueAtTime() {}, cancelScheduledValues() {}, linearRampToValueAtTime() {} }, connect() {}, disconnect() {} };
    }
    createBuffer(_ch, len, sr) {
      const data = new Float32Array(len);
      return { duration: len / sr, copyToChannel(src) { data.set(src.subarray(0, len)); }, _data: data };
    }
    createBufferSource() {
      const src = { buffer: null, onended: null, connect() {}, start() { renderedChunks.push(src.buffer._data); }, stop() {}, addEventListener() {} };
      return src;
    }
    resume() { return Promise.resolve(); }
    close() { return Promise.resolve(); }
  };

  const player = new PcmPlayer();
  player.beginSegment(1, 1, 1, "连续重采样测试");
  // Feed 6 consecutive 32kHz chunks of a smooth 440Hz sine wave
  const chunkSamples = 320;
  let sampleIdx = 0;
  for (let c = 0; c < 6; c++) {
    const buf = Buffer.alloc(chunkSamples * 2);
    for (let i = 0; i < chunkSamples; i++, sampleIdx++) {
      const v = Math.round(0.5 * Math.sin(2 * Math.PI * 440 * sampleIdx / 32000) * 32767);
      buf.writeInt16LE(v, i * 2);
    }
    assert.equal(player.enqueuePcmBase64(1, 1, 1, buf.toString("base64"), 32000), true);
  }
  assert.equal(renderedChunks.length, 6);
  // Check seam discontinuity between consecutive 48kHz buffers (440Hz max step per 48kHz sample is ~0.029)
  for (let c = 1; c < renderedChunks.length; c++) {
    const prevEnd = renderedChunks[c - 1][renderedChunks[c - 1].length - 1];
    const nextStart = renderedChunks[c][0];
    const jump = Math.abs(nextStart - prevEnd);
    assert.ok(jump < 0.06, `seam ${c} jump too large: ${jump}`);
  }
  player.dispose();
});

test("S1-15: LipSyncEngine supports 16kHz/44.1kHz/48kHz and keeps bilabial closures active on loud TTS", () => {
  for (const sr of [16000, 44100, 48000]) {
    const eng = new LipSyncEngine();
    assert.equal(eng.beginTurn(1, 1), true);
    const n = Math.round(sr * 0.12);
    const pcm = new Int16Array(n);
    for (let i = 0; i < n; i++) {
      const t = i / sr;
      pcm[i] = Math.round(0.22 * (Math.sin(2 * Math.PI * 790 * t) + 0.6 * Math.sin(2 * Math.PI * 1260 * t)) * 32767);
    }
    assert.equal(eng.push({ epoch: 1, turnId: 1, sampleRate: sr, startSample: 0, pcm, final: true }), true);
    const frame = eng.sampleAt(Math.round(sr * 0.06), sr);
    assert.ok(frame.energy > 0.3 && frame.aa > 0.1, `expected active mouth at ${sr}Hz, got ${JSON.stringify(frame)}`);
  }

  // High-loudness TTS followed by a bass-heavy bilabial murmur should still produce closed > 0
  const loud = new LipSyncEngine();
  loud.beginTurn(1, 2);
  const sr = 32000;
  const openPcm = new Int16Array(sr * 0.1);
  for (let i = 0; i < openPcm.length; i++) openPcm[i] = Math.round(0.32 * Math.sin(2 * Math.PI * 790 * i / sr) * 32767);
  const murmurPcm = new Int16Array(sr * 0.08);
  for (let i = 0; i < murmurPcm.length; i++) murmurPcm[i] = Math.round(0.16 * Math.sin(2 * Math.PI * 150 * i / sr) * 32767);
  loud.push({ epoch: 1, turnId: 2, sampleRate: sr, startSample: 0, pcm: openPcm, phrase: { text: "爸爸", durationSec: 0.2 } });
  loud.push({ epoch: 1, turnId: 2, sampleRate: sr, startSample: openPcm.length, pcm: murmurPcm, final: true });
  const closedFrame = loud.sampleAt(openPcm.length + Math.round(sr * 0.04), sr);
  assert.ok(closedFrame.closed > 0.1, `expected bilabial closure on loud TTS, got closed=${closedFrame.closed}`);
});

test("S1-12: VadInterruptController allows two short consonant gaps across syllables and VoiceDetector tracks female 330Hz F0", () => {
  const fired = [];
  const vad = new VadInterruptController((ev) => fired.push(ev));
  const scope = { mode_epoch: 1, turn_id: 3 };
  vad.begin(scope, { mode: "private", localVad: true, localAsr: true });
  const voiced = new Float32Array(320).fill(0.05);
  const gap = new Float32Array(320).fill(0.0001);
  // 80ms voiced -> 60ms gap -> 60ms voiced -> 60ms gap -> 60ms voiced.
  const feed = (samples, p, count) => {
    for (let i = 0; i < count; i++) {
      vad.frame({ ...scope, samples, sampleRate: 16000, playing: true, probability: p, noiseCalibrated: true });
    }
  };
  feed(voiced, 0.95, 4);
  feed(gap, 0.1, 3);
  feed(voiced, 0.95, 3);
  feed(gap, 0.1, 3);
  feed(voiced, 0.95, 2);
  assert.equal(fired.length, 0, "180ms of voice should remain below the threshold");
  feed(voiced, 0.95, 1);
  assert.equal(fired.length, 1, "two separate <=80ms consonant gaps should allow multi-syllable barge-in");

  // High-pitched female F0 = 330Hz (lag ~48.5 at 16kHz)
  const det = new VoiceDetector();
  const female = new Float32Array(320);
  for (let i = 0; i < 320; i++) {
    const t = i / 16000;
    female[i] = 0.06 * (Math.sin(2 * Math.PI * 330 * t) + 0.7 * Math.sin(2 * Math.PI * 660 * t) + 0.4 * Math.sin(2 * Math.PI * 990 * t));
  }
  const p = det.probability(female);
  assert.ok(p >= 0.85, `expected high probability for 330Hz female voice, got ${p}`);
});

test("S2-6: gazePoint, applyGazeCalibration, and cropJpeg never propagate NaN", () => {
  assert.deepEqual(gazePoint({ originX: 10, originY: 10, width: 50, height: 50 }, 0, 0, false), { x: 0, y: 0 });
  assert.deepEqual(gazePoint({ originX: NaN, originY: 10, width: 50, height: 50 }, 640, 360, true), { x: 0, y: 0 });
  const cal = { leftX: -0.5, centerX: 0, rightX: 0.5, centerY: 0 };
  const mapped = applyGazeCalibration(NaN, Infinity, cal);
  assert.equal(Number.isFinite(mapped.x) && Number.isFinite(mapped.y), true);
  assert.equal(cropJpeg({ videoWidth: 0, videoHeight: 0 }, { originX: 0, originY: 0, width: 50, height: 50 }), undefined);
  assert.equal(cropJpeg({ videoWidth: 640, videoHeight: 360 }, { originX: NaN, originY: 0, width: 50, height: 50 }), undefined);
});
