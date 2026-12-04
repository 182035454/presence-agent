import { encodePcm16Wav, MIC_RATE } from "./WavRecorder.ts";
import { confidentMicVoice } from "./vadInterruptController.ts";

export const FRAME_SAMPLES = MIC_RATE / 50; // 20 ms
const PRE_ROLL = 20; // 400 ms also covers the allowed gaps between syllables during barge-in.
const END_SILENCE = 36;
const MIN_VOICE = 13;
const MIN_BARGED_VOICE = 8;
const STATIONARY_WINDOW = 20;
const MAX_FRAMES = 20 * 50;

// Second-order Butterworth filters; keep delay elements across microphone frames.
function biquad(hz: number, highPass: boolean) {
  const cos = Math.cos(2 * Math.PI * hz / MIC_RATE);
  const a0 = 1 + Math.sin(2 * Math.PI * hz / MIC_RATE) / Math.SQRT2;
  const b0 = (highPass ? 1 + cos : 1 - cos) / (2 * a0);
  const b1 = highPass ? -2 * b0 : 2 * b0;
  const a1 = -2 * cos / a0, a2 = (2 - a0) / a0;
  let d1 = 0, d2 = 0;
  return (x: number) => {
    const y = b0 * x + d1;
    d1 = b1 * x - a1 * y + d2;
    d2 = b0 * x - a2 * y;
    return y;
  };
}

const unit = (v: number) => Math.max(0, Math.min(1, v));

export class VoiceDetector {
  private readonly high = biquad(300, true);
  private readonly low = biquad(3400, false);
  private readonly band = new Float32Array(FRAME_SAMPLES);
  private noise = .0012;
  private continuation = 0;
  private strongFrames = 0;
  private readonly levels = new Float32Array(STATIONARY_WINDOW);
  private readonly fractions = new Float32Array(STATIONARY_WINDOW);
  private levelIndex = 0;
  private levelsSeen = 0;
  private previousLevel = 0;
  private previousFraction = 0;

  private stationary(level: number, fraction: number) {
    if (level < .0015) {
      this.levelsSeen = 0;
      this.levelIndex = 0;
      return false;
    }
    // Two-frame averages reduce beating between the pitch period and our 20 ms clock.
    const i = this.levelIndex;
    this.levels[i] = this.levelsSeen ? (this.previousLevel + level) / 2 : level;
    this.fractions[i] = this.levelsSeen ? (this.previousFraction + fraction) / 2 : fraction;
    this.previousLevel = level;
    this.previousFraction = fraction;
    this.levelIndex = (i + 1) % this.levels.length;
    this.levelsSeen = Math.min(this.levelsSeen + 1, this.levels.length);
    if (this.levelsSeen < 8) return false;
    let low = Infinity, high = 0, lowFraction = Infinity, highFraction = 0;
    for (let j = 0; j < this.levelsSeen; j++) {
      low = Math.min(low, this.levels[j]);
      high = Math.max(high, this.levels[j]);
      lowFraction = Math.min(lowFraction, this.fractions[j]);
      highFraction = Math.max(highFraction, this.fractions[j]);
    }
    const fullWindow = this.levelsSeen === this.levels.length;
    // An almost invariant harmonic onset can be rejected before a 200 ms barge-in.
    // The looser stationary-envelope test needs all 400 ms of evidence.
    return high < (fullWindow ? 1.075 : 1.03) * low
      && highFraction - lowFraction < (fullWindow ? .065 : .04);
  }

  probability(frame: Float32Array): number {
    let total = 0, bandPower = 0, crossings = 0, cross = 0, predictionPower = 0, previousPower = 0;
    for (let i = 0; i < frame.length; i++) {
      const x = frame[i];
      total += x * x;
      const y = this.low(this.high(x));
      this.band[i] = y;
      bandPower += y * y;
      if (i && (x >= 0) !== (frame[i - 1] >= 0)) crossings++;
      if (i >= 2) {
        // A single steady sinusoid obeys x[n]+x[n-2] = k*x[n-1].
        const pair = x + frame[i - 2], previous = frame[i - 1];
        cross += previous * pair;
        predictionPower += pair * pair;
        previousPower += previous * previous;
      }
    }
    const rms = Math.sqrt(total / FRAME_SAMPLES), level = Math.sqrt(bandPower / FRAME_SAMPLES);
    const fraction = bandPower / Math.max(total, 1e-10), zcr = crossings / FRAME_SAMPLES;
    const residual = (predictionPower - cross * cross / Math.max(previousPower, 1e-10)) / Math.max(total, 1e-10);
    const headroom = level / Math.max(.00055, this.noise);
    const steady = this.stationary(level, fraction);
    let periodicity = 0;
    if (rms >= .0025 && (fraction > .09 || this.continuation > 0) && zcr > .002 && zcr < .48 && residual > .000008) {
      // Search the pitch range on the speech band. Use step=1 for high-pitched
      // female F0 (200-444 Hz, lag 36..80) to avoid harmonic phase loss, and step=3 below.
      for (let lag = 36; lag <= 210; lag += lag < 80 ? 1 : 3) {
        let dot = 0, a = 0, b = 0;
        for (let i = lag; i < FRAME_SAMPLES; i += 3) {
          const u = this.band[i], v = this.band[i - lag];
          dot += u * v; a += u * u; b += v * v;
        }
        periodicity = Math.max(periodicity, dot / Math.sqrt(Math.max(1e-16, a * b)));
      }
    }
    const p = unit((headroom - 1.15) / 1.8) * unit((fraction - .07) / .23)
      * unit((periodicity - .33) / .38);
    if (steady && periodicity > .7) {
      // Fans may be harmonic inside the speech band. Suppress their steady
      // envelope without raising the broadband floor for a quieter next voice.
      this.continuation = 0;
      this.strongFrames = 0;
      return 0;
    }
    if (p >= .88) {
      this.strongFrames++;
      this.continuation = this.strongFrames >= 3 ? 12 : 4;
      return p;
    }
    this.strongFrames = 0;
    if (this.continuation > 0) {
      this.continuation--;
      // Nasals carry little 300–3400 Hz energy; sibilants can sit above it.
      // Admit them only following voiced speech, with actual above-floor audio.
      const nasal = periodicity > .62 && zcr < .25 && fraction > .004;
      const sibilant = zcr > .26 && zcr < .85 && residual > .16 && fraction < .16;
      const aboveFloor = headroom > 1.45 || ((nasal || sibilant) && rms > Math.max(.0035, 5 * this.noise));
      if (rms >= .0025 && aboveFloor && residual > .000008 &&
          (nasal || sibilant || (fraction > .08 && zcr < .62 && p > .24))) return .89;
    }
    if (p < .55) {
      const target = Math.min(.022, level);
      this.noise = Math.max(.00055, this.noise + (target - this.noise) * (target < this.noise ? .12 : .025));
    }
    return p;
  }

  suppressEcho() {
    this.strongFrames = 0;
    this.continuation = 0;
  }
}

/** All lengths below are counts of 20 ms microphone frames, independent of render/timer jitter. */
export class SpeechEndpoint {
  private readonly before = Array.from({ length: PRE_ROLL }, () => new Float32Array(FRAME_SAMPLES));
  private readonly beforeVoiced = new Uint8Array(PRE_ROLL);
  private next = 0;
  private count = 0;
  private audio: Float32Array[] | null = null;
  private confirmed = false;
  private barged = false;
  private run = 0;
  private voiced = 0;
  private quiet = 0;
  private tail = 0;
  private tailVoiced = 0;
  private wasPlaying = false;
  private readonly deliver: (wav: ArrayBuffer) => void;

  constructor(deliver: (wav: ArrayBuffer) => void) { this.deliver = deliver; }

  get speaking() { return this.confirmed; }

  clear(afterPlayback = false) {
    for (const frame of this.before) frame.fill(0);
    this.beforeVoiced.fill(0);
    for (const frame of this.audio ?? []) frame.fill(0);
    this.next = this.count = 0;
    this.audio = null;
    this.confirmed = this.barged = false;
    this.voiced = this.quiet = this.run = 0;
    this.tail = afterPlayback ? 10 : 0;
    this.tailVoiced = 0;
    this.wasPlaying = false;
  }

  private finish() {
    // Endpointing waits for 720 ms, but Whisper only needs a short tail to keep soft final consonants.
    const end = (this.audio?.length ?? 0) - Math.max(0, this.quiet - 6);
    const minimum = this.barged ? MIN_BARGED_VOICE : MIN_VOICE;
    const wav = this.audio && this.confirmed && this.voiced >= minimum ? encodePcm16Wav(this.audio.slice(0, end)) : null;
    for (const frame of this.audio ?? []) frame.fill(0);
    this.audio = null;
    this.confirmed = this.barged = false;
    this.voiced = this.quiet = this.run = this.tailVoiced = 0;
    if (wav) this.deliver(wav);
  }

  frame(samples: Float32Array, probability: number, playing: boolean, barged: boolean) {
    if (this.wasPlaying && !playing && !this.confirmed) {
      if (this.audio) {
        // Someone may have started speaking just before playback ended. Keep
        // that tentative prefix, but require new voice after the tail window.
        this.tail = 10;
        this.tailVoiced = this.run = 0;
      } else {
        this.clear(true);
      }
    }
    this.wasPlaying = playing;
    let power = 0;
    for (const x of samples) power += x * x;
    const rms = Math.sqrt(power / samples.length);
    const voiced = confidentMicVoice(rms, probability, playing, true);
    if (this.tail && !playing && !this.confirmed) {
      this.tail--;
      if (this.audio) {
        this.audio.push(samples.slice());
        if (voiced) this.tailVoiced++;
        if (!this.tail && this.tailVoiced < 3) this.finish();
      }
      return;
    }
    this.run = voiced ? this.run + 1 : 0;
    if (barged) this.barged = true;
    if (!this.audio) {
      this.before[this.next].set(samples);
      this.beforeVoiced[this.next] = voiced ? 1 : 0;
      this.next = (this.next + 1) % PRE_ROLL;
      this.count = Math.min(this.count + 1, PRE_ROLL);
      // Save the onset locally as soon as a word may be starting. It cannot
      // change the UI, interrupt playback or leave this object until confirmed.
      if (!barged && this.run < (playing ? 3 : 6)) return;
      this.confirmed = !playing || barged;
      this.audio = [];
      this.voiced = 0;
      for (let i = 0; i < this.count; i++) {
        const slot = (this.next + PRE_ROLL - this.count + i) % PRE_ROLL;
        const saved = this.before[slot];
        this.voiced += this.beforeVoiced[slot];
        this.audio.push(saved.slice());
        saved.fill(0);
      }
      this.next = this.count = 0;
    } else {
      this.audio.push(samples.slice());
      if (voiced) this.voiced++;
      if (!this.confirmed && (barged || (!playing && this.run >= 6))) {
        this.confirmed = true;
        this.voiced += this.tailVoiced;
        this.tailVoiced = 0;
      }
    }
    this.quiet = voiced ? 0 : this.quiet + 1;
    if ((!this.confirmed && (this.quiet >= 10 || this.audio.length >= 75))
      || this.quiet >= END_SILENCE || this.audio.length >= MAX_FRAMES) this.finish();
  }
}
