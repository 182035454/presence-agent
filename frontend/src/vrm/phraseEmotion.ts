export const faceChannels = ["happy", "sad", "angry", "surprised", "relaxed", "blush", "browLift"] as const;
export type FaceChannel = typeof faceChannels[number];
export type FaceWeights = Readonly<Record<FaceChannel, number>>;

const neutral: FaceWeights = { happy: 0, sad: 0, angry: 0, surprised: 0, relaxed: 0, blush: 0, browLift: 0 };
// Morph weights, beat amplitude and lateral head tilt (radians at the apex).
export const emotionProfiles = {
  neutral:   { face: neutral,                                  strength: 1,    tilt: 0 },
  gentle:    { face: { ...neutral, happy: .16, relaxed: .22 }, strength: .80,  tilt: .030 },
  happy:     { face: { ...neutral, happy: .54 },               strength: 1.06, tilt: .044 },
  sad:       { face: { ...neutral, sad: .46 },                 strength: .66,  tilt: -.028 },
  surprised: { face: { ...neutral, surprised: .56 },           strength: 1.10, tilt: -.050 },
  thinking:  { face: { ...neutral, browLift: .38, sad: .11 },  strength: .92,  tilt: .055 },
  shy:       { face: { ...neutral, blush: .46, happy: .14 },   strength: .75,  tilt: -.035 },
  angry:     { face: { ...neutral, angry: .49 },               strength: 1.08, tilt: -.018 },
} as const;
export type PhraseEmotion = keyof typeof emotionProfiles;

export function normalizePhraseEmotion(value: unknown): PhraseEmotion {
  return typeof value === "string" && Object.hasOwn(emotionProfiles, value) ? value as PhraseEmotion : "neutral";
}

export const recoverySeconds = .140;
const publicIdle: FaceWeights = { ...neutral, angry: .20, surprised: .16 };
type FaceTarget = PhraseEmotion | "publicIdle";

/** Crossfades on the audible timeline. Re-targeting samples the previous curve
 * at the boundary, including when several short sentences land between frames. */
export class SentenceFace {
  private start = 0;
  private duration = 0;
  private target: FaceTarget = "gentle";
  private from: FaceWeights = emotionProfiles.gentle.face;

  transition(target: FaceTarget, at: number, duration = .20) {
    if (this.target === target) return;
    this.from = this.sample(at);
    this.target = target;
    this.start = at;
    this.duration = duration;
  }

  sample(now: number): FaceWeights {
    const to = this.target === "publicIdle" ? publicIdle : emotionProfiles[this.target].face;
    if (!this.duration || now >= this.start + this.duration - 1e-9) return to;
    const u = Math.max(0, (now - this.start) / this.duration);
    const blend = u * u * (3 - 2 * u);
    const face = { ...this.from };
    for (const key of faceChannels) face[key] += (to[key] - face[key]) * blend;
    return face;
  }
}
