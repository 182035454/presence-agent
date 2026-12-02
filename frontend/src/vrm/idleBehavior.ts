const labels = {
  attentive: "", glance: "东张西望", tilt: "歪头等你", stretch: "深呼吸舒展",
  daydream: "发呆放空", sway: "轻晃哼歌", look_hand: "低头看手", yawn: "小打哈欠",
};
type State = keyof typeof labels;
type Habit = Exclude<State, "attentive">;
const light: Habit[] = ["glance", "tilt", "stretch"];
const deep: Habit[] = ["daydream", "sway", "look_hand"];
const mixed = [...deep, ...light];
const withYawn: Habit[] = [...mixed, "yawn"];
const seconds = { glance: 3.2, tilt: 3.6, stretch: 4.4, daydream: 6.8, sway: 5.8, look_hand: 4.8, yawn: 2.55 };

const neutral = {
  state: "attentive" as State, label: "", eyeX: 0, eyeY: 0, headX: 0, headY: 0, headZ: 0,
  spineX: 0, spineZ: 0, chestX: 0, shoulderLift: 0, rightArmLift: 0, rightElbowBend: 0,
  blinkFloor: 0, mouthAdd: 0, happyAdd: 0, breathAmp: 1,
};
export type IdlePose = typeof neutral;

function ease(from: number, to: number, t: number) {
  const u = Math.max(0, Math.min(1, (t - from) / (to - from)));
  return u * u * (3 - 2 * u);
}

function gesture(phase: number, rise = 0.28, release = 0.68) {
  return ease(0, rise, phase) * (1 - ease(release, 1, phase));
}

function bell(t: number) {
  return t > 0 && t < 1 ? Math.sin(Math.PI * t) ** 2 : 0;
}

export class IdleBehavior {
  private readonly habits: Habit[];
  private quiet = 0;
  private habit: State = "attentive";
  private start = 0;
  private end = 5;
  private side = 1;
  private nextSaccade = 2.4;
  private saccadeAt = -1;
  private eyeX = 0;
  private eyeY = 0;

  constructor(style: "full" | "gentle" = "full") {
    this.habits = style === "gentle" ? ["glance", "tilt", "daydream", "sway"] : withYawn;
  }

  update(dt: number, active: boolean, rng = Math.random): IdlePose {
    const pose = { ...neutral };
    if (active) {
      this.quiet = 0;
      this.end = 5;
      this.nextSaccade = 2.4;
      this.saccadeAt = -1;
      return pose;
    }

    this.quiet += dt;
    while (this.nextSaccade < 5 && this.nextSaccade <= this.quiet) {
      this.saccadeAt = this.nextSaccade;
      this.nextSaccade += 2 + 2 * rng();
      this.eyeX = (rng() < 0.5 ? -1 : 1) * 0.07;
      this.eyeY = (rng() - 0.5) * 0.06;
    }
    if (this.quiet < 5) {
      const hold = 1 - ease(0.22, 0.72, this.quiet - this.saccadeAt);
      pose.eyeX = this.eyeX * hold;
      pose.eyeY = this.eyeY * hold;
      return pose;
    }

    while (this.end <= this.quiet) this.pickHabit(rng);
    pose.state = this.habit;
    pose.label = labels[this.habit];
    const t = this.quiet - this.start;
    const phase = t / (this.end - this.start);
    const weight = gesture(phase);
    const side = this.side;
    switch (this.habit) {
      case "glance": {
        const eyes = gesture(phase, 0.12, 0.56);
        pose.eyeX = side * 0.52 * eyes;
        pose.eyeY = 0.08 * eyes;
        pose.headY = side * 0.14 * gesture((phase - 0.08) / 0.92);
        break;
      }
      case "tilt":
        pose.headZ = side * 0.13 * weight;
        pose.headY = side * 0.045 * weight;
        pose.happyAdd = 0.17 * weight;
        break;
      case "stretch": {
        const inhale = bell(phase);
        pose.shoulderLift = 0.095 * inhale;
        pose.chestX = -0.065 * inhale;
        pose.spineX = -0.025 * inhale;
        pose.breathAmp += 0.45 * inhale;
        break;
      }
      case "daydream":
        pose.eyeX = side * (0.36 + 0.04 * Math.sin(t)) * weight;
        pose.eyeY = 0.42 * weight;
        pose.headX = -0.075 * weight;
        pose.headY = side * 0.10 * weight;
        pose.spineZ = 0.026 * Math.sin(t * 0.85) * weight;
        pose.blinkFloor = 0.26 * weight;
        pose.breathAmp -= 0.25 * weight;
        break;
      case "sway": {
        const beat = t * 2.35;
        pose.spineZ = side * 0.055 * Math.sin(beat) * weight;
        pose.headZ = side * 0.065 * Math.sin(beat - 0.35) * weight;
        pose.happyAdd = 0.18 * weight;
        pose.mouthAdd = (0.045 + 0.028 * Math.sin(beat * 2)) * weight;
        break;
      }
      case "look_hand": {
        const look = gesture((phase - 0.07) / 0.93);
        pose.rightArmLift = 0.28 * weight;
        pose.rightElbowBend = 0.62 * gesture((phase - 0.04) / 0.96);
        pose.eyeX = -0.48 * look;
        pose.eyeY = -0.68 * look;
        pose.headX = 0.18 * look;
        pose.headY = -0.13 * look;
        break;
      }
      case "yawn": {
        const opening = bell(t / 2.2);
        pose.headX = -0.13 * opening;
        pose.mouthAdd = 0.48 * opening;
        pose.blinkFloor = Math.max(0.88 * opening, 0.62 * bell((t - 2.2) / 0.25));
        break;
      }
    }
    return pose;
  }

  private pickHabit(rng: () => number) {
    this.start = this.end;
    let pool = this.start < 12 ? light : deep;
    if (this.start > 12) pool = this.start < 20 ? mixed : withYawn;
    const choices = pool.filter(habit => habit !== this.habit && this.habits.includes(habit));
    const habit = choices[Math.floor(rng() * choices.length)];
    this.habit = habit;
    this.side = rng() < 0.5 ? -1 : 1;
    // Fit both light habits into the first seven seconds of waiting.
    if (this.start === 5) this.end = 8 + rng();
    else if (this.start < 12) this.end = 12;
    else this.end += seconds[habit] * (habit === "yawn" ? 1 : 0.9 + 0.2 * rng());
  }
}
