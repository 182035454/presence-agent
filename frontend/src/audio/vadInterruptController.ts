/** Supply normalized mono PCM and an optional probability computed on-device (e.g. Silero).
 * No audio capture, transcription, network clients, or DOM. The host fans the synchronous
 * event out to audio, lips, captions, gestures and the existing controller WebSocket.
 */
export interface TurnScope {
  mode_epoch: number
  turn_id: number
}
export interface LocalSpeechCapabilities {
  mode: 'private' | 'public'
  localVad: boolean
  localAsr: boolean
}
export interface VadFrame extends TurnScope {
  samples: Float32Array
  sampleRate: number
  playing: boolean
  probability?: number
  noiseCalibrated?: boolean
  playbackRms?: number
}
export type InterruptEvent = TurnScope & { type: 'turn.interrupt' }

// A noise-calibrated local probability already checks signal-to-noise ratio.
// Keep the higher absolute floor for callers supplying uncalibrated probabilities.
export function confidentMicVoice(
  rms: number, probability: number, playing: boolean, calibrated = false, playbackRms = 0,
): boolean {
  const baseline = calibrated ? (playing ? 0.0035 : 0.002) : (playing ? 0.022 : 0.009)
  // A calibrated probability still needs a louder microphone signal during strong playback.
  const echoFloor = playing && Number.isFinite(playbackRms) ? 0.18 * playbackRms : 0
  const floor = Math.max(baseline, echoFloor)
  return probability <= 1 && probability >= (playing ? 0.88 : 0.67) && rms >= floor
}

export class VadInterruptController {
  private scope?: TurnScope
  private privateMode = true
  private manualOnly = true
  private fired = false
  private voicedMs = 0
  private gapMs = 0
  private playing?: boolean
  private readonly cancel: (e: InterruptEvent) => void

  constructor(cancel: (e: InterruptEvent) => void) {
    this.cancel = cancel
  }

  begin(scope: TurnScope, capabilities: LocalSpeechCapabilities): 'manual' | 'voice' {
    if (!this.matches(scope)) this.fired = false
    this.scope = {...scope}
    this.voicedMs = this.gapMs = 0
    this.playing = undefined
    this.privateMode = capabilities.mode === 'private'
    // In private mode losing either local model leaves push-button / typed input only.
    this.manualOnly = this.privateMode && !(capabilities.localVad && capabilities.localAsr)
    return this.manualOnly ? 'manual' : 'voice'
  }

  end(scope: TurnScope): void {
    if (this.matches(scope)) {
      this.scope = undefined
      this.voicedMs = this.gapMs = 0
    }
  }

  private matches(scope: TurnScope): boolean {
    return this.scope?.turn_id === scope.turn_id && this.scope?.mode_epoch === scope.mode_epoch
  }

  manualInterrupt(scope: TurnScope): void {
    if (!this.scope || this.fired || !this.matches(scope)) return
    this.fired = true
    this.cancel({type: 'turn.interrupt', mode_epoch: scope.mode_epoch, turn_id: scope.turn_id})
  }

  frame(f: VadFrame): void {
    if (this.manualOnly || this.fired || !this.matches(f)) return
    const ms = 1000 * f.samples.length / f.sampleRate
    if (!(ms > 0 && ms <= 100)) {
      this.voicedMs = this.gapMs = 0
      return
    }
    if (this.playing !== f.playing) this.voicedMs = this.gapMs = 0
    this.playing = f.playing
    let power = 0
    for (const x of f.samples) power += x * x
    const rms = Math.sqrt(power / f.samples.length)
    const p = f.probability
    const voiced = p === undefined
      ? !this.privateMode && rms >= (f.playing ? 0.085 : 0.032)
      : confidentMicVoice(rms, p, f.playing, f.noiseCalibrated, f.playbackRms)
    if (Number.isFinite(rms) && voiced) {
      this.voicedMs += ms
      this.gapMs = 0
    } else if (f.noiseCalibrated && f.playing && this.voicedMs > 0 && this.gapMs + ms <= 80) {
      // A brief voiceless consonant gap (<= 80 ms consecutive) does not erase
      // accumulated syllables during multi-word Chinese barge-in.
      this.gapMs += ms
    } else {
      this.voicedMs = this.gapMs = 0
    }
    if (this.voicedMs >= (f.playing ? 200 : 140)) this.manualInterrupt(f)
  }
}

