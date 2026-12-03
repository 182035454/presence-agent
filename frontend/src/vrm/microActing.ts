import { emotionProfiles, recoverySeconds, type PhraseEmotion } from "./phraseEmotion.ts";

/** Local additive rotation deltas (radians) relative to the animated rest pose.
 * Clear last frame's deltas before applying new ones; never accumulate on bones.
 * The rig adapter owns PMX axis/bone-name conversion. No renderer dependencies.
 */
export type ActingState='listen'|'think'|'explain'|'emphasize'|'interrupt_recoil';
type Gesture='explain'|'emphasize';
export type BeatPhase='idle'|'anticipation'|'apex'|'recovery';
export interface ActingCue {
  epoch:number; turnId:number; action:Exclude<ActingState,'interrupt_recoil'>;
  emotion?:PhraseEmotion;
  /** Absolute seconds on the audible playback clock. Schedule before this time. */
  accentSec:number;
}
export interface Attention {gazeYaw?:number; gazePitch?:number; voiceActive?:boolean; mode?:'private'|'public'}
export interface ActingCalibration {eye:number; head:number; chest:number; arms:number; ambient:number}
export const ACTING_CALIBRATION:Readonly<Record<'vrm'|'pmx',Readonly<ActingCalibration>>>={
  vrm:{eye:1,head:1,chest:1,arms:1,ambient:1},
  pmx:{eye:.82,head:.92,chest:.87,arms:.82,ambient:.82},
};
export interface ActingFrame {
  state:ActingState; phase:BeatPhase; activeGesture:Gesture|null;
  /** No morph weights here: the lip-sync layer exclusively owns the mouth. */
  mouth:{owner:'lipSync'};
  eyeHead:{gazeYaw:number;gazePitch:number;headYaw:number;headPitch:number;headRoll:number};
  upperBody:{chestPitch:number;chestYaw:number;chestRoll:number;rightShoulderRoll:number;rightArmPitch:number;rightElbowFlex:number};
  /** Add breath only to chest translation; blink is a normalized eyelid weight. */
  ambient:{breathMeters:number;blink:number};
}
const body=(q:number,tilt:number,c:ActingCalibration):ActingFrame['upperBody']=>({
  chestPitch:q*.078*c.chest,chestYaw:q*.045*c.chest,chestRoll:q*tilt*.6*c.chest,rightShoulderRoll:-q*.063*c.arms,
  rightArmPitch:q*.168*c.arms,rightElbowFlex:q*.26*c.arms,
});
const smooth=(u:number)=>{u=Math.max(0,Math.min(1,u));return u*u*(3-2*u);};
const validId=(x:number)=>Number.isSafeInteger(x)&&x>=0;
const limit=(v:number|undefined,max:number)=>Number.isFinite(v)?Math.min(max,Math.max(-max,v!)):0;
const beat={
  explain:{lead:.24,tail:.42,size:.72},
  emphasize:{lead:.19,tail:.32,size:1},
};
export class MicroActing {
  private c:ActingCalibration;
  private epoch=-1;
  private turn=-1;
  private armed=false;
  private mode:'listen'|'think'='listen';
  private gesture:ActingCue & {action:Gesture}|null=null;
  private recoil:{at:number;amplitude:number;emotion:PhraseEmotion}|null=null;
  private lastEmotion:PhraseEmotion='neutral';
  private time:number|null=null;
  private q=0;
  private gazeYaw=0;
  private gazePitch=0;
  private lastAccent=-Infinity;
  constructor(rig:'vrm'|'pmx'='vrm', calibration:Partial<ActingCalibration>={}) {
    this.c={...ACTING_CALIBRATION[rig]};
    for(const k of Object.keys(this.c) as (keyof ActingCalibration)[]) {
      const v=calibration[k]; if(v!==undefined && Number.isFinite(v)) this.c[k]=Math.max(0,Math.min(3,v));
    }
  }
  beginTurn(epoch:number,turnId:number):boolean {
    if(!validId(epoch)||!validId(turnId)||epoch<this.epoch || (epoch===this.epoch&&turnId<this.turn))return false;
    if(epoch===this.epoch && turnId===this.turn) return this.armed;
    this.withdraw(); this.epoch=epoch; this.turn=turnId; this.armed=true; this.lastAccent=-Infinity;
    return true;
  }
  cue(c:ActingCue):boolean {
    if(!this.armed || c.epoch!==this.epoch || c.turnId!==this.turn || !Number.isFinite(c.accentSec) ||
      c.accentSec<=this.lastAccent) return false;
    // One upcoming accent. Queue subsequent accents in the adapter until the
    // previous recovery completes. Reject overlapping beats rather than snap.
    if(c.action==='explain'||c.action==='emphasize') {
      if(this.gesture || this.recoil || (this.time!==null && c.accentSec<this.time)) return false;
      this.gesture={...c,action:c.action};
    } else {
      this.withdraw(); this.mode=c.action;
    }
    this.lastAccent=c.accentSec; return true;
  }
  listen(at?:number):void { this.withdraw(at); }

  waitForSpeech():void {
    this.withdraw();
    this.mode = 'think';
  }

  private withdraw(at?:number) {
    this.gesture=null; this.mode='listen';
    if(this.recoil===null && this.q!==0 && this.time!==null)
      this.recoil={at:at??this.time,amplitude:this.q,emotion:this.lastEmotion};
  }
  /** Call synchronously on interruption. Invalidates all cues of this turn.
   * The last rendered pose is the starting point of a 140 ms neutral return. */
  interrupt(at?:number):void {this.withdraw(at); this.armed=false;}
  /** The replacement player's server epoch may equal the disconnected one's. */
  resetTurnScope():void {
    this.interrupt();
    this.epoch=-1;
    this.turn=-1;
  }
  /** Supplying an epoch retires it entirely, including delayed turn starts. */
  cancel(epoch?:number,at?:number):void {
    if(epoch!==undefined) {
      if(!validId(epoch)||epoch<this.epoch) return;
      this.epoch=epoch; this.turn=Infinity;
    }
    this.interrupt(at);
  }
  sample(nowSec:number, attention:Attention={}):ActingFrame {
    const now=Number.isFinite(nowSec)?Math.max(nowSec,this.time??nowSec):this.time??0;
    const dt=this.time===null?Infinity:now-this.time;
    this.time=now;
    let state:ActingState=this.mode,phase:BeatPhase='idle',activeGesture:Gesture|null=null,q=0;
    let emotion:PhraseEmotion='neutral';
    if(this.recoil) {
      emotion=this.recoil.emotion;
      const u=now>=this.recoil.at+recoverySeconds-1e-9 ? 1 : Math.max(0,now-this.recoil.at)/recoverySeconds;
      if(u<1){q=this.recoil.amplitude*(1-smooth(u));state='interrupt_recoil';phase='recovery';}
      else this.recoil=null;
    } else if(this.gesture) {
      const {action,accentSec}=this.gesture, {lead,tail,size}=beat[action], x=now-accentSec;
      emotion=this.gesture.emotion??'neutral';
      if(x>=tail)this.gesture=null;
      else if(x>=-lead) {
        activeGesture=action;state=action;
        if(x<-.025) {
          phase='anticipation';
          const u=(x+lead)/(lead-.025);
          q=u<.35?-.19*smooth(u/.35):-.19+1.10*smooth((u-.35)/.65);
        } else if(x<=.025) {
          phase='apex'; q=.91+.09*(1-smooth(Math.abs(x)/.025));
        } else {
          phase='recovery'; q=.91*(1-smooth((x-.025)/(tail-.025)));
        }
        q*=size*emotionProfiles[emotion].strength;
      }
    }
    this.q=q;
    this.lastEmotion=emotion;
    const tilt=emotionProfiles[emotion].tilt;
    // No speech-edge or silence detector drives pitch. Eyes return toward
    // the interlocutor in listen; thinking shifts the gaze slightly off axis.
    const think=state==='think';
    const targetYaw=limit(attention.gazeYaw,.30)+(think?.095:0);
    const targetPitch=limit(attention.gazePitch,.18)+(think?.055:0);
    const blend=1-Math.exp(-dt/.12);
    this.gazeYaw+=(targetYaw-this.gazeYaw)*blend; this.gazePitch+=(targetPitch-this.gazePitch)*blend;
    const blinkCycle=((now%4.7)+4.7)%4.7;
    const blink=blinkCycle>3.82 && blinkCycle<3.98?Math.sin(Math.PI*(blinkCycle-3.82)/.16)**2:0;
    return {state,phase,activeGesture,mouth:{owner:'lipSync'},
      eyeHead:{gazeYaw:this.gazeYaw*this.c.eye,gazePitch:this.gazePitch*this.c.eye,
        headYaw:(this.gazeYaw*.18+q*.013)*this.c.head,headPitch:q*.034*this.c.head,headRoll:q*tilt*this.c.head},
      upperBody:body(q,tilt,this.c),
      ambient:{breathMeters:.0015*Math.sin(now*2*Math.PI/4.1)*this.c.ambient,blink:Math.min(1,blink*this.c.ambient)}};
  }
}
