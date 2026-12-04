/** Mono signed PCM16, native-rate sample coordinates on ONE playback timeline.
 * startSample / sampleRate is the scheduled start (including queued silence).
 * Feed contiguous packets in order; mark final on the last packet of a segment
 * to flush its partial 20 ms window. Only beginTurn may arm a new stream.
 */
export type Vowel = 'aa' | 'ih' | 'ou' | 'ee' | 'oh';
export type MouthFrame = Record<Vowel | 'closed' | 'energy', number> & {
  activeTurnId: number | null; activeEpoch: number | null;
};
export interface PcmChunk {
  epoch: number; turnId: number; sampleRate: number;
  startSample: number; pcm: Int16Array; final?: boolean;
  /** Optional phrase starting at this packet, duration from TTS if available.
   * Text spacing is approximate; acoustic evidence takes precedence. */
  phrase?: {text: string; durationSec: number};
}
export const VRM_MOUTH = {aa:'aa',ih:'ih',ou:'ou',ee:'ee',oh:'oh'} as const;
export const PMX_MOUTH = {aa:'あ',ih:'い',ou:'う',ee:'え',oh:'お'} as const;
const keys = Object.keys(VRM_MOUTH) as Vowel[];
const unit = (x:number) => Number.isFinite(x) ? Math.max(0,Math.min(1,x)) : 0;
const validId = (x:number) => Number.isSafeInteger(x) && x>=0;
const neutral = (epoch:number|null,turn:number|null): MouthFrame => ({
  aa:0,ih:0,ou:0,ee:0,oh:0,closed:0,energy:0,activeTurnId:turn,activeEpoch:epoch,
});

// Gain acts on the summed opening. Sharpen the vowel mix separately so a louder
// syllable keeps its identity and the five overlapping targets share one lip envelope.
const visualMouth = {
  pmx: { gain: 1.65, contrast: 1.32, maximum: 0.92 },
  vrm: { gain: 1.30, contrast: 1.20, maximum: 0.88 },
};

/** Writes all five owned channels including zeros. Neutral lips represent closed.
 * Ignore missing morphs; never set blink, lookAt, emotion or arbitrary face binds.
 * three-vrm already applies block/blend overrideMouth from other expressions:
 * pass 1 there (avoid double attenuation). For a manual mixer pass its remaining
 * mouth influence, 0 when blocked. Do not edit the model's override metadata.
 */
export function mouthWeights(f:MouthFrame, rig:'vrm'|'pmx', remainingInfluence=1): Record<string,number> {
  const map=rig==='vrm'?VRM_MOUTH:PMX_MOUTH, out:Record<string,number>={};
  const { gain, contrast, maximum } = visualMouth[rig];
  let open = 0, total = 0;
  for (const k of keys) {
    const value = unit(f[k]);
    open += value;
    out[map[k]] = value ** contrast;
    total += out[map[k]];
  }
  const budget = Math.min(maximum, Math.max(0, 1 - unit(f.closed) / 0.8), open * gain) * unit(remainingInfluence);
  for (const k of keys) out[map[k]] = total > 0 ? budget * out[map[k]] / total : 0;
  return out;
}

const hz=Array.from({length:29},(_,i)=>(i+1)*100);
const templates=[[790,1260],[300,2350],[310,820],[490,2020],[510,1030]].map(([f1,f2])=>{
  const arr=hz.map(f=>Math.exp(-.5*((f-f1)/115)**2)+.66*Math.exp(-.5*((f-f2)/185)**2));
  const norm=Math.hypot(...arr);
  return arr.map(x=>x/norm);
});
const plans=new Map<number,{window:Float64Array; coeff:number[]}>();
function plan(rate:number) {
  let p=plans.get(rate);
  if(!p) {
    const n=Math.max(16,Math.round(rate/50));
    p={window:Float64Array.from({length:n},(_,i)=>.5-.5*Math.cos(2*Math.PI*(i+.5)/n)),
      coeff:hz.map(f=>2*Math.cos(2*Math.PI*f/rate))};
    plans.set(rate,p);
  }
  return p;
}
const labial=/[bpm爸八把巴白百拜班半帮包抱保宝报杯北本比笔必毕边变遍标表别宾冰并病拨波伯播博不步部布补怕爬拍排牌派盘判旁胖跑泡配陪喷朋碰捧批皮片骗偏票漂飘品拼平苹瓶坡破扑普铺妈麻马码吗买卖麦满慢忙猫毛帽没每美妹门们闷梦米迷密面免苗秒妙民名明命摸模末沫默木目]/i;
const pause=/[\s，。！？、；：…—,.!?;:]/u;
type Slot={t:number; end:number; f:MouthFrame};
export class LipSyncEngine {
  private epoch:number|null=null;
  private turn:number|null=null;
  private floorEpoch=-1;
  private floorTurn=-1;
  private frames:Slot[]=[];
  private state=neutral(null,null);
  private buf=new Int16Array(1920);
  private tapered=new Float64Array(1920);
  private count=0;
  private start=0;
  private rate=0;
  private nextSec=-Infinity;
  private envPeak=0.12;
  private noiseFloor=0.003;
  private phrase:{chars:string[];t:number;duration:number}|null=null;
  private clear() {
    this.frames=[]; this.count=0; this.rate=0; this.nextSec=-Infinity;
    this.envPeak=0.12; this.noiseFloor=0.003;
    this.phrase=null; this.state=neutral(this.epoch,this.turn);
  }
  beginTurn(epoch:number,turnId:number):boolean {
    if(!validId(epoch)||!validId(turnId)) return false;
    if(this.epoch===epoch && this.turn===turnId) return true;
    if(epoch<this.floorEpoch || (epoch===this.floorEpoch && turnId<=this.floorTurn)) return false;
    this.floorEpoch=this.epoch=epoch; this.floorTurn=this.turn=turnId; this.clear();
    return true;
  }
  /** No args cuts the current turn. With just epoch retire the entire epoch;
   * with both, retire through that turn. Delayed older cuts leave new audio alone. */
  cancel(epoch=this.epoch??this.floorEpoch, turnId?:number):void {
    const through=arguments.length===0?this.floorTurn:(turnId??Infinity);
    if(!validId(epoch) || (through!==Infinity&&!validId(through))) return;
    if(epoch<this.floorEpoch || (epoch===this.floorEpoch && through<this.floorTurn)) return;
    this.floorEpoch=epoch; this.floorTurn=through; this.epoch=this.turn=null; this.clear();
  }
  /** Clear playback, retaining the stale packet barrier. For a new connection
   * which reuses epoch/turn numbers construct a new engine. */
  reset():void { this.cancel(); }

  push(c:PcmChunk):boolean {
    if(c.epoch!==this.epoch || c.turnId!==this.turn || !c.pcm.length ||
      !(Number.isFinite(c.sampleRate) && c.sampleRate>=8000 && c.sampleRate<=96000) || !validId(c.startSample)) return false;
    const t=c.startSample/c.sampleRate, eps=.51/c.sampleRate;
    if(t<this.nextSec-eps) return false;
    const gap=t>this.nextSec+eps;
    if(gap || c.sampleRate!==this.rate) {
      if(this.count) this.emit();
      if(gap) this.state=neutral(this.epoch,this.turn);
      this.rate=c.sampleRate;
    }
    if(c.phrase) {
      // A short last window belongs to the previous phrase.
      if(this.count) this.emit();
      const chars=Array.from(c.phrase.text.trim());
      this.phrase=chars.length && Number.isFinite(c.phrase.durationSec) && c.phrase.durationSec>0 ?
        {chars,t,duration:c.phrase.durationSec}:null;
    }
    const size=Math.max(16,Math.round(this.rate/50));
    if(size>this.buf.length) {
      this.buf=new Int16Array(size);
      this.tapered=new Float64Array(size);
    }
    for(let i=0;i<c.pcm.length;) {
      if(!this.count) this.start=c.startSample+i;
      const take=Math.min(size-this.count,c.pcm.length-i);
      this.buf.set(c.pcm.subarray(i,i+take),this.count);
      this.count+=take; i+=take;
      if(this.count===size) this.emit();
    }
    this.nextSec=(c.startSample+c.pcm.length)/this.rate;
    if(c.final && this.count) this.emit();
    return true;
  }

  endSegment(epoch:number, turnId:number):void {
    if (epoch !== this.epoch || turnId !== this.turn) return;
    if (this.count) this.emit();
    this.phrase = null;
  }

  private emit() {
    const n=this.count, rate=this.rate, {window,coeff}=plan(rate);
    const t=this.start/rate, dt=n/rate, f=neutral(this.epoch,this.turn);
    let power=0,mean=0;
    for(let i=0;i<n;i++) mean+=this.buf[i];
    mean/=n;
    for(let i=0;i<n;i++) {
      const x=(this.buf[i]-mean)/32768;
      this.tapered[i]=x*window[Math.floor(i*window.length/n)]; power+=x*x;
    }
    const rms=Math.sqrt(power/n);
    if(rms<=0.008) {
      this.noiseFloor=Math.max(0.003,Math.min(0.0075,this.noiseFloor+(rms-this.noiseFloor)*0.12));
    }
    const gate=this.noiseFloor;
    if(rms>gate) {
      if(rms>this.envPeak) this.envPeak+=(rms-this.envPeak)*0.25;
      else this.envPeak=Math.max(0.075,this.envPeak+(rms-this.envPeak)*0.015);
      const normRms=rms*(0.12/Math.max(0.075,this.envPeak));
      const bands=coeff.map(co=>{
        let a=0,b=0;
        for(let j=0;j<n;j++){const v=this.tapered[j]+co*a-b;b=a;a=v;}
        return Math.max(0,a*a+b*b-co*a*b);
      });
      const total=bands.reduce((s,x)=>s+x,1e-15);
      const bass=(bands[0]+bands[1])/total;
      const ph=this.phrase;
      const ix=ph?((t+dt*.5-ph.t)/ph.duration)*ph.chars.length:-1;
      const ch=ph?.chars[Math.floor(ix)]??'';
      const onset=ix-Math.floor(ix)<.45 && labial.test(ch);
      // Use normalized loudness so high-loudness real TTS keeps b/p/m closures
      // and quiet speech still opens naturally, while breath noise stays closed.
      const closed=unit((bass-(onset?.32:.46))/.36)*unit((.13-normRms)/.06);
      const strength=unit((normRms-gate)*6.8);
      const scores=templates.map(row=>row.reduce((s,w,i)=>s+w*bands[i],0)/total);
      const best=Math.max(...scores);
      const vote=scores.map(s=>Math.exp(24*(s-best)));
      const sum=vote.reduce((s,x)=>s+x,0);
      const ease=(from:number,to:number,rise:number,fall:number)=>
        to+(from-to)*Math.exp(-dt/(to>from?rise:fall));
      f.closed=ease(this.state.closed,closed,.009,.018);
      f.energy=ease(this.state.energy,strength,.012,.028);
      // Give quiet punctuation a faster release. Blend acoustic targets from
      // successive windows, then limit total open morph weight under closure.
      let open=0;
      for(const [j,k] of keys.entries()) {
        f[k]=ease(this.state[k],strength*(1-closed)*vote[j]/sum,.014,pause.test(ch)?.022:.034);
        open+=f[k];
      }
      const scale=Math.min(1,(1-f.closed)/Math.max(open,1e-12));
      for(const k of keys) f[k]*=scale;
    }
    this.frames.push({t,end:t+dt,f}); this.state=f; this.count=0;
  }

  /** Query the render cursor in samples at clockRate (may differ from PCM rate).
   * outputLatencySec delays the mouth if the cursor precedes hardware output;
   * use 0 when the cursor already represents audible samples. No wall clock.
   * Intended for forward playback; history before the last ~10 s can be evicted. */
  sampleAt(playbackSample:number,clockRate:number,outputLatencySec=0):MouthFrame {
    const t=playbackSample/clockRate-Math.max(0,outputLatencySec);
    const frames=this.frames;
    let lo=0,hi=frames.length;
    while(lo<hi){const mid=Math.floor((lo+hi)/2);if(frames[mid].t<=t)lo=mid+1;else hi=mid;}
    const a=frames[lo-1], previous=frames[lo-2], next=frames[lo];
    if(lo>1024) frames.splice(0,lo-512);
    if(!a || !Number.isFinite(t) || !(clockRate>0) || t>=a.end) return neutral(this.epoch,this.turn);
    const beforeCenter=t<(a.t+a.end)/2;
    const left=beforeCenter?previous:a, right=beforeCenter?a:next;
    if(!left || !right || Math.abs(right.t-left.end)>1e-6) return {...a.f};
    const alpha=unit((2*t-left.t-left.end)/(right.t+right.end-left.t-left.end));
    const out={...left.f};
    for(const k of [...keys,'closed','energy'] as const) out[k]+=(right.f[k]-out[k])*alpha;
    return out;
  }
}
