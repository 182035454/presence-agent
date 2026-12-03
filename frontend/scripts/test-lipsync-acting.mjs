import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

// Early Node 22 has no native TS loader. The fallback compiles in memory only.
async function moduleAt(path) {
  const url = new URL(path, import.meta.url);
  try { return await import(url); } catch (e) {
    if (e.code !== 'ERR_UNKNOWN_FILE_EXTENSION') throw e;
    const ts = (await import('typescript')).default;
    const source = await readFile(url, 'utf8');
    const { outputText } = ts.transpileModule(source, { compilerOptions: {
      target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext,
    } });
    return import('data:text/javascript;base64,' + Buffer.from(outputText).toString('base64'));
  }
}
const { LipSyncEngine, VRM_MOUTH, PMX_MOUTH, mouthWeights } = await moduleAt('../src/audio/lipSyncEngine.ts');
const { MicroActing } = await moduleAt('../src/vrm/microActing.ts');

// One score per spoken character. / is punctuation, prefixes b/p/m mark lip seals.
// Two vowel symbols within a syllable trace its changing resonance.
const corpus = [
  ['爸爸买米。', 'ba ba mai mi /'],
  ['妈妈慢慢来。', 'ma ma ma ma ai /'],
  ['跑步别急。', 'pao bu bie i /'],
  ['苹果派，好吃。', 'pi uo pai / ao i /'],
  ['杯子不满。', 'bei i bu ma /'],
  ['门牌八号。', 'me pai ba ao /'],
  ['明白以后再说。', 'mi bai i ou ai uo /'],
  ['泡沫漂走了。', 'pao mo piao ou e /'],
  ['把票给我。', 'ba piao ei uo /'],
  ['白猫扑过来。', 'bai mao pu uo ai /'],
  ['一二三，八秒。', 'i e a / ba miao /'],
  ['五百零八。', 'u bai i ba /'],
  ['银行旁边。', 'i a pa bia /'],
  ['重新排队。', 'o i pai uei /'],
  ['音乐，真美。', 'i ue / e mei /'],
  ['长大别怕。', 'a a bie pa /'],
  ['不要碰，等我。', 'bu iao pe / e uo /'],
  ['拍拍手，再来。', 'pai pai ou / ai ai /'],
  ['麻烦把门关上。', 'ma a ba me ua a /'],
  ['我明白，先别——等等！', 'uo mi bai / ia bie / / e e /'],
];
const vowel = { a:'aa', i:'ih', u:'ou', e:'ee', o:'oh' };
const bands = { a:[780,1290], i:[295,2380], u:[315,825], e:[495,2030], o:[505,1010] };
const names = Object.values(vowel);
const zeroMouth = x => names.concat('closed','energy').every(k => x[k] === 0);
const p95 = a => a.toSorted((x,y)=>x-y)[Math.ceil(.95*a.length)-1];
const id = {epoch:3,turnId:7};
function synth(sentence, score, rate, variant) {
  const tokens = score.split(' ');
  assert.equal([...sentence].length,tokens.length,sentence);
  const chunks=[], marks=[], pauses=[];
  let n=0, previous=null;
  function part(ms, fn) {
    const b=new Int16Array(Math.round(rate*ms/1000));
    for(let j=0;j<b.length;j++) b[j]=Math.round(fn(j/rate,j/b.length,(n+j)/rate)*32767);
    n+=b.length; chunks.push(b);
  }
  const wave=(hz,t)=>Math.sin(2*Math.PI*hz*t);
  for(const [j,token] of tokens.entries()) {
    if(token==='/') {
      pauses.push(n/rate); part(135+variant%37,()=>0); previous=null; continue;
    }
    const seal=/^[bpm]/.test(token);
    if(seal) {
      marks.push({k:'closed',t:n/rate});
      // Weak voiced murmur for m; shorter attenuated prevoicing for b/p.
      part((token[0]==='m'?78:57)+(variant+j)%12,(t)=>.029*wave(135+variant%18,t)+.008*wave(265,t));
      previous=null;
    }
    for(const sound of token.slice(seal?1:0)) {
      if(previous!==sound) marks.push({k:vowel[sound],t:n/rate});
      const [f1,f2]=bands[sound], detune=1+.018*Math.sin(j+variant);
      part(104+(j*17+variant*9)%62,(t,_,abs)=>
        .22*wave(f1*detune,t)+.16*wave(f2*detune,t)+.051*wave(120+variant,abs));
      previous=sound;
    }
  }
  const pcm=new Int16Array(n); let pos=0;
  for(const b of chunks) { pcm.set(b,pos); pos+=b.length; }
  return {pcm,marks,pauses};
}

test('20 Mandarin scores at each native rate, measured at render frames on the audible timeline',t=>{
  for(const rate of [24000,32000]) {
    const errors=[], closureErrors=[];
    const rendered = {vrm: [], pmx: []};
    let missing=0,cutCount=0;
    for(const [i,[sentence,score]] of corpus.entries()) {
      const e=new LipSyncEngine(), {pcm,marks,pauses}=synth(sentence,score,rate,i);
      const offset=rate*2+137, latency=.063;
      assert.ok(e.beginTurn(id.epoch,id.turnId));
      let pos=0;
      while(pos<pcm.length) {
        const next=Math.min(pcm.length,pos+301+(pos%1201));
        assert.ok(e.push({...id,sampleRate:rate,startSample:offset+pos,pcm:pcm.subarray(pos,next),
          ...(pos===0?{phrase:{text:sentence,durationSec:pcm.length/rate}}:{}),final:next===pcm.length}));
        pos=next;
      }
      // The last utterance really is interrupted while the vowel is sounding.
      const cut=i===19?pauses[1]-.035:Infinity;
      const frames=[];
      for(let tick=-5;;tick++) {
        const time=tick/60;
        if(time>=cut) {
          assert.ok(frames.at(-1).f.energy>.1);
          e.cancel(); cutCount++;
          assert.ok(zeroMouth(e.sampleAt(offset+Math.round((time+latency)*rate),rate,latency)));
          assert.equal(e.push({...id,sampleRate:rate,startSample:offset+pcm.length,pcm}),false);
          break;
        }
        if(time>pcm.length/rate+.05) break;
        const f=e.sampleAt(offset+Math.round((time+latency)*rate),rate,latency);
        assert.ok([...names,'closed','energy'].every(k=>f[k]>=0 && f[k]<=1));
        if(time<-.005 || pauses.some(p=>time>p+.065 && time<p+.115)) assert.ok(zeroMouth(f));
        frames.push({time,f});
      }
      for (const format of ['vrm', 'pmx']) {
        const map = format === 'vrm' ? VRM_MOUTH : PMX_MOUTH;
        const changes = [];
        let previous;
        for (const { time, f } of frames) {
          const weights = mouthWeights(f, format);
          const dominant = names.reduce((a,b) => weights[map[a]] > weights[map[b]] ? a : b);
          const closed = f.closed >= .50 && Math.max(...Object.values(weights)) < .21;
          const label = closed ? 'closed' : weights[map[dominant]] >= .21 ? dominant : null;
          if (label && label !== previous) changes.push({ t:time, k:label });
          previous = label;
        }
        let used = -1;
        for (const mark of marks.filter(m => m.t + .06 < cut)) {
          const next = changes.findIndex((x,j) => j > used && x.k === mark.k && x.t >= mark.t-.034 && x.t <= mark.t+.135);
          assert.ok(next >= 0, format + ' ' + sentence + ' missing visible ' + mark.k);
          rendered[format].push(Math.abs(changes[next].t-mark.t)*1000); used=next;
        }
      }
      const observed=[];
      let prior=null;
      for(const {time,f} of frames) {
        const k=f.closed>=.50?'closed':names.reduce((a,b)=>f[a]>f[b]?a:b);
        const label=f[k]>=.21?k:null;
        if(label && label!==prior) observed.push({t:time,k:label});
        prior=label;
      }
      let used=-1;
      for(const m of marks.filter(m=>m.t+.06<cut)) {
        const index=observed.findIndex((x,j)=>j>used && x.k===m.k && x.t>=m.t-.034 && x.t<=m.t+.135);
        if(index<0 && m.k==='closed') {missing++;continue;}
        assert.ok(index>=0,`${rate} ${sentence} missing ${m.k} at ${m.t.toFixed(3)}s`);
        used=index;
        const err=Math.abs(observed[index].t-m.t)*1000;
        errors.push(err); if(m.k==='closed') closureErrors.push(err);
      }
    }
    t.diagnostic(JSON.stringify({rate,sentences:corpus.length,keypoints:errors.length,mouthP95ms:p95(errors),
      closures:closureErrors.length,closureP95ms:p95(closureErrors),missing,midSentenceCuts:cutCount}));
    for (const [format,values] of Object.entries(rendered)) {
      assert.ok(p95(values) <= 100); t.diagnostic(JSON.stringify({rate,format,renderedKeypoints:values.length,renderedP95ms:p95(values)}));
    }
    assert.equal(missing,0); assert.ok(p95(errors)<=100); assert.equal(cutCount,1);
  }
});

test('rate switch, gaps, stale turns, reset and mouth-only morph ownership',t=>{
  const e=new LipSyncEngine();
  const push=(epoch,turnId,rate,sec)=>e.push({epoch,turnId,sampleRate:rate,startSample:Math.round(sec*rate),
    pcm:synth('啊','a',rate,1).pcm,final:true});
  assert.ok(e.beginTurn(2,8)); assert.ok(push(2,8,24000,1)); assert.ok(push(2,8,32000,1.3));
  assert.ok(e.sampleAt(32000*1.04,32000).aa>.4);
  assert.ok(zeroMouth(e.sampleAt(24000*1.2,24000)));
  const f=e.sampleAt(32000*1.35,32000); assert.equal(f.activeTurnId,8);
  assert.deepEqual(Object.keys(mouthWeights(f,'vrm')),Object.values(VRM_MOUTH));
  assert.deepEqual(Object.keys(mouthWeights(f,'pmx')),Object.values(PMX_MOUTH));
  assert.equal(Math.max(...Object.values(mouthWeights(f,'vrm',0))),0);
  assert.equal(push(2,8,24000,1),false); // overlapping stale chunks
  e.cancel(2,7); assert.equal(e.sampleAt(43200,32000).activeTurnId,8);
  e.cancel(2,8); assert.ok(zeroMouth(e.sampleAt(43200,32000)));
  assert.equal(e.beginTurn(2,8),false); assert.ok(e.beginTurn(2,9));
  assert.ok(push(2,9,32000,2)); const fresh=e.sampleAt(65600,32000);
  let rejected=0;
  for(let i=0;i<100;i++) {
    const stale=i%2?[2,8]:[1,99];
    if(!push(...stale,24000,3+i)) rejected++;
  }
  assert.deepEqual(e.sampleAt(65600,32000),fresh); assert.equal(rejected,100);
  e.reset(); assert.ok(zeroMouth(e.sampleAt(65600,32000))); assert.equal(push(2,9,32000,3),false);
  t.diagnostic(`stale PCM rejected ${rejected}/100; cancelled mouth weights all zero`);
});

test('actual shoulder/chest trajectories peak near accent and withdraw on cut',t=>{
  const err=[]; let rejected=0,residual=0;
  for(const rig of ['vrm','pmx']) for(let i=0;i<20;i++) {
    const actor=new MicroActing(rig), accent=1+i*.007;
    actor.beginTurn(3,7);
    const cue={...id,action:i%2?'explain':'emphasize',accentSec:accent};
    assert.ok(actor.cue(cue));
    const samples=[];
    for(let n=0;n<110;n++) {
      const time=n/48, f=actor.sample(time);
      samples.push({time,angle:f.upperBody.chestPitch,phase:f.phase});
    }
    assert.ok(samples.some(s=>s.phase==='anticipation' && s.angle<0));
    assert.ok(samples.some(s=>s.phase==='recovery'));
    assert.equal(samples.at(-1).angle,0);
    const peak=samples.reduce((a,b)=>a.angle>b.angle?a:b);
    assert.ok(peak.angle>.01); err.push(Math.abs(peak.time-accent)*1000);
    const later={...cue,accentSec:4}; assert.ok(actor.cue(later));
    const at=actor.sample(4);
    if(i%2) actor.cancel(3); else actor.interrupt();
    const recoil=actor.sample(4);
    assert.equal(recoil.state,'interrupt_recoil'); assert.equal(recoil.activeGesture,null);
    assert.equal(recoil.upperBody.chestPitch,at.upperBody.chestPitch);
    if(!actor.cue(later)) rejected++;
    const halfway=actor.sample(4.07); assert.ok(halfway.upperBody.chestPitch<at.upperBody.chestPitch);
    const end=actor.sample(4.14);
    residual+=Object.values(end.upperBody).filter(v=>v!==0).length;
    assert.equal(end.state,'listen');
  }
  assert.equal(residual,0); assert.equal(rejected,40); assert.ok(p95(err)<=150);
  t.diagnostic(JSON.stringify({accents:err.length,apexP95ms:p95(err),lateGesturesRejected:rejected,residual}));
});

test('listening never nods on gaps and gaze returns from thinking',t=>{
  const a=new MicroActing('vrm'); a.beginTurn(3,7);
  assert.ok(a.cue({...id,action:'think',accentSec:0}));
  assert.ok(Math.abs(a.sample(.5).eyeHead.gazeYaw)>.01);
  assert.ok(a.cue({...id,action:'listen',accentSec:.6}));
  let maxPitch=0, turns=0;
  for(let n=0;n<600;n++){
    const time=.6+n/60;
    const f=a.sample(time,{voiceActive:Math.floor(n/12)%2===0,gazeYaw:0});
    maxPitch=Math.max(maxPitch,Math.abs(f.eyeHead.headPitch));
    if(n%24===12)turns++;
    assert.equal(f.activeGesture,null);
  }
  assert.ok(Math.abs(a.sample(10.6).eyeHead.gazeYaw)<.001);
  assert.equal(maxPitch,0); t.diagnostic(`listen pauses=${turns}, nods=0, peak pitch=${maxPitch} rad`);
});

test('vowel transition is continuous across analysis windows and independent of packet splits',()=>{
  const rate=24000, {pcm}=synth('啊衣','a i',rate,0);
  const a=new LipSyncEngine(), b=new LipSyncEngine();
  for(const e of [a,b]) {
    e.beginTurn(3,7);
    for(let i=0;i<pcm.length;) {
      const end=Math.min(pcm.length,i+(e===a?pcm.length:97));
      e.push({...id,sampleRate:rate,startSample:i,pcm:pcm.subarray(i,end),final:end===pcm.length});
      i=end;
    }
  }
  let mixed=false;
  for(let i=1;i<pcm.length;i+=1) {
    const f=a.sampleAt(i,rate);
    if(i%43===0) assert.deepEqual(f,b.sampleAt(i,rate));
    if(f.aa>.1 && f.ih>.1) mixed=true;
    if(i%480===0) assert.ok(Math.abs(f.ih-a.sampleAt(i-1,rate).ih)<.01,'jump at window boundary');
  }
  assert.ok(mixed);
});

test('epoch cut also blocks later turn-start callbacks from that epoch',()=>{
  const e=new LipSyncEngine();
  e.beginTurn(3,7); e.cancel(3);
  assert.equal(e.beginTurn(3,8),false); assert.ok(e.beginTurn(4,1));
  e.cancel(3); assert.equal(e.sampleAt(0,24000).activeEpoch,4);
  const a=new MicroActing('vrm');
  a.beginTurn(3,7); a.cancel(3);
  assert.equal(a.beginTurn(3,8),false); assert.ok(a.beginTurn(4,1));
  a.cancel(3);
  assert.ok(a.cue({epoch:4,turnId:1,action:'emphasize',accentSec:1}));
});

test('visual vowels lift quiet speech, preserve identity, share one bounded opening, and seal instantly', () => {
  const muted={aa:0,ih:0,ou:0,ee:0,oh:0,closed:0,energy:.4};
  for (const [format,map] of [['pmx', PMX_MOUTH], ['vrm',VRM_MOUTH]]) {
    for(const k of names) {
      const w=mouthWeights({...muted,[k]:.38},format);
      assert.ok(w[map[k]] >= (format==='pmx'?.60:.48));
      for(const other of names.filter(x=>x!==k))assert.equal(w[map[other]],0);
    }
    const mixed=mouthWeights({...muted,aa:.3,ih:.09},format);
    assert.ok(mixed[map.aa]/mixed[map.ih]>.3/.09);
    const extreme=mouthWeights({...muted,aa:2,ih:1,ee:NaN,oh:Infinity},format);
    assert.ok(Object.values(extreme).every(v=>Number.isFinite(v)&&v>=0&&v<=1));
    assert.ok(Object.values(extreme).reduce((a,b)=>a+b,0)<=.93);
    for(const f of [{...muted,aa:1,closed:1},muted]) assert.deepEqual(Object.values(mouthWeights(f,format)),[0,0,0,0,0]);
  }
});
test('speaking beats reach the upper torso and arm with bounded head and elbow rotation in both formats', () => {
  for(const format of ['vrm','pmx']) {
    const apex = action => { const actor=new MicroActing(format); actor.beginTurn(3,7); actor.cue({...id,action,accentSec:1});return actor.sample(1); };
    const a=apex('explain'), b=apex('emphasize');
    assert.ok(a.upperBody.rightArmPitch>.09 && a.upperBody.chestPitch>.045);
    assert.ok(b.upperBody.rightElbowFlex>a.upperBody.rightElbowFlex && b.upperBody.rightElbowFlex<=.27);
    assert.ok(b.eyeHead.headPitch>=.03 && b.eyeHead.headPitch<.04);
  }
});
