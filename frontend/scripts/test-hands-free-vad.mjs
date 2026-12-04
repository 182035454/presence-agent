import test from 'node:test';
import assert from 'node:assert/strict';
import { VoiceDetector, SpeechEndpoint } from '../src/audio/handsFreeVad.ts';
import { TurnPerformance } from '../src/audio/turnPerformance.ts';
import { MicroActing } from '../src/vrm/microActing.ts';
import { CAMERA_STALE_MS } from '../src/vision/cameraFreshness.ts';
import { act } from 'react';
import { audioDevice, loadFlows, mountApp } from './fixtures/camera-speech-app.mjs';
const {App} = await loadFlows();

const rate = 16000, size = 320;
const silence = () => new Float32Array(size);
function signal(frame, hz, sample) {
  return Float32Array.from({length: size}, (_, i) => {
    const t = (frame * size + i) / rate;
    return sample(2 * Math.PI * hz * t, t);
  });
}
const voice = i => signal(i, 176, (p,t) => (.8 + .2*Math.sin(21*t)) *
  (.032*Math.sin(p) + .077*Math.sin(3*p) + .041*Math.sin(6*p) + .019*Math.sin(11*p)));
const fan = i => signal(i, 90, p => .032*Math.sin(p) + .014*Math.sin(2*p));
const noise = (n, amp = .05) => {
  let seed = n + 1357;
  return Float32Array.from({length: size}, () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return amp * (seed / 2147483648 - 1);
  });
};

function link(playbackRms = 0) {
  const events = [], clips = [], detector = new VoiceDetector();
  const player = { currentEpoch: 1, currentTurnId: 3, invalidatedThroughTurnId: 0, isPlaying: true, audibleTime: .1,
    getPlaybackRms: () => playbackRms,
    stopTurn(id) { this.isPlaying = false; this.invalidatedThroughTurnId = id; } };
  const perf = new TurnPerformance(() => player, e => events.push(e));
  perf.phrase({mode_epoch: 1, turn_id: 3}, 'private', '你好', 0);
  perf.setMicCapabilities(true, true); // Enable during an already audible turn.
  const endpoint = new SpeechEndpoint(wav => clips.push(wav));
  function frame(samples) {
    const playing = player.isPlaying;
    const p = detector.probability(samples);
    const cut = perf.feedMicFrame(samples, rate, p);
    endpoint.frame(samples, p, playing, cut);
  }
  return {player, events, clips, detector, endpoint, perf, frame};
}

test('real PCM and local probability interrupt once at 200 ms, keeping the onset in the WAV', () => {
  const f = link();
  for (let i=0;i<60;i++) f.frame(fan(i));
  for (let i=0;i<45;i++) f.frame(noise(i));
  for (let i=0;i<40;i++) f.frame(signal(i, 960, p => .07*Math.sin(p)));
  f.frame(noise(4, .75));
  for (let i=0;i<20;i++) f.frame(silence());
  assert.deepEqual(f.events, []);
  const first = voice(0);
  for (let i=0;i<9;i++) f.frame(voice(i));
  assert.deepEqual(f.events, []);
  f.frame(voice(9));
  assert.deepEqual(f.events, [{type:'turn.interrupt', mode_epoch:1, turn_id:3}]);
  assert.equal(f.player.isPlaying, false);
  for (let i=10;i<27;i++) f.frame(voice(i));
  for (let i=0;i<35;i++) f.frame(silence());
  assert.equal(f.clips.length, 0);
  f.frame(silence()); // Exactly 720 ms since the last voiced frame.
  assert.equal(f.clips.length, 1);
  const bytes = Buffer.from(f.clips[0]);
  assert.equal(bytes.toString('ascii',0,4),'RIFF');
  assert.equal(bytes.readUInt32LE(24), rate);
  assert.equal(bytes.readUInt16LE(22), 1);
  assert.equal(bytes.readUInt16LE(34), 16);
  const start = Buffer.alloc(120 * 2);
  for(let i=0;i<120;i++) start.writeInt16LE(Math.round(first[i]*(first[i]<0?32768:32767)),i*2);
  assert.ok(bytes.indexOf(start,44)>=44, 'opening waveform was captured before the barge-in fired');
});

test('short sounds and the first 200 ms of speaker tail never enter a later utterance', () => {
  const f=link();
  for(let i=0;i<8;i++) f.frame(voice(i));
  f.player.isPlaying = false;
  for(let i=0;i<10;i++) f.frame(voice(i+8));
  for(let i=0;i<48;i++) f.frame(silence());
  for(let i=0;i<9;i++) f.frame(voice(i));
  for(let i=0;i<45;i++) f.frame(silence());
  assert.equal(f.clips.length,0);
  assert.equal(f.events.length,0);
});

test('stationary fan harmonics inside the speech band neither interrupt nor produce an idle Whisper request', () => {
  const f = link();
  const motor = i => signal(i, 187, p => .048*Math.sin(p) + .060*Math.sin(3*p) + .028*Math.sin(5*p));
  for (let i = 0; i < 100; i++) f.frame(motor(i));
  assert.equal(f.events.length, 0);
  f.player.isPlaying = false;
  for (let i = 0; i < 100; i++) f.frame(motor(i));
  for (let i = 0; i < 40; i++) f.frame(silence());
  assert.equal(f.clips.length, 0);
});

test('a gently modulated held vowel is not classified as stationary after only 240 ms', () => {
  const detector = new VoiceDetector();
  const held = i => signal(i, 200, (p, t) => (.975 + .025 * Math.sin(25 * t)) *
    (.031 * Math.sin(p) + .074 * Math.sin(3 * p) + .035 * Math.sin(5 * p)));
  const probabilities = Array.from({ length: 20 }, (_, i) => detector.probability(held(i)));
  assert.ok(probabilities[15] >= .88, 'retain the voiced portion at 320 ms');
  assert.equal(probabilities[19], 0, 'the long-window stationary decision uses 400 ms of evidence');
});

test('quiet speech with a weak consonant still barges in, and sub-noise-floor input never opens Whisper', () => {
  const f = link();
  for (let i = 0; i < 60; i++) f.frame(voice(i).map(x => x * .009));
  assert.deepEqual(f.events, []);
  const quietSyllables = i => voice(i).map(x => x * (i === 5 || i === 6 ? .072 : .18));
  for (let i = 0; i < 16; i++) f.frame(quietSyllables(i));
  assert.equal(f.events.length, 1);
  for (let i = 0; i < 40; i++) f.frame(silence());
  assert.equal(f.clips.length, 1);
});

test('a short consonant gap preserves the onset and does not count toward the 200 ms of voice', () => {
  const f = link();
  for (let i = 0; i < 6; i++) f.frame(voice(i));
  for (let i = 0; i < 3; i++) f.frame(silence());
  for (let i = 0; i < 3; i++) f.frame(voice(i + 9));
  assert.equal(f.events.length, 0);
  f.frame(voice(12)); // 200 ms voiced, 60 ms pause.
  assert.equal(f.events.length, 1);
  for (let i = 0; i < 40; i++) f.frame(silence());
  assert.equal(f.clips.length, 1, 'a complete short barge-in is usable even if followed immediately by silence');
});

test('0.14 RMS playback rejects weak but speech-shaped echo and allows an 80 ms consonant gap', () => {
  const f = link(.14);
  for (let i = 0; i < 40; i++) f.frame(voice(i).map(sample => sample * .26));
  assert.deepEqual(f.events, []);
  for (let i = 0; i < 5; i++) f.frame(voice(i));
  for (let i = 0; i < 4; i++) f.frame(silence());
  for (let i = 5; i < 9; i++) f.frame(voice(i));
  assert.deepEqual(f.events, []);
  f.frame(voice(9));
  assert.deepEqual(f.events, [{ type: 'turn.interrupt', mode_epoch: 1, turn_id: 3 }]);
});

test('a confirmed 160 ms barge-in reaches Whisper, an isolated impulsive frame never does', () => {
  const clips = [], endpoint = new SpeechEndpoint(wav => clips.push(wav));
  endpoint.frame(noise(1, .8), .99, true, false);
  for (let i = 0; i < 40; i++) endpoint.frame(silence(), 0, true, false);
  assert.equal(clips.length, 0);
  for (let i = 0; i < 8; i++) endpoint.frame(voice(i), .99, true, i === 7);
  for (let i = 0; i < 36; i++) endpoint.frame(silence(), 0, false, false);
  assert.equal(clips.length, 1);
  assert.equal(Buffer.from(clips[0]).readUInt32LE(24), rate);
  assert.ok(Buffer.from(clips[0]).subarray(44).some(sample => sample !== 0));
});

test('a tentative opening word is retained when a syllable pause delays the actual barge beyond the ring', () => {
  const f = link();
  const first = voice(0).map(x => x * .42);
  f.frame(first);
  for (let i = 1; i < 8; i++) f.frame(voice(i).map(x => x * .42));
  for (let i = 0; i < 7; i++) f.frame(silence());
  assert.equal(f.events.length, 0);
  for (let i = 0; i < 16; i++) f.frame(voice(i));
  assert.equal(f.events.length, 1);
  for (let i = 0; i < 40; i++) f.frame(silence());
  const prefix = Buffer.alloc(200);
  for (let i = 0; i < 100; i++) prefix.writeInt16LE(Math.round(first[i] * (first[i] < 0 ? 32768 : 32767)), i * 2);
  assert.ok(Buffer.from(f.clips[0]).indexOf(prefix, 44) >= 44);
});

test('natural playback tail is absent from the next valid utterance even when the user speaks right after cooldown', () => {
  const clips = [];
  const endpoint = new SpeechEndpoint(wav => clips.push(wav));
  endpoint.frame(silence(), 0, true, false);
  const tail = new Float32Array(size).fill(.75);
  for (let i = 0; i < 10; i++) endpoint.frame(tail, .99, false, false);
  for (let i = 0; i < 15; i++) endpoint.frame(voice(i), .99, false, false);
  for (let i = 0; i < 36; i++) endpoint.frame(silence(), 0, false, false);
  assert.equal(clips.length, 1);
  const data = new DataView(clips[0]);
  for (let i = 44; i < data.byteLength; i += 2) assert.ok(data.getInt16(i, true) < 15000);
});

test('a word starting just before natural playback end keeps its prefix if speech continues after cooldown', () => {
  const f = link();
  const first = voice(0).map(x => x * .43);
  f.frame(first);
  for (let i = 1; i < 7; i++) f.frame(voice(i));
  f.player.isPlaying = false;
  for (let i = 7; i < 34; i++) f.frame(voice(i));
  for (let i = 0; i < 40; i++) f.frame(silence());
  assert.equal(f.events.length, 0, 'reply already ended naturally');
  assert.equal(f.clips.length, 1);
  const prefix = Buffer.alloc(200);
  for (let i = 0; i < 100; i++) prefix.writeInt16LE(Math.round(first[i] * (first[i] < 0 ? 32768 : 32767)), i * 2);
  assert.ok(Buffer.from(f.clips[0]).indexOf(prefix, 44) >= 44);
});

test('a 21 second utterance is split into bounded PCM and the following words are still heard', () => {
  const clips=[];
  const e=new SpeechEndpoint(wav=>clips.push(wav));
  for(let i=0;i<1050;i++) e.frame(voice(i),.99,false,false);
  for(let i=0;i<40;i++) e.frame(silence(),0,false,false);
  assert.equal(clips.length,2);
  assert.ok(clips.every(wav => wav.byteLength<=44+20*rate*2));
  assert.ok(clips[1].byteLength>=44+rate*2);
});

async function appFixture(t, { ready = true, mode = 'private', owner = true, output } = {}) {
  const mic = audioDevice(), requests = [], sources = [];
  const app = await mountApp(t, App, {mode, install() {
    const video = navigator.mediaDevices.getUserMedia;
    mic.install();
    const audio = navigator.mediaDevices.getUserMedia;
    navigator.mediaDevices.getUserMedia = constraints => constraints.audio ? audio(constraints) : video(constraints);
    globalThis.fetch = async (url, options) => {
      if (url === '/api/health/providers') {
        const service = {status:'ready'};
        return Response.json({providers:{chat:service, vision:service, tts:service}, capabilities:{local_stt:ready}});
      }
      if (url.startsWith('/api/stt/')) {
        const reply = Promise.withResolvers();
        requests.push({url, options, reply});
        return reply.promise;
      }
      return new Response(null, {status:404});
    };
  }});
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'AudioContext');
  globalThis.AudioContext = class {
    state = 'running'; sampleRate = 48000;
    get currentTime() { return performance.now()/1000; }
    createAnalyser() { return {connect(){}, disconnect(){}, frequencyBinCount:128, getByteTimeDomainData(a){a.fill(128);},
      getFloatTimeDomainData: output && (a => {
        const end = this.currentTime;
        for (let i = 0; i < a.length; i++) a[i] = output(end - (a.length - i) / 48000);
      })}; }
    createGain() {return {gain:{value:1,setValueAtTime(){},cancelScheduledValues(){},linearRampToValueAtTime(){}},connect(){},disconnect(){}};}
    createBuffer(_, n, sr) {return {duration:n/sr,copyToChannel(){}};}
    createBufferSource() {
      const s = { connect(){}, start(){}, stop(){s.stopped=true;}, addEventListener(){} };
      sources.push(s); return s;
    }
    async close() {}
  };
  t.after(() => previous ? Object.defineProperty(globalThis, 'AudioContext', previous) : delete globalThis.AudioContext);
  const state = (nextMode=mode, epoch=1, controller=owner) => app.receive({type:'mode.state',
    mode:nextMode, mode_epoch:epoch, turn_id:0, is_controller:controller, recent_events:[],
    ...(nextMode==='public' ? {public_stt_token:'public-only'} : controller ? {control_token:'private-only'} : {})});
  await act(() => state());
  const toggle=()=>app.props(n=>n.type==='button' && n.props.className==='hands-free','the hands-free switch');
  const hold=()=>app.props(n=>n.type==='button' && n.props.className==='hold-speech','the PTT button');
  const open=async ()=>{
    await act(()=>toggle().onClick());
    await act(async ()=>mic.permission.resolve(mic.stream));
  };
  const frames = async (count, make) => act(()=>{
    const ctx=mic.contexts.at(-1);
    for(let i=0;i<count;i++){
      const frame=make(i);
      ctx.frame([Float32Array.from({length:960},(_,n)=>frame[Math.floor(n/3)])]);
      t.mock.timers.tick(20);
    }
  });
  const speak=async()=>{await frames(22,voice); await frames(39,silence);};
  async function changeReadiness(value) {
    ready = value;
    const drawer = app.props(n => n.type === 'button' && n.props.children === '演示与调试', 'health panel');
    await act(async () => drawer.onClick());
  }
  return {app, mic, requests, sources, toggle, hold, open, frames, speak, state, changeReadiness};
}

test('App microphone → playing PCM, mouth and actor → scoped WS interrupt, then one local WAV and user.message', async t=>{
  const f = await appFixture(t);
  await f.open();
  assert.equal(f.hold().disabled,true);
  assert.deepEqual(f.mic.constraints.audio,{channelCount:1,echoCancellation:true,noiseSuppression:true,autoGainControl:true});
  const tag={mode:'private',mode_epoch:1,turn_id:3,segment_id:1};
  const actor = new MicroActing('vrm');
  const performanceTrack = f.app.stage().performanceTrack;
  performanceTrack.bind(actor);
  const pcm=Buffer.alloc(96000);
  for(let i=0;i<pcm.length/2;i++) pcm.writeInt16LE(Math.round(8000*Math.sin(i/11)),i*2);
  await act(()=>{
    f.app.receive({type:'segment.begin',...tag,text:'我在说话'});
    f.app.receive({type:'audio.chunk',...tag,sample_rate:24000,pcm_b64:pcm.toString('base64')});
  });
  await f.app.elapse(46);
  performanceTrack.sample(actor, {mode:'private'});
  assert.equal(f.app.stage().subtitle,'我在说话');
  await f.frames(5,fan);
  await f.frames(1,()=>noise(5,.7));
  await f.frames(2,silence);
  await f.frames(9,voice);
  assert.deepEqual(f.app.messages('turn.interrupt'),[]);
  assert.equal(f.app.stage().readInteraction().mouth.activeTurnId,3);
  assert.ok(f.app.stage().readInteraction().mouth.energy>0);
  assert.ok(performanceTrack.sample(actor, {}).upperBody.rightArmPitch > 0);
  await f.frames(1,()=>voice(9));
  assert.deepEqual(f.app.messages('turn.interrupt'),[{type:'turn.interrupt',mode_epoch:1,turn_id:3}]);
  assert.ok(f.sources[0].stopped);
  assert.equal(performanceTrack.sample(actor, {}).state, 'interrupt_recoil');
  assert.equal(f.app.stage().subtitle,'');
  const mouth=f.app.stage().readInteraction().mouth;
  assert.equal(mouth.activeTurnId,null);
  assert.deepEqual([mouth.aa,mouth.ih,mouth.ou,mouth.ee,mouth.oh,mouth.energy],[0,0,0,0,0,0]);
  assert.ok(f.app.stage().readInteraction().renderMouth.energy > 0, "barge-in retains the visual tail only");
  assert.equal(performanceTrack.waiting,false);
  await f.frames(6,i=>voice(i+10));
  assert.equal(f.app.stage().readInteraction().renderMouth.energy, 0);
  assert.ok(Object.values(performanceTrack.sample(actor, {}).upperBody).every(value => value === 0));
  await f.frames(37,silence);
  assert.equal(f.requests.length,1);
  const {url, options,reply}=f.requests[0];
  assert.equal(url,'/api/stt/transcribe?mode_epoch=1');
  assert.equal(new Headers(options.headers).get('X-Control-Token'),'private-only');
  assert.equal(options.mode,'same-origin');
  assert.equal(options.redirect,'error');
  assert.equal(Buffer.from(options.body).readUInt32LE(24),16000);
  await act(async()=>reply.resolve(Response.json({text:'等等，我想说一句。',mode_epoch:1})));
  assert.deepEqual(f.app.messages('user.message').map(m=>m.text),['等等，我想说一句。']);
  // Continuous listening needs neither another click nor another mic permission.
  await f.speak();
  await act(async()=>f.requests[1].reply.resolve(Response.json({text:'……？！',mode_epoch:1})));
  await f.speak();
  await act(async()=>f.requests[2].reply.resolve(Response.json({text:'',mode_epoch:1})));
  assert.equal(f.app.messages('user.message').length,1);
  assert.equal(f.toggle()['aria-pressed'],true);
  assert.equal(f.mic.requests,1);
});

for (const why of ['privacy.cut','epoch','demotion','close','disconnect','capability loss']) {
  test('App ' + why + ' stops capture, wipes the WAV and ignores even a buffered late success', async t=>{
    const f = await appFixture(t);
    await f.open(); await f.speak();
    await f.frames(15,voice); // another utterance is already in the microphone
    const {options,reply}=f.requests[0];
    if (why === 'capability loss') await f.changeReadiness(false);
    else await act(()=>{
      if (why==='privacy.cut') f.app.props(n=>n.props.children==='切换到公开模式','cut button').onClick();
      if (why==='epoch') f.state('private',2,true);
      if (why==='demotion') f.state('private',1,false);
      if (why==='close') f.toggle().onClick();
      if (why==='disconnect') f.app.disconnect();
    });
    assert.equal(options.signal.aborted,true);
    assert.ok(new Uint8Array(options.body).every(x=>x===0));
    assert.equal(f.mic.track.stops,1);
    assert.equal(f.toggle()['aria-pressed'],false);
    await act(async()=>reply.resolve(Response.json({text:'迟到的私密内容',mode_epoch:1})));
    assert.deepEqual(f.app.messages('user.message'),[]);
  });
}

for (const why of ['Whisper unavailable','private observer']) {
test(why+' refuses capture even if a stale click executes',async t=>{
  const f=await appFixture(t,why==='private observer'?{owner:false}:{ready:false});
  assert.equal(f.toggle().disabled,true);
  assert.match(f.toggle().title,why==='private observer'?/权限/:/本机听写/);
  await act(()=>f.toggle().onClick());
  assert.equal(f.mic.requests,0);
  assert.equal(f.requests.length,0);
});
}

test('public observer uses only its public socket grant and the public epoch',async t=>{
  const f=await appFixture(t,{mode:'public',owner:false});
  assert.equal(f.toggle().disabled,false);
  await f.open(); await f.speak();
  const {url,options,reply}=f.requests[0];
  const route = new URL(url,'http://localhost');
  assert.equal(route.searchParams.get('mode'),'public');
  assert.equal(new Headers(options.headers).get('X-Control-Token'),'public-only');
  await act(async()=>reply.resolve(Response.json({text:'公开发言',mode_epoch:1})));
  const [{client_req_id, ...request}] = f.app.messages('user.message');
  assert.match(client_req_id, /^[a-f0-9-]{36}$/);
  assert.deepEqual(request,{type:'user.message',mode_epoch:1,text:'公开发言'});
});

test('delayed speaker speech alone for 800 ms cannot barge in; a second, louder voice overlapping it does',async t=>{
  function speaker(t) {
    if(t<0) return 0;
    const p=2*Math.PI*137*t+1.5*Math.sin(2*Math.PI*3*t);
    return .043*Math.sin(p)+.057*Math.sin(3*p)+.033*Math.sin(8*p)+.016*Math.sin(13*p);
  }
  const f=await appFixture(t,{output:speaker});
  await f.open();
  const tag={mode:'private',mode_epoch:1,turn_id:6,segment_id:1};
  await act(()=>{
    f.app.receive({type:'segment.begin',...tag,text:'这是一句测试播报'});
    const pcm=Buffer.alloc(96000);
    for(let i=0;i<pcm.length/2;i++) pcm.writeInt16LE(Math.round(speaker(i/24000)*32767),i*2);
    f.app.receive({type:'audio.chunk',...tag,sample_rate:24000,pcm_b64:pcm.toString('base64')});
  });
  const returned=i=>Float32Array.from({length:320},(_,n)=>.71*speaker((i*320+n)/16000-.091));
  await f.frames(40,returned);
  assert.equal(f.app.messages('turn.interrupt').length,0);
  assert.equal(f.requests.length,0);
  assert.ok(!f.sources[0].stopped);
  await f.frames(16,i=>{const v=voice(i);return returned(i+40).map((x,n)=>.30*x+v[n]);});
  assert.equal(f.app.messages('turn.interrupt').length,1);
  assert.ok(f.sources[0].stopped);
});

test('cancel before permission arrives closes the late track without interrupting or uploading',async t=>{
  const f=await appFixture(t);
  await act(()=>f.toggle().onClick());
  assert.equal(f.mic.requests,1);
  await act(()=>f.toggle().onClick());
  await act(async()=>f.mic.permission.resolve(f.mic.stream));
  assert.equal(f.mic.track.stops,1);
  assert.deepEqual(f.app.messages('turn.interrupt'),[]);
  assert.equal(f.requests.length,0);
});

test('Esc discards a pending transcription, and a fresh utterance still works on the same mic',async t=>{
  const f=await appFixture(t);
  await f.open();
  await f.speak();
  await act(()=>window.dispatchEvent(Object.assign(new Event('keydown'),{key:'Escape'})));
  assert.equal(f.requests[0].options.signal.aborted,true);
  await act(async()=>f.requests[0].reply.resolve(Response.json({text:'已经取消',mode_epoch:1})));
  await f.speak();
  await act(async()=>f.requests[1].reply.resolve(Response.json({text:'新的句子',mode_epoch:1})));
  assert.deepEqual(f.app.messages('user.message').map(m=>m.text),['新的句子']);
  assert.equal(f.mic.requests,1);
});

test('typing owns the input immediately and clears both the pending and queued utterances', async t => {
  const f = await appFixture(t);
  await f.open();
  await f.speak();
  await f.speak();
  assert.equal(f.requests.length, 1, 'only one STT upload is allowed in flight');
  const input = f.app.props(n => n.type === 'input' && 'value' in n.props, 'chat input');
  await act(() => input.onCompositionStart());
  await act(() => input.onChange({target:{value:'我改用文字'}}));
  assert.equal(f.mic.track.stops, 1);
  assert.equal(f.requests[0].options.signal.aborted, true);
  await act(async () => f.requests[0].reply.resolve(Response.json({text:'旧录音', mode_epoch:1})));
  assert.equal(f.requests.length, 1);
  assert.equal(f.app.messages('user.message').length, 0);
  await act(() => f.app.props(n => n.type === 'form', 'chat form').onSubmit({preventDefault(){}}));
  assert.deepEqual(f.app.messages('user.message').map(m => m.text), ['我改用文字']);
});

for (const change of ['bystander', 'primary lost', 'frozen camera']) {
  test('camera privacy cut cancels hands-free before the server acknowledges: ' + change, async t => {
    const f = await appFixture(t);
    await f.open();
    await f.speak();
    const camera = f.app.props(n => n.type === 'button' && n.props.children === '打开摄像头', 'camera');
    await act(async () => camera.onClick());
    const face = {originX:120, originY:100, width:80, height:80};
    for (let i = 0; i < 6; i++) await f.app.frame([face]);
    assert.equal(f.app.messages('privacy.cut').length, 0);
    await f.frames(9, voice);
    if (change === 'bystander') await f.app.frame([face, {...face, originX:420}]);
    if (change === 'primary lost') await f.app.frame([]);
    if (change === 'frozen camera') await f.app.elapse(CAMERA_STALE_MS + 501);
    assert.deepEqual(f.app.messages('privacy.cut').map(m => m.mode_epoch), [1]);
    assert.equal(f.mic.track.stops, 1);
    assert.equal(f.requests[0].options.signal.aborted, true);
    await act(async () => f.requests[0].reply.resolve(Response.json({text:'私聊旧录音', mode_epoch:1})));
    assert.deepEqual(f.app.messages('user.message'), []);
  });
}
