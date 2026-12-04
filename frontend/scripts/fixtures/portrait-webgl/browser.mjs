// Browser-only fixture. All rig, animation, expression and physics code comes from src.
import * as T from "three";
import { loadAvatar, relaxArms, framePortrait, portraitFov, getMmdBones } from "../../../src/vrm/avatarRig.ts";
import { VrmaPlayer } from "../../../src/vrm/vrmaPlayer.ts";
import { emotionProfiles } from "../../../src/vrm/phraseEmotion.ts";
import { VRM_MOUTH, PMX_MOUTH, mouthWeights } from "../../../src/audio/lipSyncEngine.ts";

const format = document.querySelector('meta[name="format"]').content;
const phase = document.querySelector('meta[name="phase"]').content;
const W = 960, H = 864, WW=1360, WH=960, dt = 1 / 30;
const views = [-30, 0, 30], viewIds = ["m30", "front", "p30"];
const expected = ["idle_loop", "LookAround", "Thinking", "Relax", "Sleepy", "Blush"];
const wait = ms => new Promise(r => setTimeout(r, ms));
const check = (v, msg) => { if (!v) throw Error(msg); };
const vec = () => new T.Vector3();
const emptyMouth = { aa:0, ih:0, ou:0, ee:0, oh:0, closed:0, energy:0, activeTurnId:1, activeEpoch:1 };
async function post(path, data, type = "application/json") {
  const res = await fetch("/" + path, { method:"POST", headers:{"Content-Type":type}, body:type === "image/png" ? data : JSON.stringify(data) });
  check(res.ok, "Report POST failed: " + res.status);
}
async function note(event) { await post("progress", {event}); }

function textureInventory(root) {
  const textures = new Set();
  root.traverse(o => {
    for (const m of [].concat(o.material ?? [])) {
      for (const v of Object.values(m)) if (v?.isTexture) textures.add(v);
      for (const u of Object.values(m.uniforms ?? {})) if (u?.value?.isTexture) textures.add(u.value);
    }
  });
  const decoded = [...textures].filter(t => {
    const im = t.source?.data;
    return im && (im.naturalWidth ?? im.width) > 0 && (im.naturalHeight ?? im.height) > 0;
  }).length;
  return { count:textures.size, decoded };
}

async function loadActivePlayer(target) {
  // Observe only the public registration seam. The shipped loader decides which files to load.
  const add = VrmaPlayer.prototype.addClip, clips = new Map();
  let player;
  try {
    VrmaPlayer.prototype.addClip = function(name, clip) {
      if (this === player) clips.set(name, clip);
      return add.call(this, name, clip);
    };
    player = VrmaPlayer.load(target);
    const end = performance.now() + 45000;
    while (clips.size < expected.length && performance.now() < end) await wait(25);
    check(JSON.stringify([...clips.keys()].sort()) === JSON.stringify([...expected].sort()), "Unexpected installed motion list");
    return { player, clips };
  } finally { VrmaPlayer.prototype.addClip = add; }
}

function snapshot(root) {
  // Includes the evaluated raw bones, spring/cloth followers and final morph weights.
  // Restoring a frame for drawing never steps the mixer or the physics world.
  const nodes = [];
  root.traverse(o => nodes.push([o, o.position.clone(), o.quaternion.clone(), o.scale.clone(), o.morphTargetInfluences?.slice()]));
  return () => {
    for (const [o,p,q,s,m] of nodes) {
      o.position.copy(p); o.quaternion.copy(q); o.scale.copy(s);
      if (m) for (let i=0; i<m.length; ++i) o.morphTargetInfluences[i]=m[i];
    }
    root.updateMatrixWorld(true);
  };
}

function faceRegions(rig, cameras) {
  const gather = key => {
    const pairs = rig.vrm
      ? (rig.vrm.expressionManager.getExpression(key)?.binds ?? []).flatMap(b=>(b.primitives ?? []).map(m=>[m,b.index]))
      : [[rig.root,rig.root.morphTargetDictionary[key === "aa" ? PMX_MOUTH.aa : "まばたき"]]];
    const points = [];
    for (const [mesh, i] of pairs) {
      const g=mesh.geometry, shape=g.morphAttributes.position?.[i];
      if (!shape) continue;
      const base=g.morphTargetsRelative ? null : g.attributes.position;
      for(let k=0;k<shape.count;k++) {
        const p=vec().fromBufferAttribute(shape,k);
        if(base) p.sub(vec().fromBufferAttribute(base,k));
        if(p.lengthSq()<1e-14) continue;
        points.push(mesh.getVertexPosition(k,p).applyMatrix4(mesh.matrixWorld));
      }
    }
    check(points.length>0,"Missing rendered face landmarks for "+key);
    return points;
  };
  const lips=gather("aa"), lids=gather("blink");
  const bounds=(points,cam)=>{
    const xy=points.map(p=>p.clone().project(cam));
    const range=a=>{a.sort((x,y)=>x-y); return [a[Math.floor(a.length*.025)],a[Math.min(a.length-1,Math.floor(a.length*.975))]];};
    const [l,r]=range(xy.map(p=>(p.x+1)*W/2)),[t,b]=range(xy.map(p=>(1-p.y)*H/2));
    return [Math.floor(l),Math.floor(t),Math.ceil(r),Math.ceil(b)];
  };
  return cameras.map(cam=>({lips:bounds(lips,cam),lids:bounds(lids,cam)}));
}

async function run() {
  await note("fixture-loaded");
  const scene = new T.Scene(), vrm = format === "vrm";
  const renderer = new T.WebGLRenderer({ antialias:true, alpha:true, preserveDrawingBuffer:true });
  document.body.appendChild(renderer.domElement);
  renderer.setPixelRatio(1); renderer.setSize(W,H,false);
  renderer.outputColorSpace=T.SRGBColorSpace; renderer.toneMapping=T.ACESFilmicToneMapping;
  renderer.setClearColor(0x000000,0); renderer.toneMappingExposure=vrm ? .86 : 1.08;
  const gl=renderer.getContext(), ext=gl.getExtension("WEBGL_debug_renderer_info");
  const graphics={version:gl.getParameter(gl.VERSION),renderer:ext && gl.getParameter(ext.UNMASKED_RENDERER_WEBGL),
    vendor:ext && gl.getParameter(ext.UNMASKED_VENDOR_WEBGL),attributes:gl.getContextAttributes(),ua:navigator.userAgent};
  check(/WebGL 2/i.test(graphics.version) && /SwiftShader/i.test(graphics.renderer),"Expected WebGL2 on software ANGLE: "+JSON.stringify(graphics));
  let shaderError=false; renderer.debug.onShaderError=()=>{ shaderError=true; };
  const h=new T.HemisphereLight(0xf0f6ff,0x2b3347,vrm ? .65:1.05);
  const key=new T.DirectionalLight(0xfff6ec,vrm ? .94:1.45), rim=new T.DirectionalLight(0xbad7f4,vrm ? 1.18:.87);
  key.position.set(1.2,2,2.2); rim.position.set(-1.3,.95,-2);
  const target=new T.Object3D(); target.position.set(0,1.42,2); scene.add(h,key,rim,target);
  await note("verified-software-webgl2");
  const rig=await loadAvatar({format,url:vrm?"/avatar.vrm":"/mmd/model.pmx",name:format},target);
  if(!vrm) check(rig.physicsStats?.profile==="portrait" && rig.physicsStats.dynamicRigidBodies>0,"Real PMX portrait physics failed to initialize");
  const {player,clips}=await loadActivePlayer(rig.vrm ?? rig.root);
  relaxArms(rig); scene.add(rig.root);
  const template=new T.PerspectiveCamera(portraitFov,W/H,.1,20), portrait=framePortrait(rig,template);
  const {head,height}=portrait, dist=Math.hypot(template.position.x-head.x,template.position.z-head.z);
  const cameras=views.map(deg=>{
    const c=template.clone(), a=T.MathUtils.degToRad(deg);
    c.position.set(head.x+dist*Math.sin(a),template.position.y,head.z+dist*Math.cos(a));
    c.lookAt(head.x,c.position.y,head.z); c.updateMatrixWorld(true); return c;
  });
  target.position.set(head.x+height*Math.sin(portrait.orbit),head.y,head.z+height*Math.cos(portrait.orbit));
  const end=performance.now()+75000;
  let textures;
  do { textures=textureInventory(rig.root); if(textures.count && textures.count===textures.decoded) break; await wait(30); } while(performance.now()<end);
  check(textures.count>0 && textures.decoded===textures.count,"Model textures not ready: "+JSON.stringify(textures));
  const report={format,phase,graphics,size:[W,H],fps:30,views,productionOrbitDegrees:T.MathUtils.radToDeg(portrait.orbit),
    cameras:cameras.map(c=>({position:c.position.toArray(),target:[head.x,c.position.y,head.z],fov:c.fov,near:c.near,far:c.far})),
    physics:rig.physicsStats ?? {profile:"VRM runtime spring manager",joints:rig.vrm?.springBoneManager?.joints?.size ?? null},
    textures,enabled:Object.fromEntries(expected.map(k=>[k,{duration:clips.get(k).duration,tracks:clips.get(k).tracks.length}])),rows:[],captures:[]};
  const save=async (id,camSet=cameras,labels=viewIds)=>{
    const w=camSet===cameras?W:WW, h=camSet===cameras?H:WH;
    if(renderer.domElement.width!==w || renderer.domElement.height!==h) renderer.setSize(w,h,false);
    for(let i=0;i<camSet.length;i++) {
      renderer.render(scene,camSet[i]);
      check(!shaderError && !gl.isContextLost() && gl.getError()===gl.NO_ERROR,"WebGL drawing failure");
      check(renderer.info.render.triangles>0 && renderer.info.render.calls>0,"Empty draw");
      const name=id+"-"+labels[i], blob=await new Promise(resolve=>renderer.domElement.toBlob(resolve,"image/png"));
      check(blob && blob.size>16000,"Empty PNG"); await post("frame/"+name,blob,"image/png");
      report.captures.push({name,bytes:blob.size,triangles:renderer.info.render.triangles,calls:renderer.info.render.calls});
    }
  };
  const bones=vrm ? Object.fromEntries(Object.entries(rig.vrm.humanoid.rawHumanBones).map(([k,b])=>[k,b.node])):getMmdBones(rig.root);
  let blink=0, smile=0, gazeWeight=1, steps=0;
  const step=(active,random=()=>.5)=>{
    const state=player.update(dt,active,random);
    if(steps++===0) rig.resetPhysics?.();
    blink=T.MathUtils.damp(blink,state.blinkFloor,12,dt);
    smile=active?0:T.MathUtils.damp(smile,state.happyAdd,9,dt);
    gazeWeight=T.MathUtils.damp(gazeWeight,state.isHabit ? .15 : 1,active ? 12 : 7,dt);
    const influence=1-gazeWeight;
    const headBone=rig.bones.head, sign=rig.root.getWorldDirection(vec()).z<0?-1:1;
    target.position.set(head.x+height*Math.sin(portrait.orbit),head.y,head.z+height*Math.cos(portrait.orbit));
    if(headBone && influence) target.position.lerp(vec().set(0,0,height*sign).applyQuaternion(headBone.getWorldQuaternion(new T.Quaternion())).add(headBone.getWorldPosition(vec())),influence);
    rig.express(emptyMouth,blink,smile,"neutral"); rig.update(dt); rig.root.updateMatrixWorld(true);
    return state;
  };
  try {
    await note("real-model-textures-and-six-clips-ready");
    for(let i=0;i<30;i++) step(true);
    report.regions=faceRegions(rig,cameras);
    if(phase==="motion") {
      // Second framing for the test only. Aim below the original portrait and keep wrists,
      // elbows, hips and both upper thighs in frame at all angles, including during a turn.
      const pmxBone=(...aliases)=>!vrm && rig.root.skeleton.bones.find(b=>aliases.includes(b.name.normalize("NFKC")));
      const legs=["left","right"].map((side,i)=>{
        const s=["左","右"][i];
        const hip=bones[side+"UpperLeg"] || pmxBone(s+"足",s+"大腿",s+"腿");
        const knee=bones[side+"LowerLeg"] || pmxBone(s+"ひざ",s+"膝",s+"小腿");
        check(hip && knee,"Missing thigh landmarks for extended framing");
        return {side,hip,knee};
      });
      function torsoPoints(){
        const obj={head:bones.head.getWorldPosition(vec())};
        for(const {side,hip,knee} of legs){
          obj[side+"Elbow"]=bones[side+"LowerArm"].getWorldPosition(vec());
          obj[side+"Wrist"]=bones[side+"Hand"].getWorldPosition(vec());
          obj[side+"Hip"]=hip.getWorldPosition(vec());
          obj[side+"Thigh"]=obj[side+"Hip"].clone().lerp(knee.getWorldPosition(vec()),.36);
        }
        return obj;
      }
      const points=torsoPoints(), top=portrait.crownY+.035*height;
      const bottom=Math.min(...Object.values(points).map(p=>p.y))-.105*height;
      const cy=(top+bottom)/2, cd=(top-bottom)/2/Math.tan(T.MathUtils.degToRad(portraitFov/2));
      const tx=(points.leftHip.x+points.rightHip.x)/2,tz=(points.leftHip.z+points.rightHip.z)/2;
      const wideCamera=deg=>{
        const c=template.clone(),a=T.MathUtils.degToRad(deg);c.aspect=WW/WH;
        c.position.set(tx+cd*Math.sin(a),cy,tz+cd*Math.cos(a));c.near=cd/100;c.far=cd+height*5;
        c.lookAt(tx,cy,tz);c.updateProjectionMatrix();c.updateMatrixWorld(true);return c;
      };
      const wide=views.map(wideCamera), oblique=[-60,60].map(wideCamera);
      report.torso={size:[WW,WH],target:[tx,cy,tz],angles:[...views,-60,60],cameras:[...wide,...oblique].map(c=>({position:c.position.toArray(),fov:c.fov})),landmarks:{}};
      function torsoReceipt(id){
        const pts=torsoPoints();
        report.torso.landmarks[id]=[...wide,...oblique].map(c=>Object.fromEntries(Object.entries(pts).map(([k,p])=>{
          const q=p.clone().project(c),x=(1+q.x)*WW/2,y=(1-q.y)*WH/2;
          check(x>0 && x<WW && y>0 && y<WH && Math.abs(q.z)<1,"Torso landmark outside picture: "+id+" "+k);
          return [k,[x,y]];
        })));
      }
      // Fix the landmark set from the initial portrait. Discard offscreen points per camera.
      const point=(bone)=>bone.getWorldPosition(vec());
      const headLocal=[[0,.045,.065],[-.037,.04,.045],[.037,.04,.045]].map(v=>bones.head.worldToLocal(point(bones.head).add(vec().fromArray(v).multiplyScalar(height))));
      const marks=()=>{
        const pts=[...headLocal.map(p=>p.clone().applyMatrix4(bones.head.matrixWorld)),point(bones.neck),point(bones.head),point(bones.chest)];
        for(const side of ["left","right"]) {
          const a=point(bones[side+"UpperArm"]),e=point(bones[side+"LowerArm"]),w=point(bones[side+"Hand"]);
          pts.push(point(bones[side+"Shoulder"]),a,a.clone().lerp(e,.33),a.clone().lerp(e,.67),e,e.clone().lerp(w,.5),w);
        }
        return cameras.map(c=>pts.map(p=>{const q=p.clone().project(c);return [(q.x+1)*W/2,(1-q.y)*H/2];}));
      };
      const initial=marks(), valid=initial.map(row=>row.map(([x,y])=>x>=0 && y>=0 && x<W && y<H));
      report.landmarksInFrame=valid.map(row=>row.filter(Boolean).length);
      check(Math.min(...report.landmarksInFrame)>=7,"Too few visible action landmarks");
      const score=(a,b)=>{
        let sum=0,n=0;
        for(let i=0;i<3;i++) for(let j=0;j<a[i].length;j++) if(valid[i][j]){
          sum+=(a[i][j][0]-b[i][j][0])**2+(a[i][j][1]-b[i][j][1])**2;n++;
        }
        return Math.sqrt(sum/n);
      };
      await save("reference");torsoReceipt("reference");await save("torso-reference",wide);
      let previous=null;
      for(const name of expected){
        const idle=name==="idle_loop", action=player.mixer.clipAction(clips.get(name));
        const choices=expected.slice(1).filter(k=>k!==previous), rng=()=> (choices.indexOf(name)+.5)/choices.length;
        let ref=marks(), peak=null, restorePeak, samples=0;
        const trace=[];
        const count=idle?Math.ceil(clips.get(name).duration/dt):Math.ceil((7+clips.get(name).duration)/dt);
        for(let i=0;i<count;i++){
          const st=step(idle,idle?()=>.5:rng);
          const pts=marks();
          if(st.state===name){
            const px=score(pts,ref); trace.push([action.time,px]); samples++;
            if(!peak || px>peak.rmsPx){
              peak={clipSeconds:action.time,simulationSeconds:player.mixer.time,rmsPx:px,sample:samples};
              restorePeak=snapshot(rig.root);
            }
          } else if(!samples) ref=pts;
          else break;
        }
        check(samples>=10 && peak.rmsPx>0.1,"No visible sampled peak for "+name);
        const live=snapshot(rig.root);restorePeak();
        await save("peak-"+name);torsoReceipt(name);await save("torso-"+name,wide);
        await save("oblique-"+name,oblique,["m60","p60"]);live();
        report.rows.push({id:name,samples,reference:idle?"settled idle at 1.0s":"last idle step before natural entry",peak,trace});
        await note("captured-peak-"+name);
        if(!idle) previous=name;
        if(name==="LookAround"){
          await save("return-0");
          for(let j=0;j<15;j++) step(true);
          await save("return-05");
          for(let j=0;j<45;j++) step(true);
          await save("return-2");
        }
      }
    } else {
      const settled=snapshot(rig.root);
      const face=async(id,vowel,input,mood,lid,closed=0)=>{
        settled();
        const m={...emptyMouth,closed}; if(vowel) m[vowel]=input;
        rig.express(m,lid,0,mood);rig.update(0);rig.root.updateMatrixWorld(true);
        report.rows.push({id,vowel,input,mood,blink:lid,closed,weights:mouthWeights(m,format)});
        await save(id);
      };
      if(phase==="face"){
        await face("rest",null,0,"neutral",0);
        for(const v of Object.keys(VRM_MOUTH)) await face("vowel-"+v,v,.38,"neutral",0);
        await face("closed","aa",.38,"neutral",0,1);
        for(const v of Object.keys(VRM_MOUTH)) await face("strong-"+v,v,.8,"neutral",0);
      }
      for(const mood of Object.keys(emotionProfiles)) await face("emotion-"+mood,"ih",.38,mood,.44);
      if(phase==="emotions") await face("emotion-repeat","ih",.38,"neutral",.44);
      else await face("repeat",null,0,"neutral",0);
    }
    report.simulatedSteps=steps;
    await post("done",report);
  } finally { player.dispose(); rig.dispose(); renderer.dispose(); }
}
run().catch(async e=>{ await post("failure",{message:String(e.message).slice(0,450),stack:String(e.stack).slice(0,1400)}); });
