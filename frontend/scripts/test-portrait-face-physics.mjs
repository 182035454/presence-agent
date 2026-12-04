// From frontend: node --test scripts/test-portrait-face-physics.mjs
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import * as T from "three";
import { MMDLoader } from "three/examples/jsm/loaders/MMDLoader.js";
import { PMX_MOUTH } from "../src/audio/lipSyncEngine.ts";
import { framePortrait, loadAvatar, portraitFov, relaxArms } from "../src/vrm/avatarRig.ts";
import { hasLocalPmx, loadLocalPmx, nativeCounts, serveAmmo } from "./pmx-node-fixture.mjs";
import { localChains, localLandmarks, miniPortrait } from "./fixtures/portrait-face-physics.mjs";

const DT = 1/60, W = 640, H = 720;
const vowels = ["aa","ih","ou","ee","oh"];
const moods = ["neutral","gentle","happy","sad","surprised","thinking","shy","angry"];
const base = {aa:0,ih:0,ou:0,ee:0,oh:0,energy:.38,closed:0,activeTurnId:1,activeEpoch:1};
const p90 = a => a.toSorted((x,y)=>x-y)[Math.floor(.9*(a.length-1))];
const round = v => +v.toFixed(3);

function offline(t) {
  const fetch = globalThis.fetch;
  t.mock.method(globalThis,"fetch",(resource,options)=>{
    const url=String(resource?.url ?? resource);
    assert.match(url,/^(blob:|data:)/,"Only in-memory model URLs may reach fetch");
    return fetch(resource,options);
  });
}
async function loadMini(t, profile) {
  const {mesh,layout,chains} = miniPortrait();
  // Replace ONLY the model-file reader. All face bindings, mixing and physics go through loadAvatar.
  t.mock.method(MMDLoader.prototype,"loadAsync",async()=>mesh);
  return {rig:await loadAvatar({format:"pmx",url:"fixture:portrait",name:"fixture",profile},new T.Object3D()),layout,chains};
}
const vertex = (mesh,id) => mesh.getVertexPosition(id,new T.Vector3()).applyMatrix4(mesh.matrixWorld);
function screen(mesh,id,camera) {
  const p=vertex(mesh,id).project(camera); return [p.x*W/2,p.y*H/2,p.z];
}
function box(points) {
  return [0,1,2].map(k=>[Math.min(...points.map(p=>p[k])),Math.max(...points.map(p=>p[k]))]);
}
function distances(a,b,center=false) {
  const delta=a.map((p,i)=>[p[0]-b[i][0],p[1]-b[i][1]]);
  const mean=k=>center ? delta.reduce((sum,p)=>sum+p[k],0)/delta.length : 0;
  const mx=mean(0),my=mean(1); return delta.map(([x,y])=>Math.hypot(x-mx,y-my));
}
function setFace(rig,mouth,blink,mood) {
  rig.express(mouth,blink,0,mood); rig.update(0); rig.root.updateMatrixWorld(true);
}

// Reject a cheek patch still buried in the skin. NDC depth is affine inside a projected triangle.
function cheekPose(mesh,layout,camera) {
  const cheek=layout.cheek.map(i=>screen(mesh,i,camera)), pts=new Map();
  for(const i of new Set(layout.skin.flat())) pts.set(i,screen(mesh,i,camera));
  const visible=cheek.map(([x,y,z])=>{
    for(const tri of layout.skin) {
      const [a,b,c]=tri.map(i=>pts.get(i)), u=b[0]-a[0], v=b[1]-a[1], s=c[0]-a[0], t=c[1]-a[1];
      const det=u*t-v*s; if(Math.abs(det)<1e-8) continue;
      const wb=((x-a[0])*t-(y-a[1])*s)/det, wc=(u*(y-a[1])-v*(x-a[0]))/det;
      if(wb>=0 && wc>=0 && wb+wc<=1 && a[2]+wb*(b[2]-a[2])+wc*(c[2]-a[2]) < z-1e-6) return false;
    }
    return true;
  });
  const material=mesh.material.find(m=>m.name.toLowerCase()==="cheek");
  assert.ok(material,"Dedicated cheek material");
  return {cheek,visible:visible.map(v=>v && material.visible && material.opacity>.01),
    color:[...material.color.toArray(),material.opacity]};
}
function cue(a,b) {
  const brow=p90(distances(a.brow,b.brow));
  const cheeks=distances(a.cheek,b.cheek).filter((_,i)=>a.visible[i]||b.visible[i]);
  const tint=a.color.some((c,i)=>Math.abs(c-b.color[i])>.12);
  return {px: Math.max(brow,cheeks.length>=3 ? p90(cheeks) : 0), tint:cheeks.length>=3 && tint};
}

async function faceCases(t,rig,layout) {
  const mesh=rig.root, camera=new T.PerspectiveCamera(portraitFov,W/H,.01,100);
  framePortrait(rig,camera);
  const rawBox=box(layout.rawLips);
  for(const [k,id] of layout.lips.entries()) {
    const rest=new T.Vector3().fromBufferAttribute(mesh.geometry.attributes.position,id);
    assert.ok(rest.distanceTo(new T.Vector3(...layout.rawLips[k]))<1e-5,"Landmarks use the unmodified bind positions");
  }
  t.diagnostic(`Raw lip range XYZ ${JSON.stringify(rawBox.map(pair=>pair.map(round)))}; lip/brow/cheek/protected vertices ${[layout.lips.length,layout.brow.length,layout.cheek.length,layout.protectedIds.length].join("/")}`);
  await t.test("five vowels deform the mouth outline at portrait resolution",()=>{
    assert.deepEqual(Object.keys(PMX_MOUTH).sort(),vowels.toSorted());
    const poses={},fail=[],deltas={};
    for(const k of ["rest",...vowels]) {
      setFace(rig,k==="rest"?base:{...base,[k]:.38},.44,"neutral");
      poses[k]=layout.lips.map(i=>screen(mesh,i,camera));
      for(const [other,points] of Object.entries(poses)) if(other!==k) {
        // Removing uniform translation prevents a sliding, otherwise identical mouth from passing.
        const d=p90(distances(poses[k],points,true)); deltas[`${other}/${k}`]=round(d);
        if(!(d>=1)) fail.push(`${other}/${k}=${round(d)}px`);
      }
    }
    const span=(k,axis)=>{const [lo,hi]=box(poses[k])[axis];return hi-lo;};
    assert.ok(span("ih",0)>span("oh",0) && span("oh",1)>span("ih",1),"Spread and rounded vowels must differ in width and height");
    setFace(rig,{...base,aa:.38,closed:1},.44,"neutral");
    assert.ok(Math.max(...distances(poses.rest,layout.lips.map(i=>screen(mesh,i,camera))))<1e-5,"Closed lips return to their original positions");
    t.diagnostic(`640x720 contour P90 displacement, pixels: ${JSON.stringify(deltas)}`);
    assert.ok(deltas["rest/aa"]>=5 && deltas["rest/ou"]>=3, "Open and rounded vowels must read at ordinary speech energy");
    assert.deepEqual(fail,[],"Expected at least 1 portrait pixel across the lip contour for each pair");
  });
  await t.test("moods produce distinguishable brow or visible cheek cues",()=>{
    const poses={},fail=[],neutralCue={};
    for(const mood of moods) {
      setFace(rig,{...base,ih:.38},.44,mood);
      const now={brow:layout.brow.map(i=>screen(mesh,i,camera)),...cheekPose(mesh,layout,camera)};
      for(const [other,prior] of Object.entries(poses)) {
        const signal=cue(now,prior);
        const threshold=other==="neutral" ? ({happy:2,sad:8,surprised:2,angry:8}[mood]??1) : 1;
        if(other==="neutral") neutralCue[mood]=[round(signal.px),now.visible.filter(Boolean).length];
        if(!signal.tint && !(signal.px>=threshold)) fail.push(`${other}/${mood}=${round(signal.px)}px (<${threshold})`);
      }
      poses[mood]=now;
      if(mood==="shy") assert.ok(now.visible.filter(Boolean).length>=Math.ceil(layout.cheek.length/2),
        "At least half of the cheek patch must emerge from the skin at the shy apex");
    }
    const neutral=poses.neutral.brow, center=neutral.reduce((sum,p)=>sum+p[0],0)/neutral.length;
    const ordered=neutral.map((p,i)=>[Math.abs(p[0]-center),i]).sort((a,b)=>a[0]-b[0]).map(p=>p[1]);
    const count=Math.max(1,Math.floor(ordered.length/4));
    for(const [mood,direction] of [["sad",1],["angry",-1]]){
      const mean=ids=>ids.reduce((sum,i)=>sum+poses[mood].brow[i][1]-neutral[i][1],0)/ids.length;
      const tilt=mean(ordered.slice(0,count))-mean(ordered.slice(-count));
      assert.ok(direction*tilt>3,`${mood} needs a readable inner/outer brow angle; got ${round(tilt)} px`);
    }
    t.diagnostic(`Mood vs neutral [P90 pixels, cheek vertices in front of skin]: ${JSON.stringify(neutralCue)}`);
    assert.deepEqual(fail,[],"A morph weight or an occluded overlay alone is insufficient");
  });
  await t.test("mood changes leave every authored lip and blink vertex untouched",()=>{
    let maximum=0;
    for(const [mouth,blink] of [[{...base,aa:.28,ou:.14},.72],[{...base,closed:1},0]]) {
      setFace(rig,mouth,blink,"neutral");
      const expected=layout.protectedIds.map(i=>vertex(mesh,i));
      for(const mood of moods.slice(1)) {
        setFace(rig,mouth,blink,mood);
        for(const [j,i] of layout.protectedIds.entries()) maximum=Math.max(maximum,expected[j].distanceTo(vertex(mesh,i)));
      }
    }
    setFace(rig,base,0,"neutral"); const open=layout.lid.map(i=>vertex(mesh,i));
    setFace(rig,base,1,"neutral");
    assert.ok(p90(layout.lid.map((i,j)=>vertex(mesh,i).distanceTo(open[j])))>.001,"Blink control must move real lid vertices");
    t.diagnostic(`Maximum protected-vertex drift: ${maximum}`); assert.ok(maximum<1e-6);
  });
}

function chainBodies(mesh,names,ammo) {
  const natives=Object.values(ammo.getCache(ammo.btRigidBody));
  const center=rb=>{const p=rb.getCenterOfMassTransform().getOrigin();return new T.Vector3(p.x(),p.y(),p.z());};
  const result=[];
  for(const name of names) {
    const bone=mesh.skeleton.getBoneByName(name);
    assert.ok(bone,`Missing chain joint ${name}`);
    const source=mesh.geometry.userData.MMD.rigidBodies.find(r=>mesh.skeleton.bones[r.boneIndex]===bone && r.type>0);
    if(!source) continue;
    const authored=bone.localToWorld(new T.Vector3(...source.position));
    const matches=natives.filter(rb=>center(rb).distanceTo(authored)<1e-4);
    if(!matches.length) continue; // An out-of-frame distal body may be pruned.
    assert.equal(matches.length,1,`Ambiguous native binding for ${name}`);
    result.push({bone,rb:matches[0]});
  }
  assert.ok(result.length>=3 && new Set(result.map(x=>x.rb)).size===result.length,"At least three independent dynamic links");
  return result;
}
function displace(chain,ammo) {
  const form=new ammo.btTransform(), nq=new ammo.btQuaternion(0,0,0,1), zero=new ammo.btVector3(0,0,0);
  try {
    const initial=chain.map(({rb})=>{
      const tr=rb.getCenterOfMassTransform(), p=tr.getOrigin(); tr.getBasis().getRotation(nq);
      return {rb,p:new T.Vector3(p.x(),p.y(),p.z()),q:new T.Quaternion(nq.x(),nq.y(),nq.z(),nq.w())};
    });
    const pivot=initial[0].p.clone(), turn=new T.Quaternion().setFromAxisAngle(new T.Vector3(1,0,0),1.05);
    for(const {rb,p,q} of initial) {
      p.sub(pivot).applyQuaternion(turn).add(pivot); q.premultiply(turn);
      form.setIdentity(); form.getOrigin().setValue(p.x,p.y,p.z); nq.setValue(q.x,q.y,q.z,q.w); form.setRotation(nq);
      rb.setCenterOfMassTransform(form); rb.getMotionState().setWorldTransform(form);
      rb.setLinearVelocity(zero); rb.setAngularVelocity(zero); rb.activate();
    }
  } finally { ammo.destroy(zero); ammo.destroy(nq); ammo.destroy(form); }
}
function braidCases(t,rig,chains) {
  assert.equal(rig.physicsStats.profile,"portrait","Physics fallback cannot prove recovery");
  const mesh=rig.root, ammo=globalThis.Ammo;
  const front=chainBodies(mesh,chains.front,ammo), back=chainBodies(mesh,chains.back,ammo);
  const {chest,head,leftUpperArm:shoulder}=rig.bones, v=new T.Vector3();
  const depth=p=>chest.worldToLocal(p.clone()).z-chest.worldToLocal(shoulder.getWorldPosition(v)).z;
  const read=link=>depth(link.bone.getWorldPosition(new T.Vector3()));
  const distal=front.slice(-2), rear=back.at(-1);
  const rest=distal.map(read);
  assert.ok(rest.every(z=>z>.1) && read(rear)<-.1,"Authored front and rear controls straddle the shoulder");
  relaxArms(rig);
  for(let i=0;i<60;i++)rig.update(DT);
  const h0=head.quaternion.clone(), c0=chest.quaternion.clone(), q=new T.Quaternion();
  function cycle() {
    const trace=[];
    for(let i=0;i<360;i++) {
      const s=i<180 ? Math.sin((i+1)*2*Math.PI/60) : 0;
      head.quaternion.copy(h0).multiply(q.setFromEuler(new T.Euler(.18*s,.48*s,0)));
      chest.quaternion.copy(c0).multiply(q.setFromEuler(new T.Euler(.08*s,-.18*s,0)));
      rig.update(DT); mesh.updateMatrixWorld(true);
      trace.push([...distal.map(read),read(rear)]);
    }
    return trace;
  }
  function recovered(trace,label) {
    const tail=trace.slice(-60);
    const minimum=distal.map((_,j)=>Math.min(...tail.map(p=>p[j])));
    t.diagnostic(`${label} shoulder depths: cycle ends ${[59,119,179].map(i=>round(trace[i][1]))}; last 60 minima ${minimum.map(round)}; rear end ${round(trace.at(-1)[2])}`);
    assert.ok(tail.every(p=>p[2]<0),"Rear hair must stay behind");
    assert.ok(minimum.every((z,j)=>z>=rest[j]*.2),`${label}: front links still behind or against shoulder: ${minimum.map(round)}; bind ${rest.map(round)}`);
  }
  const normal=cycle();
  assert.ok(Math.max(...normal.slice(0,180).map(p=>p[1]))-Math.min(...normal.slice(0,180).map(p=>p[1]))>.025,
    "Repeated motion must actually move the strand relative to the torso");
  recovered(normal,"ordinary motion");
  for(let trial=1;trial<=2;trial++) {
    displace(front,ammo);
    const p=distal.at(-1).rb.getCenterOfMassTransform().getOrigin();
    const seeded=depth(new T.Vector3(p.x(),p.y(),p.z()));
    assert.ok(seeded<-.1,`Seed must cross the shoulder plane in Bullet, got ${seeded}`);
    t.diagnostic(`Displacement ${trial} native depth: ${round(seeded)}`);
    recovered(cycle(),`after displacement ${trial}`); // No physics reset or test-side rewinding.
  }
}

for(const local of [false,true]) {
  const kind=local?"local PMX":"portable fixture", options={skip:local && !hasLocalPmx};
  test(`${kind}: portrait face`,options,async t=>{
    offline(t);
    const {rig,layout}=local ? {
      layout:localLandmarks(await readFile(new URL("../public/mmd/model.pmx",import.meta.url))),
      rig:await loadLocalPmx(t,"off"),
    } : await loadMini(t,"off");
    try { await faceCases(t,rig,layout); } finally { rig.dispose(); }
  });
  test(`${kind}: chest braid returns to the front after motion and settle`,options,async t=>{
    offline(t); await serveAmmo(t);
    const {rig,chains}=local ? {rig:await loadLocalPmx(t,"portrait"),chains:localChains} : await loadMini(t,"portrait");
    const ammo=globalThis.Ammo;
    try { braidCases(t,rig,chains); } finally {
      rig.dispose(); assert.deepEqual(nativeCounts(ammo),[0,0,0,0],"Native body, world or constraint leak");
    }
  });
}

test("replacement PMX keeps five independent phonemes with mixed naming conventions", async t=>{
  offline(t);
  const {mesh}=miniPortrait(), dictionary=mesh.morphTargetDictionary;
  const aliases={"あ":"ＡＡ","い":"咿","う":"OU","え":"诶","お":"oh","まばたき":"眨眼"};
  for(const [source,name] of Object.entries(aliases)){
    dictionary[name]=dictionary[source]; delete dictionary[source];
  }
  t.mock.method(MMDLoader.prototype,"loadAsync",async()=>mesh);
  const rig=await loadAvatar({format:"pmx",url:"fixture:aliases",name:"fixture",profile:"off"},new T.Object3D());
  try {
    for(const vowel of vowels){
      rig.express({...base,[vowel]:.6},.3,0,"neutral");
      for(const other of vowels){
        const value=mesh.morphTargetInfluences[dictionary[aliases[PMX_MOUTH[other]]]];
        assert.ok(other===vowel ? value>.25 : value===0);
      }
      assert.equal(mesh.morphTargetInfluences[dictionary["眨眼"]],.3);
    }
    rig.express(0,0,0,"neutral");
    assert.ok(vowels.every(v=>mesh.morphTargetInfluences[dictionary[aliases[PMX_MOUTH[v]]]]===0));
  } finally { rig.dispose(); }
});
