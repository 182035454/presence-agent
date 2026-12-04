// Original, in-memory geometry and a small articulated body. No redistributed model data.
import assert from "node:assert/strict";
import * as T from "three";
import { MMDLoader } from "three/examples/jsm/loaders/MMDLoader.js";
import { PMX_MOUTH } from "../../src/audio/lipSyncEngine.ts";

export function localLandmarks(bytes) {
  const raw = new MMDLoader()._getParser().parsePmx(
    bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength), true);
  const morph = name => {
    const m = raw.morphs.find(m => m.name === name);
    assert.equal(m?.type, 1, `Expected authored vertex morph ${name}`);
    return m.elements.filter(e => e.position.some(v => v !== 0)).map(e => e.index);
  };
  let offset = 0;
  const materials = new Map(raw.materials.map(m => {
    const triangles = raw.faces.slice(offset, offset += m.faceCount).map(f => f.indices);
    return [m.name, triangles];
  }));
  const oral = new Set(Object.values(PMX_MOUTH).flatMap(morph)), lid = morph("まばたき");
  const protectedIds = [...new Set([...oral, ...lid])];
  const labeled = new Set(materials.get("眉口").flat());
  const lips = [...oral].filter(i => labeled.has(i));
  const brow = morph("にこり").filter(i => labeled.has(i) && !protectedIds.includes(i));
  const cheekLayer = new Set(materials.get("Cheek").flat());
  const cheek = morph("照れ").filter(i => cheekLayer.has(i));
  assert.ok(lips.length >= 50 && brow.length >= 50 && cheek.length >= 3 && lid.length >= 50);
  return { lips, brow, cheek, lid, protectedIds, skin: materials.get("face"),
    rawLips: lips.map(i => raw.vertices[i].position) };
}

export const localChains = {
  front: Array.from({length: 7}, (_, i) => `Bone_Hair06${i + 1}_L`),
  back: Array.from({length: 7}, (_, i) => `Bone_Hair07${i + 1}_R`),
};

export function miniPortrait() {
  const bones = [], bind = [], positions = [], skinIndices = [], indices = [], groups = [];
  function joint(name, parent, xyz) {
    const bone = new T.Bone(), i = bones.length;
    bone.name = name; bone.position.fromArray(xyz);
    if (parent !== null) { bone.position.sub(bind[parent]); bones[parent].add(bone); }
    bones.push(bone); bind.push(new T.Vector3(...xyz)); return i;
  }
  const root = joint("root", null, [0, 0, 0]), chest = joint("上半身2", root, [0, 13, 0]);
  const head = joint("頭", chest, [0, 17, 0]), arm = joint("左腕", chest, [1.2, 15.5, 0]);
  joint("左ひじ", arm, [2.1, 14, 0]);
  const chains = {front: [], back: []}, body = [], constraints = [];
  function rigid(boneIndex, type, radius, offset = [0,0,0]) {
    body.push({ boneIndex, type, position: offset, rotation: [0,0,0], shapeType: 0,
      width: radius, height: radius, depth: radius, weight: type ? .14 : 0,
      positionDamping: .3, rotationDamping: .4, restitution: 0, friction: .45,
      groupIndex: type ? 1 : 0, groupTarget: type ? 1 : 2 });
    return body.length - 1;
  }
  const anchor = rigid(head, 0, .24);
  rigid(chest, 0, .65, [0,1.5,0]); rigid(arm, 0, .26);
  const strands = [];
  for (const [side, z] of [["front", .72], ["back", -.82]]) {
    let parent = head, previous = anchor;
    for (let k = 0; k < 5; k++) {
      const xyz = [side === "front" ? .95 : -.8, 16.9 - k * .66, z * (1 + .09 * k)];
      const name = `Hair_${side}_${k + 1}`, b = joint(name, parent, xyz);
      const current = rigid(b, 1, .11, [0,-.24,0]);
      chains[side].push(name); strands.push([b,xyz]);
      constraints.push({ rigidBodyIndex1: previous, rigidBodyIndex2: current, position: xyz,
        rotation: [0,0,0], translationLimitation1: [0,0,0], translationLimitation2: [0,0,0],
        rotationLimitation1: [-.8,-.8,-.8], rotationLimitation2: [.8,.8,.8],
        springPosition: [0,0,0], springRotation: [1.5,1.5,1.5] });
      previous = current; parent = b;
    }
  }
  function vertex(x,y,z,bone=head) {
    const i=positions.length/3; positions.push(x,y,z); skinIndices.push(bone,0,0,0); return i;
  }
  function triangles(rows, mat) {
    groups.push([indices.length, rows.length*3, mat]); indices.push(...rows.flat()); return rows;
  }
  // A face surface, a closed lip loop, an eyelid strip, brows and a separate cheek overlay.
  const skin = triangles([[vertex(-1,16.4,.4),vertex(1,16.4,.4),vertex(1,18.4,.4)]], 0);
  skin.push(...triangles([[skin[0][0],skin[0][2],vertex(-1,18.4,.4)]], 0));
  const lips = [], lid = [], brow = [], cheek = [];
  for (let i=0;i<24;i++) {
    const a=i*Math.PI/12; lips.push(vertex(.28*Math.cos(a),16.95+.035*Math.sin(a),.46));
  }
  function fan(loop, mat) { triangles(loop.slice(1,-1).map((id,j)=>[loop[0],id,loop[j+2]]), mat); }
  fan(lips,1);
  for (const sign of [-1,1]) {
    for (const [out,y,mat] of [[lid,17.50,2],[brow,17.77,1],[cheek,17.28,3]]) {
      const strip=[];
      for(let k=0;k<6;k++) for(const dy of [0,.035]) strip.push(vertex(sign*(.23+k*.065),y+dy,.48));
      triangles(strip.slice(2).map((id,k)=>[strip[k],strip[k+1],id]),mat); out.push(...strip);
    }
  }
  triangles([[vertex(0,0,0,root),vertex(.1,0,0,root),vertex(0,.1,0,root)]],0);
  for(const [b,[x,y,z]] of strands) triangles([[vertex(x-.05,y,z,b),vertex(x+.05,y,z,b),vertex(x,y-.3,z,b)]],4);
  const g = new T.BufferGeometry(); g.setIndex(indices);
  for(const group of groups) g.addGroup(...group);
  g.setAttribute("position",new T.Float32BufferAttribute(positions,3));
  g.setAttribute("skinIndex",new T.Uint16BufferAttribute(skinIndices,4));
  g.setAttribute("skinWeight",new T.Float32BufferAttribute(skinIndices.map((_,i)=>+(i%4===0)),4));
  g.computeVertexNormals(); g.morphTargetsRelative=false; g.morphAttributes.position=[];
  function shape(name, edits) {
    const a=new T.Float32BufferAttribute(positions.slice(),3); a.name=name;
    for(const [i,x,y,z=0] of edits) a.setXYZ(i,a.getX(i)+x,a.getY(i)+y,a.getZ(i)+z);
    g.morphAttributes.position.push(a);
  }
  for (const [name,dx,dy,dz] of [["あ",.02,.20,0],["い",.20,.018,0],["う",-.14,.068,.12],
    ["え",.13,.12,.02],["お",-.09,.17,.07]]) {
    shape(name,lips.map((id,j)=>[id,dx*Math.cos(j*Math.PI/12),dy*Math.sin(j*Math.PI/12),dz]));
  }
  shape("まばたき",lid.map(i=>[i,0,-.15]));
  const browShape=(name,fn)=>shape(name,[...brow.map((i,j)=>[i,...fn(j%12/11,j<12?-1:1)]),
    [lips[0],.1,.09],[lid[0],-.1,.08]]);
  browShape("にこり",k=>[0,.12*Math.sin(Math.PI*k)+.04]);
  browShape("にこり2",k=>[.02,-.15*k]); browShape("困る",(k,s)=>[-.04*s,.17*(1-2*k)]);
  browShape("怒り",(k,s)=>[.04*s,.22*(2*k-1)]); browShape("上",()=>[0,.18]);
  browShape("怪訝右",(_k,s)=>[0,s*.17]); shape("照れ",cheek.map(i=>[i,.10,.075,.03]));
  g.userData.MMD={rigidBodies:body,constraints}; g.computeBoundingBox();
  const materials=["face","眉口","eyelid","Cheek","Hair"].map(name=>Object.assign(new T.MeshBasicMaterial({side:T.DoubleSide}),{name}));
  const mesh=new T.SkinnedMesh(g,materials); mesh.add(bones[root]); mesh.updateMatrixWorld(true); mesh.bind(new T.Skeleton(bones));
  return {mesh,chains,layout:{lips,lid,brow,cheek,skin,protectedIds:[...lips,...lid],rawLips:lips.map(i=>positions.slice(i*3,i*3+3))}};
}
