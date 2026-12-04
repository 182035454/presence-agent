// Windows, installed Edge, Node, esbuild and Python with Pillow/NumPy.
// Run from any directory: node frontend/scripts/verify-portrait-webgl.mjs
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { createServer } from "node:http";
import { lstat, mkdtemp, mkdir, readFile, readdir, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, dirname, extname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";

assert.equal(process.platform,"win32","No browser fallback on the interactive desktop");
const front=await realpath(fileURLToPath(new URL("../",import.meta.url)));
const fixture=join(front,"scripts","fixtures","portrait-webgl"), launcher=join(front,"scripts","fixtures","companion-flow","isolated_edge.py");
const py=process.env.PORTRAIT_TEST_PYTHON || "python";
const temp=await realpath(tmpdir()), out=await mkdtemp(join(temp,"presence-portrait-webgl-"));
const iso=()=>new Date().toISOString(), sha=b=>createHash("sha256").update(b).digest("hex");
const json=(path,obj)=>writeFile(path,JSON.stringify(obj,null,2)+"\n","utf8");
const inside=(parent,file)=>{const rel=relative(parent,file);return rel!=="" && !isAbsolute(rel) && rel!==".." && !rel.startsWith(".."+sep);};
const names=["idle_loop","LookAround","Thinking","Relax","Sleepy","Blush"];
const moods=["neutral","gentle","happy","sad","surprised","thinking","shy","angry"];
const vowels=["aa","ih","ou","ee","oh"];
const selection=process.argv.slice(2).join(" ");
assert(["","--only=motion","--only=pmx-emotions"].includes(selection),"Optional: --only=motion or --only=pmx-emotions");
const rowsFor=phase=>phase==="motion"?["reference",...names.map(n=>"peak-"+n),"torso-reference",...names.map(n=>"torso-"+n),"return-0","return-05","return-2"]
  :phase==="emotions"?[...moods.map(n=>"emotion-"+n),"emotion-repeat"]
  :["rest",...vowels.map(n=>"vowel-"+n),"closed",...vowels.map(n=>"strong-"+n),...moods.map(n=>"emotion-"+n),"repeat"];
const manifest={started:iso(),output:out,static:[],runtime:{},runs:[]};
console.log("OUTPUT "+out);

async function assets() {
  const publicDir=await realpath(join(front,"public")), entry=await realpath(join(fixture,"browser.mjs"));
  const allowedSrc=new Set(["vrm/avatarRig.ts","vrm/vrmaPlayer.ts","vrm/faceBindings.ts","vrm/protectFaceVertices.ts",
    "vrm/pmxMouth.ts","vrm/pmxArmClearance.ts","vrm/pmxPhysicsProfile.ts","vrm/mmdPhysics.ts","vrm/phraseEmotion.ts","audio/lipSyncEngine.ts"]
    .map(p=>resolve(front,"src",p)));
  const bundle=await build({absWorkingDir:front,entryPoints:[entry],bundle:true,write:false,format:"esm",platform:"browser",
    target:"es2022",logLevel:"silent",metafile:true,plugins:[{name:"read-pinned-runtime",setup(b){
      b.onLoad({filter:/.*/},async args=>{
        const p=await realpath(args.path);
        if(inside(join(front,"node_modules"),p)) return;
        assert(p===entry || allowedSrc.has(p),"Unexpected non-dependency bundle input");
        const bytes=await readFile(p);manifest.runtime[relative(front,p).split(sep).join("/")]=sha(bytes);
        return {contents:bytes,loader:extname(p)===".ts"?"ts":"js",resolveDir:dirname(p)};
      });
    }}]});
  manifest.bundleSha256=sha(bundle.outputFiles[0].contents);
  manifest.dependencies=(Object.keys(bundle.metafile.inputs).filter(n=>n.startsWith("node_modules/"))).length;
  manifest.launcherSha256=sha(await readFile(launcher));manifest.stageReferenceSha256=sha(await readFile(join(front,"src","vrm","VrmStage.tsx")));
  const routes=new Map(), mime={".js":"text/javascript",".wasm":"application/wasm",".png":"image/png",".bmp":"image/bmp",
    ".jpeg":"image/jpeg",".jpg":"image/jpeg",".webp":"image/webp",".gif":"image/gif",".avif":"image/avif",
    ".tga":"application/octet-stream",".vrma":"model/gltf-binary",".vrm":"model/gltf-binary",".pmx":"application/octet-stream"};
  async function allow(route,id){
    const intended=join(publicDir,...route.slice(1).split("/")), f=await realpath(intended);
    assert.equal(f.toLowerCase(),intended.toLowerCase(),"Asset redirection is not allowed");
    assert(inside(publicDir,f));
    const data=await readFile(f);
    const record={id,bytes:data.length,sha256:sha(data)};manifest.static.push(record);
    // PMX texture declarations are Windows paths; directory/file casing can differ from disk.
    const key=id.startsWith("texture-")?route.toLowerCase():route;
    assert(!routes.has(key),"Ambiguous case-insensitive PMX texture path");
    routes.set(key,{id,data,type:mime[extname(f).toLowerCase()]});
  }
  for(const path of ["/avatar.vrm","/mmd/model.pmx","/libs/ammo.wasm.js","/libs/ammo.wasm.wasm",...names.map(n=>"/animations/"+n+".vrma")]) await allow(path,path);
  let count=0;
  const mmd=join(publicDir,"mmd");
  async function images(d){
    // No directory aliases, symlinks or junctions. Request paths never turn into disk paths.
    const st=await lstat(d);
    if(st.isSymbolicLink() || !st.isDirectory() || (await realpath(d)).toLowerCase()!==d.toLowerCase()) return;
    const items=await readdir(d,{withFileTypes:true});
    for(const e of items.sort((a,b)=>a.name.localeCompare(b.name,"en"))){
      if(e.isSymbolicLink() || e.name.startsWith("."))continue;
      const p=join(d,e.name);
      if(e.isDirectory()) await images(p);
      else if(e.isFile() && /\.(png|jpe?g|webp|bmp|tga|gif|avif)$/i.test(e.name) && !(await lstat(p)).isSymbolicLink()){
        await allow("/"+relative(publicDir,p).split(sep).join("/"),"texture-"+String(++count).padStart(3,"0"));
      }
    }
  }
  await images(mmd);
  routes.set("/fixture.js",{id:"fixture.js",data:bundle.outputFiles[0].contents,type:"text/javascript"});
  return routes;
}

function minimalEnv(work) {
  const env={};
  for(const k of ["SYSTEMROOT","WINDIR","PATH","PATHEXT","COMSPEC","ProgramFiles(x86)","ProgramFiles","ProgramW6432",
    "LOCALAPPDATA","APPDATA","USERPROFILE","ALLUSERSPROFILE","PROGRAMDATA","SystemDrive","PROCESSOR_ARCHITECTURE","NUMBER_OF_PROCESSORS"]){
    if(process.env[k]) env[k]=process.env[k];
  }
  return {...env,TEMP:work,TMP:work,PYTHONUTF8:"1"};
}
async function limitBody(req,max){
  let size=0;const chunks=[];for await(const chunk of req){size+=chunk.length;assert(size<=max);chunks.push(chunk);}return Buffer.concat(chunks);
}
async function run(routes,format,phase){
  const key=format+"-"+phase, raw=join(out,key);await mkdir(raw);
  const scratch=await mkdtemp(join(temp,"portrait-edge-profile-"));
  const want=new Set(rowsFor(phase).flatMap(r=>["m30","front","p30"].map(v=>r+"-"+v)));
  if(phase==="motion")for(const n of names)for(const v of ["m60","p60"])want.add("oblique-"+n+"-"+v);
  const run={format,phase,started:iso(),isolation:[],helperEvents:[],served:{},rejected:{proxy:0,unknown:0,connect:0},png:{},progress:[]};
  manifest.runs.push(run);await json(join(out,"manifest.json"),manifest);
  const done=Promise.withResolvers();done.promise.catch(()=>{});
  let port,helper,closed,timer,success=false,result;
  const html='<!doctype html><meta charset="utf-8"><meta name="format" content="'+format+'"><meta name="phase" content="'+phase+'"><body><script type="module" src="/fixture.js"></script>';
  const csp="default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; connect-src 'self' data: blob:; img-src 'self' blob: data:; style-src 'none'; base-uri 'none'; frame-src 'none'; object-src 'none'";
  const srv=createServer(async(req,res)=>{
    try{
      if(req.headers.host!=="127.0.0.1:"+port || !req.url.startsWith("/") || req.url.startsWith("//")){
        run.rejected.proxy++;return res.writeHead(403).end();
      }
      const url=decodeURIComponent(req.url);
      if(req.method==="GET" && url==="/") return res.writeHead(200,{"Content-Type":"text/html; charset=utf-8","Content-Security-Policy":csp,
        "Permissions-Policy":"camera=(), microphone=(), geolocation=()","Cache-Control":"no-store"}).end(html);
      const asset=routes.get(url) ?? (url.startsWith("/mmd/") && routes.get(url.toLowerCase()));
      if(req.method==="GET" && asset){
        const {data,type,id}=asset;run.served[id]=(run.served[id]??0)+1;
        return res.writeHead(200,{"Content-Type":type,"Content-Length":data.length,"Cache-Control":"no-store"}).end(data);
      }
      if(req.method==="GET" && url==="/favicon.ico") return res.writeHead(204).end();
      if(req.method==="POST" && req.headers.origin==="http://127.0.0.1:"+port){
        if(url.startsWith("/frame/") && want.has(url.slice(7))){
          const name=url.slice(7);
          assert(!run.png[name],"Duplicate frame");const buf=await limitBody(req,12_000_000);
          assert(buf.subarray(0,8).equals(Buffer.from("89504e470d0a1a0a","hex")));
          const wide=/^(torso|oblique)-/.test(name);
          assert.equal(buf.readUInt32BE(16),wide?1360:960);assert.equal(buf.readUInt32BE(20),wide?960:864);
          await writeFile(join(raw,name+".png"),buf,{flag:"wx"});run.png[name]=sha(buf);return res.writeHead(204).end();
        }
        if(["/done","/failure","/progress"].includes(url)){
          const data=JSON.parse((await limitBody(req,700_000)).toString("utf8"));res.writeHead(204).end();
          if(url==="/progress"){assert(/^[\w-]{1,90}$/.test(data.event));run.progress.push([iso(),data.event]);console.log(key,data.event);}
          else if(url==="/done") done.resolve(data);
          else done.reject(Error(data.message+"\n"+data.stack));
          return;
        }
      }
      run.rejected.unknown++;res.writeHead(404).end();
    }catch(e){res.destroy();done.reject(e);}
  });
  srv.on("connect",(_req,socket)=>{run.rejected.connect++;socket.destroy();});
  try{
    await new Promise((ok,bad)=>{srv.once("error",bad);srv.listen(0,"127.0.0.1",ok);});
    port=srv.address().port;assert(![8765,5173,9880].includes(port));run.bind=srv.address();
    const args=["-I","-B",launcher,String(port),scratch,"1024,960","--software-webgl"];
    helper=spawn(py,args,{cwd:scratch,env:minimalEnv(scratch),windowsHide:true,stdio:["pipe","pipe","pipe"]});
    let stdout="",stderr="",partial="";
    helper.stdout.on("data",b=>{
      stdout+=b;const lines=(partial+b.toString()).split(/\r?\n/);partial=lines.pop();
      for(const line of lines) run.helperEvents.push([iso(),line]);
    });
    helper.stderr.on("data",b=>{stderr+=b;});
    closed=new Promise(ok=>{helper.once("error",e=>{done.reject(e);ok(-1);});helper.once("close",code=>{run.isolation=stdout.trim().split(/\r?\n/);
      if(stderr.trim())run.helperError=stderr.trim().slice(-1500);
      done.reject(Error("Private Edge helper exited ("+code+"): "+stderr.slice(-650)));ok(code);});});
    timer=setTimeout(()=>done.reject(Error("Timed out in isolated Edge; last progress: "+run.progress.at(-1))),300000);
    result=await done.promise;
    assert.equal(result.format,format);assert.equal(result.phase,phase);
    assert.deepEqual(Object.keys(run.png).sort(),[...want].sort());assert.deepEqual(result.captures.map(x=>x.name).sort(),[...want].sort());
    assert(names.every(n=>run.served["/animations/"+n+".vrma"]));
    assert(run.served[format==="vrm"?"/avatar.vrm":"/mmd/model.pmx"]);
    if(format==="pmx")assert(run.served["/libs/ammo.wasm.wasm"] && Object.keys(run.served).some(s=>s.startsWith("texture-")));
    assert.equal(run.rejected.unknown,0,"Unexpected request on the private fixture origin");
    await json(join(raw,"render.json"),result);success=true;
  }finally{
    clearTimeout(timer);helper?.stdin.end();run.helperExit=closed && await closed;
    srv.closeAllConnections();await new Promise(ok=>srv.close(ok));
    const p=await realpath(scratch);assert(dirname(p)===temp && basename(p).startsWith("portrait-edge-profile-"));
    await rm(p,{recursive:true,force:true,maxRetries:10,retryDelay:150});
    run.ended=iso();run.profileRemoved=true;
    const pre=/^Verified (PresenceFlow_[0-9a-f]{32}\\Fixture) WSF_VISIBLE=0$/.exec(run.isolation[0]);
    const post=/^Edge thread (\d+) verified on (PresenceFlow_[0-9a-f]{32}\\Fixture)$/.exec(run.isolation[1]);
    run.isolationVerified=!!(pre && post && pre[1]===post[2] && run.helperExit===0);
    await json(join(out,"manifest.json"),manifest);
    if(success) assert(run.isolationVerified,"Private Edge thread verification failed");
  }
  await new Promise((ok,bad)=>{
    const p=spawn(py,["-I","-B",join(fixture,"sheets.py"),raw],{cwd:out,windowsHide:true,stdio:["ignore","inherit","inherit"]});
    p.once("error",bad);p.once("close",code=>code===0?ok():bad(Error("PNG readback or contact sheet failed ("+code+")")));
  });
  console.log("COMPLETE "+key+" "+raw);
}
try{
  const routes=await assets();
  if(selection==="--only=pmx-emotions")await run(routes,"pmx","emotions");
  else for(const phase of (selection==="--only=motion"?["motion"]:["motion","face"])) for(const fmt of ["vrm","pmx"]) await run(routes,fmt,phase);
  manifest.completed=iso();await json(join(out,"manifest.json"),manifest);
  console.log("VERIFIED "+out);
}catch(error){
  // User-facing evidence uses anonymous texture IDs. Never persist asset metadata or model display names.
  manifest.failure=String(error.message).replaceAll(/(?:\/mmd\/|\\mmd\\)[^\s]+/gi,"[local asset]").slice(0,1800);
  await json(join(out,"manifest.json"),manifest);console.error(manifest.failure);process.exitCode=1;
}
