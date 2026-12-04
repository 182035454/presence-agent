"""Read each WebGL framebuffer PNG, measure image differences and lay out contact sheets."""
from pathlib import Path
import itertools
import json
import os
import sys
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFont


base = Path(sys.argv[1]).resolve(strict=True)
report = json.loads((base / "render.json").read_text(encoding="utf-8"))
fmt, phase = report["format"], report["phase"]
W, H = report["size"]
views = ["m30", "front", "p30"]
angles = ["-30 deg", "0 deg", "+30 deg"]
prefix = fmt.upper()
fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"


def font(size, bold=False):
    name = "segoeuib.ttf" if bold else "segoeui.ttf"
    return ImageFont.truetype(str(fonts / name), size)


def load(id_, view):
    with Image.open(base / f"{id_}-{view}.png") as im:
        im.load()
        sw,sh=report["torso"]["size"] if id_.startswith(("torso-","oblique-")) else (W,H)
        assert im.format == "PNG" and im.size == (sw, sh) and "A" in im.getbands()
        a = im.getchannel("A")
        hist = a.histogram()
        assert hist[0] > sw*sh*.03 and sum(hist[190:]) > sw*sh*.06, "Missing model silhouette"
        source = im.convert("RGBA")
    # The scene itself is transparent. Give translucent materials a fixed, documented matte.
    bg = Image.new("RGBA", (sw, sh), "#344456")
    return Image.alpha_composite(bg, source).convert("RGB")


@lru_cache(maxsize=None)
def region(view, what):
    seen = report["regions"][views.index(view)]
    l, t, r, b = seen["lips"]
    ex, ey, er, eb = seen["lids"]
    cx, cy = (l+r)/2, (t+b)/2
    if what == "mouth":
        # Some authored AA targets also move vertices at eye level. Find the visible opening
        # inside the lower-face search rectangle with the strong AA versus rest control.
        if phase=="face":
            lt,rt=max(0,l-15),min(W,r+15)
            up,dn=max(0,round(max(t,ey+(eb-ey)*.8))),min(H,b+14)
            aa = np.array(load("strong-aa",view),dtype=np.int16)[up:dn,lt:rt]
            rest = np.array(load("rest",view),dtype=np.int16)[up:dn,lt:rt]
            ys,xs=np.nonzero(np.abs(aa-rest).max(2)>=20)
            if len(xs)>12:
                cx,cy=np.median(xs)+lt,np.median(ys)+up
        w, h = max(116, (r-l)*1.22), max(60,(r-l)*.57)
    elif what == "upper":
        cx, cy = (ex+er)/2, (ey+eb)/2-(er-ex)*.05
        w, h = (er-ex)*1.28, (er-ex)*.65
    else:
        cx, cy = (min(ex,l)+max(er,r))/2, (ey+b)/2-(b-ey)*.1
        w, h = max((er-ex)*1.75,(b-ey)*1.56), max((b-ey)*2,(er-ex)*1.49)
    return (max(0,round(cx-w/2)),max(0,round(cy-h/2)),min(W,round(cx+w/2)),min(H,round(cy+h/2)))


def sheet(file, title, sub, rows, cell, crop=None, extra_angles=False):
    cw, ch = cell
    w, top, pad, left, rh = 20+157+3*(cw+8)+12, 106, 8, 157, ch+12
    im = Image.new("RGB",(w,top+rh*len(rows)+24),"#111a26")
    d = ImageDraw.Draw(im)
    d.text((20,9),prefix+"   /   "+title,font=font(26,True),fill="#f1f6fb")
    d.text((20,46),sub,font=font(15),fill="#b4c5d5")
    for j, title_ in enumerate(["-60 deg","0 deg","+60 deg"] if extra_angles else angles):
        d.text((20+left+j*(cw+pad),77),title_,font=font(17,True),fill="#8edbc8")
    for i, (id_,label,detail) in enumerate(rows):
        y = top+i*rh
        d.text((20,y+10),label,font=font(18,True),fill="#eef4f8")
        d.text((20,y+40),detail,font=font(14),fill="#b5c6d4")
        for j,v in enumerate(["m60","front","p60"] if extra_angles else views):
            frame=id_.replace("torso-","oblique-",1) if extra_angles and j!=1 else id_
            p = load(frame,v)
            if crop: p=p.crop(region(v,crop))
            p.thumbnail((cw,ch), Image.Resampling.LANCZOS)
            if crop and (p.width<cw and p.height<ch):
                scale=min(cw/p.width,ch/p.height)
                p=p.resize((int(p.width*scale),int(p.height*scale)),Image.Resampling.NEAREST)
            x=20+left+j*(cw+pad)
            d.rectangle((x,y,x+cw-1,y+ch-1),fill="#273544")
            im.paste(p,(x+(cw-p.width)//2,y+(ch-p.height)//2))
        d.line((20,y+ch+5,w-16,y+ch+5), fill="#273544")
    im.save(base.parent / file)


def decimals(v):
    return f"{v:.3f} s"


def pixels(id_, v):
    return np.asarray(load(id_,v),dtype=np.int16)


def diff(a,b,crop=None):
    if crop:
        l,t,r,bt=crop
        a,b=a[t:bt,l:r],b[t:bt,l:r]
    d=np.abs(a-b).max(axis=2)
    return {"area":int(d.size),"changed":int(np.count_nonzero(d)), "over8":int(np.sum(d>=8)),
            "over24":int(np.sum(d>=24)),"max":int(d.max())}


ids = sorted({c["name"].rsplit("-",1)[0] for c in report["captures"] if not c["name"].startswith("oblique-")})
assert {p.stem for p in base.glob("*.png")} == {c["name"] for c in report["captures"]}
metrics={"format":fmt,"phase":phase,"threshold":"max absolute 8-bit RGB channel difference >= 8 on an identical matte",
         "rois":{v:{what:region(v,what) for what in ("mouth","face","upper")} for v in views},"views":{}}
if phase == "motion":
    rows=[("peak-"+r["id"],r["id"],decimals(r["peak"]["clipSeconds"])+"  /  "+f'{r["peak"]["rmsPx"]:.2f} px') for r in report["rows"]]
    sheet(fmt+"-motions.png","Motion peaks","Local clip time and landmark RMS in 960 x 864 pixels. Columns show the same evaluated pose.",rows,(384,346))
    wide=[("torso-"+r["id"],r["id"],decimals(r["peak"]["clipSeconds"])) for r in report["rows"]]
    sheet(fmt+"-torso.png","Torso and upper thighs","Same six captured peaks as the portrait. Compare abdomen, both forearms and sleeve edges across columns.",wide,(504,356))
    sheet(fmt+"-oblique.png","Side checks","Extra oblique views of the same peaks help separate the forearms, hanging fabric and rear attachment.",wide,(504,356),extra_angles=True)
    rec=[("reference","Reference","1 s settled idle"),("peak-LookAround","LookAround","sampled apex"),
         ("return-0","Return","first idle frame"),("return-05","Settle","+0.50 s"),("return-2","Settle","+2.00 s")]
    sheet(fmt+"-settle.png","Hair and shoulder return","Peak, natural return, then fixed-step idle. Keep the same camera column when comparing.",rec,(360,324))
    for v in views:
        orig=pixels("reference",v)
        wide_ref=pixels("torso-reference",v)
        metrics["views"][v]={k:diff(wide_ref if k.startswith("torso-") else orig,pixels(k,v)) for k in ids if k not in ("reference","torso-reference")}
        assert all(metrics["views"][v]["peak-"+r["id"]]["over8"]>0 for r in report["rows"])
else:
    vs=["aa","ih","ou","ee","oh"]
    moods=["neutral","gentle","happy","sad","surprised","thinking","shy","angry"]
    for group,label in ([("vowel","0.38"),("strong","0.80")] if phase=="face" else []):
        rows=[("rest","Rest","no vowel")]+[(group+"-"+v,v.upper(),label+" input") for v in vs]+[("closed","Closed","AA + closure")]
        sheet(fmt+"-"+group+"s.png","Five vowels  /  "+label,"Same pose, light, neutral expression and open eyes. Native lip crops enlarged with nearest neighbour.",rows,(255,125),"mouth")
    sheet(fmt+"-emotions.png","Sentence emotions","Constant IH 0.38, blink 0.44. Compare brows, cheeks and eyelids with the neutral row.",
          [("emotion-"+m,m.capitalize(),"fixed mouth / lids") for m in moods],(300,236),"face")
    for v in views:
        data={k:pixels(k,v) for k in ids}
        by={}
        for group,states,roi in [("vowel",["rest"]+["vowel-"+s for s in vs],"mouth"),
                                 ("strong",["rest"]+["strong-"+s for s in vs],"mouth"),
                                 ("emotion",["emotion-"+s for s in moods],"face")]:
            if phase=="emotions" and group!="emotion": continue
            by[group]={a+"/"+b:diff(data[a],data[b],region(v,roi)) for a,b in itertools.combinations(states,2)}
        by["emotionMouth"]={m:diff(data["emotion-neutral"],data["emotion-"+m],region(v,"mouth")) for m in moods[1:]}
        by["emotionUpper"]={m:diff(data["emotion-neutral"],data["emotion-"+m],region(v,"upper")) for m in moods[1:]}
        if phase=="emotions":
            by["repeat"]=diff(data["emotion-neutral"],data["emotion-repeat"])
        else:
            by["repeat"]=diff(data["rest"],data["repeat"]);by["closed"]=diff(data["rest"],data["closed"])
        metrics["views"][v]=by
        del data
(base/"pixels.json").write_text(json.dumps(metrics,indent=2)+"\n",encoding="utf-8")
if phase in ("face","emotions"):
    for v,z in metrics["views"].items():
        assert z["repeat"]["changed"]==0 and (phase!="face" or z["closed"]["changed"]==0), f"Repeat or closed control moved: {v}"
        for name in (("vowel","strong","emotion") if phase=="face" else ("emotion",)):
            assert all(p["over8"]>0 for p in z[name].values()),f"Indistinguishable {name} frames at {v}"
print(f"Read back {len(report['captures'])} {fmt.upper()} {phase} PNGs",flush=True)
