"""Veri setindeki bir koşuyu tarayıcıda izlenebilir tek bir HTML dosyasına çevirir.

    python tee/tools/view_demo.py Sunshine --open      # adında "Sunshine" geçen demo
    python tee/tools/view_demo.py --list               # demoları listele

Çıktı: data/dataset/view/<demo>.html (internet gerekmez).
"""
import argparse
import base64
import glob
import json
import os
import sys
import webbrowser
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import env as E  # noqa: E402
from dataset import DATASET, FROZEN, LAUNCH, PROCESSED, list_demos, load_demo, load_teemap  # noqa: E402
from mapio import load_processed  # noqa: E402
from measure_actions import reduce_actions  # noqa: E402
from progress import Progress  # noqa: E402
from teesim import S  # noqa: E402

OUT = os.path.join(DATASET, "view")


def build(path):
    s = load_demo(path)
    cats = load_teemap(s.map_key).categories
    m = load_processed(os.path.join(PROCESSED, f"{s.map_key}.npz"))
    prog = Progress.load(os.path.join(E.PROGRESS_DIR, f"{s.map_key}.npz"))
    ahead = E.ahead_field(m, prog.dist_rem)

    pos = s.state[:, [S.POS_X, S.POS_Y]]
    cx = np.clip((pos[:, 0] // 32).astype(int), 0, m.width - 1)
    cy = np.clip((pos[:, 1] // 32).astype(int), 0, m.height - 1)
    reduced = reduce_actions(s.action, (s.flags & LAUNCH) != 0, E.REPEAT, E.N_AIM)

    run = {
        "label": "insan",
        "pos": ints(pos), "vel": ints(s.state[:, [S.VEL_X, S.VEL_Y]] * 100),
        "hook": ints(s.state[:, [S.HOOK_STATE, S.HOOK_X, S.HOOK_Y]]),
        "ground": ints(s.state[:, S.GROUNDED]), "tick": ints(s.tick),
        "frozen": ints((s.flags & FROZEN) != 0), "launch": ints((s.flags & LAUNCH) != 0),
        "jumps": ints(air_jumps(s.state)), "act": ints(s.action), "red": ints(reduced), "ahead": ints(ahead[cy, cx]),
        "rem": ints(s.rem),
    }
    data = {"name": s.name, "split": os.path.basename(os.path.dirname(path)), "who": "İnsan", "step": 1,
            "total": round(s.total), "runs": [run]}
    return write_html(os.path.join(OUT, f"{s.name}.html"), data, m, cats)


def ints(a):
    return np.rint(a).astype(int).ravel().tolist()


def air_jumps(state):
    return (np.maximum(state[:, S.JUMPS] - 1 - state[:, S.JUMPED_TOTAL], 0)
            * ((state[:, S.JUMPED].astype(int) & 2) == 0))


def write_html(out, data, m, cats):
    """data: name, split, who, step (satır başına tick), total, runs; isteğe bağlı ref (insan yolu, piksel)."""
    data.update(w=m.width, h=m.height, cats=base64.b64encode(cats.tobytes()).decode(), grid=E.GRID,
                repeat=E.REPEAT, naim=E.N_AIM)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(page(data))
    return out


def page(data=None, panel="", script=""):
    """İzleyici sayfası. data=None: veri sonradan load() ile verilir (player.py)."""
    return (HTML.replace("__PANEL__", panel).replace("__EXTRA__", script)
            .replace("__DATA__", json.dumps(data, separators=(",", ":"))))


HTML = r"""<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8"><title>TeeAI izleyici</title>
<style>
 body{margin:0;background:#15171c;color:#e4e6eb;font:14px system-ui,Segoe UI,sans-serif}
 header{padding:10px 14px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
 button,select{background:#2a2e37;color:inherit;border:1px solid #444;border-radius:6px;padding:5px 12px;cursor:pointer}
 #time{flex:1;min-width:220px} main{display:flex;gap:14px;padding:0 14px 14px;flex-wrap:wrap;align-items:flex-start}
 canvas{background:#000;border-radius:6px;display:block} h3{margin:0 0 6px;font-size:13px;font-weight:600;color:#aab}
 .keys{display:flex;gap:6px;margin:4px 0 10px} .k{border:1px solid #555;border-radius:6px;padding:7px 12px;color:#777}
 .k.on{background:#e8b23c;color:#111;border-color:#e8b23c} table{border-collapse:collapse} td{padding:1px 14px 1px 0}
 .bar{display:flex;align-items:center;gap:6px;font-size:12px;margin:2px 0} .bar span{width:62px}
 .bar b{display:inline-block;height:9px;background:#4dabf7;border-radius:2px}
 .legend{padding:0 14px 14px;display:flex;gap:14px;flex-wrap:wrap;color:#aab;font-size:12px}
 .legend i{display:inline-block;width:11px;height:11px;margin-right:4px;vertical-align:-1px;border:1px solid #555}
</style></head><body>
__PANEL__
<header><b id="title"></b><select id="run"></select><button id="play">▶ Oynat</button>
<select id="speed"><option value="0.1">0.1x</option><option value="0.25">0.25x</option><option value="0.5">0.5x</option>
<option value="1" selected>1x</option><option value="2">2x</option><option value="4">4x</option></select>
<input type="range" id="time" min="0" value="0"><span id="clock"></span>
<label>Yakınlık <input type="range" id="zoom" min="4" max="32" value="16"></label>
<button id="rec" title="Seçili denemeyi baştan sona kaydeder (seçili hız ve yakınlıkla)">⬇ Videoyu indir</button></header>
<main>
 <div><h3 id="maptitle"></h3><canvas id="map" width="640" height="480"></canvas></div>
 <div><h3>Ajanın gördüğü ızgara (beyaz ok: bitiş yönü)</h3><canvas id="obs" width="470" height="250"></canvas></div>
 <div>
  <h3 id="keytitle"></h3><div class="keys" id="k1"></div>
  <h3 id="redtitle"></h3><div class="keys" id="k2"></div>
  <div id="probs"></div>
  <h3 id="aimtitle"></h3><canvas id="aim" width="150" height="150"></canvas>
  <h3 style="margin-top:10px">Durum</h3><table id="info"></table>
 </div>
</main>
<div class="legend" id="legend"></div>
<script>
const $=id=>document.getElementById(id);
let D=null, R=null, N=0, human=false, cats=null;
const NAMES=["hava","duvar","hook tutmaz","freeze","ölüm","unfreeze","finish","start","stopper","tele","speedup","özel"];
const COL=["#d8dde6","#8a5a33","#8b8f99","#1d2a6b","#c0262c","#f2d63a","#ec5fb0","#37b24d","#2bb3b3","#8e44ad","#f08c2e","#9bd1ff"];
$("legend").innerHTML=NAMES.map((n,i)=>`<span><i style="background:${COL[i]}"></i>${n}</span>`).join("");
const base=document.createElement("canvas");
function mapImage(canvas,b64,w,h){
 const c=Uint8Array.from(atob(b64),x=>x.charCodeAt(0)); canvas.width=w; canvas.height=h;
 const g=canvas.getContext("2d"), img=g.createImageData(w,h);
 const rgb=COL.map(x=>[1,3,5].map(i=>parseInt(x.slice(i,i+2),16)));
 c.forEach((v,i)=>img.data.set([...rgb[v],255],i*4)); g.putImageData(img,0,0); return c;}
function load(d){
 D=d; human=D.who=="İnsan"; cats=mapImage(base,D.cats,D.w,D.h);
 $("title").textContent=D.name+"  ("+D.split+")";
 $("run").innerHTML=D.runs.map((r,k)=>`<option value="${k}">${r.label}</option>`).join("");
 stopRec(); $("run").style.display=D.runs.length<2?"none":"";
 $("maptitle").textContent=human?"Harita (sarı: insanın yolu)":"Harita (sarı: ajanın yolu, mor kesik: insan yolu, ✕: denemelerin bittiği yerler)";
 $("keytitle").textContent=human?"İnsanın bastığı tuşlar":"Ajanın bastığı tuşlar";
 $("redtitle").textContent=D.runs[0].red?`Ajan formatına indirgenmiş (${D.repeat} tick'te bir karar, ${D.naim} yön)`:"";
 $("aimtitle").textContent=human?"Nişan (sarı: insan, mavi: ajan formatı)":"Nişan (sarı: seçtiği, mavi: yönlerin olasılığı)";
 $("k2").innerHTML=""; $("probs").innerHTML="";
 pick(0);
}

function line(g,x0,y0,x1,y1,color,width){g.strokeStyle=color;g.lineWidth=width;g.beginPath();g.moveTo(x0,y0);g.lineTo(x1,y1);g.stroke();}
function dot(g,x,y,r,color){g.fillStyle=color;g.beginPath();g.arc(x,y,r,0,7);g.fill();g.strokeStyle="#000";g.lineWidth=1;g.stroke();}
function teleported(i){return Math.abs(R.pos[2*i]-R.pos[2*i-2])>200||Math.abs(R.pos[2*i+1]-R.pos[2*i-1])>200;}
function path(g,p,from,to,X,Y){g.beginPath();
 for(let j=from;j<=to;j++){const jump=j==from||Math.abs(p[2*j]-p[2*j-2])>200||Math.abs(p[2*j+1]-p[2*j-1])>200;
  g[jump?"moveTo":"lineTo"](X(p[2*j]),Y(p[2*j+1]));} g.stroke();}

function drawMap(i){
 const c=$("map"), g=c.getContext("2d"), z=+$("zoom").value, k=z/32;
 const px=R.pos[2*i], py=R.pos[2*i+1], X=x=>(x-px)*k+c.width/2, Y=y=>(y-py)*k+c.height/2;
 g.fillStyle="#000"; g.fillRect(0,0,c.width,c.height); g.imageSmoothingEnabled=false;
 g.drawImage(base,X(0),Y(0),D.w*z,D.h*z);
 if(D.ref){g.strokeStyle="#9b30ff"; g.lineWidth=2; g.setLineDash([6,5]); path(g,D.ref,0,D.ref.length/2-1,X,Y); g.setLineDash([]);}
 g.strokeStyle="#e8a000"; g.lineWidth=2;
 path(g,R.pos,Math.max(0,i-300),Math.min(N-1,human?i+150:i),X,Y);
 if(!human) for(const r of D.runs){const n=r.tick.length-1, x=X(r.pos[2*n]), y=Y(r.pos[2*n+1]), c=r==R?"#d00":"#000a";
  line(g,x-6,y-6,x+6,y+6,c,3); line(g,x-6,y+6,x+6,y-6,c,3);}
 const [gh,gw]=D.grid, tx=Math.floor(px/32)-(gw>>1), ty=Math.floor(py/32)-(gh>>1);
 g.strokeStyle="#fff8"; g.lineWidth=1; g.strokeRect(X(tx*32),Y(ty*32),gw*z,gh*z);
 if(R.hook[3*i]>0) line(g,X(px),Y(py),X(R.hook[3*i+1]),Y(R.hook[3*i+2]),"#333",3);
 dot(g,X(px),Y(py),14*k,R.frozen[i]?"#6ec6ff":"#ff7043");
 aimLine(g,X(px),Y(py),R.act,i,4*z,"#e8a000");
}
function aimLine(g,x,y,arr,i,len,color){
 const dx=arr[5*i+1], dy=arr[5*i+2], n=Math.hypot(dx,dy)||1; line(g,x,y,x+dx/n*len,y+dy/n*len,color,2);}
function drawObs(i){
 const c=$("obs"), g=c.getContext("2d"), [gh,gw]=D.grid, s=c.width/gw;
 if(c.height!=Math.round(gh*s)) c.height=Math.round(gh*s);
 const cx=Math.floor(R.pos[2*i]/32)-(gw>>1), cy=Math.floor(R.pos[2*i+1]/32)-(gh>>1);
 g.fillStyle="#000"; g.fillRect(0,0,c.width,c.height);
 for(let y=0;y<gh;y++)for(let x=0;x<gw;x++){
  const tx=Math.min(Math.max(cx+x,0),D.w-1), ty=Math.min(Math.max(cy+y,0),D.h-1);
  g.fillStyle=COL[cats[ty*D.w+tx]]; g.fillRect(x*s,y*s,s-0.5,s-0.5);}
 const ox=((gw>>1)+0.5)*s, oy=((gh>>1)+0.5)*s;
 dot(g,ox,oy,s*0.45,R.frozen[i]?"#6ec6ff":"#ff7043");
 for(const [o,len,w] of [[0,3*s,5],[2,6*s,2]]){
  const dx=R.ahead[4*i+o], dy=R.ahead[4*i+o+1], n=Math.hypot(dx,dy); if(!n)continue;
  const ex=ox+dx/n*len, ey=oy+dy/n*len, a=Math.atan2(dy,dx);
  for(const [col,wd] of [["#000",w+2],["#fff",w]]){
   line(g,ox,oy,ex,ey,col,wd); line(g,ex,ey,ex-9*Math.cos(a-0.5),ey-9*Math.sin(a-0.5),col,wd);
   line(g,ex,ey,ex-9*Math.cos(a+0.5),ey-9*Math.sin(a+0.5),col,wd);}}
}
function keys(el,arr,i){
 const dir=arr[5*i], K=[["◀ sol",dir<0],["sağ ▶",dir>0],["zıpla",arr[5*i+3]],["hook",arr[5*i+4]]];
 el.innerHTML=K.map(([n,on])=>`<span class="k ${on?"on":""}">${n}</span>`).join("");}
function draw(i){
 if(!D) return;
 drawMap(i); if(rec) overlay(i); drawObs(i); keys($("k1"),R.act,i); if(R.red) keys($("k2"),R.red,i);
 if(R.prob){const names=["sol","dur","sağ","zıpla","hook"];
  $("probs").innerHTML="<h3>Ajanın olasılıkları (bu karar)</h3>"+names.map((n,k)=>
   `<div class="bar"><span>${n}</span><b style="width:${R.prob[5*i+k]*1.5}px"></b>%${R.prob[5*i+k]}</div>`).join("");}
 const a=$("aim").getContext("2d"); a.clearRect(0,0,150,150);
 a.strokeStyle="#444"; a.beginPath(); a.arc(75,75,65,0,7); a.stroke();
 if(R.aimp){let top=1; for(let k=0;k<D.naim;k++) top=Math.max(top,R.aimp[D.naim*i+k]);
  for(let k=0;k<D.naim;k++){const q=2*Math.PI*k/D.naim, l=65*R.aimp[D.naim*i+k]/top; line(a,75,75,75+l*Math.cos(q),75+l*Math.sin(q),"#4dabf7",3);}}
 if(R.red) aimLine(a,75,75,R.red,i,55,"#4dabf7");
 aimLine(a,75,75,R.act,i,68,"#e8a000"); dot(a,75,75,5,"#fff");
 const hs=R.hook[3*i], rows=[["hız x / y",(R.vel[2*i]/100).toFixed(1)+" / "+(R.vel[2*i+1]/100).toFixed(1)],
  ["hook",hs==5?"tutundu":hs==4?"uçuyor":hs==0?"boşta":"geri çekiliyor"],["yerde",R.ground[i]?"evet":"hayır"],
  ["havada zıplama hakkı",R.jumps[i]],["donuk",R.frozen[i]?"evet (girdiler etkisiz)":"hayır"],
  ...(R.launch?[["hook atışı",R.launch[i]?"bu tick":"-"]]:[]),["bitişe kalan",R.rem[i]+" / "+D.total+" tile"],["tick",R.tick[i]]];
 $("info").innerHTML=rows.map(r=>`<tr><td>${r[0]}</td><td>${r[1]}</td></tr>`).join("");
 $("time").value=i; $("clock").textContent=((R.tick[i]-R.tick[0])/50).toFixed(2)+" sn";
}
let t=0, playing=false, last=null;
function frame(now){
 if(playing&&D){ if(last!==null) t=Math.min(N-1,t+(now-last)*0.05/D.step*+$("speed").value);
  draw(Math.floor(t)); if(t>=N-1){ toggle(false);
   if(rec&&!hold){ hold=setInterval(()=>draw(N-1),50); setTimeout(stopRec,1200); } } }
 last=now; requestAnimationFrame(frame);}
// video: harita tuvali gerçek zamanlı kaydedilir, süre ve tuşlar üstüne yazılır
let rec=null, hold=null;
function overlay(i){
 const g=$("map").getContext("2d"), d=R.act[5*i];
 g.fillStyle="#000a"; g.fillRect(0,0,640,30); g.fillRect(0,446,250,34); g.font="15px system-ui,sans-serif"; g.textBaseline="middle";
 g.fillStyle="#fff"; g.fillText(D.name+"  ·  "+((R.tick[i]-R.tick[0])/50).toFixed(2)+" sn  ·  kalan "+R.rem[i]+" tile",10,15);
 [["◀",d<0],["▶",d>0],["zıpla",R.act[5*i+3]],["hook",R.act[5*i+4]]].forEach(([n,on],k)=>{
  g.fillStyle=on?"#e8b23c":"#777"; g.fillText(n,[12,48,92,160][k],463);});}
function stopRec(){ if(!rec)return; clearInterval(hold); hold=null; if(rec.state!="inactive") rec.stop(); }
function startRec(){
 const type=["video/mp4;codecs=avc1.42E01E","video/mp4","video/webm;codecs=vp9","video/webm"].find(x=>window.MediaRecorder&&MediaRecorder.isTypeSupported(x));
 if(!type) return alert("Bu tarayıcı video kaydını desteklemiyor (Chrome ya da Edge kullan).");
 const chunks=[], name=D.name+"_"+(+$("run").value+1)+(type.startsWith("video/mp4")?".mp4":".webm");
 rec=new MediaRecorder($("map").captureStream(60),{mimeType:type,videoBitsPerSecond:5e6});
 rec.ondataavailable=e=>chunks.push(e.data);
 rec.onstop=()=>{const a=document.createElement("a"); a.href=URL.createObjectURL(new Blob(chunks,{type})); a.download=name;
  a.click(); rec=null; $("rec").textContent="⬇ Videoyu indir"; draw(Math.floor(t));};
 t=0; draw(0); rec.start(); toggle(true); $("rec").textContent="■ Bitir ve indir";}
$("rec").onclick=()=>{ if(!D)return; if(rec){toggle(false); stopRec();} else startRec(); };
function toggle(on){playing=on; $("play").textContent=on?"⏸ Durdur":"▶ Oynat";}
function seek(i){t=Math.min(N-1,Math.max(0,i)); draw(Math.floor(t));}
$("play").onclick=()=>{ if(!D)return; if(!playing&&t>=N-1)t=0; toggle(!playing); };
$("time").oninput=e=>seek(+e.target.value); $("zoom").oninput=()=>draw(Math.floor(t));
document.onkeydown=e=>{
 if(!D||(["INPUT","SELECT","BUTTON"].includes(e.target.tagName)&&e.target.id!="time")) return;
 if(e.code==="Space"){e.preventDefault(); $("play").click();}
 if(e.code==="ArrowLeft"||e.code==="ArrowRight"){e.preventDefault(); toggle(false);
  seek(Math.floor(t)+(e.code==="ArrowRight"?1:-1)*(e.shiftKey?50/D.step:1));}};
function pick(k){stopRec(); R=D.runs[k]; N=R.tick.length; $("time").max=N-1; $("run").value=k; toggle(false); seek(0);}
$("run").onchange=e=>{pick(+e.target.value); e.target.blur();};
const INIT=__DATA__;
if(INIT){load(INIT); seek(+location.hash.slice(1)||0);}
requestAnimationFrame(frame);
__EXTRA__
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("demo", nargs="?", help="demo adının bir parçası")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--open", action="store_true", help="tarayıcıda aç")
    args = ap.parse_args()
    files = [p for split in ("train", "val", "test") for p in list_demos(split)]
    if args.list or not args.demo:
        for p in files:
            print(f"{os.path.basename(os.path.dirname(p)):6s}{os.path.basename(p)[:-4]}")
        return
    hits = [p for p in files if args.demo.lower() in os.path.basename(p).lower()]
    if not hits:
        sys.exit(f"'{args.demo}' ile eşleşen demo yok (--list ile bak)")
    if len(hits) > 1:
        print("birden çok eşleşme, ilki kullanılıyor:", ", ".join(os.path.basename(p)[:-4] for p in hits))
    out = build(hits[0])
    print(out)
    if args.open:
        webbrowser.open(Path(out).as_uri())


if __name__ == "__main__":
    main()
