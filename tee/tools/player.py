"""Etkileşimli izleme: tarayıcıdan ajan, harita ve başlangıç seç, oynamasını izle.

    python tee/tools/player.py --open          # http://127.0.0.1:8765  (durdurmak için Ctrl+C)

Ajanlar: "rastgele" ve runs/ altındaki bütün .pt dosyaları (model.save_policy biçimi). Haritalar: eğitim,
doğrulama ve test (test ölçümü Faz 10'da yapıldı; izlemek yalnız bakmak içindir, ayar bu sonuca bakarak seçilmez).
Yalnız bu bilgisayardan erişilir.
"""
import argparse
import base64
import glob
import json
import os
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import torch  # noqa: E402

import env as E  # noqa: E402
from dataset import PROCESSED, ROOT  # noqa: E402
from mapio import load_processed  # noqa: E402
from model import load_policy  # noqa: E402
from progress import GROUND_MOTION, Progress, lookup  # noqa: E402
from teesim import CAT  # noqa: E402
from view_demo import ints, page  # noqa: E402
from watch import WHY, pack, play  # noqa: E402

RANDOM = "rastgele"
MAX_ATTEMPTS = 10


def policies():
    found = glob.glob(os.path.join(ROOT, "runs", "**", "*.pt"), recursive=True)
    found = sorted(found, key=os.path.getmtime, reverse=True)
    found.sort(key=lambda p: os.path.basename(p) != "best.pt")
    return [os.path.relpath(p, ROOT).replace(os.sep, "/") for p in found] + [RANDOM]


def maps():
    """Anahtar -> bölme, kolaydan zora."""
    return {k: split for split in ("train", "val", "test") for k in E.list_maps(split)}


class Game:
    def __init__(self):
        self.maps = maps()
        self.cache = {}
        self.busy = threading.Lock()  # aynı anda tek oynatma; harita ve liste istekleri beklemez

    def map(self, key):
        if key not in self.maps:
            raise ValueError("bilinmeyen harita")
        if key not in self.cache:
            m = load_processed(os.path.join(PROCESSED, f"{key}.npz"))
            prog = Progress.load(os.path.join(E.PROGRESS_DIR, f"{key}.npz"))
            self.cache = {key: (m, prog, E.MapBank([(key, m, prog)]))}  # yalnız son harita
        return self.cache[key]

    def map_info(self, key):
        m, prog, bank = self.map(key)
        return {
            "w": m.width, "h": m.height, "total": round(float(prog.path_rem[0])),
            "cats": base64.b64encode(bank.teemaps[0].categories.tobytes()).decode(),
            "spawn": ints(np.array(m.spawn)), "ref": ints((np.asarray(prog.path) + 0.5) * 32),
            "starts": ints(prog.starts), "start_rem": ints(prog.start_rem),
        }

    def run(self, q):
        key, name = q["map"], q["policy"]
        m, prog, bank = self.map(key)
        if name not in policies():
            raise ValueError("bilinmeyen ajan")
        net = None if name == RANDOM else load_policy(os.path.join(ROOT, name))
        attempts = int(np.clip(int(q["attempts"]), 1, MAX_ATTEMPTS))
        temperature = float(np.clip(float(q["temperature"]), 0, 3))
        max_sec = float(np.clip(float(q["max_sec"]), 1, 600))
        plan = (8, 12) if q.get("plan") else None  # simülatörle planlama: yavaş
        if plan:
            attempts = min(attempts, 4)
        torch.manual_seed(int(q["seed"]))

        saved = bank.n_starts, bank.start_pos, bank.start_motion, bank.start_idx
        try:
            start = q["start"]
            if start["type"] == "spawn":
                level, where = int(bank.n_starts[0]), "start"
            elif start["type"] == "point":
                level = int(np.clip(int(start["k"]), 0, int(bank.n_starts[0]) - 1))
                where = f"ara nokta {level} (finish'e {int(prog.start_rem[level])} tile)"
            else:
                level, where = 0, self.custom_start(m, prog, bank, start)
            rows, episodes = play(bank, net, [level] * attempts, temperature, plan=plan, caution=0.5, max_sec=max_sec,
                                  seed=int(q["seed"]) + 1)
        finally:
            bank.n_starts, bank.start_pos, bank.start_motion, bank.start_idx = saved

        runs = [pack(f"{i + 1}. deneme: {int(ep['tiles'])} tile, {ep['ticks'] / E.TICK_HZ:.1f} sn, {WHY[ep['reason']]}",
                     r) for i, (r, ep) in enumerate(zip(rows, episodes))]
        return {
            "key": key, "name": key.rsplit("_", 1)[0], "split": f"{self.maps[key]}, {where}", "who": "Ajan", "step": E.REPEAT,
            "total": round(float(prog.path_rem[0])), "runs": runs, "ref": ints((np.asarray(prog.path) + 0.5) * 32),
            "w": m.width, "h": m.height, "cats": base64.b64encode(bank.teemaps[0].categories.tobytes()).decode(),
            "grid": E.GRID, "repeat": E.REPEAT, "naim": E.N_AIM,
        }

    def custom_start(self, m, prog, bank, start):
        """Seçilen konum ve hızı bankanın tek başlangıç noktası yapar (geçici)."""
        x, y = float(start["x"]), float(start["y"])
        vx, vy = (float(np.clip(float(start.get(k, 0)), -60, 60)) for k in ("vx", "vy"))
        if not (0 <= x < m.width * 32 and 0 <= y < m.height * 32):
            raise ValueError("konum harita dışında")
        if bank.teemaps[0].categories[int(y // 32), int(x // 32)] in (CAT.SOLID, CAT.NOHOOK):
            raise ValueError("duvarın içinden başlanamaz")
        motion = np.array(GROUND_MOTION, np.int32)
        motion[:2] = round(vx * 256), round(vy * 256)
        rem = float(lookup(prog.demo_rem, x, y))
        if not np.isfinite(rem):
            rem = float(prog.path_rem[0])
        bank.n_starts = np.array([1])
        bank.start_pos = np.array([[x, y]], np.float32)
        bank.start_motion = motion[None]
        # Yol indeksi: yalnız en yakın yol hücresi değil, alanla (duvardan geçmeyen mesafe) tutarlı olanı.
        # Yoksa duvarın ardındaki ileri bir yol parçası seçilip bütün koşu "0 tile" görünebiliyor.
        d = np.hypot(*(np.asarray(prog.path) + 0.5 - (x / 32, y / 32)).T)
        bank.start_idx = np.array([np.argmin(d + np.abs(rem - (np.asarray(prog.path_rem) + d)))], np.int64)
        return f"seçilen konum ({x / 32:.1f}, {y / 32:.1f})"


PANEL = r"""
<style>
 #panel{padding:10px 14px;border-bottom:1px solid #333;display:flex;flex-wrap:wrap;gap:10px 18px;align-items:end}
 #panel label{display:flex;flex-direction:column;gap:3px;font-size:12px;color:#aab}
 #panel input[type=number]{width:70px} #panel input{background:#2a2e37;color:#e4e6eb;border:1px solid #444;border-radius:6px;padding:4px 6px}
 #go{background:#2f6f3e;font-weight:600;padding:7px 22px} #msg{color:#ffb4a9;align-self:center}
 #pickwrap{padding:8px 14px;border-bottom:1px solid #333} #pickscroll{overflow:auto;max-height:300px;border-radius:6px;background:#000}
 #pick{display:block;cursor:crosshair;border-radius:0} #pickbar{display:flex;gap:16px;align-items:center;margin-bottom:6px;font-size:12px;color:#aab;flex-wrap:wrap}
</style>
<div id="panel">
 <label>Ajan<select id="policy"></select></label>
 <label>Harita (kolaydan zora)<input id="mapname" list="maplist" size="26" placeholder="yazıp ara"><datalist id="maplist"></datalist></label>
 <label>Başlangıç<select id="stype"><option value="spawn">gerçek start</option><option value="point">ara nokta</option>
   <option value="custom">seçtiğim konum</option></select></label>
 <label id="klabel">Ara nokta (0 = finish'e en yakın)<input id="k" type="number" min="0" value="0"></label>
 <label class="c">x [tile]<input id="x" type="number" step="0.5"></label>
 <label class="c">y [tile]<input id="y" type="number" step="0.5"></label>
 <label class="c">hız x<input id="vx" type="number" value="0"></label>
 <label class="c">hız y<input id="vy" type="number" value="0"></label>
 <label>Sıcaklık<input id="temp" type="number" step="0.1" min="0" value="0.7"></label>
 <label>Deneme<input id="attempts" type="number" min="1" max="10" value="3"></label>
 <label>Tohum<input id="seed" type="number" value="0"></label>
 <label title="Ajan freeze yakınında kendi fiziğinde ileriyi dener. Çok yavaş: en çok 4 deneme, birkaç dakika sürer">Planlama<input id="plan" type="checkbox"></label>
 <label>En çok [sn]<input id="maxsec" type="number" value="120"></label>
 <button id="go">Oynat ▶</button>
 <button id="here" title="İzleyicide o an durduğun konum ve hızı başlangıç yapar">Şu andan başlat</button>
 <span id="msg"></span>
</div>
<div id="pickwrap">
 <div id="pickbar"><span>Haritaya tıklayarak başlangıç seç (mor: insan yolu, beyaz noktalar: ara noktalar, kırmızı: seçimin)</span>
  <label>Büyütme <input id="pz" type="range" min="1" max="14" step="0.5" value="4"></label></div>
 <div id="pickscroll"><canvas id="pick" width="10" height="10"></canvas></div>
</div>
"""

SCRIPT = r"""
const over=document.createElement("canvas"); let MI=null, KEY=null, KEYS={};
const val=id=>$(id).value, say=t=>$("msg").textContent=t;
async function api(url,body){
 const r=await fetch(url,body?{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)}:undefined);
 const j=await r.json(); if(!r.ok) throw new Error(j.error); return j;}
function drawPick(){
 if(!MI) return; const c=$("pick"), z=+val("pz"), g=c.getContext("2d"); c.width=MI.w*z; c.height=MI.h*z;
 g.imageSmoothingEnabled=false; g.drawImage(over,0,0,c.width,c.height);
 g.strokeStyle="#9b30ff"; g.lineWidth=2; path(g,MI.ref,0,MI.ref.length/2-1,x=>x*z/32,y=>y*z/32);
 for(let k=0;k<MI.start_rem.length;k++) dot(g,MI.starts[2*k]*z/32,MI.starts[2*k+1]*z/32,Math.min(1+z/4,4),"#fff");
 const t=val("stype"), p=t=="spawn"?[MI.spawn[0]/32,MI.spawn[1]/32]:t=="point"?[MI.starts[2*+val("k")]/32,MI.starts[2*+val("k")+1]/32]:[+val("x"),+val("y")];
 if(isFinite(p[0])&&isFinite(p[1])) dot(g,p[0]*z,p[1]*z,6,"#ff2d2d");
}
function showFields(){
 const t=val("stype"); $("klabel").style.display=t=="point"?"":"none";
 document.querySelectorAll("label.c").forEach(e=>e.style.display=t=="custom"?"":"none"); drawPick();}
function centerPick(){
 const z=+val("pz"), s=$("pickscroll"); const p=val("stype")=="custom"?[+val("x")*32,+val("y")*32]:MI.spawn;
 s.scrollLeft=p[0]*z/32-s.clientWidth/2; s.scrollTop=p[1]*z/32-s.clientHeight/2;}
async function loadMap(){
 const key=KEYS[val("mapname")]; if(!key||key==KEY) return !!key;
 say("harita yükleniyor…"); MI=await api("/api/map?key="+encodeURIComponent(key)); KEY=key;
 mapImage(over,MI.cats,MI.w,MI.h); $("k").max=MI.start_rem.length-1; $("k").value=Math.min(+val("k"),MI.start_rem.length-1);
 $("x").value=(MI.spawn[0]/32).toFixed(1); $("y").value=(MI.spawn[1]/32).toFixed(1);
 say(`${MI.w}×${MI.h} tile, yol ${MI.total} tile, ${MI.start_rem.length} ara nokta`); drawPick(); centerPick(); return true;}
async function run(){
 try{
  if(!await loadMap()) return say("listeden bir harita seç");
  const t=val("stype"), start={type:t};
  if(t=="point") start.k=+val("k");
  if(t=="custom") Object.assign(start,{x:+val("x")*32,y:+val("y")*32,vx:+val("vx"),vy:+val("vy")});
  $("go").disabled=true; say($("plan").checked?"ajan planlayarak oynuyor (birkaç dakika sürebilir)…":"ajan oynuyor…");
  load(await api("/api/run",{policy:val("policy"),map:KEY,start,temperature:+val("temp"),attempts:+val("attempts"),
                            seed:+val("seed"),max_sec:+val("maxsec"),plan:$("plan").checked}));
  say(""); $("play").click();
 }catch(e){say(e.message);} finally{$("go").disabled=false;}
}
$("go").onclick=run;
$("mapname").onchange=()=>loadMap().catch(e=>say(e.message));
$("mapname").onfocus=e=>e.target.select();
$("stype").onchange=showFields;
for(const id of ["k","x","y"]) $(id).oninput=drawPick;
$("pz").oninput=()=>{drawPick(); centerPick();};
$("pick").onclick=e=>{
 const r=$("pick").getBoundingClientRect(), z=+val("pz");
 $("x").value=((e.clientX-r.left)/z).toFixed(1); $("y").value=((e.clientY-r.top)/z).toFixed(1);
 $("vx").value=0; $("vy").value=0; $("stype").value="custom"; showFields();};
$("here").onclick=()=>{
 if(!D||D.key!=KEY) return say("önce bu haritada bir deneme oynat");
 const i=Math.floor(t);
 $("x").value=(R.pos[2*i]/32).toFixed(2); $("y").value=(R.pos[2*i+1]/32).toFixed(2);
 $("vx").value=(R.vel[2*i]/100).toFixed(1); $("vy").value=(R.vel[2*i+1]/100).toFixed(1);
 $("stype").value="custom"; showFields(); run();};
(async()=>{
 const l=await api("/api/list");
 $("policy").innerHTML=l.policies.map(p=>`<option>${p}</option>`).join("");
 for(const [key,split] of l.maps){const n=key.slice(0,key.lastIndexOf("_")); KEYS[KEYS[n]?key:n]=key;
  const o=document.createElement("option"); o.value=KEYS[n]==key?n:key; o.label=split=="val"?"doğrulama (ajan görmedi)":split=="test"?"test (ajan görmedi, Faz 10)":"eğitim"; $("maplist").append(o);}
 const q=new URLSearchParams(location.search);
 $("mapname").value=q.get("map")||Object.keys(KEYS)[0];
 for(const id of ["policy","temp","attempts"]) if(q.has(id)) $(id).value=q.get(id);
 if(q.get("plan")=="1") $("plan").checked=true;
 showFields(); await loadMap();
 if(q.has("auto")) await run();
})().catch(e=>say(e.message));
"""


def make_handler(game):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, body, kind="application/json"):
            data = body.encode() if isinstance(body, str) else json.dumps(body, separators=(",", ":")).encode()
            self.send_response(code)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def handle_safely(self, fn):
            # başka bir sitenin bu adrese istek yaptırmasına karşı
            if self.headers.get("Host", "").split(":")[0] not in ("127.0.0.1", "localhost"):
                return self.reply(403, {"error": "yalnız yerel erişim"})
            try:
                fn()
            except ValueError as e:
                self.reply(400, {"error": str(e)})
            except Exception as e:  # sunucu ayakta kalsın, hata sayfada görünsün
                traceback.print_exc()
                self.reply(500, {"error": f"{type(e).__name__}: {e}"})

        def do_GET(self):
            url = urlparse(self.path)

            def fn():
                if url.path == "/":
                    self.reply(200, page(None, PANEL, SCRIPT), "text/html")
                elif url.path == "/api/list":
                    self.reply(200, {"policies": policies(), "maps": list(game.maps.items())})
                elif url.path == "/api/map":
                    self.reply(200, game.map_info(parse_qs(url.query).get("key", [""])[0]))
                else:
                    self.reply(404, {"error": "yok"})

            self.handle_safely(fn)

        def do_POST(self):
            def fn():
                if self.path != "/api/run" or self.headers.get("Content-Type") != "application/json":
                    return self.reply(404, {"error": "yok"})
                q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with game.busy:
                    self.reply(200, game.run(q))

            self.handle_safely(fn)

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open", action="store_true", help="tarayıcıda aç")
    args = ap.parse_args()
    torch.set_num_threads(2)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(Game()))
    except OSError as e:
        sys.exit(f"{args.port} portu açılamadı ({e}); --port ile başka port ver")
    url = f"http://127.0.0.1:{args.port}/"
    print(f"izleyici: {url}   (durdurmak için Ctrl+C)", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
