"""PPO eğitiminin grafik sayfası (TensorBoard yerine tek dosyalık HTML).

    python tee/tools/train_report.py runs/ppo/main      # -> runs/ppo/main/report.html

ppo.py her turdan sonra kendisi yazar; tarayıcıda açık bırakılırsa dakikada bir yenilenir.
"""
import csv
import json
import os
import sys

MAX_POINTS = 400


def read(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def thin(rows, keys):
    """Ardışık satırları ortalayarak en fazla MAX_POINTS nokta: {anahtar: liste}."""
    n = len(rows)
    size = max(1, -(-n // MAX_POINTS))
    out = {k: [] for k in keys}
    for a in range(0, n, size):
        part = rows[a:a + size]
        for k in keys:
            v = [float(r[k]) for r in part]
            out[k].append(round(v[-1] if k == "decisions" else sum(v) / len(v), 5))
    return out


# (başlık, açıklama, [(seri adı, kaynak, sütun)], ölçek)
PANELS = [
    ("Ölçüm: ortalama ilerleme", "tile; sabit başlangıçlar, asıl başarı ölçüsü",
     [("doğrulama (görülmemiş)", "val", "tiles_mean"), ("eğitim (kolay 30)", "train", "tiles_mean")], 1),
    ("Ölçüm: 40+ tile ilerleyen", "% başlangıç",
     [("doğrulama (görülmemiş)", "val", "over40"), ("eğitim (kolay 30)", "train", "over40")], 100),
    ("Ölçüm: bitirilen başlangıç", "adet (çoğu harita ortasından)",
     [("doğrulama (görülmemiş)", "val", "finishes"), ("eğitim (kolay 30)", "train", "finishes")], 1),
    ("Ölçüm: gerçek start'tan", "yolun yüzde kaçı (medyan)",
     [("doğrulama (görülmemiş)", "val", "start_frac"), ("eğitim (kolay 30)", "train", "start_frac")], 100),
    ("Müfredat seviyesi", "% ; açık haritalarda başlangıcın start'a yakınlığı", [("seviye", "log", "level")], 100),
    ("Açık harita", "adet", [("harita", "log", "active_maps")], 1),
    ("Eğitim bölümlerinde bitiş", "% ; müfredata bağlıdır", [("bitiş", "log", "finish")], 100),
    ("Freeze / ölümle biten", "% bölüm", [("freeze", "log", "freeze_end")], 100),
    ("Bölüm getirisi", "ortalama", [("getiri", "log", "return")], 1),
    ("Entropi", "düşükse politika kesinleşiyor", [("entropi", "log", "entropy")], 1),
    ("Taklit modelinden uzaklık", "KL", [("KL", "log", "kl_bc")], 1),
    ("Değer tahmini", "açıklanan varyans (1 = kusursuz)", [("EV", "log", "explained_var")], 1),
    ("Hız", "karar / saniye", [("hız", "log", "sps")], 1),
]


def build(run_dir):
    log = read(os.path.join(run_dir, "log.csv"))
    ev = read(os.path.join(run_dir, "eval.csv"))
    sources = {}
    log_keys = ["decisions"] + [c for p in PANELS for _, s, c in p[2] if s == "log"]
    sources["log"] = thin(log, log_keys)
    ev_keys = ["decisions"] + [c for p in PANELS for _, s, c in p[2] if s == "val"]
    for split in ("val", "train"):
        sources[split] = thin([r for r in ev if r["split"] == split], ev_keys)
    panels = []
    for title, note, series, scale in PANELS:
        panels.append({"title": title, "note": note, "series": [
            {"name": name, "x": [d / 1e6 for d in sources[s]["decisions"]], "y": [v * scale for v in sources[s][c]]}
            for name, s, c in series]})
    tiles = []
    if log:
        last = log[-1]
        recent = log[-20:]
        tiles = [("Karar", f"{float(last['decisions']) / 1e6:.1f} M"), ("Süre", f"{float(last['hours']):.1f} saat"),
                 ("Hız", f"{sum(float(r['sps']) for r in recent) / len(recent):,.0f} /sn".replace(",", ".")),
                 ("Açık harita", last["active_maps"]), ("Müfredat", f"%{100 * float(last['level']):.0f}"),
                 ("Start'tan bitiş (eğitim, toplam)", str(sum(int(r["from_start_finish"]) for r in log)))]
    table = [[f"{float(r['decisions']) / 1e6:.1f}", r["split"], f"{float(r['tiles_median']):.0f}",
              f"{float(r['tiles_mean']):.0f}", f"{100 * float(r['over40']):.0f}",
              f"{100 * float(r['over100']):.0f}", f"{r['finishes']}/{r['starts']}",
              f"{100 * float(r['start_frac']):.1f}"] for r in ev[-40:]][::-1]
    return {"name": os.path.basename(os.path.normpath(run_dir)), "tiles": tiles, "panels": panels, "table": table}


HTML = """<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8"><meta http-equiv="refresh" content="60">
<title>PPO eğitimi</title><style>
:root{color-scheme:light dark;--page:#f9f9f9;--card:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;--axis:#c2c2c2;
 --s1:#257de0;--s2:#f47230}
@media (prefers-color-scheme:dark){:root{--page:#0b0b0b;--card:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;
 --axis:#474747;--s1:#338ced;--s2:#e76624}}
body{margin:0;padding:16px;background:var(--page);color:var(--ink);font:14px system-ui,"Segoe UI",sans-serif}
h1{font-size:18px;margin:0 0 12px} h2{font-size:14px;margin:0} .note,.k{color:var(--ink2);font-size:12px}
.row{display:flex;flex-wrap:wrap;gap:12px;margin-bottom:12px} .card{background:var(--card);border-radius:8px;padding:12px}
.v{font-size:22px} #panels{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:12px}
svg{width:100%;height:auto;display:block} text{fill:var(--ink2);font-size:11px}
.legend{display:flex;gap:12px;font-size:12px;margin-top:4px}.legend i{display:inline-block;width:10px;height:10px;
 border-radius:5px;margin-right:4px} .read{font-size:12px;min-height:16px;color:var(--ink2)}
table{border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:3px 10px;text-align:right;
 border-bottom:1px solid var(--grid)}th{color:var(--ink2);font-weight:500}
</style></head><body><h1></h1><div class="row" id="tiles"></div><div id="panels"></div>
<div class="card" style="margin-top:12px;overflow-x:auto"><h2>Ölçüm tablosu (yeniden eskiye)</h2>
<table id="table"></table></div><script>
const D=__DATA__, W=360, H=170, L=40, R=8, T=8, B=20;
const $=(t,a={},p)=>{const e=document.createElementNS("http://www.w3.org/2000/svg",t);
 for(const k in a)e.setAttribute(k,a[k]); if(p)p.appendChild(e); return e};
const div=(c,h,p)=>{const e=document.createElement("div"); e.className=c; if(h!==undefined)e.textContent=h;
 p.appendChild(e); return e};
const fmt=v=>v.toLocaleString("tr",{maximumFractionDigits:Math.abs(v)>=100?0:Math.abs(v)>=10?1:Math.abs(v)>=1?2:3});
document.querySelector("h1").textContent="PPO eğitimi: "+D.name;
for(const [k,v] of D.tiles){const c=div("card","",document.getElementById("tiles")); div("k",k,c); div("v",v,c)}
for(const P of D.panels){
 const card=div("card","",document.getElementById("panels"));
 const h=document.createElement("h2"); h.textContent=P.title; card.appendChild(h); div("note",P.note,card);
 const xs=P.series.flatMap(s=>s.x), ys=P.series.flatMap(s=>s.y);
 if(!xs.length){div("note","henüz veri yok",card); continue}
 const x0=Math.min(...xs), x1=Math.max(...xs,x0+1e-9);
 let y0=Math.min(0,...ys), y1=Math.max(...ys); if(y1<=y0)y1=y0+1; y1+=(y1-y0)*0.05;
 const X=v=>L+(v-x0)/(x1-x0||1)*(W-L-R), Y=v=>H-B-(v-y0)/(y1-y0)*(H-T-B);
 const svg=$("svg",{viewBox:`0 0 ${W} ${H}`},card);
 for(let i=0;i<=4;i++){const v=y0+(y1-y0)*i/4;
  $("line",{x1:L,x2:W-R,y1:Y(v),y2:Y(v),stroke:i?"var(--grid)":"var(--axis)"},svg);
  $("text",{x:L-4,y:Y(v)+4,"text-anchor":"end"},svg).textContent=fmt(v)}
 for(const [v,a] of [[x0,"start"],[x1,"end"]]) $("text",{x:X(v),y:H-6,"text-anchor":a},svg).textContent=fmt(v)+" M karar";
 P.series.forEach((s,k)=>{
  if(s.x.length>1)$("polyline",{points:s.x.map((v,i)=>X(v)+","+Y(s.y[i])).join(" "),fill:"none",
   stroke:`var(--s${k+1})`,"stroke-width":2,"stroke-linejoin":"round"},svg);
  const n=s.x.length-1; if(n>=0)$("circle",{cx:X(s.x[n]),cy:Y(s.y[n]),r:4,fill:`var(--s${k+1})`,
   stroke:"var(--card)","stroke-width":2},svg)});
 const cross=$("line",{y1:T,y2:H-B,stroke:"var(--axis)",visibility:"hidden"},svg);
 if(P.series.length>1){const lg=div("legend","",card); P.series.forEach((s,k)=>{const e=document.createElement("span");
  const i=document.createElement("i"); i.style.background=`var(--s${k+1})`; e.append(i,s.name); lg.appendChild(e)})}
 const last=()=>P.series.map(s=>(P.series.length>1?s.name+": ":"son: ")+(s.y.length?fmt(s.y[s.y.length-1]):"-")).join("  ·  ");
 const read=div("read",last(),card);
 svg.onmousemove=ev=>{const b=svg.getBoundingClientRect(), v=x0+((ev.clientX-b.left)/b.width*W-L)/(W-L-R)*(x1-x0);
  let at=null; const parts=P.series.map(s=>{if(!s.x.length)return""; let j=0;
   s.x.forEach((x,i)=>{if(Math.abs(x-v)<Math.abs(s.x[j]-v))j=i}); at=s.x[j];
   return (P.series.length>1?s.name+": ":"")+fmt(s.y[j])});
  if(at===null)return; cross.setAttribute("x1",X(at)); cross.setAttribute("x2",X(at));
  cross.setAttribute("visibility","visible"); read.textContent=fmt(at)+" M  ·  "+parts.join("  ·  ")};
 svg.onmouseleave=()=>{cross.setAttribute("visibility","hidden"); read.textContent=last()};
}
const tb=document.getElementById("table");
[["M karar","küme","medyan tile","ort. tile","40+ %","100+ %","bitiş","start'tan %"],...D.table].forEach((r,i)=>{
 const tr=tb.insertRow(); r.forEach(v=>{const c=document.createElement(i?"td":"th"); c.textContent=v; tr.appendChild(c)})});
</script></body></html>
"""


def write(run_dir):
    out = os.path.join(run_dir, "report.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(HTML.replace("__DATA__", json.dumps(build(run_dir), ensure_ascii=False)))
    return out


if __name__ == "__main__":
    print(write(sys.argv[1] if len(sys.argv) > 1 else os.path.join("runs", "ppo", "main")))
