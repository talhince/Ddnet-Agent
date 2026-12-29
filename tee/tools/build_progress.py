"""Her harita için ilerleme alanları, başlangıç noktaları ve PNG.

    python tee/tools/build_progress.py              # desteklenen bütün haritalar
    python tee/tools/build_progress.py Sunrise      # adı eşleşenler
    python tee/tools/build_progress.py --no-png

Çıktılar:
    data/maps/progress/<harita>.npz        progress.Progress
    data/maps/progress_png/<harita>.png        kullanılan alan (kırmızı = başta, yeşil = finish'e yakın)
    data/maps/progress_png/<harita>_dist.png   yalnızca haritadan hesaplanan mesafe alanı
    data/maps/progress.csv                 kalite ölçüleri (en şüpheli haritalar üstte)

Kalite ölçüleri, insan koşusu boyunca ilerleme okunarak çıkarılır:
    takip_son_kalan  yol takipçisinin koşu sonunda gösterdiği kalan [tile] (büyükse takip kopmuş)
    takip_geri_max   takipçide en büyük "geri gitme" sıçraması (iki ardışık satır, ışınlanma hariç)
    takip_ileri_max  aynı şekilde en büyük ileri sıçrama
    alan_*           aynıları, konuma bakan demo alanı için (kavşaklarda büyük olabilir)
    dist_geri_max      mesafe alanında, o ana kadarki en iyi değerden en fazla ne kadar uzaklaşıldığı [tile]
    dist_geri_oran     koşunun, o en iyi değerden 10 tile'dan fazla geride geçen kısmı
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tee"))
sys.path.insert(0, os.path.join(ROOT, "tee", "tools"))
from demoio import load_parsed  # noqa: E402
from mapio import load_processed, to_teemap  # noqa: E402
from progress import build, lookup, race_points, teleport_steps  # noqa: E402
from render_map import render  # noqa: E402

PROCESSED = os.path.join(ROOT, "data", "maps", "processed")
OUT = os.path.join(ROOT, "data", "maps", "progress")
PNG = os.path.join(ROOT, "data", "maps", "progress_png")
SUMMARY = os.path.join(ROOT, "data", "maps", "progress.csv")


def best_demos():
    """harita -> en hızlı bitirilmiş koşunun parsed dosyası."""
    out = {}
    with open(os.path.join(ROOT, "data", "demos", "parsed.csv"), encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["bitirdi"] != "evet":
                continue
            t = float(r["kosu_suresi"])
            name = os.path.splitext(os.path.basename(r["demo"].replace("\\", "/")))[0]
            if r["harita"] not in out or t < out[r["harita"]][0]:
                out[r["harita"]] = (t, os.path.join(ROOT, "data", "demos", "parsed", name + ".npz"))
    return {k: v[1] for k, v in out.items()}


def quality(m, p, demo):
    pts, ticks = race_points(demo)
    jump = teleport_steps(m, pts, ticks)
    # bitişten sonrasını sayma
    fin = m.tile_mask(34)
    c = (pts // 32).astype(int)
    hit = np.nonzero(fin[np.clip(c[:, 1], 0, m.height - 1), np.clip(c[:, 0], 0, m.width - 1)])[0]
    end = hit[0] + 1 if len(hit) else len(pts)
    pts, jump = pts[:end], jump[:end - 1]
    out = {}
    _, tr = p.tracker().follow(pts)
    out["takip_son_kalan"] = round(float(tr[-1]), 1)  # koşu sonunda ~0 olmalı
    for name, d in (("takip", tr), ("alan", lookup(p.demo_rem, pts[:, 0], pts[:, 1]))):
        with np.errstate(invalid="ignore"):
            step = np.diff(d)
        step = step[~jump & np.isfinite(step)]
        out[name + "_geri_max"] = round(float(max(step.max(initial=0), 0)), 1)
        out[name + "_ileri_max"] = round(float(max(-step.min(initial=0), 0)), 1)
    v = lookup(p.dist_rem, pts[:, 0], pts[:, 1])
    v = v[np.isfinite(v)]
    back = v - np.minimum.accumulate(v) if len(v) else np.zeros(1)
    out["dist_geri_max"] = round(float(back.max()), 1)
    out["dist_geri_oran"] = round(float((back > 10).mean()), 3)
    return out


def draw(m, p, field, total, out):
    base = render(m, None, scale=8)
    scale = base.width // m.width
    img = np.asarray(base).copy()
    g = m.game[..., 0]
    show = np.isfinite(field) & ~((g == 1) | (g == 3) | m.tile_mask(9) | m.tile_mask(2) | m.tile_mask(11))
    t = np.clip(1 - np.where(show, field, 0) / max(total, 1), 0, 1)  # 0 başta, 1 finish'te
    rgb = np.stack([np.clip(2 - 2 * t, 0, 1) * 235, np.clip(2 * t, 0, 1) * 200, 60 + 0 * t], axis=-1)
    stripes = (np.floor(np.where(show, field, 0) / 25) % 2) * 0.25  # 25 tile'lık eş değer şeritleri
    rgb = (rgb * (1 - stripes[..., None])).astype(np.uint8)
    mask = np.repeat(np.repeat(show, scale, 0), scale, 1)
    img[mask] = np.repeat(np.repeat(rgb, scale, 0), scale, 1)[mask]
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    if p.path is not None:
        for a, b in zip(p.path[:-1], p.path[1:]):
            if np.abs(a - b).max() <= 4:
                d.line([tuple(a * scale + scale // 2), tuple(b * scale + scale // 2)], fill=(30, 90, 255),
                       width=max(1, scale // 4))
    r = max(2, scale // 3)
    for (x, y), mo in zip(p.starts * (scale / 32), p.start_motion):
        ground = mo[0] == 0 and mo[1] == 0  # beyaz: duran, siyah: demodaki havadaki an
        d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255) if ground else (20, 20, 20), outline=(0, 0, 0))
    im.save(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("filter", nargs="*", help="harita adı parçaları")
    ap.add_argument("--no-png", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(PNG, exist_ok=True)
    demos = best_demos()
    files = [f for f in sorted(glob.glob(os.path.join(PROCESSED, "*.npz")), key=str.lower)
             if not args.filter or any(q.lower() in os.path.basename(f).lower() for q in args.filter)]
    rows, failed = [], []
    for i, f in enumerate(files, 1):
        stem = os.path.splitext(os.path.basename(f))[0]
        try:
            m = load_processed(f)
            tm = to_teemap(m)
            demo = load_parsed(demos[stem]) if stem in demos else None
            p = build(m, tm, demo)
            p.save(os.path.join(OUT, stem + ".npz"))
            gaps = np.diff(np.concatenate([[0], p.start_rem, [p.total]]))
            row = {"harita": stem, "demo": "evet" if demo else "hayir", "demo_yol": round(p.demo_total or 0, 1),
                   "dist_yol": round(p.dist_total, 1), "baslangic_sayisi": len(p.starts),
                   "baslangic_en_buyuk_bosluk": round(float(gaps.max()), 1)}
            if demo:
                row.update(quality(m, p, demo))
            rows.append(row)
            if not args.no_png:
                draw(m, p, p.field, p.total, os.path.join(PNG, stem + ".png"))
                draw(m, p, p.dist_rem, p.dist_total, os.path.join(PNG, stem + "_dist.png"))
        except (ValueError, KeyError, IndexError, OSError) as e:
            failed.append((stem, repr(e)))
        if i % 25 == 0 or i == len(files):
            print(f"{i}/{len(files)}", flush=True)

    rows.sort(key=lambda r: (-r.get("takip_son_kalan", 0),
                             -max(r.get("takip_geri_max", 0), r.get("takip_ileri_max", 0))))
    if rows and not args.filter:
        with open(SUMMARY, "w", encoding="utf-8-sig", newline="") as f:
            wr = csv.DictWriter(f, list(rows[0]), restval="")
            wr.writeheader()
            wr.writerows(rows)
        print("özet:", os.path.relpath(SUMMARY, ROOT))
    elif rows:
        for r in rows:
            print(r)
    if rows:
        for key in ("takip_son_kalan", "takip_geri_max", "takip_ileri_max", "alan_geri_max", "dist_geri_max", "dist_geri_oran", "baslangic_sayisi",
                    "baslangic_en_buyuk_bosluk"):
            v = np.array([r[key] for r in rows if key in r], float)
            if len(v):
                print(f"{key:26s} medyan {np.median(v):8.2f}  %90 {np.percentile(v, 90):8.2f}  maks {v.max():8.2f}")
    print(f"üretildi: {len(rows)}, hata: {len(failed)}")
    for s, e in failed:
        print("  HATA", s, e)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
