"""Demoları okur: data/demos/parsed/<demo>.npz + yol çizimi data/demos/png/<demo>.png

    python tee/tools/parse_demos.py              # yalnızca desteklenen haritaların demoları
    python tee/tools/parse_demos.py Sunrise      # adı eşleşenler
    python tee/tools/parse_demos.py --all        # elenen haritalar dahil

"Desteklenen" = data/maps/processed/ altında haritası olan (map_report.py, destek=evet).
Özet: data/demos/parsed.csv
"""
import argparse
import csv
import os
import re
import sys

import numpy as np
from PIL import ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tee"))
sys.path.insert(0, os.path.join(ROOT, "tee", "tools"))
from demoio import C, DEFAULT_TUNES, FLAG, parse_demo, race_segment, save_parsed  # noqa: E402
from extract_maps import iter_demos  # noqa: E402
from mapio import load_map, read_demo_header, to_teemap  # noqa: E402
from render_map import render  # noqa: E402

PARSED = os.path.join(ROOT, "data", "demos", "parsed")
PNG = os.path.join(ROOT, "data", "demos", "png")
SUMMARY = os.path.join(ROOT, "data", "demos", "parsed.csv")
PROCESSED = os.path.join(ROOT, "data", "maps", "processed")


def map_file(stem):
    for sub in ("raw", "from_demos"):
        p = os.path.join(ROOT, "data", "maps", sub, stem + ".map")
        if os.path.exists(p):
            return p
    return None


def touches(mask, x, y):
    h, w = mask.shape
    return mask[np.clip(y // 32, 0, h - 1), np.clip(x // 32, 0, w - 1)]


def analyse(d, m, name):
    """Özet satırı: koşu bitmiş mi, süre dosya adıyla uyuşuyor mu, veri temiz mi."""
    r = d.rows
    x, y, tick = r[:, C["x"]], r[:, C["y"]], r[:, C["tick"]]
    seg = race_segment(r)
    run_time, finished = "", False
    first, end = 0, len(r)
    if seg:
        start_tick, first, end = seg
        if end < len(r):
            # sayaç durdu: finish tile'ının yanındaysa bitirmiştir (değilse ölüm / kill)
            fy, fx = np.nonzero(m.tile_mask(34))
            near = r[max(0, end - 3):end + 1]
            dist = min((np.hypot(fx * 32 + 16 - q[C["x"]], fy * 32 + 16 - q[C["y"]]).min() for q in near),
                       default=1e9)
            finished = dist < 80
            run_time = round(float(tick[end] - start_tick) / 50, 2)
    sel = r[first:end]
    times = re.findall(r"_(\d+\.\d+)(?=_)", name)
    flags = sel[:, C["flags"]]
    solid = (m.game[..., 0] == 1) | (m.game[..., 0] == 3)
    tunes_changed = any(list(t[:16]) != DEFAULT_TUNES for t in d.tunes if len(t) >= 16)
    return {
        "oyuncu": d.player,
        "satir": len(r),
        "kosu_satir": len(sel),
        "bitirdi": "evet" if finished else "hayir",
        "kosu_ilk_satir": first,
        "kosu_suresi": run_time,
        "dosya_suresi": float(times[-1]) if times else "",
        "ort_tick_araligi": round(float(np.diff(tick).mean()), 2) if len(r) > 1 else "",
        "duvar_icinde": int(touches(solid, x, y).sum()),
        "ddnet_verisi": "evet" if len(sel) and sel[:, C["has_ddnet"]].all() else "hayir",
        "nisan_verisi": "evet" if np.any(sel[:, C["target_x"]]) or np.any(sel[:, C["target_y"]]) else "hayir",
        "freeze_satir": int(((sel[:, C["freeze_end"]] != 0) | (flags & FLAG["IN_FREEZE"] != 0)).sum()),
        "yakin_tee_satir": int((sel[:, C["other_dist"]] < 400).sum()),
        # 0 çekiç, 1 tabanca (harekete etkisi yok); 2 shotgun, 3 grenade, 4 laser
        "silah_ates": int(((np.diff(sel[:, C["attack_tick"]]) != 0) & (sel[1:, C["weapon"]] >= 2)).sum()),
        "tune_mesaji": len(d.tunes),
        "tune_farkli": "evet" if tunes_changed else "hayir",
        "hata": d.errors,
    }


def draw(m, d, out):
    im = render(m, None, scale=8)
    scale = im.width / (m.width * 32)
    draw_ = ImageDraw.Draw(im)
    pts = d.rows[:, [C["x"], C["y"]]]
    for a, b in zip(pts[:-1], pts[1:]):
        if np.hypot(*(b - a)) <= 400:
            draw_.line([tuple(a * scale), tuple(b * scale)], fill=(255, 60, 0), width=2)
    im.save(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("filter", nargs="*", help="demo adı parçaları")
    ap.add_argument("--all", action="store_true", help="elenen haritaların demolarını da oku")
    ap.add_argument("--no-png", action="store_true")
    args = ap.parse_args()
    os.makedirs(PARSED, exist_ok=True)
    os.makedirs(PNG, exist_ok=True)

    demos = [p for p in iter_demos()
             if not args.filter or any(q.lower() in os.path.basename(p).lower() for q in args.filter)]
    rows, skipped, failed = [], 0, []
    for i, path in enumerate(demos, 1):
        name = os.path.splitext(os.path.basename(path))[0]
        try:
            with open(path, "rb") as f:
                h = read_demo_header(f)
            stem = f"{h.map_name}_{h.map_crc:08x}"
            if not args.all and not os.path.exists(os.path.join(PROCESSED, stem + ".npz")):
                skipped += 1
                continue
            src = map_file(stem)
            if src is None:
                raise ValueError(f"harita yok: {stem}.map (extract_maps.py çalıştır)")
            m = load_map(src)
            if not m.spawns:
                m.spawns = [(16.0, 16.0)]
            d = parse_demo(path, to_teemap(m))
            if not len(d.rows):
                raise ValueError("oyuncu verisi yok")
            save_parsed(d, os.path.join(PARSED, name + ".npz"))
            rows.append({"demo": os.path.relpath(path, ROOT), "harita": stem, **analyse(d, m, name)})
            if not args.no_png:
                draw(m, d, os.path.join(PNG, name + ".png"))
        except (ValueError, KeyError, IndexError, OSError) as e:
            failed.append((path, repr(e)))
        if i % 25 == 0 or i == len(demos):
            print(f"{i}/{len(demos)}", flush=True)

    if rows and not args.filter:
        with open(SUMMARY, "w", encoding="utf-8-sig", newline="") as f:
            wr = csv.DictWriter(f, list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        print("özet:", os.path.relpath(SUMMARY, ROOT))
    elif rows:
        for r in rows:
            print(r)
    print(f"okundu: {len(rows)}, elenen haritalar yüzünden atlanan: {skipped}, hata: {len(failed)}")
    for p, e in failed:
        print("  HATA", os.path.basename(p), e)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
