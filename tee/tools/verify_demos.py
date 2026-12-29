"""Faz 4: simülatörün demolarla birebir aynı sonucu verdiğini ölçer.

    python tee/tools/verify_demos.py                 # okunmuş bütün demolar
    python tee/tools/verify_demos.py Sunrise         # adı eşleşenler
    python tee/tools/verify_demos.py --show 20 X     # eşleşmeyen ilk 20 geçişin ayrıntısı
    python tee/tools/verify_demos.py --default-hook  # sunucu tune'unu yok say (hook_fire_speed=80)

Önce: python tee/tools/parse_demos.py
Özet: data/demos/verify.csv

Ölçüm yarış bölümü (race_segment) üzerindedir. Geçişler üç kümeye ayrılır:
    serbest   freeze yok, yakında başka tee yok (hedef: > %99)
    freeze    freeze içeren
    tee       başka tee etkileyebilecek uzaklıkta ya da hook'lanmış (simüle edilmiyor)
"""
import argparse
import csv
import glob
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tee"))
from demoio import C, load_parsed, race_segment  # noqa: E402
from mapio import load_processed, to_teemap  # noqa: E402
from verify import COMPARED, FIELDS, MATCH, MISMATCH, SKIPPED, frozen_rows, verify_demo  # noqa: E402

PARSED = os.path.join(ROOT, "data", "demos", "parsed")
PROCESSED = os.path.join(ROOT, "data", "maps", "processed")
SUMMARY = os.path.join(ROOT, "data", "demos", "verify.csv")
OTHER_TEE_RANGE = 440  # hook uzunluğu (380) + pay
CLASSES = ("serbest", "freeze", "tee")


def classify(d):
    """Yarış satırlarının maskesi ve her küme için maske."""
    n = len(d.rows)
    race = np.zeros(n, bool)
    seg = race_segment(d.rows)
    if seg:
        race[seg[1] + 1:seg[2]] = True
    near = (d.rows[:, C["other_dist"]] < OTHER_TEE_RANGE) | (d.rows[:, C["hooked_player"]] != -1)
    near[1:] |= near[:-1].copy()
    frozen = frozen_rows(d) & ~near
    return race, {"serbest": race & ~near & ~frozen, "freeze": race & frozen, "tee": race & near}


def run(path, use_tunes=True):
    d = load_parsed(path)
    m = load_processed(os.path.join(PROCESSED, f"{d.map_name}_{d.map_crc:08x}.npz"))
    if not m.spawns:
        m.spawns = [(16.0, 16.0)]
    v = verify_demo(d, to_teemap(m), use_tunes)
    race, classes = classify(d)
    out = {}
    for name, mask in classes.items():
        sel = mask & (v.status != SKIPPED)
        out[name] = (int(sel.sum()), int((v.status[sel] == MATCH).sum()))
    out["atlanan"] = int((race & (v.status == SKIPPED)).sum())
    return d, v, race, out


def show(d, v, race, limit):
    for i in np.nonzero((v.status == MISMATCH) & race)[0][:limit]:
        diff = ", ".join(f"{f}: demo {v.rows[i, k]} / sim {v.pred[i, k]}" for k, f in enumerate(FIELDS)
                         if f in COMPARED and v.rows[i, k] != v.pred[i, k])
        r = d.rows[i]
        print(f"  satır {i} tick {r[C['tick']]} konum ({r[C['x']]}, {r[C['y']]}): {diff}")


def pct(ok, total):
    return f"{100 * ok / total:.3f}" if total else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("filter", nargs="*", help="demo adı parçaları")
    ap.add_argument("--show", type=int, default=0, help="demo başına gösterilecek uyumsuzluk sayısı")
    ap.add_argument("--default-hook", action="store_true")
    args = ap.parse_args()
    files = [p for p in sorted(glob.glob(os.path.join(PARSED, "*.npz")))
             if not args.filter or any(q.lower() in os.path.basename(p).lower() for q in args.filter)]
    if not files:
        print("demo yok; önce parse_demos.py çalıştır")
        return 1
    rows, t0 = [], time.time()
    total = {k: [0, 0] for k in CLASSES}
    for i, path in enumerate(files, 1):
        d, v, race, out = run(path, not args.default_hook)
        name = os.path.splitext(os.path.basename(path))[0]
        row = {"demo": name, "harita": f"{d.map_name}_{d.map_crc:08x}"}
        for k in CLASSES:
            n, ok = out[k]
            total[k][0] += n
            total[k][1] += ok
            row[f"{k}_gecis"], row[f"{k}_uyumsuz"], row[f"{k}_yuzde"] = n, n - ok, pct(ok, n)
        row["atlanan"] = out["atlanan"]
        rows.append(row)
        if args.filter:
            print(name, "  ".join(f"{k} %{pct(out[k][1], out[k][0])} ({out[k][0]})" for k in CLASSES if out[k][0]))
        if args.show:
            show(d, v, race, args.show)
        if not args.filter and (i % 25 == 0 or i == len(files)):
            print(f"{i}/{len(files)}", flush=True)

    print(f"\n{len(files)} demo, {time.time() - t0:.0f} sn")
    for k in CLASSES:
        n, ok = total[k]
        print(f"  {k:8s} %{pct(ok, n)}  ({n - ok} uyumsuz / {n} geçiş)")
    low = [r for r in rows if r["serbest_yuzde"] and float(r["serbest_yuzde"]) < 99]
    print(f"  serbest oranı %99'un altında kalan demo: {len(low)} {[r['demo'] for r in low]}")
    if not args.filter and not args.default_hook:
        with open(SUMMARY, "w", encoding="utf-8-sig", newline="") as f:
            wr = csv.DictWriter(f, list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        print("özet:", os.path.relpath(SUMMARY, ROOT))
    return 1 if low else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
