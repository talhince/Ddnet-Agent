"""Faz 6: demolardan veri seti.

    python tee/tools/build_dataset.py              # bütün demolar
    python tee/tools/build_dataset.py Sunrise      # adı eşleşenler (index.csv yazılmaz)

Önce: parse_demos.py ve build_progress.py
Çıktı: data/dataset/{train,val,test}/<demo>.npz, data/dataset/index.csv
Biçim ve okuma: tee/dataset.py

Her demonun yarış bölümü için tick başına girdiler aranır (tee/verify.py), ardından kaydedilen dosyadaki
girdiler simülatörde baştan oynatılıp demo satırlarıyla birebir karşılaştırılır.
"""
import argparse
import csv
import dataclasses
import glob
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tee"))
from dataset import (DATASET, FROZEN, LAUNCH, OTHER_TEE, SPLITS, DemoSamples, check_replay, load_teemap,  # noqa: E402
                     split_of)
from demoio import C, load_parsed, race_segment  # noqa: E402
from progress import Progress  # noqa: E402
from teesim import HOOK_IDLE, S  # noqa: E402
from verify import MATCH, verify_demo  # noqa: E402

PARSED = os.path.join(ROOT, "data", "demos", "parsed")
PROGRESS = os.path.join(ROOT, "data", "maps", "progress")
OTHER_TEE_RANGE = 440


def extract(name, d, teemap, progress):
    """DemoSamples; d: okunmuş demo (DemoData)."""
    _, first, end = race_segment(d.rows)
    end = min(end + 1, len(d.rows))  # sayacın durduğu satıra geçiş de yarışın parçası
    race = dataclasses.replace(d, rows=d.rows[first:end])
    v = verify_demo(race, teemap, True, states=True)

    rows = race.rows
    near = (rows[:, C["other_dist"]] < OTHER_TEE_RANGE) | (rows[:, C["hooked_player"]] != -1)
    near[1:] |= near[:-1].copy()
    tick = rows[:, C["tick"]]

    matched = np.nonzero(v.status == MATCH)[0]
    gaps = tick[matched] - tick[matched - 1]
    row_of = np.repeat(matched, gaps)                                  # örnek -> satır
    sub = np.arange(len(row_of)) - np.repeat(np.cumsum(gaps) - gaps, gaps)  # satır içindeki tick

    state = v.states[row_of, sub]
    action = v.inputs[row_of, sub]
    meta = v.meta[row_of, sub]
    sample_tick = (tick[row_of - 1] + sub).astype(np.int32)

    # bölümler: kök satır + ardından eşleşenler; eşleşeni olmayan kökler atlanır
    roots = np.nonzero(v.root >= 0)[0]
    roots = roots[np.isin(roots + 1, matched)]
    seg_start = np.append(np.searchsorted(row_of, roots + 1), len(row_of)).astype(np.int64)

    frozen = (state[:, S.FREEZE_TIME] > 0) | (state[:, S.DEEP_FROZEN] > 0)
    launch = (action[:, 4] != 0) & (state[:, S.HOOK_STATE] == HOOK_IDLE) & ~frozen
    flags = (frozen * FROZEN | launch * LAUNCH | near[row_of] * OTHER_TEE).astype(np.uint8)

    _, rem = progress.tracker().follow(state[:, [S.POS_X, S.POS_Y]])

    s = DemoSamples(name, f"{d.map_name}_{d.map_crc:08x}", state, action, sample_tick, rem.astype(np.float32), flags,
                    meta, seg_start, (roots + first).astype(np.int32), v.root[roots], progress.total)
    return s, int(tick[-1] - tick[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("filter", nargs="*", help="demo adı parçaları")
    args = ap.parse_args()
    files = [p for p in sorted(glob.glob(os.path.join(PARSED, "*.npz")))
             if not args.filter or any(q.lower() in os.path.basename(p).lower() for q in args.filter)]
    if not files:
        print("demo yok; önce parse_demos.py çalıştır")
        return 1
    for split in SPLITS:
        os.makedirs(os.path.join(DATASET, split), exist_ok=True)
        if not args.filter:  # eski üretimden kalan (bölmesi değişmiş olabilecek) dosyalar
            for old in glob.glob(os.path.join(DATASET, split, "*.npz")):
                os.remove(old)

    index, t0 = [], time.time()
    for i, path in enumerate(files, 1):
        name = os.path.splitext(os.path.basename(path))[0]
        d = load_parsed(path)
        key = f"{d.map_name}_{d.map_crc:08x}"
        teemap = load_teemap(key)
        s, span = extract(name, d, teemap, Progress.load(os.path.join(PROGRESS, f"{key}.npz")))
        split = split_of(d.map_name)
        out = os.path.join(DATASET, split, f"{name}.npz")
        s.save(out)
        compared, bad = check_replay(DemoSamples.load(out), d.rows, teemap)
        index.append({
            "demo": name, "harita": key, "bolme": split, "tick": len(s), "yaris_tick": span,
            "kapsama_yuzde": f"{100 * len(s) / max(span, 1):.3f}", "bolum": len(s.seg_row),
            "donuk_tick": int((s.flags & FROZEN != 0).sum()), "hook_atis": int((s.flags & LAUNCH != 0).sum()),
            "yakin_tee_tick": int((s.flags & OTHER_TEE != 0).sum()), "oynatilan_satir": compared,
            "oynatma_hatasi": bad,
        })
        if args.filter:
            print(index[-1])
        elif i % 25 == 0 or i == len(files):
            print(f"{i}/{len(files)}", flush=True)

    print(f"\n{len(files)} demo, {time.time() - t0:.0f} sn")
    for split in SPLITS:
        sel = [r for r in index if r["bolme"] == split]
        ticks = sum(r["tick"] for r in sel)
        size = sum(os.path.getsize(os.path.join(DATASET, split, f"{r['demo']}.npz")) for r in sel)
        print(f"  {split:5s} {len(sel):3d} demo  {len({r['harita'] for r in sel}):3d} harita  {ticks:9d} tick"
              f"  ({ticks / 50 / 3600:.2f} saat)  {size / 1e6:.0f} MB")
    ticks = sum(r["tick"] for r in index)
    span = sum(r["yaris_tick"] for r in index)
    compared = sum(r["oynatilan_satir"] for r in index)
    bad = sum(r["oynatma_hatasi"] for r in index)
    print(f"  kapsama: yarış tick'lerinin %{100 * ticks / max(span, 1):.3f}'i")
    print(f"  yeniden oynatma: {compared} satırda {bad} uyuşmazlık")
    if not args.filter:
        with open(os.path.join(DATASET, "index.csv"), "w", encoding="utf-8-sig", newline="") as f:
            wr = csv.DictWriter(f, list(index[0]))
            wr.writeheader()
            wr.writerows(index)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
