"""Harita okuyucu testleri. Çalıştırma: python tee/tests/test_maps.py

Önce: python tee/tools/extract_maps.py && python tee/tools/map_report.py
"""
import glob
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tee"))
from mapio import load_map, load_processed, to_teemap  # noqa: E402
from teesim import S, TeeBatch  # noqa: E402


def main():
    files = sorted(glob.glob(os.path.join(ROOT, "data", "maps", "processed", "*.npz")))
    if not files:
        print("işlenmiş harita yok; önce map_report.py çalıştır")
        return 1
    bad = {"npz aynı değil": [], "spawn katı içinde": [], "spawn'da ölüyor/donuyor": []}
    for f in files:
        stem = os.path.splitext(os.path.basename(f))[0]
        m = load_processed(f)
        src = os.path.join(ROOT, "data", "maps", "from_demos", stem + ".map")
        if not os.path.exists(src):
            src = os.path.join(ROOT, "data", "maps", "raw", stem + ".map")
        o = load_map(src)
        same = all(np.array_equal(getattr(m, k), getattr(o, k))
                   for k in ("game", "front", "tele", "speedup", "switch", "tune"))
        if not (same and m.spawns == o.spawns and m.settings == o.settings):
            bad["npz aynı değil"].append(stem)
        tx, ty = int(m.spawn[0] // 32), int(m.spawn[1] // 32)
        if m.game[ty, tx, 0] in (1, 3):
            bad["spawn katı içinde"].append(stem)
        # 2 saniye hiçbir tuşa basmadan: tee sağ ve çözük kalmalı
        b = TeeBatch(to_teemap(m), 1)
        b.step(np.array([[0, 0, -1, 0, 0]], np.int32), repeat=100)
        s = b.state()[0]
        if not s[S.ALIVE] or s[S.FREEZE_COUNT]:
            bad["spawn'da ölüyor/donuyor"].append(stem)
    ok = True
    for name, items in bad.items():
        ok &= not items
        print(f"[{'FAIL' if items else 'OK '}] {name}: {len(items)}/{len(files)} {items[:8]}")
    print("ALL OK" if ok else "SOME TESTS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
