"""Demo okuyucu testleri. Çalıştırma: python tee/tests/test_demos.py

Önce: python tee/tools/parse_demos.py
"""
import csv
import glob
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tee"))
from demoio import C, load_parsed  # noqa: E402
from mapio import load_processed  # noqa: E402


def main():
    summary = os.path.join(ROOT, "data", "demos", "parsed.csv")
    if not os.path.exists(summary):
        print("özet yok; önce parse_demos.py çalıştır")
        return 1
    with open(summary, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    ok = True

    def check(name, bad):
        nonlocal ok
        ok &= not bad
        print(f"[{'FAIL' if bad else 'OK '}] {name}: {len(bad)}/{len(rows)} sorunlu {bad[:6]}")

    names = {r["demo"]: os.path.splitext(os.path.basename(r["demo"]))[0] for r in rows}
    check("açılamayan snapshot", [names[r["demo"]] for r in rows if r["hata"] != "0"])
    check("tee duvarın içinde", [names[r["demo"]] for r in rows if r["duvar_icinde"] != "0"])
    check("koşu bitmemiş", [names[r["demo"]] for r in rows if r["bitirdi"] != "evet"])
    check("süre dosya adından 1 sn'den fazla farklı",
          [names[r["demo"]] for r in rows
           if r["kosu_suresi"] and abs(float(r["kosu_suresi"]) - float(r["dosya_suresi"])) > 1.0])

    # ardışık satırlar arasındaki yer değiştirme hızla uyumlu mu (ışınlanma hariç)
    jumps = []
    for f in sorted(glob.glob(os.path.join(ROOT, "data", "demos", "parsed", "*.npz"))):
        d = load_parsed(f)
        a = d.rows
        m = load_processed(os.path.join(ROOT, "data", "maps", "processed", f"{d.map_name}_{d.map_crc:08x}.npz"))
        dt = np.diff(a[:, C["tick"]])
        move = np.hypot(np.diff(a[:, C["x"]]), np.diff(a[:, C["y"]]))
        speed = np.hypot(a[:, C["vel_x"]], a[:, C["vel_y"]]) / 256
        limit = (np.maximum(speed[1:], speed[:-1]) + 20) * dt
        bad = np.nonzero((move > limit) & (dt <= 4) & (move < 400))[0]
        if len(bad) and m.tele is not None:  # ışınlayıcı çıkışına varan sıçramalar normal
            ys, xs = np.nonzero(np.isin(m.tele[..., 1], (27, 30)))
            if len(xs):
                bad = [i for i in bad
                       if np.hypot(xs * 32 + 16 - a[i + 1, C["x"]], ys * 32 + 16 - a[i + 1, C["y"]]).min() > 64]
        if len(bad) > 0.001 * len(a):
            jumps.append(os.path.basename(f))
    check("konum hızla uyumsuz", jumps)
    print("ALL OK" if ok else "SOME TESTS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
