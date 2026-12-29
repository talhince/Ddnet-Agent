"""İlerleme alanı, yol takipçisi ve başlangıç noktası testleri. Çalıştırma: python tee/tests/test_progress.py

Gerçek harita testleri için önce: python tee/tools/build_progress.py
"""
import csv
import glob
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tee"))
from mapio import MapData, load_processed, to_teemap  # noqa: E402
from progress import PathTracker, Progress, distance_field  # noqa: E402
from teesim import S, TeeBatch  # noqa: E402

results = []


def check(name, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'OK ' if cond else 'FAIL'}] {name} {detail}")


def make_map(rows, tele=None):
    """'#' duvar, 'x' freeze, 'F' finish, '>' sağa gidilemeyen stopper, '.' hava."""
    codes = {"#": (1, 0), "x": (9, 0), "F": (34, 0), ">": (60, 11), ".": (0, 0)}
    game = np.array([[codes[c] for c in r] for r in rows], np.uint8)
    return MapData(game.shape[1], game.shape[0], game, tele=tele)


def test_distance():
    d = distance_field(make_map(["#######",
                                 "#..#.F#",
                                 "#..#..#",
                                 "#.....#",
                                 "#######"]))
    check("duvarın etrafından dolaşır", d[1, 1] > d[3, 1] > d[3, 4] > d[1, 5] == 0, f"{d[1, 1]:.1f}")
    check("duvar ulaşılamaz", not np.isfinite(d[1, 3]))

    d = distance_field(make_map(["#######",
                                 "#.x..F#",
                                 "#.x...#",
                                 "#.....#",
                                 "#######"]))
    check("freeze'in etrafından dolaşır", d[1, 1] > 5, f"{d[1, 1]:.1f}")

    d = distance_field(make_map(["#########",
                                 "#...>..F#",
                                 "#########"]))
    check("stopper tek yön", not np.isfinite(d[1, 1]) and np.isfinite(d[1, 5]))

    tele = np.zeros((3, 11, 2), np.uint8)
    tele[1, 3] = (1, 26)
    tele[1, 8] = (1, 27)
    d = distance_field(make_map(["###########",
                                 "#...##..F.#",
                                 "###########"], tele))
    check("ışınlanma yolu", np.isclose(d[1, 1], 2, atol=0.1), f"{d[1, 1]:.2f}")


def test_tracker():
    # sağa 60, aşağı 5, sola 30, yukarı çıkıp ilk koridoru dikine kesen yol
    cells = [(x, 10) for x in range(60)]
    cells += [(59, y) for y in range(11, 16)]
    cells += [(x, 15) for x in range(58, 29, -1)]
    cells += [(30, y) for y in range(14, 4, -1)]
    path = np.array(cells)
    step = np.hypot(*np.diff(path, axis=0).T)
    rem = (step.sum() - np.concatenate([[0], np.cumsum(step)])).astype(np.float32)
    t = PathTracker(path, rem)
    idx, r = t.follow(path * 32 + 16)
    check("takipçi kesişen yolda indeksi korur", np.abs(idx - np.arange(len(path))).max() <= 1)
    check("takipçide kalan hep azalır", np.diff(r).max() <= 1e-6 and r[-1] < 1e-6)
    _, a = t.update(10, 10 * 32 + 16, 10 * 32 + 16)
    _, b = t.update(10, 10 * 32 + 24, 10 * 32 + 16)
    _, c = t.update(10, 10 * 32 + 16, 7 * 32 + 16)
    check("adım içi ilerleme sürekli", np.isclose(a - b, 0.25), f"{(a - b)[0]:.3f}")
    check("yoldan uzaklaşmak cezalı", np.isclose(c - a, 3), f"{(c - a)[0]:.2f}")


def test_real():
    files = sorted(glob.glob(os.path.join(ROOT, "data", "maps", "progress", "*.npz")))
    if not files:
        print("ilerleme dosyası yok; önce build_progress.py çalıştır")
        results.append(False)
        return
    n_maps = len(glob.glob(os.path.join(ROOT, "data", "maps", "processed", "*.npz")))
    check("her haritanın ilerleme dosyası var", len(files) == n_maps, f"{len(files)}/{n_maps}")
    with open(os.path.join(ROOT, "data", "maps", "progress.csv"), encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    last = max(float(r["takip_son_kalan"]) for r in rows)
    jump = max(max(float(r["takip_geri_max"]), float(r["takip_ileri_max"])) for r in rows)
    check("her koşu takipçiyle sona kadar izleniyor", last < 3, f"en fazla kalan {last}")
    check("takipçide büyük sıçrama yok", jump < 40, f"en büyük {jump}")

    bad = {"başlangıçta donuk/ölü": [], "set_motion hızı farklı": [], "kalan tutarsız": [], "az başlangıç": []}
    for f in files[::10]:
        stem = os.path.splitext(os.path.basename(f))[0]
        p = Progress.load(f)
        m = load_processed(os.path.join(ROOT, "data", "maps", "processed", stem + ".npz"))
        n = len(p.starts)
        if n < 20 or np.any(np.diff(p.start_rem) < -5):
            bad["az başlangıç"].append(stem)
        b = TeeBatch(to_teemap(m), n)
        b.reset(pos=p.starts, started=np.ones(n, np.int32))
        b.set_motion(p.start_motion)
        s = b.state()
        if not (s[:, S.ALIVE].all() and not s[:, S.FREEZE_COUNT].any() and np.allclose(s[:, S.POS_X], p.starts[:, 0])):
            bad["başlangıçta donuk/ölü"].append(stem)
        if not np.allclose(s[:, S.VEL_X], p.start_motion[:, 0] / 256):
            bad["set_motion hızı farklı"].append(stem)
        if p.path is not None:
            _, rem = p.tracker().update(p.start_idx, p.starts[:, 0], p.starts[:, 1])
            if np.abs(rem - p.start_rem).max() > 3:
                bad["kalan tutarsız"].append(stem)
    for name, items in bad.items():
        check(name + " yok", not items, f"{len(items)}/{len(files[::10])} {items[:6]}")


def main():
    test_distance()
    test_tracker()
    test_real()
    print("ALL OK" if all(results) else "SOME TESTS FAILED")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
