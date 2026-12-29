"""Ortamın bölüm sonu kuralları insan koşularında yanlış alarm veriyor mu? (Faz 7)

Eğitim demolarının durumları REPEAT tick'te bir ortamın takip/ödül mantığından geçirilir. İnsan koşuyu
bitirdiği için "stuck", "tele" ve "stall" hiç tetiklenmemeli; toplanan ilerleme yol boyuna yakın olmalı.

Kullanım: python tee/tools/check_env_rules.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import env as E  # noqa: E402
from dataset import list_demos, load_demo  # noqa: E402
from teesim import CAT, S  # noqa: E402


def check(bank, k, s):
    st = s.state[::E.REPEAT]
    pos = st[:, [S.POS_X, S.POS_Y]]
    ids = np.array([k])
    idx = np.array([bank.path_lo[k]])
    best = stall_ref = None
    stall = still = frozen_t = 0
    res = {"tele": 0, "stuck": 0, "max_stall": 0.0, "gain": 0.0, "off_tele": []}
    cats = bank.cats[bank.cell(np.full(len(st), k), pos)]
    for i in range(len(st)):
        tele = i > 0 and np.abs(pos[i] - pos[i - 1]).max() > 64 * E.REPEAT
        tele |= bool(st[i, S.TELEPORTED])
        new_idx, rem, off = bank.remaining(ids, idx, pos[i:i + 1])
        frozen = st[i, S.FREEZE_TIME] > 0 or st[i, S.DEEP_FROZEN] > 0
        bad = tele and off[0] > E.TELE_OFF
        if bad:
            res["tele"] += 1
            res["off_tele"].append(float(off[0]))
        idx = new_idx  # yanlış alarmda da takibe devam et
        r = rem[0]
        if best is None:
            best = stall_ref = r
            continue
        if not frozen:
            res["gain"] += max(best - r, 0)
            best = min(best, r)
        if best < stall_ref - 1:
            stall_ref, stall = best, 0
        else:
            stall += E.REPEAT
        res["max_stall"] = max(res["max_stall"], stall / E.TICK_HZ)
        frozen_t = frozen_t + E.REPEAT if frozen else 0
        quiet = (frozen and np.abs(pos[i] - pos[i - 1]).max() < 1 and abs(st[i, S.VEL_Y]) < 1
                 and cats[i] == CAT.FREEZE)
        still = still + E.REPEAT if quiet else 0
        if still == E.STUCK_STILL_TICKS + 1 or frozen_t == E.STUCK_FROZEN_TICKS:
            res["stuck"] += 1
    res["total"] = float(bank.tracker.rem[bank.path_lo[k]])
    res["left"] = float(best)
    return res


def main():
    bank = E.MapBank.load("train")
    index = {n: i for i, n in enumerate(bank.names)}
    rows = []
    for path in list_demos("train"):
        s = load_demo(path)
        rows.append((s.name, s.map_key, len(s) / E.TICK_HZ, check(bank, index[s.map_key], s)))
    print(f"{len(rows)} koşu")
    for key, label in (("tele", "ceza ışınlanması sayılan"), ("stuck", "stuck sayılan")):
        hit = [(n, m, r[key]) for n, m, _, r in rows if r[key]]
        print(f"{label}: {len(hit)} koşu, {sum(h[2] for h in hit)} olay; ör. {[h[0] for h in hit[:6]]}")
    stall = np.array([r["max_stall"] for *_, r in rows])
    print(f"ilerlemesiz en uzun süre [sn]: medyan {np.median(stall):.1f}, %90 {np.percentile(stall, 90):.1f}, "
          f"%99 {np.percentile(stall, 99):.1f}, en çok {stall.max():.1f}; {E.STALL_SEC:.0f} sn'yi aşan koşu: "
          f"{(stall >= E.STALL_SEC).sum()}")
    gain = np.array([r["gain"] / max(r["total"], 1) for *_, r in rows])
    left = np.array([r["left"] for *_, r in rows])
    print(f"toplanan ilerleme / yol boyu: medyan {np.median(gain):.3f}, en az {gain.min():.3f}; "
          f"sonda kalan [tile] en çok {left.max():.1f}")
    pace = np.array([r["total"] / sec for _, _, sec, r in rows])
    print(f"insan hızı [tile/sn]: medyan {np.median(pace):.1f}, en yavaş {pace.min():.1f}")


if __name__ == "__main__":
    main()
