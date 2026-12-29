"""Faz 10: görülmemiş test haritalarında (6 Easy) bitirme oranı, süre ve takıldığı yerler.

    python tee/tools/test_eval.py runs/ppo/colab/snap_00125M.pt
    python tee/tools/test_eval.py <kayıt> --attempts 40 --temperature 0.6 --out runs/test/sonuc.txt

Her haritada gerçek start'tan --attempts deneme. Bu araç test haritalarını okur: modeli ya da ayarı bu
sonuca bakarak seçme. Süre: start çizgisinden bitişe (yarış süresi); insan süresi veri seti dosya adından
(`Harita_<süre>_<oyuncu>.npz`).
"""
import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import torch  # noqa: E402

import env as E  # noqa: E402
from dataset import DATASET  # noqa: E402
from evaluate import FixedStarts  # noqa: E402
from model import load_policy  # noqa: E402
from teesim import S  # noqa: E402


def human_times():
    """Harita adı (crc'siz) -> insan süreleri [sn], dosya adlarından."""
    out = {}
    for path in glob.glob(os.path.join(DATASET, "test", "*.npz")):
        name, sec, _ = os.path.basename(path)[:-4].split("_", 2)
        out.setdefault(name, []).append(float(sec))
    return out


def play(bank, net, attempts, temperature, seed=0, max_sec=300):
    """Her harita için attempts bölüm. Dönen: bölüm özetleri listesi (harita sırasıyla) ve yarış süreleri."""
    pairs = [(m, 0) for m in range(len(bank)) for _ in range(attempts)]  # demosuz banka: seviye 0 = gerçek start
    e = E.TeeEnv(bank, len(pairs), curriculum=False, seed=seed + 1, max_sec=max_sec,
                  hist=net.config.get("hist", 0))
    e.curriculum = FixedStarts(pairs)
    last = np.zeros((len(pairs), S.DIM), np.float32)
    reset = e._reset

    def keep_final(mask):
        if e.state is not None:
            last[mask] = e.state[mask]
        reset(mask)

    e._reset = keep_final
    torch.manual_seed(seed)
    obs = e.reset()
    done, race, left = [None] * len(pairs), [None] * len(pairs), len(pairs)
    while left:
        obs, _, _, info = e.step(net.act(obs, temperature))
        for ep in info["episodes"]:
            i = ep["env"]
            if done[i] is None:
                done[i] = ep
                race[i] = (last[i, S.FINISH_TICK] - last[i, S.START_TICK]) / E.TICK_HZ if ep["finished"] else None
                left -= 1
    return done, race


def clusters(points, radius=6.0, top=3):
    """En kalabalık takılma noktaları: [(sayı, x, y)] (tile)."""
    pts = np.asarray(points, float).reshape(-1, 2) / 32
    free, out = np.ones(len(pts), bool), []
    for _ in range(top):
        if not free.any():
            break
        d = np.hypot(*(pts[:, None] - pts[None]).transpose(2, 0, 1))
        near = (d <= radius) & free[None]
        i = int(np.argmax(np.where(free, near.sum(1), -1)))
        sel = near[i]
        out.append((int(sel.sum()), *np.median(pts[sel], axis=0).round(0)))
        free &= ~sel
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("--attempts", type=int, default=40)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="özeti bu dosyaya da yaz")
    args = ap.parse_args()
    torch.set_num_threads(4)
    bank = E.MapBank.load("test", demo=False)
    net = load_policy(args.policy)
    done, race = play(bank, net, args.attempts, args.temperature, args.seed)
    human = human_times()
    lines = [f"model {args.policy} | sıcaklık {args.temperature} | harita başına {args.attempts} deneme, gerçek start"]
    total = 0
    for m, key in enumerate(bank.names):
        sl = slice(m * args.attempts, (m + 1) * args.attempts)
        eps, times = done[sl], [t for t in race[sl] if t is not None]
        name = key.rsplit("_", 1)[0]
        total += len(times)
        reasons = {r: sum(e["reason"] == r for e in eps) for r in E.REASONS}
        reasons = " ".join(f"{k}={v}" for k, v in reasons.items() if v and k != "finish")
        fast = f"en iyi {min(times):.1f} sn, ortanca {np.median(times):.1f} sn" if times else "-"
        stuck = [e["end"] for e in eps if not e["finished"]]
        where = ", ".join(f"{c} deneme @({x:.0f},{y:.0f})" for c, x, y in clusters(stuck)) if stuck else "-"
        h = human.get(name, [])
        lines.append(f"{name:18s} bitiş {len(times):2d}/{args.attempts} | {fast} | insan {min(h):.1f} sn | "
                     f"bitmeyenler: {reasons or '-'} | takıldığı yerler: {where}")
    lines.append(f"TOPLAM bitiş {total}/{len(done)} (%{100 * total / len(done):.0f}); en az bir kez bitirilen harita "
                 f"{sum(any(race[m * args.attempts + i] is not None for i in range(args.attempts)) for m in range(len(bank)))}"
                 f"/{len(bank)}")
    text = "\n".join(lines)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
