"""Bir politikayı simülatörde oynatıp ne kadar ilerlediğini ölçer.

    python tee/tools/evaluate.py runs/bc/main/best.pt                 # val haritaları
    python tee/tools/evaluate.py random --split train --maps 30

Her haritada gerçek start'tan ve yola yayılmış başlangıç noktalarından birer bölüm. "ilerleme": bölüm bitene
kadar insan yolunda katedilen tile. Test haritaları burada yok (Faz 10).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import env as E  # noqa: E402


class FixedStarts:
    """TeeEnv müfredatı yerine: i. tee i. (harita, seviye) çiftinden başlar."""

    GOAL = 40.0

    def __init__(self, pairs):
        self.pairs = np.array(pairs, np.int64)

    def sample(self, rng, count):
        p = self.pairs[:count]
        return p[:, 0], p[:, 1], np.zeros(count, bool)

    def finished_episodes(self, count):
        pass


def starts_for(bank, per_map):
    pairs = []
    for m in range(len(bank)):
        n = int(bank.n_starts[m])
        pairs.append((m, n))  # gerçek start
        # finish'in dibindekiler hariç: ilerlenecek yol kalsın
        mid = np.unique(np.linspace(min(8, n - 1), n - 1, per_map).astype(int))
        pairs += [(m, int(k)) for k in mid]
    return pairs


def run(bank, policy, per_map=8, seed=0, hist=0):
    """policy(obs) -> aksiyon. Her başlangıcın ilk bölümünün özeti (başlangıç sırasında)."""
    pairs = starts_for(bank, per_map)
    e = E.TeeEnv(bank, len(pairs), curriculum=False, seed=seed + 1, hist=hist)
    e.curriculum = FixedStarts(pairs)
    obs = e.reset()
    done_eps = [None] * len(pairs)
    left = len(pairs)
    while left:
        obs, _, _, info = e.step(policy(obs))
        for ep in info["episodes"]:
            if done_eps[ep["env"]] is None:
                done_eps[ep["env"]] = ep
                left -= 1
    for (m, level), ep in zip(pairs, done_eps):
        ep["total"] = float(bank.tracker.rem[bank.path_lo[m]])
    return done_eps


def summary(name, eps):
    tiles = np.array([e["tiles"] for e in eps])
    start = [e for e in eps if e["from_start"]]
    frac = np.array([e["tiles"] / max(e["total"], 1) for e in start])
    sec = np.array([e["ticks"] for e in eps]) / E.TICK_HZ
    reasons = {r: sum(e["reason"] == r for e in eps) for r in E.REASONS}
    print(f"{name:22s} ilerleme [tile] medyan {np.median(tiles):6.1f} ort {tiles.mean():6.1f} | "
          f">=40: %{100 * (tiles >= 40).mean():4.1f}  >=100: %{100 * (tiles >= 100).mean():4.1f} | "
          f"start'tan medyan %{100 * np.median(frac):.1f} | bitiş {reasons['finish']} | süre {np.median(sec):.1f} sn | "
          + " ".join(f"{k}={v}" for k, v in reasons.items() if v))


def random_policy(seed=0):
    rng = np.random.default_rng(seed)

    def act(obs):
        n = len(obs["vec"])
        return np.stack([rng.integers(0, k, n) for k in (3, 2, 2, E.N_AIM)], axis=1)

    return act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", help="checkpoint yolu ya da 'random'")
    ap.add_argument("--split", default="val", choices=("val", "train"))
    ap.add_argument("--maps", type=int, default=None, help="en kolay N harita")
    ap.add_argument("--per-map", type=int, default=8)
    ap.add_argument("--temperature", type=float, nargs="+", default=[1.0, 0.5, 0.0])
    args = ap.parse_args()
    bank = E.MapBank.load(args.split, limit=args.maps)
    print(f"{args.split}: {len(bank)} harita, {len(starts_for(bank, args.per_map))} başlangıç")
    if args.policy == "random":
        summary("rastgele", run(bank, random_policy(), args.per_map))
        return
    import torch

    from model import load_policy

    torch.set_num_threads(4)
    net = load_policy(args.policy)
    for t in args.temperature:
        torch.manual_seed(0)
        summary(f"sıcaklık {t:g}", run(bank, lambda o: net.act(o, t), args.per_map))


if __name__ == "__main__":
    main()
