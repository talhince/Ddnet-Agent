"""Deney: simülatörle planlama. Ajan her kararda (freeze/ölüm yakınındayken) kendi fizik kopyasında birkaç aday
ilk hareketi H karar boyunca oynar, sonunu değer başlığıyla puanlar ve en iyisini uygular.

    python tee/tools/plan_eval.py runs/ppo/colab/snap_00125M.pt --split val --attempts 6           # planlamasız
    python tee/tools/plan_eval.py runs/ppo/colab/snap_00125M.pt --split val --attempts 6 --plan 12 20

Aynı başlangıçlar ve aynı tohumla planlamalı/planlamasız karşılaştırılır. Test haritaları bu araçta yok.
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import torch  # noqa: E402

import env as E  # noqa: E402
from evaluate import FixedStarts  # noqa: E402
from model import load_policy, tensors  # noqa: E402
from teesim import CAT, S, TeeBatch  # noqa: E402

VALUE_SCALE = 5.0
DEAD, FROZEN_END = 3.0, 1.0      # aday cezaları (getiri birimi)
CAUTION = 1.0                    # ceza çarpanı (--caution)
NEAR = 8                         # (--near) bu yarıçapta freeze/ölüm varsa planla [tile]


def sample(logits, temperature):
    """Gumbel hilesi: softmax(l/T)'den örnekleme, tek hamlede (multinomial'dan hızlı)."""
    return torch.stack([(l / temperature - torch.log(-torch.log(torch.rand_like(l).clamp_min(1e-20)))).argmax(1)
                        for l in logits], dim=1).numpy()


def vec_of(bank, ids, st):
    return E.features(st, bank.ahead[bank.cell(ids, st[:, [S.POS_X, S.POS_Y]])])


def danger(grid):
    h, w = grid.shape[1] // 2, grid.shape[2] // 2
    crop = grid[:, h - NEAR:h + NEAR + 1, w - NEAR:w + NEAR + 1]
    return ((crop == CAT.FREEZE) | (crop == CAT.DEATH)).any(axis=(1, 2))


def plan(net, bank, e, obs, logits, idx, clones, K, H, stats):
    """idx: planlanacak tee'ler. Dönen: aksiyonlar [len(idx), 4]."""
    cand = np.zeros((len(idx), K, 4), np.int64)
    for t, i in enumerate(idx):
        lg = [l[i:i + 1].expand(K, -1) for l in logits]
        cand[t] = sample(lg, 1.0)
        cand[t, 0] = [int(l[i].argmax()) for l in logits]
        cand[t, K // 2:] = sample([l[i:i + 1].expand(K - K // 2, -1) for l in logits], 2.0)
    ids = np.repeat(e.map_id[idx], K)
    path = np.repeat(e.idx[idx], K)
    best0 = np.repeat(e.best[idx], K)
    best = best0.copy()
    dead = np.zeros(len(idx) * K, bool)
    done = np.zeros(len(idx) * K, bool)
    for t, i in enumerate(idx):
        clones[i].fill_from(e.batch, i)
        clones[i].step(E.decode_action(cand[t]), repeat=E.REPEAT)
    for h in range(H):
        st = np.concatenate([clones[i].state() for i in idx])
        dead |= st[:, S.ALIVE] == 0
        done |= st[:, S.FINISHED] > 0
        # ilerleme ödülü: ortamla aynı kural (canlı ve donuk değilken, yoldaki en iyi kalan mesafe)
        path, rem, _ = bank.remaining(ids, path, st[:, [S.POS_X, S.POS_Y]])
        count = (st[:, S.ALIVE] > 0) & ~((st[:, S.FREEZE_TIME] > 0) | (st[:, S.DEEP_FROZEN] > 0)) & np.isfinite(rem)
        best = np.where(count, np.minimum(best, rem), best)
        grid = np.concatenate([clones[i].obs(*E.GRID) for i in idx])
        vec = vec_of(bank, ids, st)
        with torch.inference_mode():
            lg, value = net(torch.from_numpy(grid.astype(np.int64)), torch.from_numpy(vec))
        if h == H - 1:
            break
        act = sample(lg, 0.6)
        for t, i in enumerate(idx):
            clones[i].step(E.decode_action(act[t * K:(t + 1) * K]), repeat=E.REPEAT)
    frozen = (st[:, S.FREEZE_TIME] > 0) | (st[:, S.DEEP_FROZEN] > 0)
    with np.errstate(invalid="ignore"):
        gain = np.where(np.isfinite(best0), best0 - best, 0.0)
    score = (E.PROGRESS * gain + value.numpy() * VALUE_SCALE - CAUTION * (DEAD * dead + FROZEN_END * frozen)
             + E.FINISH * done - E.TIME * H)
    best = score.reshape(len(idx), K).argmax(axis=1)
    out = cand[np.arange(len(idx)), best]
    stats["plans"] += len(idx)
    return out


def run(bank, net, pairs, temperature=0.6, seed=0, plan_args=None, max_sec=150):
    n = len(pairs)
    hist = net.config.get("hist", 0)
    assert not (hist and plan_args), "planlayıcı hafızalı ağı desteklemiyor"
    e = E.TeeEnv(bank, n, curriculum=False, seed=seed + 1, max_sec=max_sec, hist=hist)
    e.curriculum = FixedStarts(pairs)
    torch.manual_seed(seed)
    obs = e.reset()
    done, left = [None] * n, n
    stats = {"plans": 0, "decisions": 0}
    clones = {}
    if plan_args:
        K, H = plan_args
        clones = {i: TeeBatch(bank.teemaps[0], K, 0) for i in range(n)}
    while left:
        live = np.array([d is None for d in done])
        with torch.inference_mode():
            logits, _ = net(*tensors(obs))
        action = sample(logits, temperature)
        stats["decisions"] += int(live.sum())
        if plan_args:
            idx = np.nonzero(live & danger(obs["grid"]))[0]
            if len(idx):
                action[idx] = plan(net, bank, e, obs, logits, idx, clones, K, H, stats)
        obs, _, _, info = e.step(action)
        for ep in info["episodes"]:
            if done[ep["env"]] is None:
                done[ep["env"]] = ep
                left -= 1
    return done, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("--split", default="val", choices=("val", "train"))
    ap.add_argument("--limit", type=int, default=None, help="en kolay N harita")
    ap.add_argument("--attempts", type=int, default=6)
    ap.add_argument("--plan", type=int, nargs=2, metavar=("K", "H"), default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--near", type=int, default=8, help="planlama yarıçapı [tile]")
    ap.add_argument("--caution", type=float, default=1.0, help="ölüm/donma cezası çarpanı")
    args = ap.parse_args()
    global CAUTION, NEAR
    CAUTION, NEAR = args.caution, args.near
    torch.set_num_threads(4)
    bank = E.MapBank.load(args.split, limit=args.limit)
    net = load_policy(args.policy)
    pairs = [(m, int(bank.n_starts[m])) for m in range(len(bank)) for _ in range(args.attempts)]
    t0 = time.time()
    done, stats = run(bank, net, pairs, seed=args.seed, plan_args=args.plan)
    fin = np.array([d["finished"] for d in done])
    frac = np.array([1.0 if d["finished"] else d["tiles"] / float(bank.tracker.rem[bank.path_lo[m]])
                     for (m, _), d in zip(pairs, done)])
    reasons = {r: sum(d["reason"] == r for d in done) for r in E.REASONS}
    print(f"{'planlı K=%d H=%d c=%g' % (*args.plan, args.caution) if args.plan else 'planlamasız':22s} bitiş {fin.sum()}/{len(done)} | "
          f"ortalama yol %{100 * frac.mean():.1f} | " + " ".join(f"{k}={v}" for k, v in reasons.items() if v)
          + f" | planlanan karar %{100 * stats['plans'] / max(stats['decisions'], 1):.0f} | {time.time() - t0:.0f} sn")
    for m, name in enumerate(bank.names):
        sl = slice(m * args.attempts, (m + 1) * args.attempts)
        print(f"   {name.rsplit('_', 1)[0]:22s} bitiş {fin[sl].sum()}/{args.attempts} yol %{100 * frac[sl].mean():.0f}")


if __name__ == "__main__":
    main()
