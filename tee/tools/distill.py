"""Deney: planlayıcıyı öğretmen yapıp politikaya damıtmak (DAgger).

Ajan eğitim haritalarında kendi (öğrenci) aksiyonlarıyla oynar. Freeze/ölüm yakınındaki her kararda planlayıcı
(`plan_eval.plan`: kendi fizik kopyasında K aday, H karar ileri, değer başlığıyla puan) en iyi ilk hareketi bulur;
bu hareket etiket olarak saklanır. Sonra politika bu etiketlere taklit kaybıyla, planlanmayan durumlarda ise eski
politikaya KL ile bağlı ince ayar görür. Sonuç: planlamasız oynayan, planlayıcının kararlarını bilen politika.

    python tee/tools/distill.py runs/ppo/colab/snap_00125M.pt --steps 400 --out runs/distill/d1
    python tee/tools/plan_eval.py runs/distill/d1/policy.pt --split val --attempts 6      # planlamasız ölçüm

Yalnız eğitim haritaları kullanılır (val/test'e bakılmaz).
"""
import argparse
import copy
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import bc  # noqa: E402
import env as E  # noqa: E402
import plan_eval as PE  # noqa: E402
from model import load_policy, save_policy, tensors  # noqa: E402
from teesim import TeeBatch  # noqa: E402


class RandomStarts:
    """TeeEnv müfredatı yerine: her bölüm rastgele harita; yarısı gerçek start, yarısı insan yolundan bir nokta."""

    GOAL = 40.0

    def __init__(self, bank, real=0.5):
        self.bank, self.real = bank, real

    def sample(self, rng, count):
        m = rng.integers(0, len(self.bank), count)
        n = self.bank.n_starts[m]
        level = np.where(rng.random(count) < self.real, n, rng.integers(0, n + 1))
        return m, level, np.zeros(count, bool)

    def finished_episodes(self, count):
        pass


def collect(net, bank, envs, steps, K, H, anchor, seed):
    e = E.TeeEnv(bank, envs, curriculum=False, seed=seed, max_sec=90)
    e.curriculum = RandomStarts(bank)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    obs = e.reset()
    clones = {i: TeeBatch(bank.teemaps[0], K, 0) for i in range(envs)}
    stats = {"plans": 0, "decisions": 0}
    plan_g, plan_v, plan_l, anc_g, anc_v = [], [], [], [], []
    t0 = time.time()
    for step in range(steps):
        with torch.inference_mode():
            logits, _ = net(*tensors(obs))
        action = PE.sample(logits, 1.0)  # öğrenci kendi aksiyonuyla ilerler (DAgger)
        idx = np.nonzero(PE.danger(obs["grid"]))[0]
        if len(idx):
            label = PE.plan(net, bank, e, obs, logits, idx, clones, K, H, stats)
            plan_g.append(obs["grid"][idx].copy())
            plan_v.append(obs["vec"][idx].copy())
            plan_l.append(label.astype(np.int8))
        rest = np.setdiff1d(np.arange(envs), idx)
        keep = rest[rng.random(len(rest)) < anchor]
        if len(keep):
            anc_g.append(obs["grid"][keep].copy())
            anc_v.append(obs["vec"][keep].copy())
        stats["decisions"] += envs
        obs, _, _, _ = e.step(action)
        if step % 20 == 0:
            n = sum(len(x) for x in plan_l)
            print(f"  toplama {step}/{steps} | etiket {n} | {time.time() - t0:.0f} sn", flush=True)
    cat = lambda xs: np.concatenate(xs) if xs else None  # noqa: E731
    return cat(plan_g), cat(plan_v), cat(plan_l), cat(anc_g), cat(anc_v)


def kl_heads(student, teacher):
    return sum(F.kl_div(F.log_softmax(s, 1), F.log_softmax(t, 1), log_target=True, reduction="batchmean")
               for s, t in zip(student, teacher))


def train(net, data, epochs, lr, anchor_w, batch=512):
    pg, pv, pl, ag, av = data
    teacher = copy.deepcopy(net).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam([p for n, p in net.named_parameters() if not n.startswith("value")], lr=lr)
    rng = np.random.default_rng(0)
    pg, pv, pl = (torch.from_numpy(x) for x in (pg.astype(np.int64), pv, pl.astype(np.int64)))
    ag, av = torch.from_numpy(ag.astype(np.int64)), torch.from_numpy(av)
    ok = torch.ones(batch, dtype=torch.bool)
    net.train()
    for ep in range(epochs):
        order = rng.permutation(len(pl))
        tot = [0.0, 0.0, 0]
        for a in range(0, len(order) - batch + 1, batch):
            i = torch.from_numpy(order[a:a + batch])
            loss_bc = sum(bc.losses(net(pg[i], pv[i])[0], pl[i], ok))
            j = torch.from_numpy(rng.integers(0, len(ag), batch))
            with torch.no_grad():
                ref = teacher(ag[j], av[j])[0]
            loss_kl = kl_heads(net(ag[j], av[j])[0], ref)
            loss = loss_bc + anchor_w * loss_kl
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot[0] += float(loss_bc.detach())
            tot[1] += float(loss_kl.detach())
            tot[2] += 1
        print(f"  dönem {ep + 1}/{epochs} | taklit kaybı {tot[0] / max(tot[2], 1):.3f} | KL {tot[1] / max(tot[2], 1):.4f}", flush=True)
    net.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--maps", type=int, default=None, help="en kolay N eğitim haritası")
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--steps", type=int, default=400, help="toplama adımı (her adım envs karar)")
    ap.add_argument("--plan", type=int, nargs=2, default=(12, 20), metavar=("K", "H"))
    ap.add_argument("--anchor", type=float, default=0.1, help="planlanmayan durumlardan saklanan oran")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--anchor-w", type=float, default=1.0)
    ap.add_argument("--caution", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--data", default=None, help="toplamayı atla: bu .npz'den yükle")
    args = ap.parse_args()
    PE.CAUTION = args.caution
    torch.set_num_threads(4)
    os.makedirs(args.out, exist_ok=True)
    net = load_policy(args.policy).eval()
    data_path = args.data or os.path.join(args.out, "data.npz")
    if args.data:
        z = np.load(args.data)
        data = tuple(z[k] for k in ("pg", "pv", "pl", "ag", "av"))
    else:
        bank = E.MapBank.load("train", limit=args.maps)
        t0 = time.time()
        data = collect(net, bank, args.envs, args.steps, *args.plan, args.anchor, args.seed)
        print(f"toplandı: {len(data[2])} etiket, {len(data[3])} çıpa, {time.time() - t0:.0f} sn")
        np.savez_compressed(data_path, **dict(zip(("pg", "pv", "pl", "ag", "av"), data)))
    train(net, data, args.epochs, args.lr, args.anchor_w)
    save_policy(net, os.path.join(args.out, "policy.pt"))
    print("kaydedildi:", os.path.join(args.out, "policy.pt"))


if __name__ == "__main__":
    main()
