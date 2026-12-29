"""Taklit öğrenme (Faz 8): demolardaki insan girdilerinden ön eğitim.

    python tee/bc.py                      # runs/bc/main/ altına; kesilirse aynı komut kaldığı yerden sürer
    python tee/bc.py --name deneme --epochs 2

Örnek: bir tick'teki durum -> o tick'ten başlayan REPEAT tick'lik bloğun ajan formatına indirgenmiş girdisi.
Donuk tick'ler atlanır. Nişan kaybı yalnız hook'un atıldığı bloklarda (nişan yalnız orada fiziği etkiler).
Her örnek yarı olasılıkla yatay aynalanır. Izgara bellekte tutulmaz, paket hazırlanırken kesilir.
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import env as E
from dataset import FROZEN, LAUNCH, PROCESSED, ROOT, list_demos, load_demo
from mapio import load_processed
from model import Policy, save_policy
from progress import Progress
from teesim import HOOK_IDLE, S

RUNS = os.path.join(ROOT, "runs", "bc")
AIM_SMOOTH = 0.15  # nişan hedefinin iki komşu yöne verilen payı


def block_labels(action, flags, seg_start, repeat=E.REPEAT, n_aim=E.N_AIM):
    """(satırlar, etiket [K, 4], nişan_geçerli [K]).

    Satır t kullanılır: [t, t+repeat) aynı bölümde ve t donuk değil. İndirgeme: yön ilk tick'ten, zıplama blokta
    herhangi biri, blokta hook atışı varsa hook=1 ve o tick'in nişanı, yoksa son tick'in hook'u.
    """
    n = len(action)
    end = np.repeat(seg_start[1:], np.diff(seg_start))  # her satırın bölüm sonu
    rows = np.nonzero((np.arange(n) + repeat <= end) & ((flags & FROZEN) == 0))[0]
    block = rows[:, None] + np.arange(repeat)
    launch = (flags[block] & LAUNCH) != 0
    has = launch.any(axis=1)
    aim_row = rows + np.where(has, launch.argmax(axis=1), 0)
    x = action[rows].copy()
    x[:, 1:3] = action[aim_row, 1:3]
    x[:, 3] = action[block, 3].max(axis=1)
    x[:, 4] = np.where(has, 1, action[block[:, -1], 4])
    return rows, E.encode_action(x, n_aim).astype(np.int8), has


def load_bank(keys):
    """Yalnız gözlem için (demo yolu kullanılmaz)."""
    return E.MapBank(((k, load_processed(os.path.join(PROCESSED, f"{k}.npz")),
                       Progress.load(os.path.join(E.PROGRESS_DIR, f"{k}.npz"))) for k in keys), demo=False)


class Samples:
    """Bir bölmenin bütün örnekleri (ızgara hariç)."""

    def __init__(self, bank, files, keep=None):
        """keep: yalnız bu harita anahtarlarının demoları (None: hepsi)."""
        index = {n: i for i, n in enumerate(bank.names)}
        parts = {k: [] for k in ("map", "cx", "cy", "vec", "label", "aim", "idle")}
        for path in files:
            s = load_demo(path)
            assert E.split_of(s.map_key) != "test", "test demosu eğitime giremez"
            if keep is not None and s.map_key not in keep:
                continue
            m = index[s.map_key]
            rows, label, aim = block_labels(s.action, s.flags, s.seg_start)
            st = s.state[rows]
            pos = st[:, [S.POS_X, S.POS_Y]]
            parts["map"].append(np.full(len(rows), m, np.int16))
            parts["cx"].append(np.floor(pos[:, 0] / 32).astype(np.int16))
            parts["cy"].append(np.floor(pos[:, 1] / 32).astype(np.int16))
            parts["vec"].append(E.features(st, bank.ahead[bank.cell(np.full(len(rows), m), pos)]))
            parts["label"].append(label)
            parts["aim"].append(aim)
            parts["idle"].append(st[:, S.HOOK_STATE] == HOOK_IDLE)
        for k, v in parts.items():
            setattr(self, k, np.concatenate(v))
        self.bank = bank

    def __len__(self):
        return len(self.map)

    def grid(self, i, size=E.GRID):
        """bank.observe / TeeBatch.obs ile aynı ızgara, uint8 [len(i), h, w]."""
        b, m = self.bank, self.map[i].astype(np.int64)
        gh, gw = size
        ys = np.clip(self.cy[i, None].astype(np.int64) - gh // 2 + np.arange(gh), 0, b.h[m, None] - 1)
        xs = np.clip(self.cx[i, None].astype(np.int64) - gw // 2 + np.arange(gw), 0, b.w[m, None] - 1)
        return b.cats[b.offset[m, None, None] + ys[:, :, None] * b.w[m, None, None] + xs[:, None, :]]

    def batch(self, i, rng=None):
        """(grid, vec, label, nişan_geçerli) tensörleri; rng verilirse yarısı aynalanır."""
        grid, vec, label = self.grid(i), self.vec[i], self.label[i].astype(np.int64)
        if rng is not None:
            flip = rng.random(len(i)) < 0.5
            grid[flip], vec[flip], label[flip] = E.mirror(grid[flip], vec[flip], label[flip])
        return (torch.from_numpy(grid.astype(np.int64)), torch.from_numpy(vec), torch.from_numpy(label),
                torch.from_numpy(self.aim[i]))


def losses(logits, label, aim):
    """Başlık başına ortalama kayıp [yön, zıplama, hook, nişan]."""
    out = [F.cross_entropy(logits[k], label[:, k]) for k in range(3)]
    if aim.any():
        logp = F.log_softmax(logits[3][aim], dim=1)
        n = logp.shape[1]
        t = label[aim, 3]
        pick = [logp.gather(1, ((t + d) % n)[:, None])[:, 0] for d in (-1, 0, 1)]
        out.append(-(AIM_SMOOTH * (pick[0] + pick[2]) + (1 - 2 * AIM_SMOOTH) * pick[1]).mean())
    else:
        out.append(logits[3].sum() * 0)
    return out


@torch.inference_mode()
def evaluate(net, data, batch=2048):
    net.eval()
    logits = [[], [], [], []]
    for a in range(0, len(data), batch):
        grid, vec, _, _ = data.batch(np.arange(a, min(a + batch, len(data))))
        for k, l in enumerate(net(grid, vec)[0]):
            logits[k].append(l)
    logits = [torch.cat(l) for l in logits]
    label = torch.from_numpy(data.label.astype(np.int64))
    aim, idle = torch.from_numpy(data.aim), torch.from_numpy(data.idle)
    loss = [float(x) for x in losses(logits, label, aim)]
    jump_p = torch.softmax(logits[1], 1)[:, 1]
    press = torch.softmax(logits[2], 1)[idle, 1]
    want = label[idle, 2] == 1
    diff = (logits[3][aim].argmax(1) - label[aim, 3]) % net.heads[3]
    diff = torch.minimum(diff, net.heads[3] - diff)
    return {
        "loss": sum(loss), "dir": loss[0], "jump": loss[1], "hook": loss[2], "aim": loss[3],
        "dir_acc": float((logits[0].argmax(1) == label[:, 0]).float().mean()),
        "hook_acc": float((logits[2].argmax(1) == label[:, 2]).float().mean()),
        # hook boştayken: insanın bastığı ve basmadığı anlarda modelin ortalama basma olasılığı
        "press_when_pressed": float(press[want].mean()), "press_when_not": float(press[~want].mean()),
        "jump_p_when_jump": float(jump_p[label[:, 1] == 1].mean()), "jump_p_mean": float(jump_p.mean()),
        "aim_within1": float((diff <= 1).float().mean()), "aim_within3": float((diff <= 3).float().mean()),
    }


def baseline(train, data, n_aim=E.N_AIM):
    """Durumdan bağımsız (yalnız sıklıkları bilen) tahmincinin kaybı: model bunun altına inmeli."""
    total = []
    for k, n in enumerate((3, 2, 2, n_aim)):
        sel_t, sel = (train.aim, data.aim) if k == 3 else (slice(None), slice(None))
        p = np.bincount(train.label[sel_t, k], minlength=n) + 1.0
        total.append(float(-np.log(p / p.sum())[data.label[sel, k].astype(np.int64)].mean()))
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    files = {split: list_demos(split) for split in ("train", "val")}
    keys = sorted({load_demo(p).map_key for f in files.values() for p in f})
    bank = load_bank(keys)
    train, val = Samples(bank, files["train"]), Samples(bank, files["val"])
    print(f"örnek: train {len(train):,}, val {len(val):,}; hook atışlı: {train.aim.sum():,}")
    base = baseline(train, val)
    print("val, yalnız sıklıkları bilen tahminci: yön %.3f zıplama %.4f hook %.3f nişan %.3f" % tuple(base))

    out = os.path.join(RUNS, args.name)
    os.makedirs(out, exist_ok=True)
    net = Policy()
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.05)
    steps = len(train) // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps * args.epochs, pct_start=0.05)
    start, best = 0, float("inf")
    last = os.path.join(out, "last.pt")
    if os.path.exists(last):
        d = torch.load(last, map_location="cpu", weights_only=True)
        net.load_state_dict(d["model"])
        opt.load_state_dict(d["opt"])
        sched.load_state_dict(d["sched"])
        start, best = d["epoch"], d["best"]
        print(f"{last} yüklendi, {start}. turdan devam")
    log = os.path.join(out, "log.csv")

    for epoch in range(start, args.epochs):
        net.train()
        rng = np.random.default_rng((args.seed, epoch))
        order = rng.permutation(len(train))
        total, t0 = np.zeros(4), time.time()
        for step in range(steps):
            i = np.sort(order[step * args.batch:(step + 1) * args.batch])
            grid, vec, label, aim = train.batch(i, rng)
            loss = losses(net(grid, vec)[0], label, aim)
            opt.zero_grad()
            sum(loss).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            total += [x.item() for x in loss]
            if step % 500 == 499:
                print(f"  tur {epoch + 1} adım {step + 1}/{steps} kayıp {total.sum() / (step + 1):.3f} "
                      f"({(step + 1) * args.batch / (time.time() - t0):,.0f} örnek/sn)", flush=True)
        m = evaluate(net, val)
        m = {"epoch": epoch + 1, "train_loss": total.sum() / steps, **m, "sec": time.time() - t0}
        print(" ".join(f"{k}={v:.4g}" for k, v in m.items()), flush=True)
        new = not os.path.exists(log)
        with open(log, "a", encoding="utf-8") as f:
            if new:
                f.write(",".join(m) + "\n")
            f.write(",".join(f"{v:.6g}" for v in m.values()) + "\n")
        if m["loss"] < best:
            best = m["loss"]
            save_policy(net, os.path.join(out, "best.pt"), epoch=epoch + 1)
        save_policy(net, last + ".tmp", epoch=epoch + 1, best=best, opt=opt.state_dict(), sched=sched.state_dict())
        os.replace(last + ".tmp", last)
    print("en iyi val kaybı", round(best, 4), "->", os.path.join(out, "best.pt"))


if __name__ == "__main__":
    main()
