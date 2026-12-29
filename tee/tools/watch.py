"""Ajanı bir haritada oynatıp izlenebilir bir HTML sayfası üretir.

    python tee/tools/watch.py Terran --open
    python tee/tools/watch.py Savannux --policy runs/bc/main/best.pt --temperature 0.7 --seed 3
    python tee/tools/watch.py --list

Sayfada birkaç deneme vardır: gerçek start'tan 3 tane ve yola yayılmış ara noktalardan birer tane.
Yalnız eğitim ve doğrulama haritaları (test haritaları Faz 10'a saklanıyor). Çıktı: runs/watch/<harita>.html
"""
import argparse
import os
import sys
import webbrowser
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import torch  # noqa: E402

import env as E  # noqa: E402
from dataset import PROCESSED, ROOT  # noqa: E402
from evaluate import FixedStarts  # noqa: E402
from mapio import load_processed  # noqa: E402
from model import load_policy, tensors  # noqa: E402
from progress import Progress  # noqa: E402
from teesim import S, TeeBatch  # noqa: E402
from view_demo import air_jumps, ints, write_html  # noqa: E402

import plan_eval as PE  # noqa: E402

OUT = os.path.join(ROOT, "runs", "watch")
POLICY = os.path.join(ROOT, "runs", "bc", "main", "best.pt")
WHY = {"finish": "BİTİRDİ", "death": "öldü", "stuck": "freeze'de kaldı", "tele": "ceza ışınlanması",
       "stall": "ilerleyemedi", "timeout": "süre doldu"}


def play(bank, net, levels, temperature, plan=None, caution=1.0, **env_args):
    """Her seviyeden bir bölüm. net=None: rastgele oyuncu. Dönen: (satır listeleri, bölüm özetleri).

    plan=(K, H): freeze/ölüm yakınında simülatörle planlama (plan_eval.py). Gösterilen olasılıklar politikanın
    kendisidir; uygulanan hareket planlayıcının seçtiği olabilir. Çok yavaştır (deneme başına dakikalar).
    """
    n = len(levels)
    e = E.TeeEnv(bank, n, curriculum=False, hist=(net.config.get("hist", 0) if net is not None else 0), **env_args)
    e.curriculum = FixedStarts([(0, k) for k in levels])
    last = np.zeros((n, S.DIM), np.float32)  # bölüm bitince sıfırlanmadan önceki durum
    reset = e._reset

    def keep_final(mask):
        if e.state is not None:
            last[mask] = e.state[mask]
        reset(mask)

    e._reset = keep_final
    obs = e.reset()
    rows, episodes = [[] for _ in range(n)], [None] * n
    clones = {i: TeeBatch(bank.teemaps[0], plan[0], 0) for i in range(n)} if plan else {}
    while any(ep is None for ep in episodes):
        state = e.state.copy()
        if net is None:
            logits = [torch.zeros(n, k) for k in (3, 2, 2, e.n_aim)]
        else:
            with torch.inference_mode():
                logits, _ = net(*tensors(obs))
        probs = [torch.softmax(x / max(temperature, 1e-3), dim=1) for x in logits]
        action = torch.stack([torch.multinomial(p, 1)[:, 0] for p in probs], dim=1).numpy()
        if plan and net is not None:
            idx = np.nonzero(np.array([ep is None for ep in episodes]) & PE.danger(obs["grid"]))[0]
            if len(idx):
                PE.CAUTION = caution
                action[idx] = PE.plan(net, bank, e, obs, logits, idx, clones, plan[0], plan[1], {"plans": 0})
        inputs = E.decode_action(action, e.n_aim)
        cell = bank.cell(np.zeros(n, np.int64), state[:, [S.POS_X, S.POS_Y]])
        ahead = bank.ahead[cell]
        rem = e.best.copy()
        p = torch.cat([probs[0], probs[1][:, 1:], probs[2][:, 1:]], dim=1).numpy() * 100
        aimp = probs[3].numpy() * 100
        obs, _, _, info = e.step(action)
        for i in range(n):
            if episodes[i] is None:
                rows[i].append((state[i], inputs[i], ahead[i], rem[i], p[i], aimp[i]))
        for ep in info["episodes"]:
            i = ep["env"]
            if episodes[i] is None:
                episodes[i] = ep
                _, inp, _, r, pr, ap = rows[i][-1]
                end = last[i]
                rows[i].append((end, inp, bank.ahead[bank.cell(np.zeros(1, np.int64), end[None, :2])][0], r, pr, ap))
    return rows, episodes


def pack(label, rows):
    state, inputs, ahead, rem, probs, aimp = (np.array(x) for x in zip(*rows))
    return {
        "label": label,
        "pos": ints(state[:, [S.POS_X, S.POS_Y]]), "vel": ints(state[:, [S.VEL_X, S.VEL_Y]] * 100),
        "hook": ints(state[:, [S.HOOK_STATE, S.HOOK_X, S.HOOK_Y]]), "ground": ints(state[:, S.GROUNDED]),
        "tick": [E.REPEAT * k for k in range(len(rows))],
        "frozen": ints((state[:, S.FREEZE_TIME] > 0) | (state[:, S.DEEP_FROZEN] > 0)),
        "jumps": ints(air_jumps(state)), "act": ints(inputs), "ahead": ints(ahead),
        "rem": ints(np.where(np.isfinite(rem), rem, 0)), "prob": ints(probs), "aimp": ints(aimp),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("map", nargs="?", help="harita adının bir parçası")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--policy", default=POLICY)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--open", action="store_true")
    args = ap.parse_args()
    keys = {k: split for split in ("val", "train") for k in E.list_maps(split)}
    if args.list or not args.map:
        for k, split in keys.items():
            print(f"{split:6s}{k.rsplit('_', 1)[0]}")
        return
    q = args.map.lower()
    hits = sorted((k for k in keys if q in k.lower()), key=lambda k: k.rsplit("_", 1)[0].lower() != q)
    if not hits:
        sys.exit(f"'{args.map}' ile eşleşen eğitim/doğrulama haritası yok (--list ile bak)")
    key = hits[0]
    if len(hits) > 1:
        print("birden çok eşleşme, kullanılan:", key)

    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    net = load_policy(args.policy)
    m = load_processed(os.path.join(PROCESSED, f"{key}.npz"))
    prog = Progress.load(os.path.join(E.PROGRESS_DIR, f"{key}.npz"))
    bank = E.MapBank([(key, m, prog)])
    top = int(bank.n_starts[0])
    mids = sorted({int(k) for k in np.linspace(min(8, top - 1), top - 1, 7)}, reverse=True)
    levels = [top] * 3 + mids
    rows, episodes = play(bank, net, levels, args.temperature)

    total = float(bank.tracker.rem[bank.path_lo[0]])
    runs, finished = [], 0
    for k, (level, r, ep) in enumerate(zip(levels, rows, episodes)):
        where = (f"start {k + 1}" if level == top
                 else f"ara nokta (finish'e {int(prog.start_rem[level])} tile)")
        text = f"{where}: {int(ep['tiles'])} tile, {ep['ticks'] / E.TICK_HZ:.1f} sn, {WHY[ep['reason']]}"
        print(" ", text)
        runs.append(pack(text, r))
        finished += ep["finished"]
    print(f"{key} ({keys[key]}): yol {total:.0f} tile, {len(runs)} denemede {finished} bitiş")
    data = {"name": key.rsplit("_", 1)[0], "split": keys[key], "who": "Ajan", "step": E.REPEAT,
            "total": round(total), "runs": runs, "ref": ints((np.asarray(prog.path) + 0.5) * 32)}
    out = write_html(os.path.join(OUT, f"{key}.html"), data, m, bank.teemaps[0].categories)
    print(out)
    if args.open:
        webbrowser.open(Path(out).as_uri())


if __name__ == "__main__":
    main()
