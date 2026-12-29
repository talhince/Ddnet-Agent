"""Ajanın aksiyon formatı (R tick'te bir karar, N yönlü nişan) insan hareketini ne kadar taşıyor? (Faz 7)

Eğitim demolarından 2 sn'lik pencereler alınır; pencere başındaki durumdan simülatör iki biçimde oynatılır:

    açık döngü    insanın girdileri formata indirgenip olduğu gibi oynatılır (hata birikir)
    düzelterek    her kararda indirgenmiş girdinin komşuları denenir (yön, zıplama, hook, 3 nişan), kısa bir
                  ileri bakışla insan yoluna en yakın olan uygulanır. Kapalı döngü çalışan ajana daha yakın ölçü.

Kullanım: python tee/tools/measure_actions.py [--windows 200]
"""
import argparse
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset import FROZEN, LAUNCH, list_demos, load_demo, load_teemap  # noqa: E402
from teesim import S, TeeBatch  # noqa: E402

WINDOW = 100   # tick
LOOKAHEAD = 12  # düzelterek oynatmada ileri bakılan tick


def aim_xy(angle):
    return np.round(np.stack([np.cos(angle), np.sin(angle)], axis=-1) * 1000).astype(np.int32)


def reduce_actions(action, launch, repeat, n_aim):
    """İnsan girdileri [T, 5] -> formata indirgenmiş [T, 5]. n_aim=0: nişan sürekli."""
    out = action.copy()
    for a in range(0, len(action), repeat):
        block, hit = action[a:a + repeat], np.nonzero(launch[a:a + repeat])[0]
        aim_row = block[hit[0]] if len(hit) else block[0]
        angle = np.arctan2(aim_row[2], aim_row[1])
        if n_aim:
            step = 2 * np.pi / n_aim
            angle = np.round(angle / step) * step
        out[a:a + repeat] = (block[0, 0], *aim_xy(angle), block[:, 3].max(), 1 if len(hit) else block[-1, 4])
    return out


def start_batch(teemap, state, n=1):
    b = TeeBatch(teemap, n)
    b.reset(pos=np.tile(state[[S.POS_X, S.POS_Y]], (n, 1)), started=np.ones(n, np.int32))
    motion = (round(float(state[S.VEL_X]) * 256), round(float(state[S.VEL_Y]) * 256), state[S.JUMPED],
              state[S.JUMPED_TOTAL], state[S.JUMPS], state[S.ENDLESS_HOOK], state[S.ENDLESS_JUMP], 0)
    b.set_motion(np.tile(np.array(motion, np.int32), (n, 1)))
    return b


def open_loop(teemap, state0, actions, speed, want):
    """Tick başına konum hatası [T] (piksel)."""
    b = start_batch(teemap, state0)
    err = np.zeros(len(actions))
    for t in range(len(actions)):
        b.set_hook_fire_speed(speed[t:t + 1])
        b.step(actions[t:t + 1])
        err[t] = np.hypot(*(b.state()[0, [S.POS_X, S.POS_Y]] - want[t]))
    return err


def corrected(teemap, state0, actions, speed, want, repeat, n_aim):
    main = start_batch(teemap, state0)
    buttons = np.array(list(itertools.product((-1, 0, 1), (0, 1), (0, 1))), np.int32)
    offsets = (-1, 0, 1) if n_aim else (-0.5, 0, 0.5)
    step = 2 * np.pi / (n_aim or 64)
    k = len(buttons) * len(offsets)
    cand = TeeBatch(teemap, k)
    err = np.zeros(len(actions))
    total = len(actions)
    for a in range(0, total, repeat):
        base = np.arctan2(actions[a, 2], actions[a, 1])
        aims = aim_xy(np.array([base + o * step for o in offsets]))
        tries = np.array([(d, x, y, j, h) for d, j, h in buttons for x, y in aims], np.int32)
        cand.fill_from(main, 0)
        cost = np.zeros(k)
        for t in range(a, min(a + LOOKAHEAD, total)):
            cand.set_hook_fire_speed(np.full(k, speed[t]))
            cand.step(tries if t < a + repeat else np.tile(actions[t], (k, 1)))
            cost += np.hypot(*(cand.state()[:, [S.POS_X, S.POS_Y]] - want[t]).T)
        # eşitlikte insanın girdisine en yakın olan
        cost += 1e-3 * (np.abs(tries[:, [0, 3, 4]] - actions[a, [0, 3, 4]]).sum(axis=1))
        best = tries[np.argmin(cost)][None]
        for t in range(a, min(a + repeat, total)):
            main.set_hook_fire_speed(speed[t:t + 1])
            main.step(best)
            err[t] = np.hypot(*(main.state()[0, [S.POS_X, S.POS_Y]] - want[t]))
    return err


def windows(count, seed=0):
    """(teemap, state0, action, launch, speed, hedef konum): tek bölüm içinde, donmasız, hook boşta başlayan."""
    rng = np.random.default_rng(seed)
    files = list_demos("train")
    rng.shuffle(files)
    per_demo = max(1, int(np.ceil(count / len(files))))
    done = 0
    for path in files:
        s = load_demo(path)
        teemap = load_teemap(s.map_key)
        got = 0
        for k in rng.permutation(len(s.seg_row)).repeat(30):
            a, b = int(s.seg_start[k]), int(s.seg_start[k + 1])
            if b - a <= WINDOW + 1:
                continue
            t = int(rng.integers(a, b - WINDOW - 1))
            sl = slice(t, t + WINDOW)
            st = s.state[t]
            if st[S.HOOK_STATE] > 0 or (s.flags[t:t + WINDOW + 1] & FROZEN).any() or not (s.flags[sl] & LAUNCH).any():
                continue
            pos = s.state[t + 1:t + WINDOW + 1][:, [S.POS_X, S.POS_Y]]
            if np.abs(np.diff(pos, axis=0)).max() > 100:  # ışınlanma
                continue
            yield teemap, st, s.action[sl], (s.flags[sl] & LAUNCH) != 0, s.meta[sl, 0].astype(np.int32), pos
            got += 1
            done += 1
            if got == per_demo or done == count:
                break
        if done == count:
            return


def report(name, errs):
    e = np.array(errs)
    m = e.max(axis=1)
    print(f"{name:34s} 1sn medyan {np.median(e[:, :50].max(axis=1)):6.1f} px | 2sn medyan {np.median(m):6.1f} px | "
          f"2sn boyunca <1 tile: %{100 * (m < 32).mean():5.1f} | <3 tile: %{100 * (m < 96).mean():5.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, default=200)
    args = ap.parse_args()
    data = list(windows(args.windows))
    print(f"{len(data)} pencere, {WINDOW} tick")
    report("insan girdisi (kontrol)", [open_loop(m, s, a, v, p) for m, s, a, _, v, p in data])
    formats = [(1, 0), (1, 64), (1, 32), (2, 0), (2, 64), (2, 32)]
    for repeat, n_aim in formats:
        name = f"karar {repeat} tick, nişan {n_aim or 'sürekli'}"
        red = [reduce_actions(a, l, repeat, n_aim) for _, _, a, l, _, _ in data]
        report(name + " açık", [open_loop(d[0], d[1], r, d[4], d[5]) for d, r in zip(data, red)])
        report(name + " düzelterek",
               [corrected(d[0], d[1], r, d[4], d[5], repeat, n_aim) for d, r in zip(data, red)])


if __name__ == "__main__":
    main()
