"""Sanity tests + speed benchmark for teesim. Run: python tests/test_sim.py"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from teesim import CAT, HOOK_GRABBED, S, TeeBatch, TeeMap  # noqa: E402

SOLID, FREEZE, START, FINISH = 1, 9, 33, 34


def make_map(w=80, h=40):
    g = np.zeros((h, w, 2), np.uint8)
    g[0, :, 0] = SOLID
    g[-1, :, 0] = SOLID
    g[:, 0, 0] = SOLID
    g[:, -1, 0] = SOLID
    g[30:, :, 0] = SOLID          # floor: top edge at y = 30*32 = 960
    g[21, 10:20, 0] = SOLID       # ceiling platform for hook test (bottom edge y = 704, within hook range)
    g[20:30, 8, 0] = START        # start line column x=8
    g[20:30, 60, 0] = FINISH      # finish column x=60
    g[29, 40:43, 0] = FREEZE      # small freeze pit on the floor (row just above floor)
    return g


def tile_center(tx, ty):
    return (tx * 32 + 16.0, ty * 32 + 16.0)


def inputs(n, d=0, tx=0, ty=-1, jump=0, hook=0):
    a = np.zeros((n, 5), np.int32)
    a[:] = (d, tx, ty, jump, hook)
    return a


def run(b, inp, ticks):
    states = []
    for _ in range(ticks):
        b.step(inp)
        states.append(b.state()[0])
    return np.array(states)


def main():
    g = make_map()
    m = TeeMap(g, spawn=tile_center(5, 28))
    ok = True

    def check(name, cond, info=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'OK ' if cond else 'FAIL'}] {name} {info}")

    # 1) idle: falls and rests on the floor
    b = TeeBatch(m, 1)
    st = run(b, inputs(1), 100)
    rest_y = st[-1, S.POS_Y]
    check("rests on ground", st[-1, S.GROUNDED] == 1 and st[-1, S.VEL_Y] == 0 and abs(rest_y - (960 - 14)) <= 2,
          f"y={rest_y} vy={st[-1, S.VEL_Y]}")

    # 2) walking: ground speed capped at 10 px/tick
    b = TeeBatch(m, 1)
    run(b, inputs(1), 30)
    st = run(b, inputs(1, d=1), 40)
    check("walk speed cap 10", abs(st[-1, S.VEL_X] - 10.0) < 1e-3, f"vx={st[-1, S.VEL_X]}")

    # 3) jump: ground jump height ~ 13.2^2 / (2*0.5) = 174 px
    b = TeeBatch(m, 1)
    run(b, inputs(1), 30)
    y0 = b.state()[0, S.POS_Y]
    st = run(b, inputs(1, jump=1), 40)
    h1 = y0 - st[:, S.POS_Y].min()
    check("ground jump height ~170px", 150 < h1 < 190, f"h={h1}")
    # double jump: release, then press again near apex
    b = TeeBatch(m, 1)
    run(b, inputs(1), 30)
    run(b, inputs(1, jump=1), 20)
    run(b, inputs(1), 2)
    st = run(b, inputs(1, jump=1), 40)
    h2 = y0 - st[:, S.POS_Y].min()
    check("double jump higher", h2 > h1 + 100, f"h={h2}")
    check("air jump used (jumped bit 2)", int(st[5, S.JUMPED]) & 2 == 2, f"jumped={st[5, S.JUMPED]}")

    # 4) hook to ceiling above (platform row 10, tee under it at x=10)
    m2 = TeeMap(g, spawn=tile_center(15, 28))
    b = TeeBatch(m2, 1)
    run(b, inputs(1), 30)
    st = run(b, inputs(1, tx=0, ty=-100, hook=1), 80)
    grabbed = (st[:, S.HOOK_STATE] == HOOK_GRABBED).any()
    check("hook grabs ceiling", grabbed)
    check("hook pulls tee up to ceiling", st[:, S.POS_Y].min() < 704 + 14 + 10, f"min_y={st[:, S.POS_Y].min()}")
    st = run(b, inputs(1), 3)
    check("hook released", st[-1, S.HOOK_STATE] == 0)

    # 5) walking into freeze pit freezes the tee
    m3 = TeeMap(g, spawn=tile_center(36, 28))
    b = TeeBatch(m3, 1)
    st = run(b, inputs(1, d=1), 60)
    check("freeze triggers", st[:, S.FREEZE_COUNT].max() >= 1 and st[:, S.FREEZE_TIME].max() > 100,
          f"freeze_time max={st[:, S.FREEZE_TIME].max()}")
    fx = st[-1, S.POS_X]
    st = run(b, inputs(1, d=1), 30)
    check("frozen tee cannot walk", abs(st[-1, S.POS_X] - fx) < 40, f"dx={st[-1, S.POS_X] - fx}")

    # 6) start + finish: jump over the freeze pit and run to the finish
    b = TeeBatch(m, 1)
    finished = False
    for t in range(400):
        x = b.state()[0, S.POS_X]
        jump = 1 if 36 * 32 < x < 39 * 32 else 0
        b.step(inputs(1, d=1, jump=jump))
        s = b.state()[0]
        if s[S.FINISHED]:
            finished = True
            break
    check("crosses start", s[S.STARTED] == 1)
    check("reaches finish", finished, f"ticks={s[S.FINISH_TICK] - s[S.START_TICK]:.0f}")

    # 7) determinism
    rng = np.random.default_rng(0)
    seq = [np.column_stack([rng.integers(-1, 2, 4), rng.integers(-200, 200, 4), rng.integers(-200, 200, 4),
                            rng.integers(0, 2, 4), rng.integers(0, 2, 4)]).astype(np.int32) for _ in range(500)]
    outs = []
    for _ in range(2):
        b = TeeBatch(m2, 4, seed=7)
        for a in seq:
            b.step(a)
        outs.append(b.state())
    check("deterministic", np.array_equal(outs[0], outs[1]))

    # 8) observation crop
    b = TeeBatch(m, 2)
    ob = b.obs(31, 41)
    check("obs shape", ob.shape == (2, 31, 41) and ob.max() < CAT.NUM)

    # 9) speed benchmark
    n = 512
    b = TeeBatch(m2, n)
    acts = [np.column_stack([rng.integers(-1, 2, n), rng.integers(-300, 300, n), rng.integers(-300, 300, n),
                             rng.integers(0, 2, n), rng.integers(0, 2, n)]).astype(np.int32) for _ in range(50)]
    steps = 2000
    t0 = time.perf_counter()
    for i in range(steps):
        b.step(acts[i % 50])
        if i % 200 == 0:
            b.reset()
    dt = time.perf_counter() - t0
    print(f"speed: {n * steps / dt:,.0f} ticks/s (single core, n={n})  = {n * steps / dt / 50:,.0f}x real time")
    t0 = time.perf_counter()
    for i in range(200):
        b.step(acts[i % 50])
        b.state()
        b.obs(31, 41)
    dt = time.perf_counter() - t0
    print(f"with state+obs each tick: {n * 200 / dt:,.0f} ticks/s")

    print("ALL OK" if ok else "SOME TESTS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
