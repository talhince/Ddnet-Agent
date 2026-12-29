"""Taklit öğrenme testleri (Faz 8): python tee/tests/test_bc.py"""
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
sys.path.insert(0, HERE)

import torch  # noqa: E402

import bc  # noqa: E402
import env as E  # noqa: E402
import progress  # noqa: E402
from dataset import FROZEN, LAUNCH, list_demos, load_demo  # noqa: E402
from mapio import MapData, to_teemap  # noqa: E402
from measure_actions import reduce_actions  # noqa: E402
from model import Policy, load_policy, save_policy  # noqa: E402

failed = []


def check(name, ok, extra=""):
    print(f"[{'OK ' if ok else 'ERR'}] {name} {extra}")
    if not ok:
        failed.append(name)


def make_map(flip):
    """Asimetrik küçük oda; flip: sağ-sol aynası."""
    h, w = 20, 41
    game = np.zeros((h, w, 2), np.uint8)
    game[0, :, 0] = game[-1, :, 0] = game[:, 0, 0] = game[:, -1, 0] = 1
    game[15:, :, 0] = 1
    game[4:6, 10:30, 0] = 1     # tavan
    game[12:15, 28:32, 0] = 1   # engel (yalnız sağda)
    game[1:15, 35, 0] = 34
    game[1:15, 4, 0] = 33
    spawn_x = 20 * 32 + 21.0
    if flip:
        game = np.ascontiguousarray(game[:, ::-1])
        spawn_x = w * 32 - spawn_x
    return MapData(w, h, game, spawns=[(spawn_x, 14 * 32 + 17.0)])


def test_mirror():
    """Aynalı haritada aynalı girdiler = gözlemin aynası."""
    banks = []
    for flip in (False, True):
        m = make_map(flip)
        banks.append(E.MapBank([("oda", m, progress.build(m, to_teemap(m)))], demo=False))
    envs = [E.TeeEnv(b, 1, curriculum=False) for b in banks]
    obs = [e.reset() for e in envs]
    # yön, zıplama, hook, nişan
    script = [(2, 0, 0, 0)] * 8 + [(2, 1, 0, 0)] * 4 + [(2, 0, 1, 26)] * 20 + [(0, 0, 0, 0)] * 6 + [(0, 1, 1, 19)] * 20
    diff, hooked, grid_ok = 0.0, False, True
    for a in script:
        a = np.array([a])
        am = E.mirror(obs[0]["grid"], obs[0]["vec"], a)[2]
        obs = [envs[0].step(a)[0], envs[1].step(am)[0]]
        g, v, _ = E.mirror(obs[0]["grid"], obs[0]["vec"], a)
        diff = max(diff, float(np.abs(v - obs[1]["vec"])[:, :24].max()))
        hooked |= obs[0]["vec"][0, 6] > 0
        if envs[0].state[0, 0] % 32 != 0:
            grid_ok &= np.array_equal(g, obs[1]["grid"])
    check("ayna: durum vektörü", diff < 0.2, f"en büyük fark {diff:.3f}")
    check("ayna: ızgara", grid_ok)
    check("ayna denemesinde hook tutundu", bool(hooked))
    o = obs[0]
    a = np.array([script[-1]])
    twice = E.mirror(*E.mirror(o["grid"], o["vec"], a))
    check("iki kez aynalama = kendisi", all(np.allclose(x, y) for x, y in zip(twice, (o["grid"], o["vec"], a))))


def test_labels():
    rng = np.random.default_rng(0)
    n = 400
    action = np.stack([rng.integers(-1, 2, n), rng.integers(-300, 300, n), rng.integers(-300, 300, n),
                       rng.integers(0, 2, n), rng.integers(0, 2, n)], axis=1).astype(np.int32)
    flags = (rng.random(n) < 0.1).astype(np.uint8) * LAUNCH
    flags[50:60] |= FROZEN
    seg = np.array([0, 201, n])
    rows, label, aim = bc.block_labels(action, flags, seg)
    want = E.encode_action(reduce_actions(action, (flags & LAUNCH) != 0, E.REPEAT, E.N_AIM))
    even = (rows < 200) & (rows % 2 == 0)
    check("etiket = ölçümdeki indirgeme", np.array_equal(label[even], want[rows[even]]))
    check("bölüm sınırı ve donuk atlanır", 200 not in rows and n - 1 not in rows and not set(range(50, 60)) & set(rows))
    check("nişan yalnız atışlı blokta", np.array_equal(aim, ((flags[rows] | flags[rows + 1]) & LAUNCH) != 0))


def test_model():
    net = Policy().eval()
    obs = {"grid": np.random.randint(0, 12, (5, *E.GRID)).astype(np.uint8),
           "vec": np.random.randn(5, E.VEC_DIM).astype(np.float32)}
    a = net.act(obs)
    check("aksiyon biçimi", a.shape == (5, 4) and all((a[:, k] < n).all() for k, n in enumerate(net.heads)))
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "p.pt")
        save_policy(net, p)
        check("kayıt/yükleme", np.array_equal(load_policy(p).act(obs, 0), net.act(obs, 0)))


def test_samples():
    """Eğitim paketindeki gözlem = ortamın gözlem fonksiyonu (veri yoksa atlanır)."""
    files = list_demos("val")[:3]
    if not files:
        print("[-- ] veri seti yok, atlandı")
        return
    bank = bc.load_bank(sorted({load_demo(p).map_key for p in files}))
    data = bc.Samples(bank, files)
    s = load_demo(files[0])
    rows, _, _ = bc.block_labels(s.action, s.flags, s.seg_start)
    i = np.arange(0, len(rows), 7)
    want = bank.observe(bank.names.index(s.map_key), s.state[rows[i]])
    check("paket gözlemi = bank.observe",
          np.array_equal(data.grid(i), want["grid"]) and np.array_equal(data.vec[i], want["vec"]))


if __name__ == "__main__":
    test_labels()
    test_mirror()
    test_model()
    test_samples()
    print("ALL OK" if not failed else f"BAŞARISIZ: {failed}")
    sys.exit(1 if failed else 0)
