"""RL ortamı testleri (Faz 7): python tee/tests/test_env.py"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import env as E  # noqa: E402
import progress  # noqa: E402
from dataset import list_demos, load_demo  # noqa: E402
from mapio import MapData, to_teemap  # noqa: E402
from teesim import S, TeeBatch  # noqa: E402

failed = []


def check(name, ok, extra=""):
    print(f"[{'OK ' if ok else 'ERR'}] {name} {extra}")
    if not ok:
        failed.append(name)


def corridor(hazard=None, w=60):
    """Düz koridor: spawn solda, start x=5, finish x=w-5. hazard: x=20'den itibaren zemine gömülü tile."""
    h = 12
    game = np.zeros((h, w, 2), np.uint8)
    game[0, :, 0] = game[-1, :, 0] = game[:, 0, 0] = game[:, -1, 0] = 1
    game[8:, :, 0] = 1
    game[1:8, 5, 0] = 33
    game[1:8, w - 5, 0] = 34
    if hazard:
        game[1 if hazard == 9 else 7:8, 20:24, 0] = hazard  # death yalnız yerde
    m = MapData(w, h, game, spawns=[(3 * 32 + 16.0, 7 * 32 + 17.0)])
    return "koridor", m, progress.build(m, to_teemap(m))


def run(bank, action, steps=2000, **kw):
    e = E.TeeEnv(bank, 1, curriculum=False, **kw)
    obs = e.reset()
    total = 0.0
    a = np.array([action])
    for _ in range(steps):
        obs, r, done, info = e.step(a)
        total += r[0]
        if done[0]:
            return info["episodes"][0], total, r[0], info
    return None, total, 0, {}


RIGHT, IDLE = (2, 0, 0, 0), (1, 0, 0, 0)


def test_episodes():
    bank = E.MapBank([corridor()], demo=False)
    ep, total, last, _ = run(bank, RIGHT)
    check("sağa yürüyen bitirir", ep and ep["reason"] == "finish", str(ep and ep["reason"]))
    check("bitiş ödülü ve ilerleme", last > E.FINISH - 0.1 and total > E.FINISH + 0.1 * 40, f"toplam {total:.1f}")

    ep, total, _, info = run(bank, IDLE, stall_sec=2)
    check("duran: stall ile kesilir", ep["reason"] == "stall" and info["truncated"][0] and not info["terminated"][0])
    check("final_obs", info["final_obs"]["vec"].shape == (1, E.VEC_DIM))
    check("duran ödül kazanmaz", total < 0 and total > -E.FAIL, f"{total:.3f}")

    ep, _, last, _ = run(E.MapBank([corridor(hazard=9)], demo=False), RIGHT)
    # freeze bandından yürünerek geçilemez: donup içinde durur
    check("freeze'de kalan: stuck", ep["reason"] == "stuck" and last < -0.9, ep["reason"])
    check("stuck 3 sn'den çabuk anlaşılır", ep["ticks"] < 400, str(ep["ticks"]))

    ep, _, _, _ = run(E.MapBank([corridor(hazard=2)], demo=False), RIGHT)
    check("death", ep["reason"] == "death", ep["reason"])


def test_observation():
    bank = E.MapBank([corridor()], demo=False)
    e = E.TeeEnv(bank, 4, curriculum=False)
    obs = e.reset()
    check("şekiller", obs["grid"].shape == (4, *E.GRID) and obs["vec"].shape == (4, E.VEC_DIM))
    for _ in range(20):
        obs, *_ = e.step(np.tile(RIGHT, (4, 1)))
    same = bank.observe(0, e.state)
    check("observe() canlı ortamla aynı", all(np.array_equal(same[k], obs[k]) for k in obs))
    check("bitiş yönü sağa", (obs["vec"][:, 24] > 0.8).all() and (obs["vec"][:, 26] > 0.8).all(),
          str(obs["vec"][0, 24:]))


def test_actions():
    a = np.stack(np.meshgrid(range(3), range(2), range(2), range(E.N_AIM), indexing="ij"), -1).reshape(-1, 4)
    check("encode(decode) geri döner", np.array_equal(E.encode_action(E.decode_action(a)), a))


def test_per_tee_map():
    """Tek batch'te iki harita = iki ayrı batch."""
    maps = [to_teemap(corridor()[1]), to_teemap(corridor(hazard=9, w=80)[1])]
    mixed = TeeBatch(maps[0], 2)
    mixed.set_map(1, maps[1])
    mixed.reset()
    alone = [TeeBatch(m, 1) for m in maps]
    act = np.array([1, 100, -100, 0, 1], np.int32)
    for t in range(150):
        act[0], act[3] = 1, t % 40 < 3
        mixed.step(np.tile(act, (2, 1)))
        for b in alone:
            b.step(act[None])
    st = mixed.state()
    keys = [S.POS_X, S.POS_Y, S.VEL_X, S.VEL_Y, S.FREEZE_TIME]
    ok = all(np.array_equal(st[i, keys], alone[i].state()[0, keys]) for i in range(2))
    check("tee başına harita", ok and np.array_equal(mixed.obs(5, 5)[1], alone[1].obs(5, 5)[0]))
    copy = TeeBatch(maps[0], 3)
    copy.fill_from(mixed, 1)
    for b in (copy, mixed):
        b.step(np.tile(act, (b.n, 1)), repeat=10)
    check("fill_from kopyası aynı ilerler", np.array_equal(copy.state()[2, keys], mixed.state()[1, keys]))


def test_curriculum():
    c = E.Curriculum([30, 30, 30], first_maps=3)
    for _ in range(c.FAST[0]):
        c.report(0, c.level[0], True)
    check("hep başarılıysa hızlı ilerler", c.level[0] == c.FAST[2] and c.level[1] == 0, str(c.level))
    for _ in range(c.ZERO[0]):
        c.report(1, c.level[1], False)
    check("hiç geçilemeyen nokta erken atlanır", c.level[1] == c.ZERO[2], str(c.level))
    for k in range(c.ADVANCE[0]):  # %75 başarı: hızlı eşiğin altında, olağan eşiğin üstünde
        c.report(2, c.level[2], k % 4 != 3)
    check("orta başarıda olağan adım", c.level[2] == c.ADVANCE[2], str(c.level))
    c = E.Curriculum([30], first_maps=1)
    for k in range(c.SKIP[0]):  # %33: eskiden sonsuza kadar takılırdı
        c.report(0, c.level[0], k % 3 == 0)
    check("takılan nokta sonunda geçilir", c.level[0] == c.SKIP[1], str(c.level))
    c = E.Curriculum([0, 0, 0], first_maps=3)  # seviyesiz: yalnız sıklık
    for _ in range(500):
        c.report(0, 0, True)
        c.report(1, 0, False)
    m = c.sample(np.random.default_rng(0), 30000)[0]
    share = np.bincount(m, minlength=3) / len(m)
    check("ara başarıdaki harita daha sık", share[2] > 3 * max(share[0], share[1]) and min(share) > 0.05,
          str(share.round(3)))
    c = E.Curriculum([10, 10], first_maps=2)
    c.report(0, 0, True)
    d = E.Curriculum([10, 10])
    d.load_state_dict(c.state_dict())
    check("müfredat kaydı", np.array_equal(d.level, c.level) and np.array_equal(d.mastery, c.mastery)
          and d.active == c.active)
    old = {k: v for k, v in c.state_dict().items() if k != "mastery"}
    d = E.Curriculum([10, 10])
    d.load_state_dict(old)
    check("eski müfredat kaydı okunur", np.array_equal(d.mastery, [0.5, 0.5]))


def test_real_maps():
    """Gerçek eğitim haritaları (veri yoksa atlanır)."""
    if not os.path.isdir(E.PROGRESS_DIR) or not list_demos("train"):
        print("[-- ] gerçek harita verisi yok, atlandı")
        return
    keys = E.list_maps("train")
    check("bölme: test/val eğitimde yok", all(E.split_of(k) == "train" for k in keys) and len(keys) > 150,
          str(len(keys)))
    bank = E.MapBank.load("train", limit=8)
    rng = np.random.default_rng(0)
    e = E.TeeEnv(bank, 64, seed=3)
    e.curriculum.level[:] = e.curriculum.top  # bütün başlangıçlar (spawn dahil)
    obs = e.reset()
    reasons, ok = {}, True
    for t in range(600):
        a = np.stack([rng.integers(0, k, e.n) for k in (3, 2, 2, E.N_AIM)], axis=1)
        obs, r, done, info = e.step(a)
        ok &= bool(np.isfinite(obs["vec"]).all() and np.isfinite(r).all() and (r < 30).all())
        for ep in info["episodes"]:
            reasons[ep["reason"]] = reasons.get(ep["reason"], 0) + 1
    check("rastgele oyuncu: sonlu değerler", ok)
    check("bölümler bitiyor", sum(reasons.values()) > 20, str(reasons))

    # demo anında ortamın gözlemi = veri setindeki durumdan gözlem
    s = next((load_demo(p) for p in list_demos("train") if load_demo(p).map_key in bank.names), None)
    if s is not None:
        o = bank.observe(bank.names.index(s.map_key), s.state[:100])
        check("veri seti durumundan gözlem", o["vec"].shape == (100, E.VEC_DIM) and np.abs(o["vec"]).max() <= 4)

    # finish'e en yakın başlangıçlarda ödül ilerlemeyle uyumlu: ilk adımda sıçrama yok
    e = E.TeeEnv(bank, 64, seed=5)
    e.curriculum.level[:] = e.curriculum.top - 1
    e.reset()
    _, r, _, _ = e.step(np.tile(IDLE, (64, 1)))
    check("başlangıçta ödül sıçraması yok", (r < 0.5).all(), f"en büyük {r.max():.2f}")


def test_memory():
    """hist>0: gözleme son kararlar eklenir; asıl vektör aynı kalır; aynalama iki kez uygulanınca özdeş."""
    bank = E.MapBank.load("val", limit=2)
    a, b = (E.TeeEnv(bank, 4, curriculum=False, seed=3, hist=h) for h in (0, 5))
    oa, ob = a.reset(), b.reset()
    check("hafıza genişliği", ob["vec"].shape[1] == E.VEC_DIM + 5 * E.HIST_SLOT, str(ob["vec"].shape))
    act = np.tile(np.array([2, 1, 0, 8]), (4, 1))
    for _ in range(3):
        oa, _, _, _ = a.step(act)
        ob, _, _, _ = b.step(act)
    check("hafızasız kısım aynı", np.allclose(oa["vec"], ob["vec"][:, :E.VEC_DIM]))
    last = ob["vec"][0, -E.HIST_SLOT:]
    check("son slot: yön +1, zıplama 1", last[2] == 1 and last[3] == 1 and last[4] == 0, str(last))
    g, v, _ = E.mirror(ob["grid"], ob["vec"], np.zeros((4, 4), np.int64))
    g, v2, _ = E.mirror(g, v, np.zeros((4, 4), np.int64))
    check("aynalama iki kez = özdeş", np.allclose(v2[:, 1:], ob["vec"][:, 1:]))


if __name__ == "__main__":
    test_actions()
    test_per_tee_map()
    test_episodes()
    test_observation()
    test_curriculum()
    test_real_maps()
    test_memory()
    print("ALL OK" if not failed else f"BAŞARISIZ: {failed}")
    sys.exit(1 if failed else 0)
