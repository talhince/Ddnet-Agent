"""PPO testleri (Faz 9): python tee/tests/test_ppo.py"""
import csv
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

import env as E  # noqa: E402
import ppo  # noqa: E402
from model import Policy, load_policy, sharpen, widen  # noqa: E402

failed = []


def check(name, ok, extra=""):
    print(f"[{'OK ' if ok else 'ERR'}] {name} {extra}")
    if not ok:
        failed.append(name)


def test_gae():
    rng = np.random.default_rng(0)
    T, n, gamma, lam = 20, 3, 0.97, 0.9
    r, v = rng.normal(size=(T, n)), rng.normal(size=(T, n))
    d = (rng.random((T, n)) < 0.15).astype(np.float64)
    last = rng.normal(size=n)
    nxt = np.concatenate([v[1:], last[None]])
    want = np.zeros((T, n))
    for t in range(T):
        for i in range(n):
            w = 1.0
            for k in range(t, T):
                want[t, i] += w * (r[k, i] + gamma * nxt[k, i] * (1 - d[k, i]) - v[k, i])
                if d[k, i]:
                    break
                w *= gamma * lam
    check("GAE = doğrudan toplam", np.allclose(ppo.gae(r, v, d, last, gamma, lam), want))


def test_terms():
    torch.manual_seed(0)
    heads = (3, 2, 2, E.N_AIM)
    logits = [torch.randn(4, k) for k in heads]
    vec = torch.zeros(4, E.VEC_DIM)
    vec[:, 4] = torch.tensor([1.0, 1.0, 0.0, 1.0])   # hook boşta
    vec[3, 18] = 1                                   # donuk
    action = torch.tensor([[0, 1, 1, 5], [2, 0, 0, 7], [1, 0, 1, 9], [1, 0, 1, 3]])
    teacher = torch.cat(logits, dim=1)
    logp, ent, kl, active = ppo.policy_terms(logits, action, vec, teacher)
    each = torch.stack([torch.log_softmax(logits[k], 1)[torch.arange(4), action[:, k]] for k in range(4)], 1)
    check("nişan yalnız hook atışında sayılır",
          torch.allclose(logp[0], each[0].sum()) and torch.allclose(logp[1], each[1, :3].sum())
          and torch.allclose(logp[2], each[2, :3].sum()))
    check("donuk adım maskelenir", active.tolist() == [True, True, True, False])
    check("öğretmen = politika ise KL 0", float(kl.abs().max()) < 1e-5)
    check("entropi pozitif", bool((ent > 0).all()))


def test_embed_paths():
    """Güncellemedeki matris yolu, nn.Embedding ile aynı çıktı ve gradyanı vermeli."""
    torch.manual_seed(0)
    net = Policy()
    grid = torch.randint(0, 12, (6, *E.GRID))
    vec = torch.randn(6, E.VEC_DIM)
    with torch.no_grad():
        a = net(grid, vec)
    b = net(grid, vec)
    check("iki yol aynı çıktı", all(torch.allclose(x, y, atol=1e-6) for x, y in zip([*a[0], a[1]], [*b[0], b[1]])))
    w = net.embed.weight.detach().clone().requires_grad_()
    x = torch.randn(*grid.shape, w.shape[1])
    (torch.nn.functional.embedding(grid, w) * x).sum().backward()
    onehot = torch.zeros(grid.numel(), w.shape[0]).scatter_(1, grid.reshape(-1, 1), 1.0)
    w2 = w.detach().clone().requires_grad_()
    ((onehot @ w2).view(*grid.shape, -1) * x).sum().backward()
    check("iki yol aynı gradyan", torch.allclose(w.grad, w2.grad, atol=1e-3))


def test_widen():
    """Genişletilmiş ağ: kenarlar boşken eskisiyle aynı çıktı; geniş ızgara eski ağda kırpılır."""
    torch.manual_seed(0)
    old = Policy(grid=(25, 31)).eval()
    with torch.no_grad():
        old.pi.weight *= 100  # çıktılar görüşe duyarlı olsun
    new = widen(old, (25, 47)).eval()
    vec = torch.randn(5, E.VEC_DIM)
    narrow = torch.randint(0, 12, (5, 25, 31))
    wide = torch.randint(0, 12, (5, 25, 47))
    wide[:, :, 8:39] = narrow
    with torch.no_grad():
        a = old(narrow, vec)
        check("eski ağ geniş ızgarayı ortadan kırpar", torch.equal(a[1], old(wide, vec)[1]))
        # gömme ve evrişim sabitleri sıfırken kenarlar sıfır dolguyla aynı: birebir uyuşmalı (hizalama sınaması)
        old.embed.weight[0] = new.embed.weight[0] = 0
        for net in (old, new):
            for layer in net.conv:
                if hasattr(layer, "bias"):
                    layer.bias.zero_()
        padded = torch.zeros(5, 25, 47, dtype=torch.long)
        padded[:, :, 8:39] = narrow
        a, b = old(narrow, vec), new(padded, vec)
        check("genişletilen ağ aynı çıktıyı verir",
              all(torch.allclose(x, y, atol=1e-5) for x, y in zip([*a[0], a[1]], [*b[0], b[1]])))


def test_sharpen():
    """Yakın çevresi büyütülen ağ, her girdide eskisiyle aynı çıktıyı verir."""
    torch.manual_seed(0)
    old = Policy().eval()
    with torch.no_grad():
        old.pi.weight *= 100
    new = sharpen(old, ppo.NEAR).eval()
    grid, vec = torch.randint(0, 12, (5, *E.GRID)), torch.randn(5, E.VEC_DIM)
    with torch.no_grad():
        a, b = old(grid, vec), new(grid, vec)
    check("keskin görüşü büyütülen ağ aynı çıktıyı verir",
          all(torch.allclose(x, y, atol=1e-5) for x, y in zip([*a[0], a[1]], [*b[0], b[1]])))
    new(grid, vec)[1].sum().backward()
    g = new.near[0].weight.grad.view(128, ppo.NEAR, ppo.NEAR, -1)
    check("yeni kenarlar öğrenebilir", float(g[:, 0].abs().sum()) > 0)


def test_mirror_obs():
    rng = np.random.default_rng(0)
    obs = {"grid": rng.integers(0, 12, (4, *E.GRID)).astype(np.uint8),
           "vec": rng.uniform(-0.9, 0.9, (4, E.VEC_DIM)).astype(np.float32)}
    flags = np.array([True, False, True, False])
    out = ppo.mirror_obs(obs, flags)
    check("yalnız işaretliler aynalanır", np.array_equal(out["grid"][1], obs["grid"][1])
          and np.array_equal(out["grid"][0], obs["grid"][0][:, ::-1]))
    a = np.stack([rng.integers(0, k, 8) for k in (3, 2, 2, E.N_AIM)], axis=1)
    x = E.decode_action(a)
    y = E.decode_action(E.mirror_action(a))
    check("aksiyon aynası: yön ve nişan x ters", np.array_equal(y[:, 0], -x[:, 0])
          and np.abs(y[:, 1] + x[:, 1]).max() <= 1 and np.abs(y[:, 2] - x[:, 2]).max() <= 1
          and np.array_equal(y[:, 3:], x[:, 3:]))


def test_train_resume():
    if not os.path.isdir(E.PROGRESS_DIR) or not os.path.exists(ppo.INIT):
        print("[-- ] veri ya da taklit modeli yok, atlandı")
        return
    with tempfile.TemporaryDirectory() as d:
        argv = ["--out", d, "--name", "t", "--maps", "4", "--envs", "32", "--steps", "32", "--minibatch", "256",
                "--epochs", "2", "--warmup", "1", "--eval-every", "0", "--snap-every", "0"]
        ppo.main(argv + ["--decisions", str(2 * 32 * 32)])
        first = ppo.Trainer(ppo.parse(argv))
        check("kayıttan devam: sayaçlar", first.iter == 2 and first.decisions == 2048)
        run = os.path.join(d, "t")
        ck = torch.load(os.path.join(run, "last.pt"), weights_only=True)
        check("kayıttan devam: ağırlık ve müfredat",
              all(torch.equal(first.net.state_dict()[k], v) for k, v in ck["model"].items())
              and first.env.curriculum.episodes == int(ck["curriculum"]["episodes"]) > 0)
        first.step()
        first.save()
        with open(os.path.join(run, "log.csv"), encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        check("günlük", [r["iter"] for r in rows] == ["1", "2", "3"])
        check("kayıt load_policy ile okunur", load_policy(os.path.join(run, "last.pt")).config == first.net.config)
        ppo.train_report.write(run)
        check("rapor", os.path.getsize(os.path.join(run, "report.html")) > 2000)

        # eski deneyin haritalarından yalnız biriyle devam: o haritanın seviyesi taşınır
        name = first.bank.names[2]
        sub = ppo.Trainer(ppo.parse(argv[:3] + ["t3"] + argv[4:] + ["--only", name, "--from", os.path.join(run, "last.pt")]))
        ck = torch.load(os.path.join(run, "last.pt"), weights_only=True)
        check("tek haritayla devam", sub.bank.names == [name] and sub.env.curriculum.active == 1
              and int(sub.env.curriculum.level[0]) == int(ck["curriculum"]["level"][2]))

        # dar görüşlü bir kayıttan yeni deneye devam
        ck = torch.load(os.path.join(run, "last.pt"), weights_only=True)
        narrow = Policy(grid=(25, 31))
        state = {k: v for k, v in ck["model"].items()}
        cut = slice((ppo.NEAR - 9) // 2, (ppo.NEAR + 9) // 2)  # eski kayıt: dar görüş ve 9x9 yakın çevre

        def shrink(t):
            return t.view(128, ppo.NEAR, ppo.NEAR, -1)[:, cut, cut].flatten(1)

        state["near.0.weight"] = shrink(state["near.0.weight"])
        state["far.0.weight"] = state["far.0.weight"].view(128, 32, 4, 6)[..., 1:5].flatten(1)
        narrow.load_state_dict(state)
        names = [n for n, _ in narrow.named_parameters()]
        for key in ("exp_avg", "exp_avg_sq"):
            far, near = (ck["opt"]["state"][names.index(n)] for n in ("far.0.weight", "near.0.weight"))
            far[key] = far[key].view(128, 32, 4, 6)[..., 1:5].flatten(1)
            near[key] = shrink(near[key])
        ck.update(model=narrow.state_dict(), config=narrow.config)
        ck["init"] = ck["init"].replace("/", "\\")  # Windows'ta alınmış eski kayıt
        old = os.path.join(run, "narrow.pt")
        torch.save(ck, old)
        second = ppo.Trainer(ppo.parse(argv[:3] + ["t2"] + argv[4:] + ["--from", old]))
        second.step()
        check("dar kayıttan devam", second.iter == 4 and second.net.config["grid"] == E.GRID
              and second.net.config["local"] == ppo.NEAR
              and os.path.exists(os.path.join(d, "t2", "log.csv")))


if __name__ == "__main__":
    torch.set_num_threads(4)
    test_gae()
    test_terms()
    test_embed_paths()
    test_widen()
    test_sharpen()
    test_mirror_obs()
    test_train_resume()
    print("ALL OK" if not failed else f"BAŞARISIZ: {failed}")
    sys.exit(1 if failed else 0)
