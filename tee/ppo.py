"""PPO eğitimi (Faz 9): taklit modelinden başlar, tee/env.py üzerinde pekiştirmeli öğrenme.

    python tee/ppo.py                     # runs/ppo/main/ altına; kesilirse aynı komut kaldığı yerden sürer
    python tee/ppo.py --hours 10          # 10 saat sonra kaydedip durur
    python tee/ppo.py --name deneme

Durdurmak: Ctrl+C (bu turu bitirip kaydeder; ikinci Ctrl+C hemen keser, en fazla bir tur kaybolur).
İzleme:    runs/ppo/main/report.html (tarayıcıda aç, kendini yeniler), log.csv, eval.csv

Çıktılar: last.pt (devam için), best.pt (doğrulama haritalarında en iyi), snap_*.pt (ara kopyalar).
Hepsi `model.load_policy` biçiminde: player.py, watch.py ve evaluate.py doğrudan okur.

Notlar
    * Donukken (vec[18]) seçilen aksiyonun etkisi yok: politika, entropi ve KL kayıplarına girmez.
    * Nişan yalnız hook boştayken hook'a basılırsa fiziği etkiler: log olasılığa yalnız o zaman girer.
    * Taklit modeline KL cezası (azalan) insan hareketlerini unutmayı yavaşlatır.
    * İlk WARMUP turda politika eğitilmez; yalnız değer başlığı (taklit politikası KL ile yerinde tutulur).
    * Kesilen bölümlerde (truncated) ödüle gamma * V(son gözlem) eklenir.
    * Aynalama: bölümlerin yarısında ajan haritayı sağ-sol ters görür (gözlem aynalanır, seçtiği aksiyon ortama
      geri aynalanır). Ölçümde aynalama yok.
    * --from eski/last.pt: yeni deneye eskisinden devam eder (ağ, iyileştirici, müfredat).
    * Kayıttaki ağın görüşü ya da keskin yakın çevresi küçükse ağırlıklar büyük ağa taşınır (model.widen,
      model.sharpen); deneyin kendi kaydından devam ederken de.
"""
import argparse
import csv
import os
import shutil
import signal
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.append(os.path.join(HERE, "tools"))

import env as E  # noqa: E402
import evaluate as EV  # noqa: E402
import train_report  # noqa: E402
import bc  # noqa: E402
from dataset import ROOT, list_demos  # noqa: E402
from model import (Policy, memorize, load_policy, near_tensor, save_policy, sharpen, tensors, widen,  # noqa: E402
                   widen_tensor)

RUNS = os.path.join(ROOT, "runs", "ppo")
INIT = os.path.join(ROOT, "runs", "bc", "main", "best.pt")

VALUE_SCALE = 5.0   # değer başlığının çıktısı bu katsayıyla getiri birimine çevrilir
AIM_ENT = 0.5       # nişan entropisinin / KL'sinin ağırlığı (32 seçenek, ötekileri bastırmasın)
NEAR = 17           # tam ayrıntıyla görülen yakın çevre [tile]; 9 iken hızlı giderken ~0,2 sn'lik yol

LOG_FIELDS = ("iter", "decisions", "hours", "sps", "episodes", "return", "tiles", "finish", "freeze_end", "stall",
              "from_start_finish", "frozen_frac", "active_maps", "level", "entropy", "kl_bc", "approx_kl",
              "clipfrac", "value_loss", "explained_var", "kl_coef", "epochs")
EVAL_FIELDS = ("iter", "decisions", "hours", "split", "tiles_median", "tiles_mean", "over40", "over100",
               "finishes", "starts", "start_frac")


# ---------------------------------------------------------------- hesaplar
def gae(reward, value, done, last_value, gamma, lam):
    """reward, value, done [T, n]; last_value [n] -> avantaj [T, n]."""
    adv = np.zeros_like(reward)
    acc = np.zeros(reward.shape[1], reward.dtype)
    nxt = last_value
    for t in range(len(reward) - 1, -1, -1):
        alive = 1.0 - done[t]
        delta = reward[t] + gamma * nxt * alive - value[t]
        acc = delta + gamma * lam * alive * acc
        adv[t] = acc
        nxt = value[t]
    return adv


def policy_terms(logits, action, vec, teacher=None):
    """(log olasılık, entropi, öğretmene KL, aktif) — hepsi [n].

    aktif = donuk değil. KL = KL(öğretmen || politika); teacher: [n, sum(heads)] logit ya da None.
    """
    active = vec[:, 18] < 0.5
    idle = vec[:, 4] > 0.5
    logp = [F.log_softmax(l, dim=1) for l in logits]
    chosen = [logp[k].gather(1, action[:, k:k + 1])[:, 0] for k in range(4)]
    aim_used = idle & (action[:, 2] == 1)
    total = chosen[0] + chosen[1] + chosen[2] + torch.where(aim_used, chosen[3], torch.zeros_like(chosen[3]))
    weight = (1.0, 1.0, 1.0, AIM_ENT * idle)
    ent = sum(-(l.exp() * l).sum(1) * w for l, w in zip(logp, weight))
    kl = torch.zeros_like(total)
    if teacher is not None:
        parts = torch.split(teacher, [l.shape[1] for l in logp], dim=1)
        for l, t, w in zip(logp, parts, weight):
            t = F.log_softmax(t, dim=1)
            kl = kl + (t.exp() * (t - l)).sum(1) * w
    return total, ent, kl, active


def masked_mean(x, mask):
    return (x * mask).sum() / mask.sum().clamp(min=1)


def mirror_obs(obs, flags):
    """flags işaretli tee'lerin gözlemi sağ-sol aynalanmış kopya."""
    grid, vec = obs["grid"].copy(), obs["vec"].copy()
    if flags.any():
        grid[flags], vec[flags], _ = E.mirror(grid[flags], vec[flags], np.zeros((int(flags.sum()), 4), np.int64))
    return {"grid": grid, "vec": vec}


def sample(logits):
    return torch.stack([torch.multinomial(torch.softmax(l, dim=1), 1)[:, 0] for l in logits], dim=1)


# ---------------------------------------------------------------- eğitim
class Trainer:
    def __init__(self, args):
        self.args = args
        self.dir = os.path.join(args.out, args.name)
        os.makedirs(self.dir, exist_ok=True)
        self.last = os.path.join(self.dir, "last.pt")
        ck = torch.load(self.last, map_location="cpu", weights_only=True) if os.path.exists(self.last) else None
        source = None  # başka bir deneyden devam
        if ck is None and args.source:
            source = os.path.abspath(args.source)
            ck = torch.load(source, map_location="cpu", weights_only=True)

        torch.manual_seed(args.seed + (ck["iter"] if ck else 0))
        name = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(name)  # ortam her zaman CPU'da; ağ burada
        print("ağ:", name if name == "cpu" else f"{name} ({torch.cuda.get_device_name()})")
        self.bank = E.MapBank.load("train", limit=args.maps, only=args.only.split(",") if args.only else None)
        self.hist = max(args.memory, ck["config"].get("hist", 0) if ck else 0)
        self.env = E.TeeEnv(self.bank, args.envs, seed=args.seed + (ck["iter"] if ck else 0), late=args.late,
                            hist=self.hist)
        # kayıt Windows ile Linux (Colab) arasında taşınabilsin: yol ayracı hep "/"
        self.init = (ck["init"] if ck else os.path.relpath(args.init, ROOT)).replace("\\", "/")
        init = os.path.join(ROOT, self.init)
        self.net = self._wide(load_policy(init)).train().to(self.device)
        self.teacher = self._wide(load_policy(init)).eval().to(self.device)
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        with torch.no_grad():  # BC değer başlığını eğitmedi: sıfırdan başlasın
            self.net.value.weight *= 0.01
            self.net.value.bias.zero_()
        self.opt = torch.optim.Adam(self.net.parameters(), lr=args.lr, eps=1e-5)
        self.iter, self.decisions, self.hours, self.best = 0, 0, 0.0, -1.0
        self.next_eval, self.next_snap = 0, args.snap_every

        if ck:
            cur = {k: v.numpy() for k, v in ck["curriculum"].items()}
            subset = ck["maps"] != self.bank.names
            if subset:  # yeni deney eskisinin haritalarını ad ile eşler (sıra/sayı değişmiş olabilir); yeni haritalar sıfırdan
                assert source, "eğitim haritaları değişmiş; yeni --name ile başla"
                where = {n: i for i, n in enumerate(ck["maps"])}
                common = sum(n in where for n in self.bank.names)
                assert args.only or common >= 0.9 * len(self.bank.names), "haritaların çoğu eski deneyle ortak değil"
                fresh = self.env.curriculum.state_dict()
                for k in ("level", "rate", "tries", "mastery"):
                    if k in cur:
                        for j, n in enumerate(self.bank.names):
                            if n in where:
                                fresh[k][j] = cur[k][where[n]]
                fresh.update(active=len(self.bank.names), episodes=0, last_grow=0)
                cur = fresh
            saved = self._load_net(ck)
            self.net.load_state_dict(saved["model"])
            self.opt.load_state_dict(saved["opt"])
            for g in self.opt.param_groups:
                g["lr"] = args.lr
            self.env.curriculum.load_state_dict(cur)
            self.iter, self.decisions = ck["iter"], ck["decisions"]
            self.hours, self.best = ck["hours"], ck["best"]
            self.next_eval, self.next_snap = ck["next_eval"], ck["next_snap"]
            if source:  # grafikler kesintisiz sürsün; "en iyi" ve ilk ölçüm baştan
                self.best, self.next_eval = -1.0, self.decisions
                for name in ("log.csv", "eval.csv"):
                    path = os.path.join(os.path.dirname(source), name)
                    if os.path.exists(path) and not subset:
                        shutil.copyfile(path, os.path.join(self.dir, name))
            for name in ("log.csv", "eval.csv"):  # kayıttan sonra yazılmış satırlar tekrarlanmasın
                self._truncate_log(os.path.join(self.dir, name), self.iter)
            print(f"{source or self.last} yüklendi: {self.iter}. tur, {self.decisions / 1e6:.1f} milyon karar")
        else:
            print(f"yeni eğitim: {self.init} ile başlıyor")

        if args.start_only:
            cu = self.env.curriculum
            cu.start_only, cu.level[:] = True, cu.top
        self.demo = None
        if args.bc_weight > 0:  # insan demoları RL sırasında da taklit kaybıyla sürer
            self.demo = bc.Samples(self.bank, list_demos("train"), keep=set(self.bank.names))
            self.demo_rng = np.random.default_rng(args.seed + 7)
            print(f"insan taklidi: {len(self.demo):,} örnek, ağırlık {args.bc_weight}, adım başına {args.bc_batch}")

        self.eval_sets = []
        if args.eval_every:
            self.eval_sets = [("val", E.MapBank.load("val"), 8), ("train", E.MapBank.load("train", limit=30), 4)]
        self.flip = self.env.rng.random(args.envs) < args.mirror
        self.obs = mirror_obs(self.env.reset(), self.flip)

        T, n = args.steps, args.envs
        self.grid = np.zeros((T, n, *E.GRID), np.uint8)
        self.vec = np.zeros((T, n, E.VEC_DIM + self.hist * E.HIST_SLOT), np.float32)
        self.action = np.zeros((T, n, 4), np.int64)
        self.logp, self.value, self.reward, self.done = (np.zeros((T, n), np.float32) for _ in range(4))

    def _forward(self, obs):
        grid, vec = (t.to(self.device) for t in tensors(obs))
        return self.net(grid, vec), vec

    def _wide(self, net):
        if net.config["grid"] != E.GRID:
            net = widen(net, E.GRID)
        net = net if net.config["local"] >= NEAR else sharpen(net, NEAR)
        return memorize(net, self.hist)

    def _load_net(self, ck):
        """Kayıttaki ağ ve iyileştirici durumu; kaydın görüşü küçükse genişletilir."""
        old = Policy(**ck["config"])
        grid, local = tuple(old.config["grid"]), old.config["local"]
        if grid == E.GRID and local >= NEAR and old.config.get("hist", 0) >= self.hist:
            return ck
        old.load_state_dict(ck["model"])
        names = [n for n, _ in old.named_parameters()]

        def moments(name):
            return ck["opt"]["state"].get(names.index(name), {})

        if grid != E.GRID:
            state = moments("far.0.weight")
            for key in ("exp_avg", "exp_avg_sq"):
                if key in state:
                    state[key] = widen_tensor(state[key], old, E.GRID)
            print(f"görüş {grid} -> {E.GRID}: ağırlıklar taşındı")
        if local < NEAR:
            state = moments("near.0.weight")
            if "exp_avg" in state:
                state["exp_avg"] = near_tensor(state["exp_avg"], old, NEAR)
                # yeni ağırlıkların adım boyu eskilerinki gibi olsun: sıfır bırakılırsa Adam'ın ilk adımı çok büyür
                sq = state["exp_avg_sq"]
                state["exp_avg_sq"] = near_tensor(sq, old, NEAR, fill=sq.mean(dim=1))
            print(f"keskin yakın çevre {local} -> {NEAR}: ağırlıklar taşındı")
        if old.config.get("hist", 0) < self.hist:
            state = moments("trunk.0.weight")
            extra = (self.hist - old.config.get("hist", 0)) * E.HIST_SLOT
            for key in ("exp_avg", "exp_avg_sq"):
                if key in state:
                    fill = state[key].mean() if key == "exp_avg_sq" else 0.0
                    state[key] = torch.cat([state[key], state[key].new_full((state[key].shape[0], extra), float(fill))], 1)
            print(f"hafıza: son {self.hist} karar gözleme eklendi")
        return {**ck, "model": self._wide(old).state_dict()}

    @staticmethod
    def _truncate_log(path, last_iter):
        if not os.path.exists(path):
            return
        with open(path, encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
        keep = rows[:1] + [r for r in rows[1:] if r and int(r[0]) <= last_iter]
        if len(keep) != len(rows):
            with open(path, "w", encoding="utf-8", newline="") as f:
                csv.writer(f).writerows(keep)

    def _append(self, name, fields, row):
        path = os.path.join(self.dir, name)
        new = not os.path.exists(path)
        with open(path, "a", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(fields)
            w.writerow([f"{row[k]:.6g}" if isinstance(row[k], float) else row[k] for k in fields])

    # ------------------------------------------------------------ veri toplama
    def collect(self):
        episodes = []
        with torch.inference_mode():
            for t in range(self.args.steps):
                obs = self.obs
                (logits, value), vec = self._forward(obs)
                action = sample(logits)
                self.grid[t], self.vec[t] = obs["grid"], obs["vec"]
                self.action[t] = action.cpu().numpy()  # ajanın gördüğü (aynalı olabilen) çerçevede
                self.logp[t] = policy_terms(logits, action, vec)[0].cpu().numpy()
                self.value[t] = value.cpu().numpy() * VALUE_SCALE
                real = self.action[t].copy()
                real[self.flip] = E.mirror_action(real[self.flip])
                next_obs, reward, done, info = self.env.step(real)
                if info["truncated"].any():
                    last_obs = mirror_obs(info["final_obs"], self.flip[info["truncated"]])
                    final = self._forward(last_obs)[0][1].cpu().numpy() * VALUE_SCALE
                    reward[info["truncated"]] += self.args.gamma * final
                self.reward[t], self.done[t] = reward, done
                # yeni başlayan bölümlerde aynalama yeniden çekilir
                self.flip[done] = self.env.rng.random(int(done.sum())) < self.args.mirror
                self.obs = mirror_obs(next_obs, self.flip)
                episodes += info["episodes"]
            last_value = self._forward(self.obs)[0][1].cpu().numpy() * VALUE_SCALE
        return episodes, last_value

    def teacher_logits(self, grid, vec, chunk=4096):
        out = []
        with torch.no_grad():
            for a in range(0, len(grid), chunk):
                with torch.inference_mode():
                    logits = self.teacher(grid[a:a + chunk].long(), vec[a:a + chunk])[0]
                    out.append(torch.cat(logits, dim=1).cpu().numpy())
        return torch.from_numpy(np.concatenate(out)).to(self.device)

    # ------------------------------------------------------------ güncelleme
    def kl_coef(self):
        a = self.args
        return a.kl_start + (a.kl_end - a.kl_start) * min(1.0, self.decisions / a.kl_decay)

    def update(self, last_value):
        args = self.args
        adv = gae(self.reward, self.value, self.done, last_value.astype(np.float32), args.gamma, args.lam)
        ret = adv + self.value
        var = float(ret.var())
        explained = 1.0 - float((ret - self.value).var()) / var if var > 1e-8 else 0.0

        dev = self.device
        grid = torch.from_numpy(self.grid).flatten(0, 1).to(dev)
        vec = torch.from_numpy(self.vec).flatten(0, 1).to(dev)
        action = torch.from_numpy(self.action).flatten(0, 1).to(dev)
        old = torch.from_numpy(self.logp).flatten().to(dev)
        adv = torch.from_numpy(adv).flatten().to(dev)
        ret = torch.from_numpy(ret).flatten().to(dev)
        teacher = self.teacher_logits(grid, vec)

        warmup = self.iter < args.warmup
        kl_coef = 1.0 if warmup else self.kl_coef()
        N, mb = len(old), min(args.minibatch, len(old))
        stats = torch.zeros(5, device=dev)  # entropi, kl_bc, approx_kl, clipfrac, değer kaybı
        bc_sum = torch.zeros((), device=dev)
        count, epochs = 0, 0
        for _ in range(args.epochs):
            perm = torch.randperm(N, device=dev)
            drift = []
            for a in range(0, N - mb + 1, mb):
                i = perm[a:a + mb]
                logits, value = self.net(grid[i].long(), vec[i])
                logp, ent, kl, active = policy_terms(logits, action[i], vec[i], teacher[i])
                w = active.float()
                x = adv[i]
                mean = masked_mean(x, w)
                x = (x - mean) / (masked_mean((x - mean) ** 2, w).sqrt() + 1e-5)
                ratio = torch.exp(logp - old[i])
                vloss = 0.5 * ((value - ret[i] / VALUE_SCALE) ** 2).mean()
                loss = args.vf_coef * vloss + kl_coef * masked_mean(kl, w)
                if self.demo is not None:
                    j = self.demo_rng.integers(0, len(self.demo), args.bc_batch)
                    dg, dv, dl, da = (t.to(dev) for t in self.demo.batch(j, self.demo_rng))
                    bl = sum(bc.losses(self.net(dg, dv)[0], dl, da))
                    loss = loss + args.bc_weight * bl
                    bc_sum += bl.detach()
                if not warmup:
                    pg = -torch.min(ratio * x, ratio.clamp(1 - args.clip, 1 + args.clip) * x)
                    loss = loss + masked_mean(pg, w) - args.ent_coef * masked_mean(ent, w)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.opt.step()
                with torch.no_grad():
                    d = masked_mean(ratio - 1 - (logp - old[i]), w)
                    clipped = masked_mean(((ratio - 1).abs() > args.clip).float(), w)
                    stats += torch.stack([masked_mean(ent, w), masked_mean(kl, w), d, clipped, vloss.detach()])
                drift.append(d)
                count += 1
            epochs += 1
            if not warmup and float(torch.stack(drift).mean()) > args.target_kl:
                break
        stats = stats.cpu() / max(count, 1)
        return dict(zip(("entropy", "kl_bc", "approx_kl", "clipfrac", "value_loss"), map(float, stats)),
                    explained_var=explained, kl_coef=float(kl_coef), epochs=epochs, bc_loss=float(bc_sum) / max(count, 1))

    # ------------------------------------------------------------ ölçüm / kayıt
    def evaluate(self):
        score = None
        for split, bank, per_map in self.eval_sets:
            with torch.random.fork_rng():
                torch.manual_seed(0)
                eps = EV.run(bank, lambda o: self.net.act(o, 1.0), per_map, hist=self.hist)
            tiles = np.array([e["tiles"] for e in eps])
            start = [e["tiles"] / max(e["total"], 1) for e in eps if e["from_start"]]
            row = {"iter": self.iter, "decisions": self.decisions, "hours": self.hours, "split": split,
                   "tiles_median": float(np.median(tiles)), "tiles_mean": float(tiles.mean()),
                   "over40": float((tiles >= 40).mean()), "over100": float((tiles >= 100).mean()),
                   "finishes": sum(e["finished"] for e in eps), "starts": len(eps),
                   "start_frac": float(np.median(start))}
            self._append("eval.csv", EVAL_FIELDS, row)
            print(f"  ölçüm {split:5s}: ilerleme medyan {row['tiles_median']:.0f} ort {row['tiles_mean']:.0f} tile, "
                  f"40+ %{100 * row['over40']:.0f}, bitiş {row['finishes']}/{row['starts']}, "
                  f"start'tan medyan %{100 * row['start_frac']:.1f}", flush=True)
            if split == "val":
                score = row["tiles_mean"]
        if score is not None and score > self.best:
            self.best = score
            self._save_policy("best.pt", score=score)

    def _save_policy(self, name, path=None, **extra):
        path = path or os.path.join(self.dir, name)
        save_policy(self.net, path + ".tmp", iter=self.iter, decisions=self.decisions, **extra)
        for attempt in range(10):  # Windows: dosya o an okunuyorsa kısa süre kilitli olabilir
            try:
                os.replace(path + ".tmp", path)
                return
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.5)

    def save(self):
        cur = {k: torch.as_tensor(np.asarray(v)) for k, v in self.env.curriculum.state_dict().items()}
        self._save_policy("last.pt", opt=self.opt.state_dict(), curriculum=cur, hours=self.hours, best=self.best,
                          init=self.init, maps=self.bank.names, next_eval=self.next_eval, next_snap=self.next_snap)

    # ------------------------------------------------------------ döngü
    def step(self):
        """Bir tur: veri topla, güncelle, günlüğe yaz."""
        t0 = time.time()
        episodes, last_value = self.collect()
        u = self.update(last_value)
        sec = time.time() - t0
        self.iter += 1
        batch = self.args.steps * self.args.envs
        self.decisions += batch
        self.hours += sec / 3600

        n = len(episodes)
        cur = self.env.curriculum

        def share(*reasons):
            return sum(e["reason"] in reasons for e in episodes) / n if n else 0.0

        row = {"iter": self.iter, "decisions": self.decisions, "hours": self.hours, "sps": batch / sec,
               "episodes": n, "return": float(np.mean([e["return"] for e in episodes])) if n else 0.0,
               "tiles": float(np.mean([e["tiles"] for e in episodes])) if n else 0.0,
               "finish": share("finish"), "freeze_end": share("stuck", "death", "tele"),
               "stall": share("stall", "timeout"),
               "from_start_finish": sum(e["finished"] and e["from_start"] for e in episodes),
               "frozen_frac": float((self.vec[..., 18] > 0.5).mean()), "active_maps": int(cur.active),
               "level": float(cur.fraction()[:cur.active].mean()), **u}
        self._append("log.csv", LOG_FIELDS, row)
        return row

    def run(self):
        args = self.args
        stop = []

        def on_sigint(*_):
            if stop:
                raise KeyboardInterrupt
            stop.append(True)
            print("durduruluyor: bu tur bitince kaydedilecek (hemen kesmek için tekrar Ctrl+C)", flush=True)

        previous = signal.signal(signal.SIGINT, on_sigint)
        started = time.time()
        try:
            if self.eval_sets and self.decisions >= self.next_eval:
                self.evaluate()
                self.next_eval = self.decisions + args.eval_every
                self.save()
            while not stop:
                if args.decisions and self.decisions >= args.decisions:
                    break
                if args.hours and time.time() - started >= args.hours * 3600:
                    break
                r = self.step()
                print(f"tur {r['iter']:5d} | {r['decisions'] / 1e6:7.2f}M | {r['sps']:5.0f} karar/sn | "
                      f"bölüm {r['episodes']:4d} getiri {r['return']:6.2f} tile {r['tiles']:5.1f} "
                      f"bitiş %{100 * r['finish']:4.1f} freeze %{100 * r['freeze_end']:4.1f} | "
                      f"harita {r['active_maps']:3d} seviye %{100 * r['level']:4.1f} | H {r['entropy']:.2f} "
                      f"KL(bc) {r['kl_bc']:.3f} EV {r['explained_var']:.2f}"
                      + (f" BC {r['bc_loss']:.2f}" if self.demo is not None else ""), flush=True)
                if self.eval_sets and self.decisions >= self.next_eval:
                    self.evaluate()
                    self.next_eval = self.decisions + args.eval_every
                if args.snap_every and self.decisions >= self.next_snap:
                    self._save_policy(f"snap_{self.decisions // 1_000_000:05d}M.pt")
                    self.next_snap += args.snap_every
                self.save()
                try:
                    train_report.write(self.dir)
                except OSError as e:  # grafik yazılamaması eğitimi durdurmasın
                    print(f"  rapor yazılamadı: {e}")
        finally:
            signal.signal(signal.SIGINT, previous)
        self.save()
        print(f"kaydedildi: {self.last} ({self.decisions / 1e6:.2f} milyon karar, {self.hours:.2f} saat)")


def keep_awake():
    """Eğitim sürerken Windows kendiliğinden uykuya geçmesin (süreç bitince etkisi kalkar)."""
    if os.name == "nt":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


class Both:
    """Çıktıyı hem ekrana hem train.txt'ye yazar."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            try:
                s.write(text)
            except UnicodeEncodeError:  # Türkçe karakter basamayan konsol
                s.write(text.encode("ascii", "replace").decode())
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main")
    ap.add_argument("--out", default=RUNS)
    ap.add_argument("--init", default=INIT, help="yalnız yeni eğitimde: başlangıç politikası")
    ap.add_argument("--from", dest="source", default=None, help="yalnız yeni deneyde: bu last.pt'den devam et")
    ap.add_argument("--mirror", type=float, default=0.5, help="aynalı oynanan bölümlerin payı")
    ap.add_argument("--hours", type=float, default=0, help="bu kadar saat sonra dur (0: durma)")
    ap.add_argument("--decisions", type=int, default=0, help="toplam bu kadar karara ulaşınca dur (0: durma)")
    ap.add_argument("--maps", type=int, default=None, help="en kolay N eğitim haritası (deneme için)")
    ap.add_argument("--only", default=None, help="yalnız bu eğitim haritaları (virgülle; deney için)")
    ap.add_argument("--start-only", action="store_true", help="hep gerçek start'tan, haritalar eşit sıklıkta (deney)")
    ap.add_argument("--late", type=float, default=0.0, help="ilerleme ödülü yol boyunca artar: 0 = sabit, 2 = sondaki tile baştakinin 3 katı")
    ap.add_argument("--bc-weight", type=float, default=0.0, help="RL sürerken insan demolarını taklit kaybının ağırlığı (0: yok)")
    ap.add_argument("--bc-batch", type=int, default=256, help="güncelleme adımı başına demo örneği")
    ap.add_argument("--memory", type=int, default=0, help="gözleme son N kararın hızı ve aksiyonu eklenir (hafıza)")
    ap.add_argument("--envs", type=int, default=512)
    ap.add_argument("--steps", type=int, default=128, help="tur başına tee başına karar")
    ap.add_argument("--minibatch", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--target-kl", type=float, default=0.03)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.005)
    ap.add_argument("--kl-start", type=float, default=0.1, help="taklit modeline KL cezası")
    ap.add_argument("--kl-end", type=float, default=0.005)
    ap.add_argument("--kl-decay", type=float, default=50e6, help="bu kadar kararda kl-end'e iner")
    ap.add_argument("--warmup", type=int, default=8, help="yalnız değer eğitilen ilk tur sayısı")
    ap.add_argument("--eval-every", type=int, default=3_000_000, help="karar; 0: ölçme")
    ap.add_argument("--snap-every", type=int, default=25_000_000, help="karar; 0: ara kopya yok")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="auto", help="auto, cpu ya da cuda")
    ap.add_argument("--seed", type=int, default=1)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    torch.set_num_threads(args.threads)
    keep_awake()
    os.makedirs(os.path.join(args.out, args.name), exist_ok=True)
    with open(os.path.join(args.out, args.name, "train.txt"), "a", encoding="utf-8") as log:
        screen = sys.stdout
        sys.stdout = Both(screen, log)
        try:
            Trainer(args).run()
        finally:
            sys.stdout = screen


if __name__ == "__main__":
    main()
