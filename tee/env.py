"""Vektörize RL ortamı (Faz 7). Her tee kendi haritasında, tek bir TeeBatch içinde.

    from env import TeeEnv, MapBank
    bank = MapBank.load("train")                 # zorluk sırasında; test/val haritaları girmez
    env = TeeEnv(bank, n=512)
    obs = env.reset()                            # {"grid": uint8 [n, 25, 47], "vec": float32 [n, VEC_DIM]}
    obs, reward, done, info = env.step(action)   # action int [n, 4]: yön 0..2, zıplama, hook, nişan 0..31

Değerlendirme (demo verisi kullanılmaz, gerçek start'tan):
    bank = MapBank.load("test", demo=False)
    env = TeeEnv(bank, n=len(bank), curriculum=False)

Gözlem
    grid  tee merkezli tile kategorisi ızgarası (one-hot model tarafında yapılır, bkz. teesim.CAT)
    vec   `features()`: hız, hook, zıplama, freeze, tile içi konum ve bitişe doğru yön (yalnız mesafe alanından)
    Aynı fonksiyonlar veri setindeki durumlarda da çalışır: `bank.observe(map_id, state)`.

Ödül
    + PROGRESS * (kalan yolun şimdiye kadarki en iyisindeki iyileşme, tile). Donukken sayılmaz; freeze'den geçip
      kurtulunursa kurtulunca sayılır. Geri gidip dönmek ödül kazandırmaz da kaybettirmez de.
    + FINISH bitişte, - FAIL ölüm / kurtulunamayan freeze / ceza ışınlanmasında, - TIME her kararda.

Bölüm sonu
    info["terminated"]  finish, death, stuck (freeze), tele (yoldan geriye ışınlanma)
    info["truncated"]   STALL_SEC boyunca ilerleme yok ya da MAX_SEC doldu; info["final_obs"] bu tee'lerin
                        sıfırlanmadan önceki gözlemi (PPO değer tahmini için), sırası np.nonzero(truncated).
    done olan tee'ler aynı adımda sıfırlanır; dönen obs yeni bölümündür.

Müfredat (`Curriculum`): her haritada başlangıç noktası finish'e yakından geriye kayar, en sonda gerçek start;
haritalar kolaydan zora açılır. Ara başarıdaki haritalar, hep ya da hiç başarılanlardan daha sık oynanır.
"""
import csv
import os

import numpy as np

from dataset import PROCESSED, ROOT, crop_obs, split_of
from mapio import load_processed, to_teemap
from progress import GROUND_MOTION, Progress, PathTracker, _hazards, lookup
from teesim import CAT, HOOK_FLYING, HOOK_GRABBED, HOOK_IDLE, S, TeeBatch

PROGRESS_DIR = os.path.join(ROOT, "data", "maps", "progress")
REPORT = os.path.join(ROOT, "data", "maps", "report.csv")

TICK_HZ = 50
REPEAT = 2          # karar başına tick (ölçüm: tee/tools/measure_actions.py)
N_AIM = 32
GRID = (25, 47)     # yükseklik, genişlik [tile]; DDNet 16:9 varsayılan görüşü ~45x25. Hook menzili ~12 tile
AHEAD = (8, 32)     # bitişe doğru yön: mesafe alanında bu kadar adım sonrası

PROGRESS = 0.1      # tile başına
FINISH = 10.0
FAIL = 1.0
TIME = 0.002        # karar başına

STALL_SEC = 15.0
MAX_SEC = 120.0
STUCK_STILL_TICKS = 25     # freeze tile'ında donuk ve kıpırtısız
STUCK_FROZEN_TICKS = 250   # kesintisiz donuk
TELE_OFF = 5.0             # ışınlanma sonrası yoldan bu kadar uzaksa ceza ışınlanması [tile]
TELE_BACK = 20.0           # demosuz haritada: ışınlanma kalan yolu bu kadar artırdıysa
HOOK_SPEED = (7925, 8075)  # KoG'un hook_fire_speed aralığı (*100), bölüm başına rastgele

REASONS = ("finish", "death", "stuck", "tele", "stall", "timeout")
# ölçümü bozan val haritaları. Koggers: spawn ile start çizgisi arası ~157 tile ve insan yolu orayı kapsamıyor
VAL_SKIP = ("Koggers_307bd6bc",)


# ---------------------------------------------------------------- aksiyon
def aim_vectors(n_aim=N_AIM):
    a = np.arange(n_aim) * (2 * np.pi / n_aim)
    return np.round(np.stack([np.cos(a), np.sin(a)], axis=1) * 1000).astype(np.int32)


def decode_action(action, n_aim=N_AIM):
    """[n, 4] (yön 0..2, zıplama, hook, nişan) -> TeeBatch girdisi [n, 5]."""
    a = np.asarray(action)
    out = np.empty((len(a), 5), np.int32)
    out[:, 0] = a[:, 0] - 1
    out[:, 1:3] = aim_vectors(n_aim)[a[:, 3]]
    out[:, 3] = a[:, 1]
    out[:, 4] = a[:, 2]
    return out


def encode_action(inputs, n_aim=N_AIM):
    """TeeBatch girdisi / veri seti action [n, 5] -> [n, 4] (taklit öğrenme etiketi)."""
    x = np.asarray(inputs)
    aim = np.round(np.arctan2(x[:, 2], x[:, 1]) / (2 * np.pi / n_aim)).astype(np.int64) % n_aim
    return np.stack([x[:, 0] + 1, x[:, 3] != 0, x[:, 4] != 0, aim], axis=1).astype(np.int64)


# ---------------------------------------------------------------- gözlem
def ahead_field(m, dist):
    """int8 [h, w, 2*len(AHEAD)]: her hücreden mesafe alanında k adım inince varılan yer (dx, dy)."""
    h, w = dist.shape
    _, freeze = _hazards(m)
    # freeze hücresine ancak başka iniş yoksa girilir
    score = np.where(freeze, dist + 1000.0, dist)
    pad = np.pad(score.astype(np.float64), 1, constant_values=np.inf)
    here = pad[1:-1, 1:-1]
    open_ = np.isfinite(pad)
    best = here.copy()
    step = np.zeros((h, w), np.int64)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        v = pad[1 + dy:h + 1 + dy, 1 + dx:w + 1 + dx].copy()
        if dy and dx:  # köşe kesme yok
            v[~(open_[1 + dy:h + 1 + dy, 1:-1] & open_[1:-1, 1 + dx:w + 1 + dx])] = np.inf
        with np.errstate(invalid="ignore"):
            use = v < best
        best = np.where(use, v, best)
        step = np.where(use, dy * w + dx, step)
    start = np.arange(h * w)
    nxt = start + step.ravel()
    cur, done, out = start, 0, []
    for k in AHEAD:
        for _ in range(k - done):
            cur = nxt[cur]
        done = k
        out += [cur % w - start % w, cur // w - start // w]
    return np.stack(out, axis=1).astype(np.int8).reshape(h, w, -1)


VEC_DIM = 24 + 2 * len(AHEAD)
HIST_SLOT = 7  # geçmiş karar başına: hız x, hız y, yön, zıplama, hook, nişan cos, nişan sin (hepsi karardan ÖNCEKİ durum + o karardaki aksiyon)


def features(state, ahead):
    """state float32 [n, S.DIM] ve ahead int8 [n, 2*len(AHEAD)] -> float32 [n, VEC_DIM].

    Harita konumu, süre ve yarış bayrakları bilerek yok.
    """
    st = np.asarray(state, np.float32)
    n = len(st)
    out = np.zeros((n, VEC_DIM), np.float32)
    pos = st[:, [S.POS_X, S.POS_Y]]
    out[:, 0:2] = np.mod(pos, 32) / 16 - 1
    out[:, 2:4] = np.clip(st[:, [S.VEL_X, S.VEL_Y]] / 15, -4, 4)
    hs = st[:, S.HOOK_STATE]
    out[:, 4] = hs == HOOK_IDLE
    out[:, 5] = hs == HOOK_FLYING
    out[:, 6] = hs == HOOK_GRABBED
    out[:, 7] = (hs != HOOK_IDLE) & (hs != HOOK_FLYING) & (hs != HOOK_GRABBED)  # geri çekiliyor
    rope = (hs > 0)[:, None]
    out[:, 8:10] = np.where(rope, np.clip((st[:, [S.HOOK_X, S.HOOK_Y]] - pos) / 380, -2, 2), 0)
    out[:, 10] = np.where(hs == HOOK_GRABBED, np.clip(st[:, S.HOOK_TICK] / 62.5, 0, 1), 0)
    jumped = st[:, S.JUMPED].astype(np.int32)
    out[:, 11] = (jumped & 1) != 0
    out[:, 12] = (jumped & 2) != 0
    out[:, 13] = np.clip(st[:, S.JUMPS] - 1 - st[:, S.JUMPED_TOTAL], 0, 4) / 2
    out[:, 14] = st[:, S.GROUNDED]
    out[:, 15] = st[:, S.FREEZE_TIME] / 150
    out[:, 16] = st[:, S.DEEP_FROZEN]
    out[:, 17] = st[:, S.LIVE_FROZEN]
    out[:, 18] = (st[:, S.FREEZE_TIME] > 0) | (st[:, S.DEEP_FROZEN] > 0)
    out[:, 19] = st[:, S.ENDLESS_HOOK]
    out[:, 20] = st[:, S.ENDLESS_JUMP]
    out[:, 21] = st[:, S.COLLIDING] == 1
    out[:, 22] = st[:, S.COLLIDING] == 2
    out[:, 23] = st[:, S.JUMPS] / 2
    out[:, 24:] = np.asarray(ahead, np.float32) / np.repeat(np.array(AHEAD, np.float32), 2)
    return out


# ---------------------------------------------------------------- yatay aynalama (veri artırma)
def mirror_action(action, n_aim=N_AIM):
    """[n, 4] aksiyonun sağ-sol aynası (kopya)."""
    a = action.copy()
    a[:, 0] = 2 - a[:, 0]
    a[:, 3] = (n_aim // 2 - a[:, 3]) % n_aim
    return a


def mirror(grid, vec, action, n_aim=N_AIM):
    """Gözlem ve aksiyonun sağ-sol aynası: (grid [n, h, w], vec [n, VEC_DIM], action [n, 4]) kopyaları."""
    grid = np.ascontiguousarray(grid[:, :, ::-1])
    v = vec.copy()
    v[:, 0] = np.where(v[:, 0] > -1, -v[:, 0], -1)  # tile içi x
    v[:, [2, 8]] *= -1                               # vel_x, hook x
    v[:, [21, 22]] = v[:, [22, 21]]                  # çarpılan duvar
    v[:, 24:VEC_DIM:2] *= -1                         # bitiş yönü x
    if v.shape[1] > VEC_DIM:                         # geçmiş (hafıza): hız x, yön, nişan cos
        h = v[:, VEC_DIM:].reshape(len(v), -1, HIST_SLOT)
        h[:, :, [0, 2, 5]] *= -1
        v[:, VEC_DIM:] = h.reshape(len(v), -1)
    return grid, v, mirror_action(action, n_aim)


# ---------------------------------------------------------------- haritalar
def list_maps(split):
    """Bölmedeki harita anahtarları (Ad_crc), kolaydan zora."""
    with open(REPORT, encoding="utf-8-sig", newline="") as f:
        score = {os.path.splitext(r["dosya"])[0]: float(r["zorluk_puani"]) for r in csv.DictReader(f)}
    keys = [f[:-4] for f in os.listdir(PROCESSED) if f.endswith(".npz")]
    if split == "val":
        keys = [k for k in keys if k not in VAL_SKIP]
    return sorted((k for k in keys if split_of(k) == split), key=lambda k: (score.get(k, 1e9), k))


class MapBank:
    """Haritalar ve onların uç uça eklenmiş dizileri (tee başına harita vektörize sorgulanabilsin diye).

    entries: (ad, MapData, Progress) listesi, kolaydan zora. demo=False: insan yolu ve başlangıç noktaları
    kullanılmaz, ilerleme mesafe alanından.
    """

    def __init__(self, entries, demo=True):
        self.names, self.teemaps = [], []
        w, h, spawn, use_path = [], [], [], []
        dist, ahead, cats, total = [], [], [], []
        xy, rem, lo, hi = [], [], [], []
        starts, n_path = [], 0
        for name, m, p in entries:
            if not m.spawns:
                m.spawns = [(16.0, 16.0)]
            tm = to_teemap(m)
            self.names.append(name)
            total.append(p.demo_total if p.demo_total else p.dist_total)
            self.teemaps.append(tm)
            w.append(m.width)
            h.append(m.height)
            spawn.append(m.spawn)
            dist.append(np.asarray(p.dist_rem, np.float32).ravel())
            ahead.append(ahead_field(m, p.dist_rem).reshape(m.width * m.height, -1))
            cats.append(tm.categories.ravel())
            has = demo and p.path is not None
            use_path.append(has)
            path = np.asarray(p.path) if has else np.zeros((1, 2), np.int32)
            path_rem = np.asarray(p.path_rem) if has else np.zeros(1, np.float32)
            xy.append(path)
            rem.append(path_rem)
            lo.append(n_path)
            n_path += len(path_rem)
            hi.append(n_path)
            if demo and p.starts is not None and len(p.starts):
                idx = p.start_idx if has else np.zeros(len(p.starts), np.int64)
                starts.append((np.asarray(p.starts, np.float32), np.asarray(p.start_motion, np.int32),
                               np.asarray(idx, np.int64) + lo[-1]))
            else:
                starts.append((np.zeros((0, 2), np.float32), np.zeros((0, 8), np.int32), np.zeros(0, np.int64)))

        self.total = np.array(total)  # yolun toplam uzunluğu [tile]
        self.w, self.h = np.array(w, np.int64), np.array(h, np.int64)
        self.offset = np.concatenate([[0], np.cumsum(self.w * self.h)[:-1]]).astype(np.int64)
        self.spawn = np.array(spawn, np.float32)
        self.use_path = np.array(use_path)
        self.dist = np.concatenate(dist)
        self.ahead = np.concatenate(ahead)
        self.cats = np.concatenate(cats)
        self.path_lo, self.path_hi = np.array(lo, np.int64), np.array(hi, np.int64)
        self.tracker = PathTracker(np.concatenate(xy), np.concatenate(rem))
        self.tracker.linked[self.path_hi - 1] = False  # bir haritanın yolu ötekine bağlanmaz
        # başlangıç noktaları, finish'e yakından uzağa
        self.n_starts = np.array([len(s[0]) for s in starts], np.int64)
        self.start_lo = np.concatenate([[0], np.cumsum(self.n_starts)[:-1]]).astype(np.int64)
        self.start_pos = np.concatenate([s[0] for s in starts])
        self.start_motion = np.concatenate([s[1] for s in starts])
        self.start_idx = np.concatenate([s[2] for s in starts])

    @classmethod
    def load(cls, split="train", demo=True, limit=None, only=None):
        assert not (split == "test" and demo), "test haritalarının demo verisi kullanılmaz"

        def entries():
            keys = list_maps(split)
            if only is not None:  # yalnız adı verilen haritalar (crc'li ya da crc'siz)
                keys = [k for k in keys if k in only or k.rsplit("_", 1)[0] in only]
                assert len(keys) == len(only), f"{split} içinde bulunamayan ya da birden çok sürümlü harita: {keys}"
            for key in keys[:limit]:
                yield (key, load_processed(os.path.join(PROCESSED, f"{key}.npz")),
                       Progress.load(os.path.join(PROGRESS_DIR, f"{key}.npz")))

        return cls(entries(), demo=demo)

    @classmethod
    def load_keys(cls, keys):
        """Adı verilen haritalar, insan yolu ve başlangıç noktaları olmadan (oyun içi bot)."""
        return cls(((k, load_processed(os.path.join(PROCESSED, f"{k}.npz")),
                     Progress.load(os.path.join(PROGRESS_DIR, f"{k}.npz"))) for k in keys), demo=False)

    def __len__(self):
        return len(self.names)

    def cell(self, ids, pos):
        """Düz dizilerdeki hücre indeksi. ids [n], pos [n, 2] piksel."""
        cx = np.clip((pos[:, 0] // 32).astype(np.int64), 0, self.w[ids] - 1)
        cy = np.clip((pos[:, 1] // 32).astype(np.int64), 0, self.h[ids] - 1)
        return self.offset[ids] + cy * self.w[ids] + cx

    def observe(self, map_id, state, grid=GRID):
        """Tek haritadaki durumlardan (veri seti) gözlem; canlı ortamla aynı sonuç."""
        st = np.asarray(state, np.float32)
        pos = st[:, [S.POS_X, S.POS_Y]]
        ids = np.full(len(st), map_id)
        return {"grid": crop_obs(self.teemaps[map_id].categories, pos, *grid),
                "vec": features(st, self.ahead[self.cell(ids, pos)])}

    def remaining(self, ids, idx, pos):
        """(yol indeksi, kalan tile, yoldan uzaklık). Yolu olmayan haritada mesafe alanı, uzaklık 0."""
        j, rem, off = idx.copy(), np.zeros(len(ids)), np.zeros(len(ids))
        p = self.use_path[ids]
        if p.any():
            j[p], rem[p], off[p] = self.tracker.update(idx[p], pos[p, 0], pos[p, 1], self.path_lo[ids[p]],
                                                       self.path_hi[ids[p]], return_off=True)
        for m in np.unique(ids[~p]):
            sel = ~p & (ids == m)
            o, w, h = self.offset[m], self.w[m], self.h[m]
            rem[sel] = lookup(self.dist[o:o + w * h].reshape(h, w), pos[sel, 0], pos[sel, 1])
        return j, rem, off


# ---------------------------------------------------------------- müfredat
class Curriculum:
    """Harita başına başlangıç seviyesi, oynanma sıklığı ve açık harita sayısı.

    Seviye k < n_starts: k. başlangıç noktası (0 = finish'e en yakın); k = n_starts: gerçek start.
    Başarı: o başlangıçtan kalan yolu GOAL tile azaltmak ya da bitirmek. Gerçek start'ta yalnız bitirmek.
    Sıklık: haritanın sınır seviyedeki başarısı s ise ağırlığı FLOOR + 4 s (1 - s).
    """

    GOAL = 40.0
    FRONTIER_P = 0.7     # bölümlerin bu kadarı sınır seviyeden, kalanı daha kolay seviyelerden
    # (en az deneme, en az başarı ortalaması, seviye artışı); bir seviye ~8 tile
    FAST = (10, 0.9, 5)    # kolay geçilen yerde GOAL kadar geriye atla
    ADVANCE = (30, 0.75, 2)
    ZERO = (80, 0.02, 1)   # neredeyse hiç geçilemeyen nokta (insan hızıyla havada başlayan, belki kurtuluşsuz)
    SKIP = (300, 1)        # (deneme, artış): bu kadar denemede ADVANCE'e ulaşamayan nokta da geride bırakılır
    EMA = 0.05
    MASTERY_EMA = 0.02     # sıklığı belirleyen başarı ortalaması; seviye değişince sıfırlanmaz
    FLOOR = 0.15           # hiç ilerlenemeyen ve tam öğrenilen haritanın ağırlığı
    FIRST_MAPS = 16
    GROW = (4, 0.2)      # açık haritaların ortalama ilerlemesi bunu geçince bu kadar harita daha
    GROW_EVERY = 2000    # bölüm

    def __init__(self, n_starts, first_maps=FIRST_MAPS):
        self.top = np.asarray(n_starts, np.int64)  # gerçek start'ın seviyesi
        n = len(self.top)
        self.level = np.zeros(n, np.int64)
        self.rate = np.zeros(n)
        self.tries = np.zeros(n, np.int64)
        self.mastery = np.full(n, 0.5)  # bilinmeyen harita: en yüksek ağırlık
        self.active = min(first_maps, n)
        self.episodes = 0
        self.last_grow = 0
        self.start_only = False  # hep gerçek start'tan, haritalar eşit sıklıkta (deney)

    def sample(self, rng, count):
        """(harita, seviye, sınır seviyesi mi)."""
        if self.start_only:
            m = rng.integers(0, self.active, count)
            return m, self.top[m], np.ones(count, bool)
        w = self.weights()
        m = rng.choice(self.active, count, p=w / w.sum())
        level = self.level[m]
        front = rng.random(count) < self.FRONTIER_P
        level = np.where(front, level, rng.integers(0, level + 1))
        return m, level, level == self.level[m]

    def report(self, m, level, success):
        """Sınır seviyeden başlayan bir bölümün sonucu."""
        if level != self.level[m]:
            return  # bu arada seviye değişti
        self.tries[m] += 1
        a = max(self.EMA, 1.0 / self.tries[m])
        self.rate[m] += a * (float(success) - self.rate[m])
        self.mastery[m] += self.MASTERY_EMA * (float(success) - self.mastery[m])
        if self.level[m] >= self.top[m]:
            return
        up = 0
        for tries, rate, step in (self.FAST, self.ADVANCE):
            if self.tries[m] >= tries and self.rate[m] >= rate:
                up = step
                break
        else:
            if self.tries[m] >= self.ZERO[0] and self.rate[m] < self.ZERO[1]:
                up = self.ZERO[2]
            elif self.tries[m] >= self.SKIP[0]:
                up = self.SKIP[1]
        if up:
            self.level[m] = min(self.level[m] + up, self.top[m])
            self.rate[m] = 0
            self.tries[m] = 0

    def finished_episodes(self, count):
        self.episodes += count
        if self.active < len(self.top) and self.episodes - self.last_grow >= self.GROW_EVERY:
            if self.fraction()[:self.active].mean() >= self.GROW[1]:
                self.active = min(self.active + self.GROW[0], len(self.top))
                self.last_grow = self.episodes

    def weights(self):
        """Açık haritaların oynanma ağırlığı."""
        s = self.mastery[:self.active]
        return self.FLOOR + 4 * s * (1 - s)

    def fraction(self):
        return self.level / np.maximum(self.top, 1)

    def state_dict(self):
        return {k: np.copy(getattr(self, k)) for k in ("level", "rate", "tries", "mastery", "active", "episodes", "last_grow")}

    def load_state_dict(self, d):
        assert len(d["level"]) == len(self.level), "harita sayısı farklı"
        for k, v in d.items():
            setattr(self, k, np.array(v) if np.ndim(v) else int(v))


# ---------------------------------------------------------------- ortam
class TeeEnv:
    """curriculum=True: harita ve başlangıç müfredattan. False: i. tee hep i % len(bank) haritasında, gerçek start."""

    def __init__(self, bank, n, curriculum=True, repeat=REPEAT, n_aim=N_AIM, grid=GRID, seed=1,
                 hook_speed=None, stall_sec=STALL_SEC, max_sec=MAX_SEC, late=0.0, hist=0):
        """late: ilerleme ödülünün yol boyunca artışı; bir tile'ın değeri 1 + late * (yolun kaçta kaçı), toplam sabit."""
        self.bank, self.n, self.repeat, self.n_aim, self.grid = bank, n, repeat, n_aim, grid
        self.late = late
        self.hist = hist  # gözleme eklenen son karar sayısı (hafıza); 0: yok
        self.past = np.zeros((n, max(hist, 1), HIST_SLOT), np.float32)
        self.curriculum = Curriculum(bank.n_starts) if curriculum else None
        self.hook_speed = hook_speed if hook_speed is not None else (HOOK_SPEED if curriculum else (8000, 8000))
        self.stall_ticks, self.max_ticks = int(stall_sec * TICK_HZ), int(max_sec * TICK_HZ)
        self.rng = np.random.default_rng(seed)
        self.batch = TeeBatch(bank.teemaps[0], n, seed)
        self.map_id = np.zeros(n, np.int64)
        self.level = np.zeros(n, np.int64)
        self.pending = np.zeros(n, bool)   # müfredata sonucu henüz bildirilmedi
        self.idx = np.zeros(n, np.int64)
        self.start_rem, self.best, self.stall_ref = np.zeros(n), np.zeros(n), np.zeros(n)
        self.ticks, self.stall, self.still, self.frozen = (np.zeros(n, np.int64) for _ in range(4))
        self.ret = np.zeros(n)
        self.state = None

    def reset(self):
        self._reset(np.ones(self.n, bool))
        return self._obs()

    def _obs(self):
        st = self.state
        cell = self.bank.cell(self.map_id, st[:, [S.POS_X, S.POS_Y]])
        vec = features(st, self.bank.ahead[cell])
        if self.hist:
            vec = np.concatenate([vec, self.past.reshape(self.n, -1)], axis=1)
        return {"grid": self.batch.obs(*self.grid), "vec": vec}

    def _reset(self, mask):
        bank, ids = self.bank, np.nonzero(mask)[0]
        count = len(ids)
        if self.curriculum is not None:
            maps, level, front = self.curriculum.sample(self.rng, count)
        else:
            maps = ids % len(bank)
            level, front = bank.n_starts[maps], np.zeros(count, bool)
        self.map_id[ids], self.level[ids], self.pending[ids] = maps, level, front
        for i, m in zip(ids, maps):
            self.batch.set_map(i, bank.teemaps[m])

        mid = level < bank.n_starts[maps]  # harita ortasından; değilse spawn'dan
        pos = np.zeros((self.n, 2), np.float32)
        motion = np.tile(np.array(GROUND_MOTION, np.int32), (self.n, 1))
        started = np.zeros(self.n, np.int32)
        pos[ids] = bank.spawn[maps]
        self.idx[ids] = bank.path_lo[maps]
        k = bank.start_lo[maps[mid]] + level[mid]
        pos[ids[mid]], motion[ids[mid]] = bank.start_pos[k], bank.start_motion[k]
        self.idx[ids[mid]], started[ids[mid]] = bank.start_idx[k], 1
        speed = self.rng.integers(self.hook_speed[0], self.hook_speed[1] + 1, self.n).astype(np.int32)

        self.batch.reset(mask, pos=pos, started=started)
        self.batch.set_motion(motion, mask)
        self.batch.set_hook_fire_speed(speed, mask)
        self.state = self.batch.state()

        self.idx[ids], rem, _ = bank.remaining(maps, self.idx[ids], self.state[ids][:, [S.POS_X, S.POS_Y]])
        self.start_rem[ids] = self.best[ids] = self.stall_ref[ids] = rem
        for a in (self.ticks, self.stall, self.still, self.frozen, self.ret):
            a[ids] = 0
        self.past[ids] = 0

    def step(self, action):
        bank = self.bank
        prev = self.state
        if self.hist:  # karardan önceki hız ve verilen aksiyon geçmişe girer
            a = np.asarray(action)
            ang = a[:, 3] * (2 * np.pi / self.n_aim)
            slot = np.stack([prev[:, S.VEL_X] / 15, prev[:, S.VEL_Y] / 15, a[:, 0] - 1.0, a[:, 1], a[:, 2],
                             np.cos(ang), np.sin(ang)], axis=1).astype(np.float32)
            slot[:, :2] = np.clip(slot[:, :2], -4, 4)
            self.past = np.concatenate([self.past[:, 1:], slot[:, None]], axis=1)
        self.batch.step(decode_action(action, self.n_aim), repeat=self.repeat)
        st = self.state = self.batch.state()
        pos = st[:, [S.POS_X, S.POS_Y]]
        self.ticks += self.repeat

        alive = st[:, S.ALIVE] > 0
        finished = st[:, S.FINISHED] > 0
        frozen = (st[:, S.FREEZE_TIME] > 0) | (st[:, S.DEEP_FROZEN] > 0)
        teleported = st[:, S.TELEPORTED] > 0

        old_idx = self.idx.copy()
        self.idx, rem, off = bank.remaining(self.map_id, self.idx, pos)
        tele_fail = teleported & np.where(bank.use_path[self.map_id], off > TELE_OFF, rem > self.best + TELE_BACK)
        self.idx = np.where(tele_fail, old_idx, self.idx)

        # ilerleme: yalnız canlı, donuk değilken ve ceza ışınlanması yokken
        count = alive & ~frozen & ~tele_fail & np.isfinite(rem)
        # bitiş çizgisi yolun son hücresinden önce geçilebilir: kalan sıfır sayılır
        rem = np.where(finished, 0.0, rem)
        count |= finished
        first = ~np.isfinite(self.best)  # alanın ulaşamadığı yerde başlayan (demosuz)
        self.best = np.where(first & count, rem, self.best)
        self.stall_ref = np.where(first & count, rem, self.stall_ref)
        with np.errstate(invalid="ignore"):
            gain = np.where(count & ~first, np.maximum(self.best - rem, 0), 0.0)
        if self.late:
            total = np.maximum(bank.total[self.map_id], 1.0)
            with np.errstate(invalid="ignore"):
                f0, f1 = 1 - self.best / total, 1 - np.minimum(self.best, rem) / total
                w = (1 + self.late * (f0 + f1) / 2) / (1 + self.late / 2)
            gain = np.where(gain > 0, gain * w, 0.0)
        self.best = np.where(count, np.minimum(self.best, rem), self.best)

        moved = self.best < self.stall_ref - 1.0
        self.stall_ref = np.where(moved, self.best, self.stall_ref)
        self.stall = np.where(moved, 0, self.stall + self.repeat)

        # kurtulunamayan freeze
        self.frozen = np.where(frozen, self.frozen + self.repeat, 0)
        still = (frozen & (np.abs(pos - prev[:, [S.POS_X, S.POS_Y]]).max(axis=1) < 1)
                 & (np.abs(st[:, S.VEL_Y]) < 1) & (bank.cats[bank.cell(self.map_id, pos)] == CAT.FREEZE))
        self.still = np.where(still, self.still + self.repeat, 0)

        death = ~alive
        stuck = alive & ((self.still >= STUCK_STILL_TICKS) | (self.frozen >= STUCK_FROZEN_TICKS))
        fail = ~finished & (death | stuck | tele_fail)
        terminated = finished | fail
        stalled = ~terminated & (self.stall >= self.stall_ticks)
        timeout = ~terminated & ~stalled & (self.ticks >= self.max_ticks)
        truncated = stalled | timeout
        done = terminated | truncated

        reward = (PROGRESS * gain + FINISH * finished - FAIL * fail - TIME).astype(np.float32)
        self.ret += reward

        if self.curriculum is not None:
            # gerçek start'ta GOAL kadar ilerlemek yetmez: sıklık haritayı bitirme başarısını görsün
            top = self.level == bank.n_starts[self.map_id]
            with np.errstate(invalid="ignore"):
                goal = finished | (~top & (self.start_rem - self.best >= self.curriculum.GOAL))
            for i in np.nonzero(self.pending & (goal | done))[0]:
                self.curriculum.report(self.map_id[i], self.level[i], goal[i])
                self.pending[i] = False

        info = {"terminated": terminated, "truncated": truncated, "frozen": frozen, "episodes": []}
        if done.any():
            reason = np.select([finished, death, stuck, tele_fail, stalled, timeout], range(len(REASONS)), -1)
            for i in np.nonzero(done)[0]:
                m = self.map_id[i]
                with np.errstate(invalid="ignore"):
                    tiles = float(self.start_rem[i] - self.best[i])
                info["episodes"].append({
                    "env": int(i), "map": bank.names[m], "reason": REASONS[reason[i]], "finished": bool(finished[i]),
                    "from_start": bool(self.level[i] == bank.n_starts[m]), "level": int(self.level[i]),
                    "tiles": tiles if np.isfinite(tiles) else 0.0, "ticks": int(self.ticks[i]),
                    "return": float(self.ret[i]), "end": (float(pos[i, 0]), float(pos[i, 1])),
                })
            if truncated.any():
                full = self._obs()
                info["final_obs"] = {k: v[truncated] for k, v in full.items()}
            if self.curriculum is not None:
                self.curriculum.finished_episodes(int(done.sum()))
            self._reset(done)
        return self._obs(), reward, done, info
