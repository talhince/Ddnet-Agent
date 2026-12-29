"""İlerleme ölçüsü (Faz 5): "bitişe ne kadar kaldı?"

Demo yolu olan haritalarda ödül için `PathTracker` kullanılmalı: insan yolu kendi üstünden geçebildiği için
konuma bakan bir alan bazı kavşaklarda belirsizdir. Alanlar görselleştirme ve demosuz haritalar içindir.

İki alan, ikisi de float32 [h, w], birim tile, ulaşılamayan hücre = inf:
    dist_rem   yalnızca haritadan (finish'ten geriye Dijkstra). Her haritada vardır.
    demo_rem   insan yolundan: en yakın yol noktasında kalan yol + yoldan uzaklık.

    from progress import Progress
    p = Progress.load("data/maps/progress/Sunrise_1234abcd.npz")
    p.remaining(x, y)          # piksel konumları (dizi olabilir) -> kalan tile
    p.progress(x, y)           # 0 (start) .. 1 (finish)
    p.starts, p.start_rem      # başlangıç konumları (müfredat), finish'e yakından uzağa
    p.start_motion             # aynı sırada hareket durumu: TeeBatch.set_motion biçimi
    # b.reset(pos=p.starts[k], started=ones); b.set_motion(p.start_motion[k])

Başlangıç noktaları iki türlüdür: zeminde duran (hız 0) ve demodaki havadaki anlar (insanın hızıyla).

Üretim: python tee/tools/build_progress.py
"""
import ctypes

import numpy as np

from demoio import C, FLAG, race_segment
from mapio import MapData
from mapstats import tele_links
from teesim import S, TeeBatch, _load

FREEZE_COST = 1000.0   # freeze'den yalnızca kaçınılmazsa geçilir
NEAR_COST = 0.5        # freeze/death'e komşu hücreye ek bedel (yol koridorun ortasından geçsin)
OFF_PATH = 1.0         # demo alanında yoldan uzaklaşmanın tile başına bedeli
WIGGLE = 40.0          # bundan kısa süren, aynı hücreye dönen salınımlar yoldan silinir [tile]


# ---------------------------------------------------------------- ızgara
def _dijkstra(cost, src, reverse, restr=None, links=()):
    h, w = cost.shape
    fn = _load().ts_dijkstra
    fn.restype = None
    fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                   ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    cost = np.ascontiguousarray(cost, np.float32)
    src = np.ascontiguousarray(src, np.int32)
    links = np.ascontiguousarray(links, np.int32).reshape(-1, 2)
    if restr is not None:
        restr = np.ascontiguousarray(restr, np.uint8)
    dist, length = np.empty((h, w), np.float32), np.empty((h, w), np.float32)
    origin = np.empty((h, w), np.int32)

    def p(a):
        return None if a is None else a.ctypes.data_as(ctypes.c_void_p)

    fn(w, h, p(cost), p(restr), int(reverse), len(links), p(links), len(src), p(src), p(dist), p(length), p(origin))
    return dist, length, origin


def _hazards(m: MapData):
    """(blocked, freeze) bool [h, w]. Check-in tele geriye yollar: kapalı sayılır."""
    g = m.game[..., 0]
    blocked = (g == 1) | (g == 3) | m.tile_mask(2)
    if m.tele is not None:
        blocked |= np.isin(m.tele[..., 1], (31, 63))
    freeze = m.tile_mask(9) | m.tile_mask(12) | m.tile_mask(144)
    return blocked, freeze


def cost_grid(m: MapData):
    blocked, freeze = _hazards(m)
    bad = np.pad(freeze | m.tile_mask(2), 1)
    near = np.zeros_like(blocked)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            near |= bad[dy:dy + m.height, dx:dx + m.width]
    cost = np.where(near, 1.0 + NEAR_COST, 1.0).astype(np.float32)
    cost[freeze] = FREEZE_COST
    cost[blocked] = 0
    return cost


# stopper bayrağı -> yasak yön (1 aşağı, 2 sol, 4 yukarı, 8 sağ); collision.cpp GetMoveRestrictionsRaw
_STOP = {0: 1, 8: 2, 3: 4, 11: 8, 2: 4, 10: 8, 1: 1, 9: 2}


def stopper_grid(m: MapData):
    out = np.zeros((m.height, m.width), np.uint8)
    for layer in (m.game, m.front):
        if layer is None:
            continue
        idx, flags = layer[..., 0], layer[..., 1] & 11
        for f, bits in _STOP.items():
            out[(idx == 60) & (flags == f)] |= bits
        for f in (0, 3, 2, 1):
            out[(idx == 61) & (flags == f)] |= 1 | 4
        for f in (8, 11, 10, 9):
            out[(idx == 61) & (flags == f)] |= 2 | 8
        out[idx == 62] = 15
    return out


def distance_field(m: MapData):
    """Finish'e kalan yol (tile). En ucuz yolun boyu döner; freeze cezası boya katılmaz."""
    cost = cost_grid(m)
    finish = np.nonzero((m.tile_mask(34) & (cost > 0)).ravel())[0]
    links = [(i, o) for i, outs in tele_links(m).items() for o in outs]
    _, length, _ = _dijkstra(cost, finish, True, stopper_grid(m), links)
    return length


# ---------------------------------------------------------------- demo yolu
def race_points(demo):
    """Yarış bölümünün piksel konumları ve tick'leri (bitiş satırı dahil)."""
    r = demo.rows
    _, first, end = race_segment(r)
    r = r[first:end + 1]
    return r[:, [C["x"], C["y"]]].astype(np.float64), r[:, C["tick"]]


def teleport_steps(m: MapData, pts, ticks):
    """bool [N-1]: i -> i+1 arasında ışınlanma var."""
    step = np.hypot(*np.diff(pts, axis=0).T)
    jump = step > 64.0 * np.maximum(np.diff(ticks), 1)
    if m.tele is not None:  # kısa mesafeli ışınlanmalar: çıkış hücresine inilmiş ve adım olağandışı
        out = np.isin(m.tele[..., 1], (27, 30))
        c = (pts[1:] // 32).astype(int)
        jump |= out[np.clip(c[:, 1], 0, m.height - 1), np.clip(c[:, 0], 0, m.width - 1)] & (step > 96)
    return jump


def demo_path(m: MapData, demo):
    """İnsan yolu: (cells int [K, 2] (x, y), rem float [K] tile).

    Silinenler: kısa salınımlar ve ışınlanmayla daha önce gidilmiş bir yere dönülen (ceza / yeniden deneme)
    döngüler; tele checkpoint numarası değiştiyse döngü gerekli sayılır ve kalır.
    """
    pts, ticks = race_points(demo)
    tele = teleport_steps(m, pts, ticks)
    _, first, end = race_segment(demo.rows)
    checkpoint = demo.rows[first:end + 1, C["tele_checkpoint"]]
    blocked, _ = _hazards(m)
    finish = m.tile_mask(34)

    path = []   # (x, y)
    along = []  # baştan itibaren tile
    cps = []    # o hücreye varıldığında tele checkpoint
    seen = {}   # hücre -> path indeksi

    def cell(p):
        return (min(max(int(p[0] // 32), 0), m.width - 1), min(max(int(p[1] // 32), 0), m.height - 1))

    def add(c, cp, jumped):
        """Hücreyi ekler; finish'e varıldıysa True."""
        if path and path[-1] == c:
            return False
        d = 0.0
        if path:
            d = 0.0 if jumped else float(np.hypot(c[0] - path[-1][0], c[1] - path[-1][1]))
        total = along[-1] + d if along else 0.0
        j = seen.get(c)
        if jumped and j is None:  # çıkışın yanındaki bir hücreden geçilmiş olabilir
            near = [seen[k] for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (k := (c[0] + dx, c[1] + dy)) in seen]
            j = min(near, default=None)
        if j is not None and (cps[j] == cp if jumped else total - along[j] < WIGGLE):
            for k in range(j + 1, len(path)):
                if seen.get(path[k]) == k:
                    del seen[path[k]]
            del path[j + 1:], along[j + 1:], cps[j + 1:]
            return False
        seen[c] = len(path)
        path.append(c)
        along.append(total)
        cps.append(cp)
        return bool(finish[c[1], c[0]])

    add(cell(pts[0]), checkpoint[0], False)
    for i in range(1, len(pts)):
        a, b = pts[i - 1], pts[i]
        if tele[i - 1]:
            done = add(cell(b), checkpoint[i], True)
        else:
            done = False
            steps = max(1, int(np.ceil(np.abs(b - a).max() / 8)))
            for s in range(1, steps + 1):
                c = cell(a + (b - a) * (s / steps))
                if blocked[c[1], c[0]]:  # köşe kesme
                    continue
                done = add(c, checkpoint[i], False)
                if done:
                    break
        if done:
            break
    along = np.array(along)
    return np.array(path, np.int32), (along[-1] - along).astype(np.float32)


# ---------------------------------------------------------------- yol takipçisi
TRACK_BACK, TRACK_AHEAD = 30, 15  # aranan pencere [yol hücresi]
TRACK_MAX_OFF = 20.0              # yoldan uzaklık cezası en fazla bu kadar [tile]


class PathTracker:
    """İnsan yolu üzerinde her tee'nin yerini hatırlar; yol kendi üstünden geçse de belirsizlik olmaz.

        t = PathTracker(p.path, p.path_rem)
        idx = p.start_idx[k]                  # başlangıç noktalarının yol indeksi
        idx, rem = t.update(idx, x, y)        # her karardan sonra (dizi olarak, piksel)
    """

    def __init__(self, path, path_rem):
        self.xy = path.astype(np.float64) + 0.5  # tile merkezleri
        self.rem = path_rem.astype(np.float64)
        step = np.hypot(*np.diff(self.xy, axis=0).T)
        self.linked = np.append(step < 4, False)  # i -> i+1 ışınlanma değil
        self.offsets = np.arange(-TRACK_BACK, TRACK_AHEAD + 1)

    def update(self, idx, x, y, lo=0, hi=None, return_off=False):
        """lo/hi: yol dizisinde her tee'nin sınırı [lo, hi) (birden çok harita yolu uç uça eklendiyse)."""
        hi = len(self.rem) if hi is None else hi
        pos = np.stack([np.atleast_1d(x), np.atleast_1d(y)], axis=1) / 32.0
        win = np.clip(np.atleast_1d(idx)[:, None] + self.offsets, np.reshape(lo, (-1, 1)),
                      np.reshape(hi, (-1, 1)) - 1)
        dist = np.hypot(*np.moveaxis(self.xy[win] - pos[:, None], -1, 0))
        best = np.argmin(dist + 0.02 * np.abs(self.offsets), axis=1)  # eşitlikte yerinde kal
        j = win[np.arange(len(pos)), best]
        # komşu iki yol parçasına izdüşüm: ödül basamaklı olmasın
        rem = self.rem[j].copy()
        off = np.hypot(*(self.xy[j] - pos).T)
        for a in (np.maximum(j - 1, 0), j):
            b = np.minimum(a + 1, len(self.rem) - 1)
            seg = self.xy[b] - self.xy[a]
            len2 = (seg ** 2).sum(axis=1)
            t = np.clip(((pos - self.xy[a]) * seg).sum(axis=1) / np.maximum(len2, 1e-9), 0, 1)
            d = np.hypot(*(self.xy[a] + t[:, None] * seg - pos).T)
            use = self.linked[a] & (len2 > 0) & (d < off)
            rem = np.where(use, self.rem[a] + t * (self.rem[b] - self.rem[a]), rem)
            off = np.where(use, d, off)
        out = rem + OFF_PATH * np.minimum(off, TRACK_MAX_OFF)
        return (j, out, off) if return_off else (j, out)

    def follow(self, pts):
        """Tek bir koşu boyunca (piksel [N, 2]): (idx [N], rem [N])."""
        idx, rem = np.zeros(len(pts), np.int64), np.zeros(len(pts))
        i = 0
        for k, (x, y) in enumerate(pts):
            j, r = self.update(i, x, y)
            i, idx[k], rem[k] = j[0], j[0], r[0]
        return idx, rem

    def nearest(self, x, y, rem):
        """Takip geçmişi olmayan noktalar için indeks: alan değeri `rem` ile tutarlı en yakın yol hücresi."""
        out = np.zeros(len(x), np.int64)
        for k in range(len(x)):
            d = np.hypot(self.xy[:, 0] - x[k] / 32, self.xy[:, 1] - y[k] / 32)
            out[k] = np.argmin(d + 0.01 * np.abs(self.rem - rem[k]))
        return out


def demo_field(m: MapData, cells, rem):
    """Her açık hücre: en yakın yol hücresinin kalanı + OFF_PATH * yoldan uzaklık."""
    cost = cost_grid(m)
    idx = cells[:, 1] * m.width + cells[:, 0]
    # aynı hücreden birden çok geçiş: en son geçiş (en küçük kalan)
    order = np.argsort(rem, kind="stable")
    uniq, first = np.unique(idx[order], return_index=True)
    urem = rem[order][first]
    # yolda olmayan tele girişleri duvar sayılır: giren oyuncu ışınlanır, alan içinden sızmamalı
    if m.tele is not None:
        entry = np.isin(m.tele[..., 1], (10, 26))
        entry.ravel()[uniq] = False
        cost[entry] = 0
    cost.ravel()[uniq] = np.maximum(cost.ravel()[uniq], 1.0)
    _, length, origin = _dijkstra(cost, uniq, False)
    out = np.full(cost.shape, np.inf, np.float32)
    ok = origin >= 0
    out[ok] = urem[origin[ok]] + OFF_PATH * length[ok]
    return out


# ---------------------------------------------------------------- başlangıç noktaları
def standable(m: MapData):
    """Altında zemin olan tehlikesiz boş hücreler."""
    blocked, freeze = _hazards(m)
    g = m.game[..., 0]
    solid = (g == 1) | (g == 3)
    bad = blocked | freeze | m.tile_mask(34)
    if m.tele is not None:
        bad |= np.isin(m.tele[..., 1], (10, 26))
    below = np.zeros_like(solid)
    below[:-1] = solid[1:]
    return ~bad & below


GROUND_MOTION = (0, 0, 0, 0, 2, 0, 0, 0)  # set_motion satırı: duran tee
SURVIVE_TICKS = 10


def ground_candidates(m: MapData, teemap, field, cells, off=3, ticks=100):
    """Yol çevresinde durulabilen yerler: pos float32 [K, 2].

    Her aday simülatörde `ticks` boyunca girdisiz bekletilir; donan, ölen, ışınlanan veya kayan elenir.
    """
    near = np.zeros((m.height, m.width), bool)
    for x, y in cells:
        near[max(0, y - off):y + off + 1, max(0, x - off):x + off + 1] = True
    ys, xs = np.nonzero(near & standable(m) & np.isfinite(field))
    pos = np.stack([xs * 32 + 16, ys * 32 + 16], axis=1).astype(np.float32)
    if not len(pos):
        return pos
    batch = TeeBatch(teemap, len(pos))
    batch.reset(pos=pos, started=np.ones(len(pos), np.int32))
    idle = np.zeros((len(pos), 5), np.int32)
    idle[:, 2] = -1
    batch.step(idle, repeat=ticks)
    st = batch.state()
    safe = ((st[:, S.ALIVE] > 0) & (st[:, S.FREEZE_COUNT] == 0) & (st[:, S.DEEP_FROZEN] == 0)
            & (np.abs(st[:, S.POS_X] - pos[:, 0]) < 8) & (np.abs(st[:, S.POS_Y] - pos[:, 1]) < 8))
    return pos[safe]


def demo_candidates(teemap, demo, tracker):
    """Demodaki başlanabilir anlar: (pos [K, 2], motion int32 [K, 8], yol indeksi [K], kalan [K]).

    Yalnızca donuk olmayan ve hook'u boşta olan anlar alınır; ayrıca basit girdilerden en az biriyle
    SURVIVE_TICKS boyunca donmadan kalınabilmeli.
    """
    r = demo.rows
    _, first, end = race_segment(r)
    r = r[first:end]
    idx, rem = tracker.follow(r[:, [C["x"], C["y"]]])
    flags = r[:, C["flags"]]
    ok = ((r[:, C["freeze_end"]] == 0) & (flags & FLAG["IN_FREEZE"] == 0) & (r[:, C["hook_state"]] <= 0)
          & (r[:, C["has_ddnet"]] != 0))
    r, flags, idx, rem = r[ok], flags[ok], idx[ok], rem[ok]
    pos = r[:, [C["x"], C["y"]]].astype(np.float32)
    motion = np.stack([r[:, C["vel_x"]], r[:, C["vel_y"]], r[:, C["jumped"]], np.maximum(r[:, C["jumped_total"]], 0),
                       r[:, C["jumps"]], flags & FLAG["ENDLESS_HOOK"] != 0, flags & FLAG["ENDLESS_JUMP"] != 0,
                       np.maximum(r[:, C["tele_checkpoint"]], 0)], axis=1).astype(np.int32)
    if not len(pos):
        return pos, motion, idx, rem

    # (yön, hedef x, hedef y, zıplama, hook)
    policies = [(d, tx, ty, j, hk) for d in (-1, 0, 1) for j in (0, 1)
                for tx, ty, hk in ((0, -100, 0), (0, -100, 1), (-100, -100, 1), (100, -100, 1))]
    n, k = len(pos), len(policies)
    batch = TeeBatch(teemap, n * k)
    batch.reset(pos=np.repeat(pos, k, axis=0), started=np.ones(n * k, np.int32))
    batch.set_motion(np.repeat(motion, k, axis=0))
    batch.step(np.tile(np.array(policies, np.int32), (n, 1)), repeat=SURVIVE_TICKS)
    st = batch.state()
    alive = (st[:, S.ALIVE] > 0) & (st[:, S.FREEZE_COUNT] == 0) & (st[:, S.DEEP_FROZEN] == 0)
    keep = alive.reshape(n, k).any(axis=1)
    return pos[keep], motion[keep], idx[keep], rem[keep]


def start_points(m: MapData, teemap, field, cells, demo=None, tracker=None, spacing=8.0):
    """Yaklaşık `spacing` tile arayla başlangıçlar, kalan artan sırada:
    (pos [K, 2], motion [K, 8], rem [K], yol indeksi [K] ya da None).

    Aynı aralıkta hem zemin hem demo anı varsa zemin seçilir.
    """
    pos = ground_candidates(m, teemap, field, cells)
    rem = lookup(field, pos[:, 0], pos[:, 1])
    ok = np.isfinite(rem)
    pos, rem = pos[ok], rem[ok]
    motion = np.tile(np.array(GROUND_MOTION, np.int32), (len(pos), 1))
    ground = np.ones(len(pos), bool)
    idx = None
    if demo is not None:
        idx = tracker.nearest(pos[:, 0], pos[:, 1], rem)
        rem = tracker.update(idx, pos[:, 0], pos[:, 1])[1] if len(pos) else rem
        dpos, dmotion, didx, drem = demo_candidates(teemap, demo, tracker)
        pos = np.concatenate([pos, dpos])
        motion = np.concatenate([motion, dmotion])
        ground = np.concatenate([ground, np.zeros(len(dpos), bool)])
        idx = np.concatenate([idx, didx])
        rem = np.concatenate([rem, drem])

    slot = np.floor(rem / spacing).astype(np.int64)
    order = np.lexsort((rem, ~ground, slot))
    pick = order[np.unique(slot[order], return_index=True)[1]]
    return (pos[pick].astype(np.float32), motion[pick], rem[pick].astype(np.float32),
            None if idx is None else idx[pick])


# ---------------------------------------------------------------- kayıt / sorgu
def lookup(field, x, y):
    """Piksel konumlarında alan değeri; ulaşılabilir komşularla çift doğrusal ara değer."""
    h, w = field.shape
    fx = np.asarray(x, np.float64) / 32 - 0.5
    fy = np.asarray(y, np.float64) / 32 - 0.5
    x0, y0 = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
    tx, ty = fx - x0, fy - y0
    cx = np.clip(np.floor(fx + 0.5).astype(np.int64), 0, w - 1)
    cy = np.clip(np.floor(fy + 0.5).astype(np.int64), 0, h - 1)
    base = field[cy, cx]
    total, weight = 0.0, 0.0
    for dy, wy in ((0, 1 - ty), (1, ty)):
        for dx, wx in ((0, 1 - tx), (1, tx)):
            v = field[np.clip(y0 + dy, 0, h - 1), np.clip(x0 + dx, 0, w - 1)]
            # duvarın / ışınlanmanın öbür tarafındaki değerler karıştırılmaz
            with np.errstate(invalid="ignore"):
                ok = np.isfinite(v) & (np.abs(v - base) <= 2.5)
            total = total + np.where(ok, v, 0) * wx * wy
            weight = weight + ok * wx * wy
    return np.where(weight > 0, total / np.maximum(weight, 1e-9), base)


class Progress:
    def __init__(self, dist_rem, dist_total, demo_rem=None, demo_total=None, starts=None, start_motion=None,
                 start_rem=None, start_idx=None, path=None, path_rem=None):
        self.dist_rem, self.dist_total = dist_rem, float(dist_total)
        self.demo_rem = demo_rem
        self.demo_total = None if demo_total is None else float(demo_total)
        self.starts, self.start_motion, self.start_rem = starts, start_motion, start_rem
        self.start_idx = start_idx
        self.path, self.path_rem = path, path_rem

    def tracker(self):
        """İnsan yolu varsa PathTracker, yoksa None (alan kullanılır)."""
        return None if self.path is None else PathTracker(self.path, self.path_rem)

    @property
    def field(self):
        """Varsa insan yolu alanı, yoksa mesafe alanı."""
        return self.dist_rem if self.demo_rem is None else self.demo_rem

    @property
    def total(self):
        return self.dist_total if self.demo_rem is None else self.demo_total

    def remaining(self, x, y):
        return lookup(self.field, x, y)

    def progress(self, x, y):
        return 1.0 - self.remaining(x, y) / max(self.total, 1.0)

    def save(self, path):
        np.savez_compressed(path, **{k: v for k, v in vars(self).items() if v is not None})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            return cls(**{k: z[k] for k in z.files})


def build(m: MapData, teemap, demo=None):
    """Bir haritanın Progress nesnesi. demo yoksa yalnızca mesafe alanı."""
    dist = distance_field(m)
    sx, sy = np.nonzero(m.tile_mask(33).T)
    at = dist[sy, sx]
    if not len(at) or not np.isfinite(at).any():
        raise ValueError("start'tan finish'e yol yok")
    p = Progress(dist, np.median(at[np.isfinite(at)]))
    if demo is not None:
        p.path, p.path_rem = demo_path(m, demo)
        p.demo_rem = demo_field(m, p.path, p.path_rem)
        p.demo_total = float(p.path_rem[0])
        cells = p.path
    else:
        ys, xs = np.nonzero(np.isfinite(dist) & (dist <= p.dist_total) & standable(m))
        cells = np.stack([xs, ys], axis=1)
    p.starts, p.start_motion, p.start_rem, p.start_idx = start_points(m, teemap, p.field, cells, demo, p.tracker())
    return p
