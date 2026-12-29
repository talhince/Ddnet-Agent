"""Harita analizi: start -> finish yolu, zorluk ölçüleri, simülatör desteği.

Buradaki yol yalnızca kaba bir tile yoludur (yerçekimi yok); rapor ve zorluk tahmini
içindir. İlerleme ölçüsü Faz 5'te ayrıca yapılacak.
"""
import heapq

import numpy as np

from mapio import ENTITY_OFFSET, MapData

FREEZE_COST = 1000  # freeze'den yalnızca kaçınılmazsa geçilir

# Entity numaraları (game/mapitems.h); tile indeksi = ENTITY_OFFSET + entity
PICKUPS = {6: "kalkan", 7: "kalp(freeze)", 8: "shotgun", 9: "grenade", 10: "ninja", 11: "laser"}
WEAPONS = (8, 9, 10, 11)
# tehlike -> (ad, yola etki yarıçapı [tile])
HAZARDS = {**{e: ("dönen laser", 12) for e in (12, 13, 14, 16, 17, 18)},
           **{e: ("plasma", 20) for e in (29, 30, 31, 32)},
           **{e: ("crazy shotgun", 25) for e in (33, 34)},
           **{e: ("dragger", 22) for e in (42, 43, 44, 45, 46, 47)},
           49: ("kapı", 10)}
# hareketi değiştiren tune parametreleri
MOVE_TUNES = ("ground_", "air_", "gravity", "velramp_", "hook_length", "hook_fire_speed", "hook_drag_",
              "hook_duration")


def move_tune_zones(m: MapData):
    """Hareketi etkileyen tune_zone numaraları."""
    zones = set()
    for s in m.settings:
        p = s.split()
        if len(p) >= 4 and p[0] == "tune_zone" and p[2].strip('"').startswith(MOVE_TUNES):
            if p[1].strip('"').isdigit():
                zones.add(int(p[1].strip('"')))
    return zones


def passability(m: MapData):
    """(blocked, freeze) bool [h, w]."""
    g = m.game[..., 0]
    solid = (g == 1) | (g == 3)
    death = m.tile_mask(2)
    freeze = m.tile_mask(9) | m.tile_mask(12) | m.tile_mask(144)
    return solid | death, freeze


def tele_links(m: MapData):
    """giriş hücresi (düz indeks) -> çıkış hücreleri."""
    if m.tele is None:
        return {}
    num, typ = m.tele[..., 0].ravel(), m.tele[..., 1].ravel()
    outs = {}
    for i in np.nonzero((typ == 27) & (num > 0))[0]:
        outs.setdefault(int(num[i]), []).append(int(i))
    links = {}
    for i in np.nonzero(((typ == 26) | (typ == 10)) & (num > 0))[0]:
        o = outs.get(int(num[i]))
        if o:
            links[int(i)] = o
    return links


def find_path(m: MapData):
    """Start'tan finish'e en ucuz tile yolu: int [N, 2] (x, y) ya da None."""
    h, w = m.game.shape[:2]
    blocked, freeze = passability(m)
    start, finish = m.tile_mask(33) & ~blocked, m.tile_mask(34) & ~blocked
    if not start.any() or not finish.any():
        return None
    n = w * h
    cost = np.where(blocked, 0, np.where(freeze, FREEZE_COST, 1)).ravel().tolist()
    links = tele_links(m)
    rev_tele = {}
    for i, outs in links.items():
        for o in outs:
            rev_tele.setdefault(o, []).append(i)
    is_start = start.ravel().tolist()

    # finish'ten geriye Dijkstra; nxt[i] = finish'e doğru bir sonraki hücre
    inf = 1 << 60
    dist = [inf] * n
    nxt = [-1] * n
    heap = []
    for i in np.nonzero(finish.ravel())[0].tolist():
        dist[i] = 0
        heap.append((0, i))
    heapq.heapify(heap)
    goal = -1
    while heap:
        d, c = heapq.heappop(heap)
        if d > dist[c]:
            continue
        if is_start[c]:
            goal = c
            break
        x = c % w
        preds = []
        if x > 0:
            preds.append(c - 1)
        if x < w - 1:
            preds.append(c + 1)
        if c >= w:
            preds.append(c - w)
        if c < n - w:
            preds.append(c + w)
        nd = d + cost[c]  # p'den c'ye girmenin bedeli
        for p in preds:
            # tele girişinden yürüyerek ileri gidilemez, oyuncu ışınlanır
            if cost[p] and nd < dist[p] and p not in links:
                dist[p] = nd
                nxt[p] = c
                heapq.heappush(heap, (nd, p))
        for p in rev_tele.get(c, ()):  # p girişine adım atan c çıkışına ışınlanır
            if cost[p] and d + 1 < dist[p]:
                dist[p] = d + 1
                nxt[p] = c
                heapq.heappush(heap, (d + 1, p))
    if goal < 0:
        return None
    path = [goal]
    while nxt[path[-1]] >= 0:
        path.append(nxt[path[-1]])
    a = np.array(path)
    return np.stack([a % w, a // w], axis=1)


def _run(bad, x, y, dx, dy, limit=20):
    h, w = bad.shape
    k = 0
    while k < limit:
        x += dx
        y += dy
        if not (0 <= x < w and 0 <= y < h) or bad[y, x]:
            break
        k += 1
    return k


def path_mask(shape, path, radius):
    """Yolun `radius` tile (kare) çevresi."""
    h, w = shape
    out = np.zeros(shape, bool)
    for x, y in path:
        out[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1] = True
    return out


def difficulty_metrics(m: MapData, path):
    blocked, freeze = passability(m)
    bad = blocked | freeze
    solid = (m.game[..., 0] == 1) | (m.game[..., 0] == 3)
    h, w = bad.shape

    widths, support = [], []
    for x, y in path:
        hor = 1 + _run(bad, x, y, -1, 0) + _run(bad, x, y, 1, 0)
        ver = 1 + _run(bad, x, y, 0, -1) + _run(bad, x, y, 0, 1)
        widths.append(min(hor, ver))
        # 4 tile içinde freeze'e değmeden basılabilecek zemin var mı
        s = False
        for k in range(1, 5):
            if y + k >= h:
                break
            if solid[y + k, x]:
                s = True
                break
            if bad[y + k, x]:
                break
        support.append(s)
    widths = np.array(widths)

    # tırmanışlar: arada 2 tile'dan fazla inmeden 6+ tile yükselme (tek zıplama yetmez)
    rises = 0
    low = high = -int(path[0, 1])
    for x, y in path:
        z = -int(y)
        if z > high:
            high = z
        if z < high - 2 or z < low:
            rises += high - low >= 6
            low = high = z
    rises += high - low >= 6

    gaps, run = 0, 0
    for s in support + [True]:
        if s:
            gaps += run >= 8
            run = 0
        else:
            run += 1

    near = path_mask((h, w), path, 5) & ~blocked
    steps = np.abs(np.diff(path, axis=0)).sum(axis=1)
    return {
        "yol_uzunlugu": int((steps == 1).sum()),  # tele sıçramaları sayılmaz
        "yol_genisligi": float(widths.mean()),
        "dar_oran": float((widths <= 3).mean()),
        "freeze_yogunlugu": float(freeze[near].mean()),
        "yukselis_sayisi": int(rises),
        "uzun_bosluk": int(gaps),
        "yoldaki_freeze": int(freeze[path[:, 1], path[:, 0]].sum()),
    }


def entity_cells(m: MapData):
    """{entity: bool [h, w]} (game, front, switch katmanları)."""
    layers = [m.game[..., 0]]
    if m.front is not None:
        layers.append(m.front[..., 0])
    if m.switch is not None:
        layers.append(m.switch[..., 1])
    out = {}
    for a in layers:
        for v in np.unique(a[a > ENTITY_OFFSET]):
            e = int(v) - ENTITY_OFFSET
            out[e] = out.get(e, False) | (a == v)
    return out


# Faz 4'te demolardan görülen, kaba yolun kaçırdığı simüle edilmeyen mekanikler
KNOWN_UNSUPPORTED = {"Rosa": "crazy shotgun (demo yolunda)", "Fuga": "crazy shotgun (demo yolunda)",
                     "BlackDoods": "laser ile unfreeze (demo yolunda)"}


def support_check(m: MapData, path, name=None):
    """Dönüş: (destek, nedenler, yoldaki_silahlar). destek: evet / belirsiz / hayir."""
    if not m.spawns:
        return "hayir", ["spawn yok"], []
    if path is None:
        return "belirsiz", ["yol bulunamadı"], []
    shape = m.game.shape[:2]
    hard, soft = [], []
    cache = {}
    if name in KNOWN_UNSUPPORTED:
        hard.append(KNOWN_UNSUPPORTED[name])
    if any("qquads" in s for s in m.settings):  # KoG'a özgü, quad'larla freeze/unfreeze
        hard.append("KoG quad'ları")

    def near(mask, radius):
        if not mask.any():
            return False
        if radius not in cache:
            cache[radius] = path_mask(shape, path, radius)
        return bool((mask & cache[radius]).any())

    ents = entity_cells(m)
    for e, mask in ents.items():
        if e in HAZARDS and near(mask, HAZARDS[e][1]):
            hard.append(HAZARDS[e][0])
    if 7 in ents and near(ents[7], 1):
        hard.append("freeze kalbi")
    weapons = [PICKUPS[e] for e in WEAPONS if e in ents and near(ents[e], 3)]
    if weapons:
        soft.append("yolda silah: " + "+".join(weapons))
    if m.switch is not None:
        t = m.switch[..., 1]
        if near(t == 7, 2):
            hard.append("switch: zıplama sayısı")
        if near((t == 9) | (t == 12) | (t == 13) | (t == 144) | (t == 145), 2):
            hard.append("switch: freeze")
    if m.tune is not None:
        zones = move_tune_zones(m)
        if zones and near(np.isin(m.tune[..., 0], list(zones)) & (m.tune[..., 1] > 0), 1):
            hard.append("tune bölgesi (hareket)")
    if near(m.tile_mask(106), 1):
        soft.append("jetpack")
    hard = sorted(set(hard))
    status = "hayir" if hard else ("belirsiz" if soft else "evet")
    return status, hard + soft, weapons
