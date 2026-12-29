"""Demolardan veri seti (Faz 6): harita bölmesi, kayıt biçimi, okuma ve gözlem kesme.

    from dataset import list_demos, load_demo, load_teemap, crop_obs, split_of
    for path in list_demos("train"):
        s = load_demo(path)                    # tek demo; hepsini birden belleğe alma
        m = load_teemap(s.map_key)
        ok = s.usable()                        # donuk olmayan tick'ler
        obs = crop_obs(m.categories, s.state[ok][:, [S.POS_X, S.POS_Y]], 31, 41)
        action = s.action[ok]                  # dir, target_x, target_y, jump, hook

Her satır bir sunucu tick'idir: `state` o tick'in girdisinden ÖNCEKİ simülatör durumu (TeeBatch.state()
düzeni), `action` o tick'te uygulanan girdi. Izgara diske yazılmaz, konumdan kesilir (TeeBatch.obs ile aynı).

state içinde gözlemde KULLANILMAMASI gereken alanlar: STARTED, TICK, START_TICK, FINISH_TICK, FREEZE_COUNT,
TELEPORTED (bölüm her snapshot yüklemesinde yeniden başlar), POS_X/POS_Y (haritayı ezberletir).

action notları:
    - Nişan yalnızca hook'un atıldığı tick'te (LAUNCH) fiziği etkiler; diğer tick'lerde demodaki fare yönüdür.
    - Donukken (FROZEN) girdiler yok sayılır, değerleri anlamsızdır.

Üretim: python tee/tools/build_dataset.py
"""
import glob
import os
from dataclasses import dataclass

import numpy as np

from mapio import load_processed, to_teemap
from teesim import S
from verify import COMPARED, FIELDS, replay

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET = os.path.join(ROOT, "data", "dataset")
PROCESSED = os.path.join(ROOT, "data", "maps", "processed")

# Harita bazında bölme (ad crc'siz: aynı haritanın bütün sürümleri aynı kümede).
# test: değerlendirme. Demoları, demo yolu ve başlangıç noktaları eğitime (taklit + RL) GİRMEZ.
#       Zorluk sırasına yayılmış 6 Easy harita.
# val:  taklit öğrenmede aşırı uyumu izlemek için (2 Easy + 7 Main). fik4SubLime 2026-12-06'da eğitime alındı
#       (koşu-atlama gerektiren bölümü ajanın demodan öğrenebilmesi için).
TEST_MAPS = ("Dandelinux", "subdue", "VampEz1", "MikuEasy", "DyrteeZ", "ChillerDragores25")
VAL_MAPS = ("2021", "Terran", "Action", "Koggers", "Sky_Dungeon", "Im_Climb_2", "FlipLipp5", "Yo1", "fik4snail")
SPLITS = ("train", "val", "test")

# flags bitleri
FROZEN = 1      # girdiler yok sayılıyor (freeze / deep freeze)
LAUNCH = 2      # bu tick'te hook atıldı: nişan önemli
OTHER_TEE = 4   # yakında başka tee (simüle edilmiyor; eşleşen tick'ler yine de tutarlı)


def split_of(map_name):
    """'Ad' ya da 'Ad_1234abcd' -> 'train' | 'val' | 'test'."""
    names = {map_name}
    head, _, tail = map_name.rpartition("_")
    if len(tail) == 8 and all(c in "0123456789abcdef" for c in tail):
        names.add(head)
    if names & set(TEST_MAPS):
        return "test"
    return "val" if names & set(VAL_MAPS) else "train"


@dataclass
class DemoSamples:
    name: str               # demo adı
    map_key: str            # Ad_crc
    state: np.ndarray       # float32 [T, S.DIM]
    action: np.ndarray      # int32 [T, 5]
    tick: np.ndarray        # int32 [T] durumun ait olduğu sunucu tick'i
    rem: np.ndarray         # float32 [T] insan yolunda finish'e kalan (tile)
    flags: np.ndarray       # uint8 [T]
    meta: np.ndarray        # int32 [T, 2] yeniden oynatma için (hook_fire_speed*100, ışınlayıcı çıkışı)
    seg_start: np.ndarray   # int64 [K+1] bölüm sınırları: bölüm k = [seg_start[k], seg_start[k+1])
    seg_row: np.ndarray     # int32 [K] bölümün başladığı demo satırı (data/demos/parsed)
    seg_root: np.ndarray    # int8 [K] o satırdan kök durum seçimi
    total: float            # insan yolunun toplam boyu (tile)

    def __len__(self):
        return len(self.tick)

    def usable(self):
        """Taklit öğrenmede kullanılabilecek tick'ler."""
        return (self.flags & FROZEN) == 0

    def save(self, path):
        np.savez_compressed(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        d.update(name=str(d["name"]), map_key=str(d["map_key"]), total=float(d["total"]))
        return cls(**d)


def list_demos(split="train"):
    assert split in SPLITS
    return sorted(glob.glob(os.path.join(DATASET, split, "*.npz")))


def load_demo(path):
    return DemoSamples.load(path)


def load_teemap(map_key):
    m = load_processed(os.path.join(PROCESSED, f"{map_key}.npz"))
    if not m.spawns:
        m.spawns = [(16.0, 16.0)]
    return to_teemap(m)


def crop_obs(categories, pos, oh, ow):
    """Tee merkezli tile kategorisi ızgarası, uint8 [n, oh, ow]. TeeBatch.obs ile aynı sonuç.

    categories: TeeMap.categories [h, w]; pos: [n, 2] piksel.
    """
    h, w = categories.shape
    c = np.floor(np.asarray(pos, np.float32).reshape(-1, 2) / np.float32(32)).astype(np.int64)
    ys = np.clip(c[:, 1:2] - oh // 2 + np.arange(oh), 0, h - 1)
    xs = np.clip(c[:, 0:1] - ow // 2 + np.arange(ow), 0, w - 1)
    return categories[ys[:, :, None], xs[:, None, :]]


def check_replay(s: DemoSamples, demo_rows, teemap):
    """Kaydedilmiş girdileri her bölümün kök satırından oynatıp demo satırlarıyla karşılaştırır.

    demo_rows: okunmuş demonun satırları (DemoData.rows). Dönen: (karşılaştırılan, uyuşmayan) satır sayısı.
    """
    from demoio import C

    rows = demo_rows[:, [C[f] for f in FIELDS]].astype(np.int32)
    cmp = [FIELDS.index(f) for f in COMPARED]
    ticks = rows[:, FIELDS.index("tick")]
    n = bad = 0
    for k in range(len(s.seg_row)):
        a, b = s.seg_start[k], s.seg_start[k + 1]
        r0 = int(s.seg_row[k])
        out = replay(teemap, rows[r0], s.seg_root[k], s.action[a:b], s.meta[a:b])
        r1 = int(np.searchsorted(ticks, ticks[r0] + (b - a), side="right"))
        want = rows[r0 + 1:r1]
        got = out[want[:, FIELDS.index("tick")] - ticks[r0] - 1]
        n += len(want)
        bad += int((got[:, cmp] != want[:, cmp]).any(axis=1).sum())
    return n, bad
