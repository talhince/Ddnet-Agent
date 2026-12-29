"""DDNet harita (datafile v3/v4) ve demo başlığı okuyucu.

    from mapio import load_map, load_processed
    m = load_map("data/maps/from_demos/Sunrise_1234abcd.map")
    m.game        # uint8 [h, w, 2]  (index, flags)
    m.spawn       # (x, y) piksel

Referans: ext/ddnet/src/engine/shared/{datafile,map,demo}.cpp, game/layers.cpp, game/mapitems.h
"""
import struct
import zlib
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------- sabitler (game/mapitems.h)
TILE_SOLID, TILE_DEATH, TILE_NOHOOK = 1, 2, 3
TILE_FREEZE, TILE_START, TILE_FINISH = 9, 33, 34
ENTITY_OFFSET = 255 - 16 * 4  # 191

_MAPITEMTYPE_INFO, _MAPITEMTYPE_GROUP, _MAPITEMTYPE_LAYER = 1, 4, 5
_LAYERTYPE_TILES = 2
_F_GAME, _F_TELE, _F_SPEEDUP, _F_FRONT, _F_SWITCH, _F_TUNE = 1, 2, 4, 8, 16, 32


# ---------------------------------------------------------------- demo başlığı
@dataclass
class DemoHeader:
    version: int
    netversion: str
    map_name: str
    map_size: int
    map_crc: int
    type: str
    length: int  # saniye
    timestamp: str
    sha256: bytes
    map_offset: int  # harita verisinin dosyadaki başlangıcı


_SHA256_EXTENSION = bytes([0x6B, 0xE6, 0xDA, 0x4A, 0xCE, 0xBD, 0x38, 0x0C, 0x9B, 0x5B, 0x12, 0x89, 0xC8, 0x42, 0xD7, 0x80])


def _cstr(b):
    return b.split(b"\0", 1)[0].decode("utf-8", "replace")


def read_demo_header(f):
    """Açık (binary) demo dosyasından başlığı okur. f.read ile ilerler."""
    h = f.read(176)
    if len(h) != 176 or h[:7] != b"TWDEMO\0":
        raise ValueError("demo dosyası değil")
    version = h[7]
    if version < 3:
        raise ValueError(f"desteklenmeyen demo sürümü {version}")
    map_size, map_crc = struct.unpack(">II", h[136:144])
    length = struct.unpack(">I", h[152:156])[0]
    offset = 176
    if version > 3:  # timeline markers
        f.read(260)
        offset += 260
    sha = b""
    if version >= 6:
        if f.read(16) == _SHA256_EXTENSION:
            sha = f.read(32)
            offset += 48
    return DemoHeader(version, _cstr(h[8:72]), _cstr(h[72:136]), map_size, map_crc, _cstr(h[144:152]), length,
                      _cstr(h[156:176]), sha, offset)


# ---------------------------------------------------------------- datafile
class DataFile:
    def __init__(self, raw: bytes):
        if len(raw) < 36 or raw[:4] not in (b"DATA", b"ATAD"):
            raise ValueError("datafile değil")
        (self.version, _size, _swaplen, n_types, n_items, n_data, item_size,
         data_size) = struct.unpack_from("<8i", raw, 4)
        if self.version not in (3, 4):
            raise ValueError(f"desteklenmeyen datafile sürümü {self.version}")
        p = 36
        self.types = {}
        for _ in range(n_types):
            t, start, num = struct.unpack_from("<3i", raw, p)
            self.types[t] = (start, num)
            p += 12
        self.item_offsets = struct.unpack_from(f"<{n_items}i", raw, p)
        p += 4 * n_items
        self.data_offsets = struct.unpack_from(f"<{n_data}i", raw, p)
        p += 4 * n_data
        self.data_sizes = None
        if self.version == 4:
            self.data_sizes = struct.unpack_from(f"<{n_data}i", raw, p)
            p += 4 * n_data
        self.item_start = p
        self.data_start = p + item_size
        self.data_size = data_size
        self.raw = raw

    def items_of_type(self, t):
        """(id, int dizisi) listesi."""
        start, num = self.types.get(t, (0, 0))
        out = []
        for i in range(start, start + num):
            p = self.item_start + self.item_offsets[i]
            type_id, size = struct.unpack_from("<Ii", self.raw, p)
            out.append((type_id & 0xFFFF, struct.unpack_from(f"<{size // 4}i", self.raw, p + 8)))
        return out

    def data(self, index):
        if index < 0 or index >= len(self.data_offsets):
            return None
        start = self.data_offsets[index]
        end = self.data_offsets[index + 1] if index + 1 < len(self.data_offsets) else self.data_size
        blob = self.raw[self.data_start + start:self.data_start + end]
        return zlib.decompress(blob) if self.version == 4 else blob


# ---------------------------------------------------------------- harita
@dataclass
class MapData:
    width: int
    height: int
    game: np.ndarray                      # uint8 [h, w, 2]  index, flags
    front: np.ndarray | None = None       # uint8 [h, w, 2]
    tele: np.ndarray | None = None        # uint8 [h, w, 2]  number, type
    speedup: np.ndarray | None = None     # int16 [h, w, 4]  force, maxspeed, type, angle
    switch: np.ndarray | None = None      # uint8 [h, w, 4]  number, type, flags, delay
    tune: np.ndarray | None = None        # uint8 [h, w, 2]  number, type
    settings: list = field(default_factory=list)
    spawns: list = field(default_factory=list)  # piksel, DDNet sırasıyla (tür 0, 1, 2)

    @property
    def spawn(self):
        return self.spawns[0] if self.spawns else None

    def tile_mask(self, index):
        """game veya front katmanında `index` olan hücreler."""
        m = self.game[..., 0] == index
        if self.front is not None:
            m |= self.front[..., 0] == index
        return m


def _unpack_tileskip(blob, count):
    """Teeworlds 0.7 tarzı sıkıştırılmış tile verisi (tilemap sürümü >= 4)."""
    src = np.frombuffer(blob, np.uint8).reshape(-1, 4)
    out = np.repeat(src, src[:, 2].astype(np.int64) + 1, axis=0)[:count].copy()
    if len(out) != count:
        raise ValueError("eksik tile verisi")
    out[:, 2] = 0
    return out


def _layer_bytes(df, index, count, size, name):
    blob = df.data(index)
    if blob is None or len(blob) < count * size:
        raise ValueError(f"{name} katmanı bozuk")
    return blob[:count * size]


def parse_map(raw: bytes) -> MapData:
    df = DataFile(raw)
    layers = df.items_of_type(_MAPITEMTYPE_LAYER)
    physics = {}  # bayrak -> (tilemap sürümü, w, h, veri indeksi)
    for _, g in df.items_of_type(_MAPITEMTYPE_GROUP):
        start_layer, num_layers = g[5], g[6]
        for _, item in layers[start_layer:start_layer + num_layers]:
            if item[1] != _LAYERTYPE_TILES:
                continue
            version, w, h, flags = item[3], item[4], item[5], item[6]
            # DDRace alanları: v2 eski düzeninde isim yok, v3+ düzeninde 3 int isim var
            base = 15 if version == 2 else 18
            for k, bit in enumerate((_F_TELE, _F_SPEEDUP, _F_FRONT, _F_SWITCH, _F_TUNE)):
                if flags & bit:
                    physics[bit] = (version, w, h, item[base + k])
                    break
            else:
                if flags & _F_GAME:
                    physics[_F_GAME] = (version, w, h, item[14])
    if _F_GAME not in physics:
        raise ValueError("game katmanı yok")

    version, w, h, idx = physics[_F_GAME]
    n = w * h

    def tiles(version, w2, h2, index, name):
        blob = df.data(index)
        if blob is None:
            raise ValueError(f"{name} katmanı bozuk")
        if version >= 4:
            a = _unpack_tileskip(blob, w2 * h2)
        else:
            a = np.frombuffer(_layer_bytes(df, index, w2 * h2, 4, name), np.uint8).reshape(-1, 4)
        # Fizik, tüm katmanlarda game katmanının düz indeksini kullanır
        return a[:n, :2].reshape(h, w, 2).copy()

    m = MapData(w, h, tiles(version, w, h, idx, "game"))
    if _F_FRONT in physics:
        v, w2, h2, i = physics[_F_FRONT]
        m.front = tiles(v, w2, h2, i, "front")
    if _F_TELE in physics:
        i = physics[_F_TELE][3]
        m.tele = np.frombuffer(_layer_bytes(df, i, n, 2, "tele"), np.uint8).reshape(h, w, 2).copy()
    if _F_SPEEDUP in physics:
        i = physics[_F_SPEEDUP][3]
        dt = np.dtype([("force", "u1"), ("maxspeed", "u1"), ("type", "u1"), ("pad", "u1"), ("angle", "<i2")])
        a = np.frombuffer(_layer_bytes(df, i, n, 6, "speedup"), dt)
        m.speedup = np.stack([a["force"], a["maxspeed"], a["type"], a["angle"]], axis=1).astype(np.int16).reshape(h, w, 4)
    if _F_SWITCH in physics:
        i = physics[_F_SWITCH][3]
        m.switch = np.frombuffer(_layer_bytes(df, i, n, 4, "switch"), np.uint8).reshape(h, w, 4).copy()
    if _F_TUNE in physics:
        i = physics[_F_TUNE][3]
        m.tune = np.frombuffer(_layer_bytes(df, i, n, 2, "tune"), np.uint8).reshape(h, w, 2).copy()

    # harita ayarları (sunucu komutları)
    for item_id, item in df.items_of_type(_MAPITEMTYPE_INFO):
        if item_id == 0 and len(item) >= 6 and item[5] > -1:
            blob = df.data(item[5]) or b""
            m.settings = [s.decode("utf-8", "replace") for s in blob.split(b"\0") if s]
            break

    # spawn noktaları: CreateAllEntities sırası (satır, sütun; game sonra front)
    found = {0: [], 1: [], 2: []}
    entity_layers = [m.game] + ([m.front] if m.front is not None else [])
    for k, layer in enumerate(entity_layers):
        for t in range(3):
            ys, xs = np.nonzero(layer[..., 0] == ENTITY_OFFSET + 1 + t)
            found[t] += [(int(y), int(x), k) for y, x in zip(ys, xs)]
    for t in range(3):
        m.spawns += [(x * 32.0 + 16.0, y * 32.0 + 16.0) for y, x, _ in sorted(found[t])]
    return m


def load_map(path) -> MapData:
    with open(path, "rb") as f:
        return parse_map(f.read())


# ---------------------------------------------------------------- işlenmiş harita (.npz)
_LAYERS = ("game", "front", "tele", "speedup", "switch", "tune")


def save_processed(m: MapData, path):
    d = {k: getattr(m, k) for k in _LAYERS if getattr(m, k) is not None}
    d["spawns"] = np.array(m.spawns, np.float32).reshape(-1, 2)
    d["settings"] = np.array(m.settings, dtype=np.str_)
    np.savez_compressed(path, **d)


def load_processed(path) -> MapData:
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in _LAYERS if k in z.files}
        h, w = d["game"].shape[:2]
        return MapData(w, h, spawns=[tuple(map(float, s)) for s in z["spawns"]],
                       settings=[str(s) for s in z["settings"]], **d)


def to_teemap(m: MapData):
    """Simülatör için TeeMap oluşturur (switch/tune katmanları aktarılmaz)."""
    from teesim import TeeMap

    return TeeMap(m.game, front=m.front, tele=m.tele, speedup=m.speedup, spawn=m.spawn)
