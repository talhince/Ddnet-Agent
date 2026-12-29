"""DDNet demo okuyucu: demoyu kaydeden oyuncunun (yerel tee) durumunu tick tick çıkarır.

    from demoio import parse_demo, load_parsed, C
    d = parse_demo("x.demo", teemap)      # teemap: dead reckoning için (mapio.to_teemap)
    d.rows[:, C["x"]]

Her satır bir demo tick'idir (sunucu genelde her 2 tick'te bir snapshot yollar).
Tüm değerler ağ nesnesindeki ham tamsayılardır:
    x, y                 piksel
    vel_x, vel_y         1/256 piksel/tick
    angle                1/256 radyan
    hook_dx, hook_dy     1/256 birim vektör

Referans: ext/ddnet/src/engine/shared/{demo,snapshot,compression,huffman}.cpp,
          game/client/gameclient.cpp (Evolve), DDNet datasrc/network.py
"""
import ctypes
import hashlib
import struct
import uuid
from dataclasses import dataclass

import numpy as np

from mapio import read_demo_header
from teesim import _load

CORE = ["core_tick", "x", "y", "vel_x", "vel_y", "angle", "direction", "jumped", "hooked_player", "hook_state",
        "hook_tick", "hook_x", "hook_y", "hook_dx", "hook_dy"]
CHARACTER = ["player_flags", "health", "armor", "ammo", "weapon", "emote", "attack_tick"]
DDNET = ["flags", "freeze_end", "jumps", "tele_checkpoint", "strong_weak_id", "jumped_total", "ninja_tick",
         "freeze_start", "target_x", "target_y"]
# DDNetCharacter alanları eski sunucularda kısa olabilir (network.py varsayılanları)
DDNET_DEFAULT = [0, 0, 2, -1, 0, -1, -1, -1, 0, 0]
COLUMNS = ["tick", *CORE, *CHARACTER, "has_ddnet", *DDNET, "game_state_flags", "warmup_timer", "other_dist",
           "snapped"]
C = {name: i for i, name in enumerate(COLUMNS)}

# CHARACTERFLAG_*
FLAG_NAMES = ["SOLO", "JETPACK", "COLLISION_DISABLED", "ENDLESS_HOOK", "ENDLESS_JUMP", "SUPER",
              "HAMMER_HIT_DISABLED", "SHOTGUN_HIT_DISABLED", "GRENADE_HIT_DISABLED", "LASER_HIT_DISABLED",
              "HOOK_HIT_DISABLED", "TELEGUN_GUN", "TELEGUN_GRENADE", "TELEGUN_LASER", "WEAPON_HAMMER", "WEAPON_GUN",
              "WEAPON_SHOTGUN", "WEAPON_GRENADE", "WEAPON_LASER", "WEAPON_NINJA", "MOVEMENTS_DISABLED", "IN_FREEZE",
              "PRACTICE_MODE", "LOCK_MODE", "TEAM0_MODE", "INVINCIBLE"]
FLAG = {n: 1 << i for i, n in enumerate(FLAG_NAMES)}

# varsayılan tune değerleri (*100), ilk 16 parametre: yer/hava hareketi, hook, yerçekimi, velramp
DEFAULT_TUNES = [1000, 200, 50, 1320, 1200, 500, 150, 95, 38000, 8000, 300, 1500, 50, 55000, 200000, 140]

# net nesnesi boyutları (int sayısı); delta içinde boyutu yazılmayan türler
_STATIC_SIZES = {1: 10, 2: 6, 3: 5, 4: 4, 5: 3, 6: 8, 7: 4, 8: 15, 9: 22, 10: 5, 11: 17, 12: 3, 13: 2, 14: 2, 15: 2,
                 16: 2, 17: 3, 18: 3, 19: 3, 20: 3}
_OBJ_GAMEINFO, _OBJ_CHARACTER, _OBJ_PLAYERINFO, _OBJ_CLIENTINFO = 6, 9, 10, 11
_MSG_SV_TUNEPARAMS = 6

_NAMESPACE = bytes.fromhex("e05ddaaac4e64cfbb6425d48e80c0029")


def _ddnet_uuid_ints(name):
    d = bytearray(hashlib.md5(_NAMESPACE + name.encode()).digest())
    d[6] = (d[6] & 0x0F) | 0x30
    d[8] = (d[8] & 0x3F) | 0x80
    return list(struct.unpack(">4i", bytes(uuid.UUID(bytes=bytes(d)).bytes)))


_DDNET_CHARACTER_UUID = _ddnet_uuid_ints("character@netobj.ddnet.tw")


def _decompressor():
    lib = _load()
    fn = lib.ts_demo_decompress
    fn.restype = ctypes.c_int
    fn.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    buf = (ctypes.c_int32 * 65536)()

    def run(data):
        n = fn(data, len(data), buf, len(buf))
        if n < 0:
            raise ValueError("chunk açılamadı")
        return buf[:n]

    return run


def iter_chunks(f, version):
    """(tür, tick, veri) üretir. tür: 'tick' | 1 (snapshot) | 2 (mesaj) | 3 (delta)."""
    tick = -1
    while True:
        b = f.read(1)
        if not b:
            return
        c = b[0]
        if c & 0x80:  # tick işareti
            if version < 5 and c & 0x3F:
                tick += c & 0x3F
            elif version >= 5 and c & 0x20:
                tick += c & 0x1F
            else:
                t = f.read(4)
                if len(t) != 4:
                    return
                tick = struct.unpack(">i", t)[0]
            yield "tick", tick, None
            continue
        kind, size = (c & 0x60) >> 5, c & 0x1F
        if size == 30:
            size = f.read(1)[0]
        elif size == 31:
            size = int.from_bytes(f.read(2), "little")
        data = f.read(size)
        if len(data) != size:
            return  # yarım kalmış kayıt
        yield kind, tick, data


def _full_snapshot(ints):
    data_size, num = ints[0], ints[1]
    offsets = ints[2:2 + num]
    base = 2 + num
    items = {}
    for i, off in enumerate(offsets):
        end = offsets[i + 1] if i + 1 < num else data_size
        p = base + off // 4
        items[ints[p]] = ints[p + 1:base + end // 4]
    return items


def _apply_delta(prev, d):
    num_deleted, num_updated = d[0], d[1]
    p = 3
    items = dict(prev)
    for key in d[p:p + num_deleted]:
        items.pop(key, None)
    p += num_deleted
    for _ in range(num_updated):
        typ, ident = d[p], d[p + 1]
        p += 2
        size = _STATIC_SIZES.get(typ)
        if size is None:
            size = d[p]
            p += 1
        if size < 0 or p + size > len(d):
            raise ValueError("bozuk delta")
        key = (typ << 16) | ident
        new = d[p:p + size]
        p += size
        old = prev.get(key)
        if old is not None:
            if len(old) != size:
                raise ValueError("delta boyutu uyuşmuyor")
            new = [((a + b + 0x80000000) & 0xFFFFFFFF) - 0x80000000 for a, b in zip(old, new)]
        items[key] = new
    return items


def _packed_ints(data):
    out, i, n = [], 0, len(data)
    while i < n:
        sign = (data[i] >> 6) & 1
        v = data[i] & 0x3F
        shift = 6
        while data[i] & 0x80:
            i += 1
            if i >= n:
                return out
            v |= (data[i] & 0x7F) << shift
            shift += 7
        i += 1
        out.append(v ^ -sign)
    return out


def _tw_string(ints):
    b = bytearray()
    for v in ints:
        b += bytes((((v >> s) & 0xFF) - 128) & 0xFF for s in (24, 16, 8, 0))
    return bytes(b).split(b"\0", 1)[0].decode("utf-8", "replace")


def _local_row(tick, items):
    """Snapshot'tan yerel oyuncunun satırı; karakter yoksa (ölü/izleyici) None."""
    local = None
    for key, v in items.items():
        if key >> 16 == _OBJ_PLAYERINFO and v[0] == 1:
            local = v[1]
            break
    if local is None:
        return None, None
    ch = items.get((_OBJ_CHARACTER << 16) | local)
    if ch is None:
        return local, None

    ddnet_type = None
    for key, v in items.items():
        if key >> 16 == 0 and v[:4] == _DDNET_CHARACTER_UUID:
            ddnet_type = key & 0xFFFF
            break
    ddnet = items.get((ddnet_type << 16) | local) if ddnet_type is not None else None
    has = ddnet is not None
    ddnet = list(ddnet[:len(DDNET)]) if has else []
    ddnet += DDNET_DEFAULT[len(ddnet):]

    state_flags = warmup = 0
    other = 1 << 30
    for key, v in items.items():
        typ = key >> 16
        if typ == _OBJ_GAMEINFO:
            state_flags, warmup = v[1], v[3]
        elif typ == _OBJ_CHARACTER and key & 0xFFFF != local:
            other = min(other, int(((v[1] - ch[1]) ** 2 + (v[2] - ch[2]) ** 2) ** 0.5))
    return local, [tick, *ch[:22], int(has), *ddnet, state_flags, warmup, other, 1]


@dataclass
class DemoData:
    rows: np.ndarray        # int32 [N, len(COLUMNS)]
    map_name: str
    map_crc: int
    player: str
    tune_ticks: np.ndarray  # int32 [K]
    tunes: np.ndarray       # int32 [K, P] (*100)
    errors: int             # açılamayan/uygulanamayan snapshot sayısı


def parse_demo(path, teemap=None) -> DemoData:
    """teemap verilirse dead reckoning uygulanır (verilmezse x/y eski kalabilir)."""
    decompress = _decompressor()
    rows, tunes = [], []
    items, player, errors = None, "", 0
    cur_tick, fresh = None, False
    with open(path, "rb") as f:
        header = read_demo_header(f)
        f.seek(header.map_offset + header.map_size)

        def emit():
            nonlocal player
            if cur_tick is None or items is None:
                return
            local, row = _local_row(cur_tick, items)
            if row is None:
                return
            if not player:
                info = items.get((_OBJ_CLIENTINFO << 16) | local)
                if info:
                    player = _tw_string(info[:4])
            row[-1] = int(fresh)
            rows.append(row)

        for kind, tick, data in iter_chunks(f, header.version):
            if kind == "tick":
                emit()
                cur_tick, fresh = tick, False
                continue
            try:
                ints = decompress(data)
                if kind == 1:
                    items, fresh = _full_snapshot(ints), True
                elif kind == 3 and items is not None:
                    items, fresh = _apply_delta(items, ints), True
                elif kind == 2:
                    msg = _packed_ints(struct.pack(f"<{len(ints)}i", *ints))
                    if msg and msg[0] == _MSG_SV_TUNEPARAMS << 1:
                        tunes.append((tick, msg[1:]))
            except (ValueError, IndexError):
                errors += 1
        emit()

    a = np.array(rows, np.int64).reshape(-1, len(COLUMNS)).astype(np.int32)
    if teemap is not None and len(a):
        _evolve(a, teemap)
    width = max((len(t) for _, t in tunes), default=0)
    return DemoData(a, header.map_name, header.map_crc, player,
                    np.array([t for t, _ in tunes], np.int32),
                    np.array([t + [0] * (width - len(t)) for _, t in tunes], np.int32).reshape(len(tunes), width),
                    errors)


def _evolve(a, teemap):
    """Eski (dead reckoning) karakter çekirdeklerini snapshot tick'ine ileri sarar."""
    lib = _load()
    fn = lib.ts_evolve
    fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int]
    lag = a[:, C["tick"]] - a[:, C["core_tick"]]
    idx = np.nonzero((a[:, C["core_tick"]] > 0) & (lag > 0) & (lag <= 150))[0]
    if not len(idx):
        return
    core = np.ascontiguousarray(a[idx, C["core_tick"]:C["core_tick"] + len(CORE)], np.int32)
    target = np.ascontiguousarray(a[idx, C["tick"]], np.int32)
    fn(teemap._h, core.ctypes.data_as(ctypes.c_void_p), target.ctypes.data_as(ctypes.c_void_p), len(idx))
    # core_tick sütununu koru: verinin ne kadar eski olduğunu gösterir
    a[idx, C["x"]:C["core_tick"] + len(CORE)] = core[:, 1:]


_GAMESTATEFLAG_RACETIME = 8


def race_segment(rows):
    """Son yarışın satır aralığı: (start_tick, ilk_satır, bitiş_satırı) ya da None.

    Sunucu yarış sürerken GameInfo'da RACETIME bayrağı ve warmup_timer = -start_tick yollar.
    rows[ilk:bitiş] yarış satırlarıdır; rows[bitiş] (varsa) sayacın durduğu ilk satırdır.
    """
    racing = (rows[:, C["game_state_flags"]] & _GAMESTATEFLAG_RACETIME) != 0
    if not racing.any():
        return None
    last = int(np.nonzero(racing)[0][-1])
    warmup = rows[:, C["warmup_timer"]]
    start_tick = -int(warmup[last])
    same = racing & (np.abs(warmup - warmup[last]) <= 5)  # değer yarış içinde 1-2 tick oynayabiliyor
    first = last
    while first > 0 and same[first - 1]:
        first -= 1
    return start_tick, first, last + 1


def save_parsed(d: DemoData, path):
    np.savez_compressed(path, rows=d.rows, columns=np.array(COLUMNS), map_name=d.map_name, map_crc=d.map_crc,
                        player=d.player, tune_ticks=d.tune_ticks, tunes=d.tunes, errors=d.errors)


def load_parsed(path) -> DemoData:
    with np.load(path, allow_pickle=False) as z:
        assert [str(s) for s in z["columns"]] == COLUMNS, "eski biçim: parse_demos.py yeniden çalıştırılmalı"
        return DemoData(z["rows"], str(z["map_name"]), int(z["map_crc"]), str(z["player"]), z["tune_ticks"],
                        z["tunes"], int(z["errors"]))
