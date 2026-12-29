"""Simülatör doğrulama: demo satırları arasındaki girdileri arar, birebir eşleşmeyi ölçer.

    from verify import verify_demo
    v = verify_demo(parsed, teemap)
    v.status      # satır başına: 0 eşleşti, 1 eşleşmedi, 2 denenmedi
    v.inputs      # [N, 4, 5] eşleşen geçişin tick başına girdileri (dir, tx, ty, jump, hook)
    verify_demo(parsed, teemap, states=True)   # ayrıca tick başına durum (veri seti için)

Girdiler bölüm (snapshot'tan yüklenen satır + ardından eşleşenler) boyunca tutarlıdır: replay() ile
yalnızca kök satırdan başlayıp bütün satırlar yeniden üretilebilir.
"""
import ctypes
from dataclasses import dataclass

import numpy as np

from demoio import C, FLAG
from teesim import S, _load

# tee/sim/teeverify.inl içindeki VR_* sırası
FIELDS = ["tick", "x", "y", "vel_x", "vel_y", "direction", "jumped", "hook_state", "hook_tick", "hook_x", "hook_y",
          "hook_dx", "hook_dy", "freeze_end", "jumps", "jumped_total", "freeze_start", "flags", "tele_checkpoint",
          "target_x", "target_y"]
COMPARED = FIELDS[1:FIELDS.index("jumped_total") + 1]
MATCH, MISMATCH, SKIPPED = 0, 1, 2
_TUNE_HOOK_FIRE_SPEED = 9


@dataclass
class Verification:
    status: np.ndarray   # uint8 [N]
    inputs: np.ndarray   # int32 [N, 4, 5]
    rows: np.ndarray     # int32 [N, len(FIELDS)] demodaki değerler
    pred: np.ndarray     # int32 [N, len(FIELDS)] eşleşmeyen satırda en yakın adayın değerleri
    root: np.ndarray     # int8 [N] bölüm kök satırında kök durum (0/1), diğerlerinde -1
    meta: np.ndarray     # int32 [N, 4, 2] tick başına (hook_fire_speed*100, ışınlayıcı çıkışı / -1)
    states: np.ndarray | None = None  # float32 [N, 4, S.DIM] girdiden ÖNCEKİ durum


def _p(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def hook_speeds(d):
    """Satır başına geçerli hook_fire_speed (*100); tune mesajı yoksa 0 (= varsayılan)."""
    out = np.zeros(len(d.rows), np.int32)
    if len(d.tune_ticks) and d.tunes.shape[1] > _TUNE_HOOK_FIRE_SPEED:
        i = np.searchsorted(d.tune_ticks, d.rows[:, C["tick"]], side="left") - 1
        out = np.where(i >= 0, d.tunes[np.maximum(i, 0), _TUNE_HOOK_FIRE_SPEED], 0).astype(np.int32)
    return out


def verify_demo(d, teemap, use_tunes=False, states=False) -> Verification:
    lib = _load()
    lib.ts_verify_fields.restype = ctypes.c_int
    assert lib.ts_verify_fields() == len(FIELDS), "DLL eski: python tee/build.py"
    lib.ts_verify.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] + [ctypes.c_void_p] * 6
    n = len(d.rows)
    rows = np.ascontiguousarray(d.rows[:, [C[f] for f in FIELDS]], np.int32)
    speeds = np.ascontiguousarray(hook_speeds(d) if use_tunes else np.zeros(n, np.int32), np.int32)
    status = np.empty(n, np.uint8)
    inputs = np.empty((n, 4, 5), np.int32)
    pred = np.empty_like(rows)
    root = np.empty(n, np.int8)
    meta = np.empty((n, 4, 2), np.int32)
    st = np.empty((n, 4, S.DIM), np.float32) if states else None
    lib.ts_verify(teemap._h, _p(rows), _p(speeds), n, _p(status), _p(inputs), _p(pred),
                  None if st is None else _p(st), _p(meta), _p(root))
    return Verification(status, inputs, rows, pred, root, meta, st)


def replay(teemap, root_row, variant, inputs, meta):
    """Bir bölümü kök satırdan oynatır: int32 [T, len(FIELDS)], her tick'ten sonraki snapshot alanları.

    root_row: int32 [len(FIELDS)], inputs: int32 [T, 5], meta: int32 [T, 2].
    """
    lib = _load()
    lib.ts_replay.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 2 + [ctypes.c_void_p] * 3
    row = np.ascontiguousarray(root_row, np.int32)
    a = np.ascontiguousarray(inputs, np.int32)
    m = np.ascontiguousarray(meta, np.int32)
    out = np.empty((len(a), len(FIELDS)), np.int32)
    lib.ts_replay(teemap._h, _p(row), int(variant), len(a), _p(a), _p(m), _p(out))
    return out


def frozen_rows(d):
    """Geçişin (önceki ya da bu satır) freeze içerdiği satırlar."""
    f = (d.rows[:, C["freeze_end"]] != 0) | ((d.rows[:, C["flags"]] & FLAG["IN_FREEZE"]) != 0)
    f[1:] |= f[:-1].copy()
    return f
