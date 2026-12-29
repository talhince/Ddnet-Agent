"""Python (ctypes + numpy) wrapper for the teesim C++ simulator.

    from teesim import TeeMap, TeeBatch, S
    m = TeeMap.from_arrays(game, spawn=(x, y))       # game: uint8 [h, w, 2] (index, flags)
    b = TeeBatch(m, n=256)
    b.step(inputs)                                   # int32 [n, 5]: dir, target_x, target_y, jump, hook
    st = b.state()                                   # float32 [n, S.DIM]
    ob = b.obs(31, 41)                               # uint8 [n, 31, 41] tile categories
"""
import ctypes
import os

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_LIBNAME = "teesim.dll" if os.name == "nt" else "libteesim.so"
_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    path = os.path.join(_HERE, _LIBNAME)
    if not os.path.exists(path):
        import build

        build.build()
    lib = ctypes.CDLL(path)
    P = ctypes.c_void_p
    lib.ts_state_dim.restype = ctypes.c_int
    lib.ts_num_categories.restype = ctypes.c_int
    lib.ts_map_new.restype = P
    lib.ts_map_new.argtypes = [ctypes.c_int, ctypes.c_int, P, P, P, P, ctypes.c_float, ctypes.c_float]
    lib.ts_map_free.argtypes = [P]
    lib.ts_map_categories.argtypes = [P, P]
    lib.ts_batch_new.restype = P
    lib.ts_batch_new.argtypes = [P, ctypes.c_int, ctypes.c_uint32]
    lib.ts_batch_free.argtypes = [P]
    lib.ts_batch_set_map.argtypes = [P, ctypes.c_int, P]
    lib.ts_batch_fill.argtypes = [P, P, ctypes.c_int]
    lib.ts_set_hook_fire_speed.argtypes = [P, P, P]
    lib.ts_reset.argtypes = [P, P, P, P]
    lib.ts_step.argtypes = [P, P, ctypes.c_int]
    lib.ts_set_motion.argtypes = [P, P, P]
    lib.ts_get_state.argtypes = [P, P]
    lib.ts_get_obs.argtypes = [P, ctypes.c_int, ctypes.c_int, P]
    _lib = lib
    return lib


class S:
    """Indices into the state vector returned by TeeBatch.state()."""

    POS_X, POS_Y, VEL_X, VEL_Y, HOOK_STATE, HOOK_X, HOOK_Y, HOOK_TICK, JUMPED, JUMPED_TOTAL, JUMPS, \
        GROUNDED, FREEZE_TIME, DEEP_FROZEN, LIVE_FROZEN, ENDLESS_HOOK, ENDLESS_JUMP, STARTED, FINISHED, \
        ALIVE, COLLIDING, TICK, FREEZE_COUNT, TELEPORTED, START_TICK, FINISH_TICK, DIM = range(27)


class CAT:
    """Tile categories used in observations."""

    AIR, SOLID, NOHOOK, FREEZE, DEATH, UNFREEZE, FINISH, START, STOPPER, TELE, SPEEDUP, SPECIAL, NUM = range(13)


# Hook states (DDNet)
HOOK_RETRACTED, HOOK_IDLE, HOOK_FLYING, HOOK_GRABBED = -1, 0, 4, 5


def _ptr(a):
    return None if a is None else a.ctypes.data_as(ctypes.c_void_p)


class TeeMap:
    def __init__(self, game, front=None, tele=None, speedup=None, spawn=None):
        lib = _load()
        game = np.ascontiguousarray(game, dtype=np.uint8)
        assert game.ndim == 3 and game.shape[2] == 2, "game must be uint8 [h, w, 2]"
        self.h, self.w = game.shape[:2]
        self.game = game
        self.front = None if front is None else np.ascontiguousarray(front, dtype=np.uint8)
        self.tele = None if tele is None else np.ascontiguousarray(tele, dtype=np.uint8)
        self.speedup = None if speedup is None else np.ascontiguousarray(speedup, dtype=np.int16)
        if spawn is None:
            raise ValueError("spawn position (pixels) required")
        self.spawn = (float(spawn[0]), float(spawn[1]))
        self._h = lib.ts_map_new(self.w, self.h, _ptr(self.game), _ptr(self.front), _ptr(self.tele),
                                 _ptr(self.speedup), self.spawn[0], self.spawn[1])
        cats = np.empty((self.h, self.w), dtype=np.uint8)
        lib.ts_map_categories(self._h, _ptr(cats))
        self.categories = cats

    @classmethod
    def from_arrays(cls, game, **kw):
        return cls(game, **kw)

    def __del__(self):
        if getattr(self, "_h", None) and _lib is not None:
            _lib.ts_map_free(self._h)
            self._h = None


class TeeBatch:
    def __init__(self, tmap: TeeMap, n: int, seed: int = 1):
        lib = _load()
        self.map = tmap  # keep alive
        self.maps = [tmap] * n
        self.n = n
        self._h = lib.ts_batch_new(tmap._h, n, seed & 0xFFFFFFFF)
        self._state = np.empty((n, S.DIM), dtype=np.float32)

    def set_map(self, i: int, tmap: TeeMap):
        """i. tee'yi başka haritaya taşır; ardından reset() gerekir."""
        self.maps[i] = tmap  # keep alive
        _lib.ts_batch_set_map(self._h, int(i), tmap._h)

    def fill_from(self, src: "TeeBatch", i: int):
        """Bütün tee'leri src'nin i. tee'sinin kopyası yapar (gizli durum ve harita dahil)."""
        self.maps = [src.maps[i]] * self.n
        _lib.ts_batch_fill(self._h, src._h, int(i))

    def set_hook_fire_speed(self, speed, mask=None):
        """speed: int32 [n], *100 (DDNet 8000). reset() varsayılana döndürür."""
        v = np.ascontiguousarray(speed, dtype=np.int32)
        assert v.shape == (self.n,)
        m = None if mask is None else np.ascontiguousarray(mask, dtype=np.int32)
        _lib.ts_set_hook_fire_speed(self._h, _ptr(m), _ptr(v))

    def reset(self, mask=None, pos=None, started=None):
        m = None if mask is None else np.ascontiguousarray(mask, dtype=np.int32)
        p = None if pos is None else np.ascontiguousarray(pos, dtype=np.float32)
        s = None if started is None else np.ascontiguousarray(started, dtype=np.int32)
        _lib.ts_reset(self._h, _ptr(m), _ptr(p), _ptr(s))

    def set_motion(self, values, mask=None):
        """reset() sonrası hareket durumu. values: int32 [n, 8] = vel_x, vel_y (1/256 piksel/tick),
        jumped, jumped_total, jumps, endless_hook, endless_jump, tele_checkpoint."""
        v = np.ascontiguousarray(values, dtype=np.int32)
        assert v.shape == (self.n, 8)
        m = None if mask is None else np.ascontiguousarray(mask, dtype=np.int32)
        _lib.ts_set_motion(self._h, _ptr(m), _ptr(v))

    def step(self, inputs, repeat: int = 1):
        a = np.ascontiguousarray(inputs, dtype=np.int32)
        assert a.shape == (self.n, 5)
        _lib.ts_step(self._h, _ptr(a), int(repeat))

    def state(self):
        _lib.ts_get_state(self._h, _ptr(self._state))
        return self._state.copy()

    def obs(self, oh: int, ow: int):
        out = np.empty((self.n, oh, ow), dtype=np.uint8)
        _lib.ts_get_obs(self._h, oh, ow, _ptr(out))
        return out

    def __del__(self):
        if getattr(self, "_h", None) and _lib is not None:
            _lib.ts_batch_free(self._h)
            self._h = None
