"""Thin wrapper over the C engine."""
from __future__ import annotations

import ctypes
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numpy.ctypeslib import ndpointer

from . import _engine

_L = ctypes.CDLL(_engine.__file__)
_I, _F, _V = ctypes.c_int, ctypes.c_float, ctypes.c_void_p
_U64, _F32, _I32 = (ndpointer(t, flags="C") for t in (np.uint64, np.float32, np.int32))
for _name, _res, _args in (
    ("ix_new", _V, [_I, _U64, _F32, _I32, _I, _I]),
    ("ix_table", None, [_V, _I]),
    ("ix_free", None, [_V]),
    ("ix_shortlist", _I, [_V, _I, _U64, _F32, _I, _I, _I, _I, _I, _I32, _I32]),
    ("ix_check", None, [_V, _I, _U64, _F32, _I, _I32, _I, _F, _F, _I, _V, _I, _I32, _F32]),
    ("check", _I, [_I, _U64, _F32, _I, _U64, _F32, _I, _F, _F, _I, _F32]),
    ("scan", _I, [_I, _F32, _I, _F, _I, _I32, _I32, _I]),
    ("jpeg8_room", _I, []),
    ("net_room", _I, []),
    ("flash_grey", _I, [ndpointer(np.uint8, flags="C"), _I, _I, _I, _F32, _V, _F32, ndpointer(np.int8, flags="C")]),
    ("flash_files", None, [_V, _I, _F32, _F32, ndpointer(np.int8, flags="C"), ndpointer(np.uint8, flags="C")]),
    ("jpeg8", _I, [_V, ctypes.c_int64, _V, _I, _V, _V]),
    ("jpeg_side", _I, [_V, ctypes.c_int64]),
    ("read_files", _I, [_V, _I, _V, ctypes.c_int64, _V, _V]),
    ("shrink", _I, [_V, _I, _I, _I, _I, _V]),
    ("look", _I, [_V, _I, _I, _I, _V, _I, _V, _V]),
    ("orb_room", ctypes.c_int64, [_I, _I, _I]),
    ("orb", _I, [ndpointer(np.uint8, flags="C"), _I, _I, _I, _I, _V, _U64, _F32]),
):
    getattr(_L, _name).restype, getattr(_L, _name).argtypes = _res, _args

MAX_BITS, RATIO, TOLERANCE, GUESSES = 72, 0.9, 3.5, 60
FILES = 8 << 20  # bytes of files each thread reads in one go; bigger ones are opened the normal way
TABLES, VOTE_BITS, CROWDED, SHORTLIST, MIN_VOTES = 12, 60, 50, 8, 3


def agree(p, q) -> tuple[int, np.ndarray]:
    """How many features of two pictures match in one consistent position, and the 2 x 3 map from p to q."""
    t = np.zeros(6, np.float32)
    n = _L.check(len(p.bits), p.bits, p.spots, len(q.bits), q.bits, q.spots, MAX_BITS, RATIO, TOLERANCE, GUESSES, t)
    return n, t.reshape(2, 3)


def scan(row: np.ndarray, skip: int, cut: float, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Positions of the k largest numbers, best first, and of every number >= cut. `skip` is left out."""
    near, hits = np.empty(max(k, 1), np.int32), np.empty(256, np.int32)
    n = _L.scan(len(row), row, skip, cut, k, near, hits, len(hits))
    if n > len(hits):
        hits = np.empty(n, np.int32)
        _L.scan(len(row), row, skip, cut, k, near, hits, n)
    return near[:k], hits[:n]


class _Desk(threading.local):
    """Memory each thread keeps between pictures: asking for it afresh takes longer than using it."""

    def __init__(self):
        self.out, self.info = np.empty(1 << 18, np.uint8), np.empty(3, np.int32)
        self.room, self.net = np.empty(_L.jpeg8_room() // 8 + 1, np.uint64), np.empty(_L.net_room() // 8 + 1, np.uint64)
        self.orb, self.files = np.empty(0, np.uint64), np.empty(0, np.uint8)


_desk = _Desk()


def features(g: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Up to n ORB features of a grey picture: 256 bits each, and x, y, size, angle."""
    h, w = g.shape
    room = _L.orb_room(w, h, 3 * n)
    if len(_desk.orb) * 8 < room:
        _desk.orb = np.empty(room // 8 + 1, np.uint64)
    bits, spots = np.empty((n, 4), np.uint64), np.empty((n, 4), np.float32)
    k = _L.orb(np.ascontiguousarray(g), w, h, 3 * n, n, _desk.orb.ctypes.data, bits, spots) if room else 0
    return (bits, spots) if k == n else (bits[:k].copy(), spots[:k].copy())


def jpeg8(b) -> tuple[np.ndarray, int] | None:
    """A JPEG as grey at 1/8 size and its Exif orientation, or None if it needs opening the normal way.

    The array is only valid until this thread reads the next one.
    """
    a, d = np.frombuffer(b, np.uint8), _desk
    r = _L.jpeg8(a.ctypes.data, len(a), d.out.ctypes.data, len(d.out), d.info.ctypes.data, d.room.ctypes.data)
    w, h, turn = d.info.tolist()
    if r < 0:
        d.out = np.empty(w * h, np.uint8)
        r = _L.jpeg8(a.ctypes.data, len(a), d.out.ctypes.data, len(d.out), d.info.ctypes.data, d.room.ctypes.data)
    return (d.out[: w * h].reshape(h, w), turn) if r > 0 else None


def flash_grey(g: np.ndarray, turn: int, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """One grey picture: the `flash` network's numbers, the 32 x 32 details, and whether there is nothing in it."""
    out, fine = np.empty(64, np.float32), np.empty(1024, np.int8)
    return out, fine, _L.flash_grey(np.ascontiguousarray(g), g.shape[1], g.shape[0], turn, weights, _desk.net.ctypes.data, out, fine) == 2


def _names(paths: list):
    if os.name == "nt":
        return (ctypes.c_wchar_p * len(paths))(*map(os.fspath, paths))
    return (ctypes.c_char_p * len(paths))(*map(os.fsencode, paths))


def flash_files(paths: list, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The same for many JPEG files in one go, from disk to numbers. A 0 means: open that one the normal way."""
    out, fine, done = np.empty((len(paths), 64), np.float32), np.empty((len(paths), 1024), np.int8), np.empty(len(paths), np.uint8)
    _L.flash_files(_names(paths), len(paths), weights, out, fine, done)
    return out, fine, done


def jpeg_side(b: bytes) -> int:
    """Longest edge from a JPEG header, without decoding it. 0 if unknown."""
    return _L.jpeg_side(b, len(b))


def read_files(paths: list):
    """For each file its bytes, only valid until the next one is asked for, and the longest edge if it is a JPEG.

    None instead of the bytes: open that one the normal way.
    """
    d = _desk
    if not len(d.files):
        d.files = np.empty(FILES, np.uint8)
    while paths:
        size, side = np.empty(len(paths), np.int64), np.empty(len(paths), np.int32)
        k, at = _L.read_files(_names(paths), len(paths), d.files.ctypes.data, FILES, size.ctypes.data, side.ctypes.data), 0
        for n, s in zip(size[:k].tolist(), side[:k].tolist()):
            yield (d.files[at : at + n], s) if n > 0 else (None, 0)
            at += max(n, 0)
        paths = paths[k:]


def shrink(g: np.ndarray, w: int, h: int) -> np.ndarray | None:
    """Smaller, by averaging. None if it would not be smaller both ways."""
    out = np.empty((h, w), np.uint8)
    return out if _L.shrink(g.ctypes.data, g.shape[1], g.shape[0], w, h, out.ctypes.data) else None


def look(g: np.ndarray, thumb: np.ndarray, x: np.ndarray) -> tuple[bool, float]:
    """Fills the thumb and the network's input, unless the picture is too narrow (False), and measures the contrast."""
    c = ctypes.c_double()
    ok = _L.look(g.ctypes.data, g.shape[1], g.shape[0], len(thumb), thumb.ctypes.data, len(x), x.ctypes.data, ctypes.byref(c))
    return bool(ok), c.value


class Index:
    """Finds the pictures that share features with a given one."""

    def __init__(self, bits: np.ndarray, spots: np.ndarray, starts: np.ndarray, threads: int):
        self._keep = bits, spots, starts = np.ascontiguousarray(bits), np.ascontiguousarray(spots), starts.astype(np.int32)
        # longer keys for bigger libraries, so each lookup keeps returning a handful of features
        key = min(28, max(20, round(math.log2(len(bits) + 1) - 1.3)))
        self._p = _L.ix_new(len(starts) - 1, bits, spots, self._keep[2], TABLES, key)
        # each table needs 8 bytes a feature while it is built, so big ones are built a few at a time
        with ThreadPoolExecutor(min(threads, TABLES if len(bits) < 10_000_000 else 3)) as pool:
            list(pool.map(lambda t: _L.ix_table(self._p, t), range(TABLES)))

    def __del__(self):
        if getattr(self, "_p", None):
            _L.ix_free(self._p)
            self._p = None

    def search(self, bits, spots, also=(), skip: int = -1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Candidates, their agreement, and the map onto each. `also` adds candidates found some other way."""
        ids, votes, score = (np.empty(SHORTLIST, np.int32) for _ in range(3))
        if len(bits) < 4:
            return ids[:0], score[:0], np.zeros((0, 2, 3), np.float32)
        _L.ix_shortlist(self._p, len(bits), bits, spots, len(bits), VOTE_BITS, CROWDED, SHORTLIST, skip, ids, votes)
        ids = ids[votes >= MIN_VOTES]
        ids = np.r_[ids, np.setdiff1d(np.asarray(also, np.int32), np.r_[ids, skip])].astype(np.int32)
        score, maps = np.zeros(len(ids), np.int32), np.zeros((len(ids), 6), np.float32)
        if len(ids):
            _L.ix_check(self._p, len(bits), bits, spots, len(ids), ids, MAX_BITS, RATIO, TOLERANCE, GUESSES, None, 0, score, maps)
        return ids, score, maps.reshape(-1, 2, 3)
