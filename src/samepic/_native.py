"""Thin wrapper over the C engine."""
from __future__ import annotations

import ctypes
import math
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
    ("spread", _I, [_I, _F32, _F32, _F, _F, _I, _I, _I32]),
):
    getattr(_L, _name).restype, getattr(_L, _name).argtypes = _res, _args

MAX_BITS, RATIO, TOLERANCE, GUESSES = 72, 0.9, 3.5, 60
TABLES, VOTE_BITS, CROWDED, SHORTLIST, MIN_VOTES = 12, 60, 50, 8, 3


def spread(xy: np.ndarray, strength: np.ndarray, shape, n: int) -> np.ndarray:
    out = np.empty(n, np.int32)
    return out[: _L.spread(len(xy), np.ascontiguousarray(xy.reshape(-1, 2)), strength, shape[1], shape[0], 5, n, out)]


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
