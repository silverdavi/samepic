from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Literal, NamedTuple

import cv2
import numpy as np

from . import _native
from ._overlay import evidence, overlay
from ._print import Print, Unreadable, features, fingerprint, flash, flash_files, load, open_all, quick

Mode = Literal["auto", "accurate", "fast", "flash"]
MODES = ("auto", "accurate", "fast", "flash")
EXTENSIONS = {".jpg", ".jpeg", ".jpe", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif", ".avif", ".heic", ".heif", ".hif"}

# Cutoffs. See "How sure is it?" in the README for how they were chosen.
ALIKE = 0.90  # likeness from the tiny network; enough by itself only in `fast`
FLASH_NEAR, FLASH_SAME, FLASH_HINT = 0.70, 0.75, 0.10  # `flash`: likeness worth a second look, details that settle it, details that ALIKE needs too
SAME_TILES = 0.5  # `auto` and `accurate` also want this share of the picture to match, tile by tile
EVIDENCE = 6.5  # matching features, discounted where the pixels underneath disagree
NEAREST = 4  # extra candidates suggested by the network
GREY_BUDGET = 1 << 30  # bytes of small pictures `auto` keeps, to avoid opening files twice


class Match(NamedTuple):
    image: object
    score: float


@dataclass
class Groups:
    """Groups of copies. Loop over it to get lists of pictures."""

    groups: list[list]
    skipped: dict = field(default_factory=dict)  # picture -> why it could not be read
    checked: int = 0

    def __iter__(self):
        return iter(self.groups)

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, i):
        return self.groups[i]

    @property
    def extras(self) -> int:
        """How many pictures are copies of another one."""
        return sum(len(g) - 1 for g in self.groups)

    def __repr__(self):
        s = f", {len(self.skipped)} skipped" if self.skipped else ""
        return f"<{len(self)} groups, {self.extras} extra copies in {self.checked} pictures{s}>"


def _mode(mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}, not {mode!r}")
    return mode


def _threads(n: int | None) -> int:
    return max(1, n or os.cpu_count() or 1)


def _scale(x, cut, top):
    """0..100 with the cutoff at 50."""
    x = np.asarray(x, np.float64)
    return np.where(x < cut, 50 * np.clip(x, 0, None) / cut, 50 + 50 * np.clip((x - cut) / (top - cut), 0, 1))


def _from_likeness(sim):
    return _scale(sim, ALIKE, 1.0)


def _from_evidence(e: float) -> float:
    return 50 * e / EVIDENCE if e < EVIDENCE else 100 - 50 * math.exp(-(e - EVIDENCE) / 25)


_STILL = np.array([[1, 0, 0], [0, 1, 0]], np.float32)


def _settled(a: Print, b: Print) -> float:
    """First look: the same picture, unmoved. 0 if that does not settle it."""
    s = float(a.whole @ b.whole)
    if s < ALIKE or overlay(a.thumb, b.thumb, a.thumb.shape, b.thumb.shape, _STILL, by_contrast=True)[0] < SAME_TILES:
        return 0.0
    return float(_from_likeness(s))


def _moved(a: Print, b: Print, n: int, m) -> float:
    """Second look: n features agree on a position m; does the picture agree there too?"""
    return _from_evidence(evidence(n, *overlay(a.thumb, b.thumb, a.shape, b.shape, m))) if n >= 5 else 0.0


def _flash(sim, fine):
    """Score from likeness and from how well the 32 x 32 details line up."""
    s = _scale(sim, ALIKE, 1.0)
    s = np.where(np.asarray(fine) >= FLASH_HINT, s, np.minimum(s, 49))
    return np.where((np.asarray(sim) >= FLASH_NEAR) & (np.asarray(fine) >= FLASH_SAME), np.maximum(s, _scale(fine, FLASH_SAME, 1.0)), s)


def _lines_up(one: np.ndarray, many: np.ndarray) -> np.ndarray:
    a, b = one.astype(np.float32), many.astype(np.float32)
    return b @ a / np.sqrt((a @ a + 1) * (np.einsum("ij,ij->i", b, b) + 1))


def _pair(a: Print, b: Print, mode: str) -> float:
    if a.flat or b.flat:
        return 100.0 if a.flat == b.flat else 0.0
    if mode == "fast":
        return float(_from_likeness(a.whole @ b.whole))
    if mode == "flash":
        return float(_flash(a.whole @ b.whole, _lines_up(a.thumb, b.thumb[None])[0]))
    s = _settled(a, b)
    if a.bits is None or (mode == "auto" and s):
        return s
    return max(s, _moved(a, b, *_native.agree(a, b)), _moved(b, a, *_native.agree(b, a)))


def compare(a, b, mode: Mode = "auto") -> float:
    """How surely two pictures are copies of the same original, 0 to 100. 50 or more counts as a copy."""
    _mode(mode)
    if mode == "flash":
        return round(_pair(flash(a), flash(b), mode), 1)
    if mode != "auto":
        return round(_pair(fingerprint(a, mode != "fast"), fingerprint(b, mode != "fast"), mode), 1)
    ga, gb = load(a), load(b)
    pa, pb = quick([ga, gb])
    s = _pair(pa, pb, mode)
    if s < 50 and not (pa.flat or pb.flat):
        (pa.bits, pa.spots), (pb.bits, pb.spots) = features(ga), features(gb)
        s = _pair(pa, pb, mode)
    return round(s, 1)


def _pictures(source) -> list:
    """A folder (searched all the way down), one file, or any list of pictures."""
    if isinstance(source, (str, os.PathLike)):
        p = Path(source)
        if p.is_dir():
            return sorted(f for f in p.rglob("*") if f.suffix.lower() in EXTENSIONS and f.is_file() and not f.name.startswith("."))
        if not p.exists():
            raise FileNotFoundError(f"no such file or folder: {source}")
        return [p]
    if isinstance(source, (bytes, bytearray, np.ndarray)) or hasattr(source, "convert"):
        raise TypeError("expected a folder or a list of pictures, got a single picture")
    return list(source)


class Library:
    """Many pictures, ready to be searched or grouped."""

    def __init__(self, pictures: str | os.PathLike | Iterable, mode: Mode = "auto", threads: int | None = None):
        self.mode, self.threads = _mode(mode), _threads(threads)
        items, self.pictures, self.skipped = _pictures(pictures), [], {}
        if self.threads > 1:
            cv2.setNumThreads(0)  # we already use every core, one picture each (1 would still mean "all" on a Mac)
        self._grey: dict[int, np.ndarray] = {}
        budget = GREY_BUDGET // (320 * 320)
        detail = self.mode == "accurate"

        def read(first):
            out = []
            for k, got in enumerate(open_all(items[first : first + step]), first):
                p, g = (got, None) if isinstance(got, str) else got
                if detail and g is not None:
                    p.bits, p.spots = features(g)
                out.append((p, g if self.mode == "auto" and k < budget else None))
            return out

        self._prints: list[Print] = []
        # pictures handled in one go: many is faster, but a short list should still reach every thread
        flashy = self.mode == "flash"
        step = max(1, min(32 if flashy else 16, len(items) // (4 * self.threads)))
        starts = range(0, len(items), step)
        if flashy:
            found = [(p, None) for part in self._map(self._glance, [items[k : k + step] for k in starts]) for p in part]
        else:
            found = [x for part in self._map(read, starts) for x in part]
        for item, (p, g) in zip(items, found):
            if isinstance(p, str):
                self.skipped[item if isinstance(item, (str, os.PathLike)) else f"picture {len(self.pictures) + len(self.skipped)}"] = p
                continue
            if g is not None:
                self._grey[len(self.pictures)] = g
            self.pictures.append(item)
            self._prints.append(p)
        self._whole = np.stack([p.whole for p in self._prints]) if self._prints else np.zeros((0, 64), np.float32)
        self._flat = np.array([p.flat is not None for p in self._prints], bool)
        self._fine = np.stack([p.thumb for p in self._prints]) if self.mode == "flash" and self._prints else None
        self._ix: tuple[np.ndarray, _native.Index] | None = None

    def __len__(self):
        return len(self.pictures)

    def _map(self, f, xs):
        if self.threads == 1:
            return [f(x) for x in xs]
        with ThreadPoolExecutor(self.threads) as pool:
            return list(pool.map(f, xs))

    @staticmethod
    def _glance(items):
        if all(isinstance(x, (str, os.PathLike)) for x in items):
            return flash_files(items)
        out = []
        for x in items:
            try:
                out.append(flash(x))
            except Unreadable as e:
                out.append(str(e))
        return out

    def _detail(self, k: int):
        p = self._prints[k]
        if p.bits is None:
            g = self._grey.pop(k, None)
            p.bits, p.spots = features(load(self.pictures[k]) if g is None else g)
        return p

    def _index(self, members: np.ndarray) -> _native.Index:
        ps = self._map(self._detail, members)
        starts = np.r_[0, np.cumsum([len(p.bits) for p in ps])]
        if starts[-1] >= 2**31 - 1:
            raise ValueError("library too large: at most about 4 million pictures")
        bits, spots = np.concatenate([p.bits for p in ps]), np.concatenate([p.spots for p in ps])
        for p, a, b in zip(ps, starts[:-1], starts[1:]):
            p.bits, p.spots = bits[a:b], spots[a:b]  # share the memory instead of keeping both
        return _native.Index(bits, spots, starts, self.threads)

    def find(self, picture, limit: int = 5, min_score: float = 50) -> list[Match]:
        """The closest pictures in the library, best first."""
        if not len(self):
            return []
        fast = self.mode == "fast"
        q = flash(picture) if self.mode == "flash" else fingerprint(picture, not fast)
        if q.flat:
            score = np.array([100.0 if p.flat == q.flat else 0.0 for p in self._prints])
        else:
            sim = self._whole @ q.whole
            sim[self._flat] = 0
            if fast:
                score = _from_likeness(sim)
            elif self.mode == "flash":
                near = np.flatnonzero(sim >= FLASH_NEAR)
                score = _flash(sim, np.zeros(len(sim)))
                score[near] = _flash(sim[near], _lines_up(q.thumb, self._fine[near]))
            else:
                score = np.zeros(len(self))
                for i in np.flatnonzero(sim >= ALIKE):
                    score[i] = _settled(q, self._prints[i])
                if self._ix is None:
                    self._ix = (members := np.flatnonzero(~self._flat)), (self._index(members) if len(members) else None)
                members, ix = self._ix
                if ix is not None:
                    near = np.argsort(-sim[members])[:NEAREST]
                    for i, n, m in zip(*ix.search(q.bits, q.spots, near)):
                        i = members[i]
                        score[i] = max(score[i], _moved(q, self._prints[i], n, m))
        best = np.argsort(-score, kind="stable")[:limit]
        return [Match(self.pictures[i], round(float(score[i]), 1)) for i in best if score[i] >= min_score]

    def _alike(self, keep: np.ndarray, cut: float, nearest: int):
        """Pairs above a likeness, and each picture's nearest few. Works in blocks, so memory stays small."""
        z, k = self._whole[keep], max(0, min(nearest, len(keep) - 1))

        def block(a):
            with np.errstate(all="ignore"):  # some NumPy versions on Apple chips warn here for no reason
                rows = z[a : a + 64] @ z.T
            found = [_native.scan(row, a + r, cut, k) for r, row in enumerate(rows)]
            pairs = []
            for r, (_, hits) in enumerate(found):
                hits = hits[hits > a + r]
                if self._fine is not None and len(hits):
                    hits = hits[_flash(rows[r, hits], _lines_up(self._fine[keep[a + r]], self._fine[keep[hits]])) >= 50]
                pairs += [(a + r, int(j)) for j in hits]
            return pairs, np.array([near for near, _ in found], np.int32).reshape(len(rows), k)

        out = self._map(block, range(0, len(keep), 64))
        return [p for pairs, _ in out for p in pairs], np.concatenate([near for _, near in out]) if out else np.zeros((0, k), np.int32)

    def groups(self) -> Groups:
        """Sort the pictures that are copies of each other into groups."""
        n = len(self)
        parent = list(range(n))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def join(a, b):
            a, b = root(a), root(b)
            parent[max(a, b)] = min(a, b)

        twins: dict[bytes, int] = {}
        for i in np.flatnonzero(self._flat):
            join(twins.setdefault(self._prints[i].flat, int(i)), int(i))
        rest = np.flatnonzero(~self._flat)
        if len(rest) > 1:
            fast = self.mode in ("fast", "flash")
            pairs, near = self._alike(rest, FLASH_NEAR if self.mode == "flash" else ALIKE, 0 if fast else NEAREST)
            for a, b in pairs:
                if fast or _settled(self._prints[rest[a]], self._prints[rest[b]]):
                    join(int(rest[a]), int(rest[b]))
            if not fast:
                # `auto` looks closer at one picture per settled group, `accurate` at every picture
                members = rest if self.mode == "accurate" else np.array([i for i in rest if root(int(i)) == i])
                where = np.full(n, -1, np.int32)
                where[members] = np.arange(len(members))
                back = np.full(n, -1, np.int32)
                back[rest] = np.arange(len(rest))
                if len(members) > 1:
                    ix = self._index(members)

                    def look(k):
                        i = members[k]
                        also = where[[root(int(j)) if self.mode == "auto" else int(j) for j in rest[near[back[i]]]]]
                        p = self._prints[i]
                        found = zip(*ix.search(p.bits, p.spots, also[also != k], k))
                        return [j for j, n, m in found if n > EVIDENCE and _moved(p, self._prints[members[j]], n, m) >= 50]

                    for k, ids in enumerate(self._map(look, range(len(members)))):
                        for j in ids:
                            join(int(members[k]), int(members[j]))
        out: dict[int, list] = {}
        for i in range(n):
            out.setdefault(root(i), []).append(self.pictures[i])
        return Groups([g for g in out.values() if len(g) > 1], self.skipped, n + len(self.skipped))


def find(picture, pictures, limit: int = 5, mode: Mode = "auto", min_score: float = 50, threads: int | None = None) -> list[Match]:
    """Search a folder or list for copies of one picture. For many searches, build a `Library` once."""
    return Library(pictures, mode, threads).find(picture, limit, min_score)


def dedupe(pictures, mode: Mode = "auto", threads: int | None = None) -> Groups:
    """Group the copies in a folder or list. Nothing is ever deleted or changed."""
    return Library(pictures, mode, threads).groups()
