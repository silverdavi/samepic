"""Turn a picture into the numbers we compare."""
from __future__ import annotations

import hashlib
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import _native
from ._overlay import thumb

SIDE = 320  # every picture is compared at this size (longest edge)
FEATURES = 500
FLAT = 2.0  # below this contrast there is nothing to compare
_tls = threading.local()
_MODEL = np.fromfile(Path(__file__).with_name("tiny.onnx"), np.uint8)
FLASH = np.load(Path(__file__).with_name("flash.npy"))


class Unreadable(ValueError):
    """The file is missing, damaged, or not a picture OpenCV can open."""


@dataclass
class Print:
    whole: np.ndarray  # 64 numbers from the tiny network (`flash` has its own, even smaller one)
    thumb: np.ndarray | None = None  # small grey square, for the last check (`flash`: 32 x 32 details)
    shape: tuple[int, int] = (0, 0)  # height, width the features were found at
    bits: np.ndarray | None = None  # n x 4 uint64
    spots: np.ndarray | None = None  # n x 4 float32: x, y, size, angle
    flat: bytes | None = None  # set for blank pictures: a digest, so only exact twins match


def _jpeg_side(b: bytes) -> int:
    """Longest edge from a JPEG header, without decoding it. 0 if unknown."""
    i, n = 2, len(b)
    while i + 9 < n:
        if b[i] != 0xFF:
            return 0
        if b[i + 1] == 0xFF:  # padding
            i += 1
            continue
        if 0xC0 <= b[i + 1] <= 0xCF and b[i + 1] not in (0xC4, 0xC8, 0xCC):
            return max(b[i + 5] << 8 | b[i + 6], b[i + 7] << 8 | b[i + 8])
        i += 2 + (b[i + 2] << 8 | b[i + 3])
    return 0


def load(image, side: int = SIDE) -> np.ndarray:
    """Any picture (path, bytes, NumPy array in RGB order, or PIL image) as grey, longest edge = side."""
    if isinstance(image, (str, os.PathLike)):
        try:
            image = Path(image).read_bytes()
        except OSError as e:
            raise Unreadable(f"cannot read {image}: {e}") from e
    if isinstance(image, (bytes, bytearray, memoryview)):
        b = bytes(image)
        s = _jpeg_side(b) if b[:2] == b"\xff\xd8" else 0
        f = next((k for k in (8, 4, 2) if s // k >= side), 1)  # JPEGs can be opened at a fraction of their size
        flag = {1: cv2.IMREAD_GRAYSCALE, 2: cv2.IMREAD_REDUCED_GRAYSCALE_2, 4: cv2.IMREAD_REDUCED_GRAYSCALE_4, 8: cv2.IMREAD_REDUCED_GRAYSCALE_8}[f]
        try:
            g = cv2.imdecode(np.frombuffer(b, np.uint8), flag) if b else None
        except cv2.error:
            g = None
        if g is None:
            raise Unreadable("not a picture that can be opened")
    else:
        if hasattr(image, "convert"):  # PIL
            image = image.convert("RGB")
        g = np.asarray(image)
        if g.dtype == bool or g.ndim not in (2, 3) or g.size == 0 or (g.ndim == 3 and g.shape[2] not in (1, 3, 4)):
            raise Unreadable(f"unsupported array: shape {g.shape}, type {g.dtype}")
        if g.dtype != np.uint8:
            top = 1.0 if g.dtype.kind == "f" and g.max() <= 1 else 65535.0 if g.dtype == np.uint16 else 255.0
            g = (np.clip(g.astype(np.float32) / top, 0, 1) * 255).astype(np.uint8)
        if g.ndim == 3:
            g = g[:, :, 0] if g.shape[2] == 1 else cv2.cvtColor(np.ascontiguousarray(g[:, :, :3]), cv2.COLOR_RGB2GRAY)
        g = np.ascontiguousarray(g)
    k = side / max(g.shape)
    if k == 1:
        return g
    size = max(1, round(g.shape[1] * k)), max(1, round(g.shape[0] * k))
    return cv2.resize(g, size, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)


def whole(g: np.ndarray) -> np.ndarray:
    net = getattr(_tls, "net", None)
    if net is None:
        net = _tls.net = cv2.dnn.readNetFromONNX(_MODEL)
    x = cv2.resize(g, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    net.setInput(x[None, None])
    return net.forward()[0].astype(np.float32)


def flash(image) -> Print:
    """The quickest look there is: JPEGs are read at 1/8 size, then a very small network."""
    if isinstance(image, (str, os.PathLike)):
        try:
            image = Path(image).read_bytes()
        except OSError as e:
            raise Unreadable(f"cannot read {image}: {e}") from e
    got = _native.jpeg8(image) if isinstance(image, (bytes, bytearray, memoryview)) else None
    # not a JPEG, or a small or unusual one: open it the normal way
    g, turn = got if got and min(got[0].shape) >= 32 else (load(image, 128), 1)
    z, fine, empty = _native.flash_grey(g, turn, FLASH)
    return Print(z, fine, flat=blank(load(image)) if empty else None)


def flash_files(paths: list) -> list[Print | str]:
    """Many files at once; for one that cannot be opened, the reason."""
    out = []
    for path, z, fine, done in zip(paths, *_native.flash_files(paths, FLASH)):
        try:
            out.append(Print(z, fine) if done == 1 else flash(path))
        except Unreadable as e:
            out.append(str(e))
    return out


def features(g: np.ndarray, n: int = FEATURES) -> tuple[np.ndarray, np.ndarray]:
    orb = getattr(_tls, "orb", None)
    if orb is None:
        orb = _tls.orb = cv2.ORB_create(FEATURES * 3, 1.2, 8, 15, 0, 2, cv2.ORB_HARRIS_SCORE, 31, 7)
    none = np.zeros((0, 4), np.uint64), np.zeros((0, 4), np.float32)
    if min(g.shape) < 32:  # too thin to hold a single feature
        return none
    k = orb.detect(g, None)
    if len(k) < 4:
        return none
    # share the strongest corners over a grid, so lettering in one place can't take them all
    pick = _native.spread(cv2.KeyPoint_convert(k).astype(np.float32), np.array([p.response for p in k], np.float32), g.shape, n)
    k = [k[i] for i in pick]
    for i, p in enumerate(k):
        p.class_id = i  # OpenCV regroups them, so remember the order
    k, d = orb.compute(g, k)
    if d is None or len(k) < 4:
        return none
    r = np.argsort([p.class_id for p in k])
    a = np.array([(*p.pt, p.size, np.pi / 180 * p.angle) for p in k], np.float32)
    return np.ascontiguousarray(d[r]).view(np.uint64), np.ascontiguousarray(a[r])


def blank(g: np.ndarray) -> bytes | None:
    return hashlib.blake2b(g.tobytes(), digest_size=16).digest() if g.std() < FLAT else None


def quick(g: np.ndarray) -> Print:
    """Everything except the features."""
    return Print(whole(g), thumb(g), g.shape, flat=blank(g))


def fingerprint(image, detail: bool = True) -> Print:
    g = load(image)
    p = quick(g)
    if detail:
        p.bits, p.spots = features(g)
    return p
