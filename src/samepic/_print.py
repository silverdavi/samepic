"""Turn a picture into the numbers we compare."""
from __future__ import annotations

import hashlib
import io
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import _native
from ._overlay import THUMB, thumb

SIDE = 320  # every picture is compared at this size (longest edge)
FEATURES = 500
FLAT = 2.0  # below this contrast there is nothing to compare
_tls = threading.local()
_MODEL = np.fromfile(Path(__file__).with_name("tiny.onnx"), np.uint8)
FLASH = np.load(Path(__file__).with_name("flash.npy"))


class Unreadable(ValueError):
    """The file is missing, damaged, or not a kind of picture we can open."""


@dataclass
class Print:
    whole: np.ndarray  # 64 numbers from the tiny network (`flash` has its own, even smaller one)
    thumb: np.ndarray | None = None  # small grey square, for the last check (`flash`: 32 x 32 details)
    shape: tuple[int, int] = (0, 0)  # height, width the features were found at
    bits: np.ndarray | None = None  # n x 4 uint64
    spots: np.ndarray | None = None  # n x 4 float32: x, y, size, angle
    flat: bytes | None = None  # set for blank pictures: a digest, so only exact twins match


NO_HEIC = 'HEIC photos need one more package: pip install "samepic[heic]"'
_HEIC = (b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx", b"mif1", b"msf1")


def _is_heic(b) -> bool:
    """iPhone photos, mostly. AVIF comes in the same kind of box, but OpenCV opens that."""
    head = bytes(b[:64])
    return head[4:8] == b"ftyp" and head[8:12] in _HEIC and b"avif" not in head


def _heic(b) -> np.ndarray:
    """A HEIC picture as grey, the way it should be shown. OpenCV cannot do it, so this needs one more package."""
    try:
        import pi_heif as heif
    except ImportError:
        try:
            import pillow_heif as heif
        except ImportError:
            raise Unreadable(NO_HEIC) from None
    try:
        f = heif.open_heif(io.BytesIO(bytes(b)))
        g = np.asarray(f)[:, : f.size[0]]  # rows can be padded
        # The pixels belong to f and go when it goes, so this makes a copy while f is still here.
        g = g.copy() if g.ndim == 2 else cv2.cvtColor(np.ascontiguousarray(g[:, :, :3]), cv2.COLOR_RGB2GRAY)
        del f
    except Exception as e:  # damaged files raise all sorts
        raise Unreadable("not a picture that can be opened") from e
    return g


def _decode(b, longest: int, side: int) -> np.ndarray:
    """An encoded picture as grey. `longest`: its longest edge if it is a JPEG, which can be opened at a fraction of its size."""
    if _is_heic(b):
        return _heic(b)
    f = next((k for k in (8, 4, 2) if longest // k >= side), 1)
    flag = {1: cv2.IMREAD_GRAYSCALE, 2: cv2.IMREAD_REDUCED_GRAYSCALE_2, 4: cv2.IMREAD_REDUCED_GRAYSCALE_4, 8: cv2.IMREAD_REDUCED_GRAYSCALE_8}[f]
    try:
        g = cv2.imdecode(b, flag) if len(b) else None
    except cv2.error:
        g = None
    if g is None:
        raise Unreadable("not a picture that can be opened")
    return g


def _fit(g: np.ndarray, side: int) -> np.ndarray:
    """Longest edge = side."""
    k = side / max(g.shape)
    if k == 1:
        return g
    w, h = max(1, round(g.shape[1] * k)), max(1, round(g.shape[0] * k))
    small = _native.shrink(g, w, h) if k < 1 else None
    return small if small is not None else cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)


def load(image, side: int = SIDE) -> np.ndarray:
    """Any picture (path, bytes, NumPy array in RGB order, or PIL image) as grey, longest edge = side."""
    if isinstance(image, (str, os.PathLike)):
        try:
            image = Path(image).read_bytes()
        except OSError as e:
            raise Unreadable(f"cannot read {image}: {e}") from e
    if isinstance(image, (bytes, bytearray, memoryview)):
        b = bytes(image)
        g = _decode(np.frombuffer(b, np.uint8), _native.jpeg_side(b), side)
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
    return _fit(g, side)


def _net(x: np.ndarray) -> np.ndarray:
    net = getattr(_tls, "net", None)
    if net is None:
        net = _tls.net = cv2.dnn.readNetFromONNX(_MODEL)
    net.setInput(x)
    return net.forward().astype(np.float32)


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
    bits, spots = _native.features(g, n)
    return (bits, spots) if len(bits) >= 4 else (bits[:0], spots[:0])


def blank(g: np.ndarray) -> bytes | None:
    return _digest(g) if cv2.meanStdDev(g)[1][0, 0] < FLAT else None


def _digest(g: np.ndarray) -> bytes:
    return hashlib.blake2b(g.tobytes(), digest_size=16).digest()


def quick(greys: list[np.ndarray]) -> list[Print]:
    """Everything except the features. The network takes several pictures at once."""
    if not greys:
        return []
    thumbs, x, out = np.empty((len(greys), THUMB, THUMB), np.uint8), np.empty((len(greys), 1, 128, 128), np.float32), []
    for g, t, y in zip(greys, thumbs, x):
        ok, contrast = _native.look(g, t, y[0])
        if not ok:
            t[:], y[0] = thumb(g), cv2.resize(g, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        out.append(Print(None, t, g.shape, flat=_digest(g) if contrast < FLAT else None))
    for p, z in zip(out, _net(x)):
        p.whole = z
    return out


def open_all(images: list) -> list[tuple[Print, np.ndarray] | str]:
    """Several pictures at once: each with its grey version, or the reason why it cannot be opened."""
    out, paths = [], all(isinstance(i, (str, os.PathLike)) for i in images)
    for image, (b, longest) in zip(images, _native.read_files(images) if paths else [(None, 0)] * len(images)):
        try:
            out.append(load(image) if b is None else _fit(_decode(b, longest, SIDE), SIDE))
        except Unreadable as e:
            out.append(str(e))
    good = iter(quick([g for g in out if not isinstance(g, str)]))
    return [g if isinstance(g, str) else (next(good), g) for g in out]


def fingerprint(image, detail: bool = True) -> Print:
    g = load(image)
    p = quick([g])[0]
    if detail:
        p.bits, p.spots = features(g)
    return p
