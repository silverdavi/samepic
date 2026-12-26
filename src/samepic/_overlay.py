"""Last check: lay one picture over the other and see whether the actual pixels agree."""
from __future__ import annotations

import cv2
import numpy as np

THUMB = 96  # pictures are kept as small squares for this
LOOKS_SAME = 0.8  # correlation at which a tile counts as the same
GRID, TILE = 48, 8  # the shared area is redrawn at GRID x GRID and judged tile by tile
_TILES = GRID // TILE


def thumb(g: np.ndarray) -> np.ndarray:
    return cv2.resize(g, (THUMB, THUMB), interpolation=cv2.INTER_AREA)


def _tiles(x):
    return x.reshape(_TILES, TILE, _TILES, TILE).swapaxes(1, 2).reshape(_TILES * _TILES, -1)


def _draw(t, m):
    """Redraw t at GRID x GRID, where m maps grid points to t. Blurs first when shrinking."""
    s = max(0.0, np.sqrt(abs(np.linalg.det(m[:, :2]))) - 0.7)
    t = cv2.GaussianBlur(t, (0, 0), 0.5 + 0.5 * s)
    return cv2.warpAffine(t, m, (GRID, GRID), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)


def overlay(ta, tb, shape_a, shape_b, m, by_contrast: bool = False) -> tuple[float, int]:
    """Share of the tiles with something in them that look the same, and how many such tiles there are.

    by_contrast: let tiles count by how much is in them, so a smooth sky cannot outvote the plane.
    ta, tb: thumbs. shapes: height, width the features were found at. m: 2 x 3 map from a to b.
    """
    ka, kb = np.array([THUMB / shape_a[1], THUMB / shape_a[0]]), np.array([THUMB / shape_b[1], THUMB / shape_b[0]])
    m = np.array(m, np.float64)
    m = np.c_[(m[:, :2] * kb[:, None]) / ka[None, :], m[:, 2] * kb]  # now thumb to thumb
    if abs(np.linalg.det(m[:, :2])) < 1e-4:
        return 0.0, 0
    back = cv2.invertAffineTransform(m)
    corners = np.array([[0, 0], [THUMB, 0], [THUMB, THUMB], [0, THUMB]], np.float64)
    inside = corners @ back[:, :2].T + back[:, 2]  # corners of b, seen in a
    lo, hi = np.clip(inside.min(0), 0, THUMB), np.clip(inside.max(0), 0, THUMB)
    if (hi - lo).min() < 6:
        return 0.0, 0
    step = (hi - lo) / GRID
    ga = np.array([[step[0], 0, lo[0] + step[0] / 2 - 0.5], [0, step[1], lo[1] + step[1] / 2 - 0.5]])
    gb = np.c_[m[:, :2] * step[None, :], m[:, :2] @ (lo + step / 2) + m[:, 2] - 0.5]
    c = np.arange(GRID)
    x = gb[0, 0] * c[None] + gb[0, 1] * c[:, None] + gb[0, 2]
    y = gb[1, 0] * c[None] + gb[1, 1] * c[:, None] + gb[1, 2]
    valid = _tiles((x > -1) & (y > -1) & (x < THUMB) & (y < THUMB)).mean(1) > 0.7
    a, b = _tiles(_draw(ta, ga)), _tiles(_draw(tb, gb))
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    sa, sb = np.sqrt((a * a).mean(1)), np.sqrt((b * b).mean(1))
    # "something in it": clear detail compared with the rest of that picture
    busy = valid & ((sa > max(2.0, 0.15 * np.median(sa[valid]))) | (sb > max(2.0, 0.15 * np.median(sb[valid])))) if valid.any() else valid
    if not busy.any():
        return 0.0, 0
    ncc = (a * b).mean(1)[busy] / (sa * sb + 1.0)[busy]
    weight = np.maximum(sa, sb)[busy] if by_contrast else None
    return float(np.average(ncc > LOOKS_SAME, weights=weight)), int(busy.sum())


def evidence(n: int, share: float, tiles: int) -> float:
    """Matching features, discounted when the pixels underneath disagree or there is little to see."""
    return n * (share * tiles / (tiles + 1)) ** 2
