"""Tiling with overlap, and merging tile-level results back into full-image coordinates."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Tile:
    x: int
    y: int
    w: int
    h: int

    @property
    def window(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)


def _starts(length: int, tile: int, step: int) -> list[int]:
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile, step))
    starts.append(length - tile)  # last tile is aligned to the far edge
    return sorted(set(starts))


def make_tiles(width: int, height: int, tile: int = 1024, overlap: float = 0.2) -> list[Tile]:
    """Cover the image with ``tile``-sized windows overlapping by ``overlap`` (fraction)."""
    if tile <= 0 or not 0 <= overlap < 1:
        raise ValueError("tile must be > 0 and overlap in [0, 1)")
    step = max(1, int(tile * (1 - overlap)))
    return [
        Tile(x, y, min(tile, width - x), min(tile, height - y))
        for y in _starts(height, tile, step)
        for x in _starts(width, tile, step)
    ]


def partition_tiles(width: int, height: int, tile: int = 1024) -> list[Tile]:
    """Non-overlapping windows that cover every pixel exactly once (edge tiles are smaller).

    Use this whenever per-tile results are SUMMED (pixel counts, areas, histograms). ``make_tiles`` aligns the last tile
    to the far edge, so even with ``overlap=0`` it overlaps its neighbour and would count that strip twice.
    """
    if tile <= 0:
        raise ValueError("tile must be > 0")
    return [
        Tile(x, y, min(tile, width - x), min(tile, height - y))
        for y in range(0, height, tile)
        for x in range(0, width, tile)
    ]


# ---------------------------------------------------------------------------
# oriented boxes
# ---------------------------------------------------------------------------
@dataclass
class Detection:
    """Oriented box in pixel coordinates: centre, size, rotation (radians), class and confidence."""

    cx: float
    cy: float
    w: float
    h: float
    angle: float
    conf: float
    cls: str

    def corners(self) -> np.ndarray:
        c, s = math.cos(self.angle), math.sin(self.angle)
        dx, dy = self.w / 2, self.h / 2
        pts = np.array([[-dx, -dy], [dx, -dy], [dx, dy], [-dx, dy]], dtype=np.float64)
        rot = np.array([[c, -s], [s, c]])
        return pts @ rot.T + np.array([self.cx, self.cy])

    def shifted(self, dx: float, dy: float) -> Detection:
        return Detection(self.cx + dx, self.cy + dy, self.w, self.h, self.angle, self.conf, self.cls)

    @property
    def area(self) -> float:
        return self.w * self.h


def _clip_polygon(subject: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman clipping of a convex polygon by a convex (counter-clockwise) polygon."""

    def inside(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> bool:
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0

    def intersect(p1: np.ndarray, p2: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        d1, d2 = p2 - p1, b - a
        den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-12:
            return p2
        t = ((a[0] - p1[0]) * d2[1] - (a[1] - p1[1]) * d2[0]) / den
        return p1 + t * d1

    out = list(subject)
    for i in range(len(clip)):
        a, b = clip[i], clip[(i + 1) % len(clip)]
        inp, out = out, []
        if not inp:
            break
        s = inp[-1]
        for e in inp:
            if inside(e, a, b):
                if not inside(s, a, b):
                    out.append(intersect(s, e, a, b))
                out.append(e)
            elif inside(s, a, b):
                out.append(intersect(s, e, a, b))
            s = e
    return np.array(out) if out else np.zeros((0, 2))


def _poly_area(p: np.ndarray) -> float:
    if len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def _ccw(p: np.ndarray) -> np.ndarray:
    x, y = p[:, 0], p[:, 1]
    signed = np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))
    return p if signed >= 0 else p[::-1]


def obb_iou(a: Detection, b: Detection) -> float:
    if math.hypot(a.cx - b.cx, a.cy - b.cy) > (math.hypot(a.w, a.h) + math.hypot(b.w, b.h)) / 2:
        return 0.0
    inter = _poly_area(_clip_polygon(_ccw(a.corners()), _ccw(b.corners())))
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def nms_obb(dets: list[Detection], iou_thr: float = 0.5, class_aware: bool = True) -> list[Detection]:
    """Greedy non-maximum suppression for oriented boxes."""
    order = sorted(dets, key=lambda d: d.conf, reverse=True)
    kept: list[Detection] = []
    for d in order:
        if all((class_aware and k.cls != d.cls) or obb_iou(k, d) < iou_thr for k in kept):
            kept.append(d)
    return kept


def touches_interior_edge(d: Detection, tile: Tile, width: int, height: int, margin: float = 2.0) -> bool:
    """True if the (tile-local) box is cut by a tile border that is not the image border."""
    c = d.corners()
    x0, x1, y0, y1 = c[:, 0].min(), c[:, 0].max(), c[:, 1].min(), c[:, 1].max()
    return bool(
        (tile.x > 0 and x0 <= margin)
        or (tile.x + tile.w < width and x1 >= tile.w - margin)
        or (tile.y > 0 and y0 <= margin)
        or (tile.y + tile.h < height and y1 >= tile.h - margin)
    )


def merge_tile_detections(
    per_tile: Iterable[tuple[Tile, list[Detection]]],
    width: int,
    height: int,
    iou_thr: float = 0.5,
) -> list[Detection]:
    """Shift tile-local boxes to full-image coordinates, drop edge-cut boxes, and de-duplicate."""
    merged: list[Detection] = []
    single_tile = True
    items = list(per_tile)
    if len(items) > 1:
        single_tile = False
    for tile, dets in items:
        for d in dets:
            if not single_tile and touches_interior_edge(d, tile, width, height):
                continue
            merged.append(d.shifted(tile.x, tile.y))
    return nms_obb(merged, iou_thr) if not single_tile else merged


# ---------------------------------------------------------------------------
# dense maps
# ---------------------------------------------------------------------------
class TileAccumulator:
    """Average overlapping tile predictions (probabilities / logits / values) into one full map."""

    def __init__(self, height: int, width: int, channels: int = 1) -> None:
        self.sum = np.zeros((channels, height, width), dtype=np.float32)
        self.count = np.zeros((height, width), dtype=np.float32)

    def add(self, tile: Tile, arr: np.ndarray) -> None:
        a = arr[None] if arr.ndim == 2 else arr
        self.sum[:, tile.y : tile.y + tile.h, tile.x : tile.x + tile.w] += a[:, : tile.h, : tile.w]
        self.count[tile.y : tile.y + tile.h, tile.x : tile.x + tile.w] += 1

    def result(self) -> np.ndarray:
        return self.sum / np.maximum(self.count, 1)[None]


def core_region(tile: Tile, width: int, height: int, overlap_px: int) -> tuple[int, int, int, int]:
    """Global ``(x0, y0, x1, y1)`` of the part of ``tile`` that "owns" its pixels.

    Interior tile borders give up half the overlap so neighbouring tiles meet in the middle of the
    overlap; borders on the image edge keep everything.
    """
    m = overlap_px // 2
    x0 = tile.x + (m if tile.x > 0 else 0)
    y0 = tile.y + (m if tile.y > 0 else 0)
    x1 = tile.x + tile.w - (m if tile.x + tile.w < width else 0)
    y1 = tile.y + tile.h - (m if tile.y + tile.h < height else 0)
    return x0, y0, x1, y1
