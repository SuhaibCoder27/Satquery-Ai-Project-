"""Rasterisation helpers: class maps, masks and heatmaps as RGBA, and PNG encoding."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image


def hex_to_rgb(color: str) -> tuple[int, int, int]:
    c = color.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def downscale_nearest(arr: np.ndarray, max_px: int) -> np.ndarray:
    """Nearest-neighbour downscale of a ``(H, W, ...)`` array so max(H, W) <= max_px."""
    h, w = arr.shape[:2]
    if max(h, w) <= max_px:
        return arr
    s = max_px / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    ys = np.minimum((np.arange(nh) / s).astype(int), h - 1)
    xs = np.minimum((np.arange(nw) / s).astype(int), w - 1)
    return arr[ys][:, xs]


def class_map_rgba(
    class_map: np.ndarray, palette: dict[int, str], alpha: int = 170, max_px: int = 2048
) -> np.ndarray:
    cm = downscale_nearest(class_map, max_px)
    out = np.zeros((*cm.shape, 4), dtype=np.uint8)
    for cid, color in palette.items():
        sel = cm == cid
        if sel.any():
            out[sel, :3] = hex_to_rgb(color)
            out[sel, 3] = alpha
    return out


def mask_rgba(mask: np.ndarray, color: str, alpha: int = 170, max_px: int = 2048) -> np.ndarray:
    return class_map_rgba(mask.astype(np.int16), {1: color}, alpha, max_px)


def heatmap_rgba(
    values: np.ndarray,
    vmin: float,
    vmax: float,
    cmap: str = "RdYlGn",
    alpha: int = 190,
    max_px: int = 2048,
    valid: np.ndarray | None = None,
) -> np.ndarray:
    """Colour-map ``values`` (NaN = transparent). Optional ``valid`` mask limits what is drawn."""
    import matplotlib

    v = downscale_nearest(values, max_px)
    norm = np.clip((v - vmin) / max(vmax - vmin, 1e-9), 0, 1)
    rgba = (matplotlib.colormaps[cmap](np.nan_to_num(norm)) * 255).astype(np.uint8)
    rgba[..., 3] = alpha
    rgba[~np.isfinite(v)] = 0
    if valid is not None:
        rgba[~downscale_nearest(valid, max_px)] = 0
    return rgba


def colormap_swatches(cmap: str, n: int = 5) -> list[str]:
    import matplotlib

    cm = matplotlib.colormaps[cmap]
    out = []
    for i in range(n):
        r, g, b = (int(c * 255) for c in cm(i / (n - 1))[:3])
        out.append(f"#{r:02x}{g:02x}{b:02x}")
    return out


def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def resize_for_display(rgb: np.ndarray, max_px: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    if max(h, w) <= max_px:
        return rgb
    s = max_px / max(h, w)
    im = Image.fromarray(rgb).resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.LANCZOS)
    return np.asarray(im)
