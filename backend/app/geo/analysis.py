"""Shared raster analysis helpers: normalised differences, aligned reads, Otsu, speckle filter, co-registration."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from scipy import ndimage

from app.geo.loader import PIL_EXTS, ImageError, ImageInfo, Win, read_bands

# index name -> (positive band role, negative band role): (a - b) / (a + b)
INDEX_DEFS: dict[str, tuple[str, str]] = {
    "ndvi": ("nir", "red"),
    "ndwi": ("green", "nir"),
    "ndbi": ("swir", "nir"),
}
INDEX_LABELS = {
    "ndvi": "NDVI (vegetation)",
    "ndwi": "NDWI (open water)",
    "ndbi": "NDBI (built-up)",
}
# default threshold above which a pixel counts as the target class
INDEX_DEFAULT_THRESHOLD = {"ndvi": 0.3, "ndwi": 0.0, "ndbi": 0.0}
INDEX_TARGET = {"ndvi": "vegetation", "ndwi": "water", "ndbi": "built-up area"}


def normalized_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (a - b) / (a + b)
    out[~np.isfinite(out)] = np.nan
    return out.astype(np.float32)


def require_index_bands(info: ImageInfo, index: str) -> tuple[int, int]:
    """Band indices (a, b) for ``index`` or a ToolError-friendly ImageError explaining what is missing."""
    from app.geo.bands import band_index

    a_role, b_role = INDEX_DEFS[index]
    missing = [r for r in (a_role, b_role) if band_index(info.band_names, r) is None]
    if missing:
        need = {"nir": "near-infrared (NIR, B08)", "swir": "shortwave-infrared (SWIR, B11)"}
        what = ", ".join(need.get(m, f"{m} band") for m in missing)
        raise ImageError(
            f"{index.upper()} needs a {what} band, but this image is {info.kind} with bands "
            f"{', '.join(info.band_names)}. Use a Sentinel-2 multispectral GeoTIFF (B02, B03, B04, B08, B11)."
        )
    return info.idx(a_role), info.idx(b_role)


def read_aligned(before: ImageInfo, after: ImageInfo, bands: list[int], window: Win) -> np.ndarray:
    """Read ``bands`` of ``before`` resampled onto ``after``'s pixel grid for ``window`` (x, y, w, h)."""
    x, y, w, h = window
    both_geo = before.georeferenced and after.georeferenced and before.transform and after.transform
    if both_geo and Path(before.path).suffix.lower() not in PIL_EXTS:
        assert after.transform is not None and after.crs is not None
        tf = rasterio.Affine(*after.transform)
        with (
            warnings.catch_warnings(),
            rasterio.open(before.path) as src,
            WarpedVRT(
                src, crs=after.crs, transform=tf, width=after.width, height=after.height,
                resampling=Resampling.bilinear, nodata=np.nan if src.dtypes[0].startswith("float") else None,
            ) as vrt,
        ):  # fmt: skip
            warnings.simplefilter("ignore")
            data = vrt.read([b + 1 for b in bands], window=Window(x, y, w, h), masked=True)
        return np.ma.filled(data.astype(np.float32), np.nan)
    # non-georeferenced: assume both cover the same area; map the window proportionally
    sx, sy = before.width / after.width, before.height / after.height
    bx, by = int(round(x * sx)), int(round(y * sy))
    bw, bh = max(1, int(round(w * sx))), max(1, int(round(h * sy)))
    return read_bands(
        before,
        bands,
        window=(bx, by, min(bw, before.width - bx), min(bh, before.height - by)),
        out_shape=(h, w),
    )


def check_coregistration(before: ImageInfo, after: ImageInfo) -> list[str]:
    """Raise ImageError if the images clearly do not cover the same area; return soft warnings."""
    warns: list[str] = []
    if before.georeferenced and after.georeferenced and before.bounds_wgs84 and after.bounds_wgs84:
        bw, bs, be, bn = before.bounds_wgs84
        aw, as_, ae, an = after.bounds_wgs84
        iw, ie = max(bw, aw), min(be, ae)
        is_, in_ = max(bs, as_), min(bn, an)
        if iw >= ie or is_ >= in_:
            raise ImageError("The two images do not overlap geographically, so they cannot be compared.")
        inter = (ie - iw) * (in_ - is_)
        frac = inter / min((be - bw) * (bn - bs), (ae - aw) * (an - as_))
        if frac < 0.5:
            raise ImageError(
                f"The two images overlap on only {frac:.0%} of the smaller footprint; "
                "change detection needs images of the same area."
            )
        if frac < 0.9:
            warns.append(
                f"The images overlap on {frac:.0%} of the smaller footprint; the non-overlapping part is ignored."
            )
        if before.pixel_size_m and after.pixel_size_m:
            r = before.pixel_size_m / after.pixel_size_m
            if r > 1.5 or r < 1 / 1.5:
                warns.append(
                    f"Pixel sizes differ ({before.pixel_size_m:.1f} m vs {after.pixel_size_m:.1f} m); "
                    "the before image was resampled to the after image's grid."
                )
    else:
        ar_b, ar_a = before.width / before.height, after.width / after.height
        if abs(ar_b - ar_a) / ar_a > 0.05:
            raise ImageError(
                "The two images have different aspect ratios and are not georeferenced, so they cannot be "
                "aligned. Use images of the same area and size, or GeoTIFFs with coordinates."
            )
        warns.append("Images are not georeferenced; assuming they cover exactly the same area.")
    return warns


def estimate_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Phase-correlation shift (dy, dx) in pixels between two 2-D arrays of equal shape."""
    a = np.nan_to_num(a - np.nanmean(a))
    b = np.nan_to_num(b - np.nanmean(b))
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa, fb = np.fft.fft2(a * win), np.fft.fft2(b * win)
    cross = fa * np.conj(fb)
    cross /= np.abs(cross) + 1e-9
    corr = np.fft.ifft2(cross).real
    py, px = np.unravel_index(int(np.argmax(corr)), corr.shape)
    dy = py if py <= a.shape[0] // 2 else py - a.shape[0]
    dx = px if px <= a.shape[1] // 2 else px - a.shape[1]
    return float(dy), float(dx)


def otsu_from_hist(hist: np.ndarray, edges: np.ndarray) -> float:
    """Otsu threshold from a histogram (``edges`` has len(hist)+1 entries)."""
    h = hist.astype(np.float64)
    total = h.sum()
    if total <= 0:
        raise ValueError("empty histogram")
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(h)
    w1 = total - w0
    m0 = np.cumsum(h * centers)
    mt = m0[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (w0 * w1) * ((m0 / w0) - ((mt - m0) / w1)) ** 2
    between[~np.isfinite(between)] = 0
    return float(centers[int(np.argmax(between))])


def otsu(values: np.ndarray, bins: int = 256) -> float:
    v = values[np.isfinite(values)]
    hist, edges = np.histogram(v, bins=bins)
    return otsu_from_hist(hist, edges)


def lee_filter(linear: np.ndarray, size: int = 5, enl: float = 4.4) -> np.ndarray:
    """Lee speckle filter on a linear-intensity image (NaNs are filled with the local mean first)."""
    x = linear.astype(np.float32)
    nan = ~np.isfinite(x)
    if nan.any():
        x = np.where(nan, np.nanmean(x) if (~nan).any() else 0.0, x)
    mean = ndimage.uniform_filter(x, size, mode="reflect")
    sq = ndimage.uniform_filter(x * x, size, mode="reflect")
    var = np.maximum(sq - mean * mean, 0)
    cu2 = 1.0 / enl
    ci2 = var / np.maximum(mean * mean, 1e-12)
    w = np.clip(1.0 - cu2 / np.maximum(ci2, 1e-12), 0, 1)
    out = mean + w * (x - mean)
    out[nan] = np.nan
    return out.astype(np.float32)
