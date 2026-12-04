"""Read PNG / JPG / GeoTIFF: inspection (bands, CRS, transform, pixel size) and windowed reads."""

from __future__ import annotations

import math
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from PIL import Image
from pydantic import BaseModel, Field
from rasterio.enums import Resampling
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window

from app.config import get_settings
from app.core.cancel import check_cancelled
from app.core.logging import get_logger
from app.geo.bands import band_index, infer_band_names

log = get_logger("loader")

# Pillow's own bomb check is replaced by an explicit pixel cap (``max_image_pixels``) in ``inspect_image``.
Image.MAX_IMAGE_PIXELS = None

PIL_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
# Pillow picks a decoder from the file CONTENT, not its name, so a GIF / TIFF / XBM renamed "x.png" would reach those
# plugins (most Pillow advisories live there). User files are opened with this allow-list only.
PIL_FORMATS = ("PNG", "JPEG", "BMP", "WEBP")
TIFF_EXTS = {".tif", ".tiff"}
SUPPORTED_EXTS = PIL_EXTS | TIFF_EXTS


class ImageError(ValueError):
    """The file could not be read as an image. The message is safe to show to users."""


class ImageInfo(BaseModel):
    id: str = ""
    filename: str
    path: str
    kind: str  # rgb | multispectral | sar | grayscale
    sensor: str = "unknown"  # sentinel-2 | sentinel-1 | unknown
    width: int
    height: int
    band_count: int
    band_names: list[str]
    dtype: str
    crs: str | None = None
    georeferenced: bool = False
    transform: list[float] | None = None  # affine a, b, c, d, e, f
    pixel_size_m: float | None = None
    pixel_area_m2: float | None = None
    bounds_wgs84: list[float] | None = None  # [west, south, east, north]
    is_sample: bool = False
    extra: dict[str, Any] = Field(default_factory=dict)

    def has(self, *roles: str) -> bool:
        return all(band_index(self.band_names, r) is not None for r in roles)

    def idx(self, role: str) -> int:
        i = band_index(self.band_names, role)
        if i is None:
            raise ImageError(f"This image has no '{role}' band (bands: {', '.join(self.band_names)}).")
        return i

    @property
    def map_mode(self) -> str:
        """``geo`` only when the raster can be drawn faithfully on a north-up web map, else ``pixel``.

        Rotated / south-up rasters and rasters whose projected grid is visibly skewed in lon/lat (large
        UTM scenes) would make PNG overlays drift away from the GeoJSON, so they use image coordinates.
        """
        if self.georeferenced and self.bounds_wgs84 and self.extra.get("map_aligned", True):
            return "geo"
        return "pixel"

    def map_bounds(self) -> list[list[float]]:
        """Leaflet bounds [[south, west], [north, east]] (pixel mode: [[0, 0], [H, W]])."""
        if self.map_mode == "geo" and self.bounds_wgs84:
            w, s, e, n = self.bounds_wgs84
            return [[s, w], [n, e]]
        return [[0.0, 0.0], [float(self.height), float(self.width)]]


# ---------------------------------------------------------------------------
# inspection
# ---------------------------------------------------------------------------
def _pixel_size_m(crs: rasterio.crs.CRS, tf: rasterio.Affine, width: int, height: int) -> tuple[float, float]:
    """Return (pixel_size_m, pixel_area_m2) for a georeferenced raster."""
    dx, dy = math.hypot(tf.a, tf.d), math.hypot(tf.b, tf.e)  # correct for rotated grids too
    if crs.is_geographic:
        lat = tf.f + tf.e * height / 2
        m_lon = 111_320.0 * math.cos(math.radians(lat))
        m_lat = 110_574.0
        sx, sy = dx * m_lon, dy * m_lat
    else:
        try:
            factor = float(crs.linear_units_factor[1])
        except Exception:
            factor = 1.0
        sx, sy = dx * factor, dy * factor
    return float((sx * sy) ** 0.5), float(sx * sy)


def inspect_image(path: str | Path, filename: str | None = None) -> ImageInfo:
    p = Path(path)
    name = filename or p.name
    ext = p.suffix.lower()
    if ext not in SUPPORTED_EXTS:
        raise ImageError(f"Unsupported file type '{ext}'. Use PNG, JPG or GeoTIFF (.tif/.tiff).")
    try:
        info = _inspect_tiff(p, name) if ext in TIFF_EXTS else _inspect_pil(p, name)
        limit = get_settings().max_image_pixels
        if info.width * info.height > limit:
            raise ImageError(
                f"The image is {info.width} x {info.height} px ({info.width * info.height / 1e6:.0f} megapixels), "
                f"above the {limit / 1e6:.0f} megapixel limit. Crop or downsample it first."
            )
        return info
    except ImageError:
        raise
    except Exception as exc:
        log.warning("image could not be read", extra={"file": name, "error": f"{type(exc).__name__}: {exc}"})
        raise ImageError(
            f"Could not read '{name}' as an image ({type(exc).__name__}). "
            "The file may be corrupt or not a valid PNG/JPG/GeoTIFF."
        ) from exc


def _inspect_pil(p: Path, name: str) -> ImageInfo:
    with Image.open(p, formats=PIL_FORMATS) as im:
        w, h = im.size
        mode = im.mode
    if mode in ("L", "P", "1"):
        bands, dtype = 1, "uint8"
    elif mode in ("I;16", "I", "F"):
        bands, dtype = 1, "uint16" if mode == "I;16" else "float32"
    elif mode == "RGBA":
        bands, dtype = 4, "uint8"
    else:
        bands, dtype = 3, "uint8"
    names, kind, sensor = infer_band_names(bands, None, dtype, name)
    if kind == "sar":  # a plain PNG is never trusted as SAR
        names, kind, sensor = ["gray"], "grayscale", "unknown"
    return ImageInfo(
        filename=name, path=str(p), kind=kind, sensor=sensor, width=w, height=h,
        band_count=bands, band_names=names, dtype=dtype,
    )  # fmt: skip


def _inspect_tiff(p: Path, name: str) -> ImageInfo:
    with rasterio.open(p) as src:
        w, h, n = src.width, src.height, src.count
        dtype = src.dtypes[0]
        descs = list(src.descriptions) if src.descriptions else None
        names, kind, sensor = infer_band_names(n, descs, dtype, name)
        extra: dict[str, Any] = {"nodata": src.nodata}
        if kind in ("multispectral", "sar") and not (descs and any(descs)):
            extra["bands_inferred"] = True  # names guessed from band count, not read from the file
        crs = src.crs
        tf = src.transform
        georef = crs is not None and not tf.is_identity
        info = ImageInfo(
            filename=name, path=str(p), kind=kind, sensor=sensor, width=w, height=h,
            band_count=n, band_names=names, dtype=dtype, georeferenced=bool(georef),
            extra=extra,
        )  # fmt: skip
        if georef:
            assert crs is not None
            info.crs = crs.to_string()
            info.transform = [tf.a, tf.b, tf.c, tf.d, tf.e, tf.f]
            info.pixel_size_m, info.pixel_area_m2 = _pixel_size_m(crs, tf, w, h)
            xs = [tf @ (0, 0), tf @ (w, 0), tf @ (w, h), tf @ (0, h)]
            lon, lat = warp_transform(crs, "EPSG:4326", [x for x, _ in xs], [y for _, y in xs])
            info.bounds_wgs84 = [min(lon), min(lat), max(lon), max(lat)]
            err = _map_alignment_error_pct(lon, lat, info.bounds_wgs84)
            info.extra["map_alignment_error_pct"] = round(err, 3)
            if tf.b != 0 or tf.d != 0 or tf.a <= 0 or tf.e >= 0:
                info.extra["map_aligned"], info.extra["map_note"] = False, "rotated or not north-up"
            elif err > _MAX_MAP_SKEW_PCT:
                info.extra["map_aligned"], info.extra["map_note"] = False, "projection skew in lon/lat"
    return info


_MAX_MAP_SKEW_PCT = 0.5


def _map_alignment_error_pct(lon: list[float], lat: list[float], bounds: list[float]) -> float:
    """Largest corner offset (% of the extent) between the true footprint and its lon/lat bounding box."""
    w, s, e, n = bounds
    expected = [(w, n), (e, n), (e, s), (w, s)]  # corners (0,0) (W,0) (W,H) (0,H) of a north-up raster
    dw, dh = max(e - w, 1e-12), max(n - s, 1e-12)
    return 100.0 * max(
        max(abs(lo - xe) / dw, abs(la - ye) / dh) for lo, la, (xe, ye) in zip(lon, lat, expected, strict=True)
    )


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------
Win = tuple[int, int, int, int]  # x, y, width, height


_pil_cache: dict[tuple[str, float, int], np.ndarray] = {}
_PIL_CACHE_MAX_BYTES = 300_000_000


def _decode_pil(info: ImageInfo) -> np.ndarray:
    """Decode a PNG/JPG once and keep the last two decoded images (tiled tools read many windows)."""
    key = (info.path, os.path.getmtime(info.path), info.band_count)
    with _stretch_lock:
        hit = _pil_cache.get(key)
    if hit is not None:
        return hit
    with Image.open(info.path, formats=PIL_FORMATS) as raw:
        im: Image.Image = raw
        if info.band_count == 1 and raw.mode == "P":
            im = raw.convert("L")
        elif info.band_count == 3 and raw.mode != "RGB":
            im = raw.convert("RGB")
        arr = np.asarray(im)
    arr = arr[None] if arr.ndim == 2 else np.transpose(arr, (2, 0, 1))
    if arr.nbytes <= _PIL_CACHE_MAX_BYTES:
        with _stretch_lock:
            while len(_pil_cache) >= 2:
                _pil_cache.pop(next(iter(_pil_cache)))
            _pil_cache[key] = arr
    return arr


def _read_pil(
    info: ImageInfo, bands: list[int] | None, win: Win | None, out_shape: tuple[int, int] | None
) -> np.ndarray:
    arr = _decode_pil(info)
    if win:
        x, y, w, h = win
        arr = arr[:, y : y + h, x : x + w]
    if bands is not None:
        arr = arr[bands]
    arr = arr.astype(np.float32)
    if out_shape and out_shape != arr.shape[1:]:
        arr = np.stack(
            [
                np.asarray(Image.fromarray(b).resize((out_shape[1], out_shape[0]), Image.Resampling.BILINEAR))
                for b in arr
            ]
        )
    return arr


def read_bands(
    info: ImageInfo,
    bands: list[int] | None = None,
    window: Win | None = None,
    out_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Read bands (0-based indices) as float32 ``(bands, H, W)``; nodata becomes NaN.

    ``window`` is ``(x, y, w, h)`` in pixels of the full image; ``out_shape`` is ``(H, W)`` to resample to.
    """
    check_cancelled()  # every tile of every tool reads through here
    if Path(info.path).suffix.lower() in PIL_EXTS:
        return _read_pil(info, bands, window, out_shape)
    idx = [b + 1 for b in bands] if bands is not None else list(range(1, info.band_count + 1))
    win = Window(window[0], window[1], window[2], window[3]) if window else None
    with rasterio.open(info.path) as src:
        data = src.read(
            idx, window=win, out_shape=(len(idx), *out_shape) if out_shape else None,
            resampling=Resampling.bilinear, masked=True,
        )  # fmt: skip
    return np.ma.filled(data.astype(np.float32), np.nan)


def is_db_array(x: np.ndarray) -> bool:
    """True if backscatter values look like dB (they contain negatives) rather than linear intensity."""
    finite = x[np.isfinite(x)]
    return bool(finite.size and finite.min() < 0)


def to_db(x: np.ndarray) -> np.ndarray:
    """Linear backscatter -> dB. Data that already contains negatives is assumed to be dB."""
    if is_db_array(x):
        return x
    return 10.0 * np.log10(np.maximum(x, 1e-6))


_stretch_cache: dict[tuple[str, float], np.ndarray] = {}
_stretch_lock = threading.Lock()


def _rgb_band_indices(info: ImageInfo) -> list[int]:
    if info.kind == "multispectral":
        return (
            [info.idx("red"), info.idx("green"), info.idx("blue")]
            if info.has("red", "green", "blue")
            else [0, 1, 2]
        )
    if info.kind == "rgb":
        return [0, 1, 2]
    return [0]


def _stretch_bounds(info: ImageInfo, bands: list[int], db: bool) -> np.ndarray:
    """Per-band (lo, hi) percentile bounds computed once from an overview of the whole image."""
    key = (info.path, os.path.getmtime(info.path))
    with _stretch_lock:
        if key in _stretch_cache:
            return _stretch_cache[key]
    scale = min(1.0, 1024 / max(info.width, info.height))
    shape = (max(1, int(info.height * scale)), max(1, int(info.width * scale)))
    arr = read_bands(info, bands, out_shape=shape)
    if db:
        arr = to_db(arr)
    out = np.zeros((len(bands), 2), dtype=np.float32)
    for i, b in enumerate(arr):
        v = b[np.isfinite(b)]
        out[i] = np.percentile(v, (2, 98)) if v.size else (0, 1)
        if out[i, 1] <= out[i, 0]:
            out[i, 1] = out[i, 0] + 1
    with _stretch_lock:
        _stretch_cache[key] = out
    return out


def read_rgb(
    info: ImageInfo, window: Win | None = None, out_shape: tuple[int, int] | None = None
) -> np.ndarray:
    """RGB ``uint8 (H, W, 3)`` for display or for RGB models.

    8-bit RGB is returned untouched; multispectral / SAR / 16-bit data gets a global 2-98 percentile stretch
    (SAR is converted to dB first and shown as grayscale), so tiles of one image share the same look.
    """
    bands = _rgb_band_indices(info)
    arr = read_bands(info, bands, window=window, out_shape=out_shape)
    if info.kind == "rgb" and info.dtype == "uint8":
        rgb = np.nan_to_num(arr, nan=0.0).clip(0, 255).astype(np.uint8)
    else:
        db = info.kind == "sar"
        if db:
            arr = to_db(arr)
        bounds = _stretch_bounds(info, bands, db)
        lo = bounds[:, 0][:, None, None]
        hi = bounds[:, 1][:, None, None]
        rgb = (np.nan_to_num((arr - lo) / (hi - lo), nan=0.0).clip(0, 1) * 255).astype(np.uint8)
    if rgb.shape[0] == 1:
        rgb = np.repeat(rgb, 3, axis=0)
    return np.transpose(rgb, (1, 2, 0))
