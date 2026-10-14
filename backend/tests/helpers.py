"""Tiny synthetic rasters for tests (GeoTIFF / PNG)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.transform import from_origin

S2_12 = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]
# Typical surface reflectance (x10000) for the classes of the synthetic scene
_REFL = {
    "water": {"B02": 600, "B03": 800, "B04": 500, "B08": 200, "B11": 100},
    "veg": {"B02": 400, "B03": 700, "B04": 400, "B08": 4000, "B11": 1800},
    "built": {"B02": 1200, "B03": 1300, "B04": 1500, "B08": 1800, "B11": 2600},
}


def scene_layout(h: int, w: int) -> np.ndarray:
    """Class map: left third water (0), middle vegetation (1), right third built-up (2)."""
    cm = np.zeros((h, w), dtype=np.uint8)
    cm[:, w // 3 : 2 * w // 3] = 1
    cm[:, 2 * w // 3 :] = 2
    return cm


def make_s2_tif(
    path: Path,
    h: int = 60,
    w: int = 90,
    names: list[str] | None = None,
    crs: str = "EPSG:32644",
    pixel: float = 10.0,
    origin: tuple[float, float] = (500000.0, 2500000.0),
    layout: np.ndarray | None = None,
    describe: bool = True,
    seed: int = 0,
) -> Path:
    names = names or S2_12
    cm = layout if layout is not None else scene_layout(h, w)
    rng = np.random.default_rng(seed)
    data = np.zeros((len(names), h, w), dtype=np.uint16)
    keys = ["water", "veg", "built"]
    for bi, n in enumerate(names):
        for ci, k in enumerate(keys):
            base = _REFL[k].get(n, 1000)
            data[bi][cm == ci] = base
        data[bi] = np.clip(data[bi] + rng.integers(-30, 30, (h, w)), 0, 10000).astype(np.uint16)
    with rasterio.open(
        path, "w", driver="GTiff", height=h, width=w, count=len(names), dtype="uint16",
        crs=crs, transform=from_origin(origin[0], origin[1], pixel, pixel),
    ) as dst:  # fmt: skip
        dst.write(data)
        if describe:
            for i, n in enumerate(names, 1):
                dst.set_band_description(i, n)
    return path


def make_rgb_tif(
    path: Path, h: int = 64, w: int = 96, crs: str | None = "EPSG:32644", pixel: float = 5.0
) -> Path:
    rng = np.random.default_rng(1)
    data = rng.integers(0, 255, (3, h, w), dtype=np.uint8)
    kwargs: dict = {}
    if crs:
        kwargs = {"crs": crs, "transform": from_origin(500000.0, 2500000.0, pixel, pixel)}
    with rasterio.open(path, "w", driver="GTiff", height=h, width=w, count=3, dtype="uint8", **kwargs) as dst:
        dst.write(data)
    return path


def make_sar_tif(
    path: Path,
    h: int = 64,
    w: int = 96,
    water_cols: tuple[int, int] = (0, 32),
    db: bool = False,
    crs: str = "EPSG:4326",
    pixel: float = 0.0001,
    seed: int = 3,
) -> Path:
    """Two-band VV/VH image. A dark (low backscatter) block simulates open water / flood."""
    rng = np.random.default_rng(seed)
    vv = rng.gamma(shape=20, scale=0.2 / 20, size=(h, w)).astype(np.float32)  # land ~ 0.2 linear
    vh = (vv * 0.4).astype(np.float32)
    vv[:, water_cols[0] : water_cols[1]] = rng.gamma(20, 0.005 / 20, size=(h, water_cols[1] - water_cols[0]))
    vh[:, water_cols[0] : water_cols[1]] = vv[:, water_cols[0] : water_cols[1]] * 0.4
    data = np.stack([vv, vh])
    if db:
        data = 10 * np.log10(data)
    with rasterio.open(
        path, "w", driver="GTiff", height=h, width=w, count=2, dtype="float32",
        crs=crs, transform=from_origin(78.0, 17.0, pixel, pixel),
    ) as dst:  # fmt: skip
        dst.write(data.astype(np.float32))
        dst.set_band_description(1, "VV")
        dst.set_band_description(2, "VH")
    return path


def make_png(path: Path, h: int = 80, w: int = 120) -> Path:
    rng = np.random.default_rng(2)
    Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(path)
    return path
