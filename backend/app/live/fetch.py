"""Download one scene's window for a box, measure cloud inside the box, cache it, register it as an image."""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.enums import Resampling

from app.config import get_settings
from app.core.logging import get_logger
from app.geo.loader import ImageInfo
from app.geo.store import get_image_store
from app.live.errors import LiveError
from app.live.models import BBox, Scene
from app.live.windows import Grid, read_window

log = get_logger("live.fetch")

# Sentinel-2 scene classification values
SCL_NODATA = 0
SCL_CLOUDY = (3, 8, 9, 10)  # cloud shadow, cloud medium prob., cloud high prob., thin cirrus
S2_OFFSET = 1000  # processing baseline >= 04.00 adds +1000 to reflectance DNs


@dataclass
class SceneStats:
    """What the scene looks like inside the box (before any band is downloaded)."""

    valid_pct: float  # share of the box the scene actually covers
    cloud_pct: float | None  # None for radar

    def to_dict(self) -> dict[str, Any]:
        return {"valid_pct": self.valid_pct, "cloud_pct": self.cloud_pct}


@dataclass
class LiveImage:
    image: ImageInfo
    scene: Scene
    stats: SceneStats
    from_cache: bool


def _key(scene: Scene, grid: Grid) -> str:
    raw = f"{scene.source}|{scene.id}|{grid.key()}|{','.join(k for _, k in scene.stack())}"
    return hashlib.sha1(raw.encode()).hexdigest()[:20]


def _paths(scene: Scene, grid: Grid) -> tuple[Path, Path, Path]:
    d = get_settings().live_cache_dir
    d.mkdir(parents=True, exist_ok=True)
    k = _key(scene, grid)
    return d / f"{k}.tif", d / f"{k}.json", d / f"{k}_stats.json"


def probe_scene(scene: Scene, grid: Grid) -> SceneStats:
    """Cloud and coverage inside the box. Sentinel-2 uses the 20 m scene classification layer (small read)."""
    _, _, stats_path = _paths(scene, grid)
    if stats_path.exists():
        d = json.loads(stats_path.read_text())
        return SceneStats(d["valid_pct"], d["cloud_pct"])
    if scene.source == "sentinel-2":
        scl = read_window(scene.hrefs["scl"], grid, scene.source, Resampling.nearest)
        valid = scl != SCL_NODATA
        n_valid = int(valid.sum())
        if n_valid == 0:
            stats = SceneStats(0.0, 100.0)
        else:
            cloudy = int(np.isin(scl, SCL_CLOUDY).sum())
            stats = SceneStats(round(100.0 * n_valid / scl.size, 1), round(100.0 * cloudy / n_valid, 1))
    else:
        probe = read_window(scene.hrefs["vv"], grid, scene.source, Resampling.nearest)
        stats = SceneStats(round(100.0 * float(np.isfinite(probe).mean()), 1), None)
    stats_path.write_text(json.dumps(stats.to_dict()))
    return stats


def _needs_offset(scene: Scene) -> bool:
    try:
        baseline = float(scene.processing_baseline or 0)
    except ValueError:
        baseline = 0.0
    return scene.source == "sentinel-2" and baseline >= 4.0 and scene.boa_offset_applied is not True


def _download(scene: Scene, grid: Grid, dest: Path) -> None:
    bands: list[np.ndarray] = []
    # Remote reads are latency-bound, so fetch all bands at once (each thread opens its own dataset).
    with ThreadPoolExecutor(max_workers=len(scene.stack())) as pool:
        raw = list(
            pool.map(
                lambda kv: read_window(scene.hrefs[kv[1]], grid, scene.source, Resampling.bilinear),
                scene.stack(),
            )
        )
    for arr in raw:
        if scene.source == "sentinel-2":
            if _needs_offset(scene):
                arr = np.where(arr > 0, np.clip(arr.astype(np.int32) - S2_OFFSET, 1, 65535), 0).astype(
                    np.uint16
                )
            bands.append(arr.astype(np.uint16))
        else:
            arr = arr.astype(np.float32)
            arr[arr <= 0] = np.nan  # RTC power is strictly positive; zeros are no-data
            bands.append(arr)
    is_s2 = scene.source == "sentinel-2"
    tmp = dest.with_suffix(".part")
    with rasterio.open(
        tmp, "w", driver="GTiff", height=grid.height, width=grid.width, count=len(bands),
        dtype="uint16" if is_s2 else "float32", crs=grid.crs, transform=grid.transform,
        nodata=0 if is_s2 else float("nan"), compress="deflate", tiled=True, blockxsize=256, blockysize=256,
    ) as dst:  # fmt: skip
        for i, ((name, _), arr) in enumerate(zip(scene.stack(), bands, strict=True), 1):
            dst.write(arr, i)
            dst.set_band_description(i, name)
        dst.update_tags(
            SOURCE=scene.source, SCENE_ID=scene.id, ACQUIRED=scene.datetime,
            CATALOGUE=get_settings().live_s2_stac_url if is_s2 else get_settings().live_s1_stac_url,
        )  # fmt: skip
    tmp.replace(dest)


def live_filename(scene: Scene) -> str:
    tag = "S2" if scene.source == "sentinel-2" else "S1"
    return f"{tag}_{scene.date}_{scene.id[-24:]}.tif".replace("/", "_")


def fetch_window(scene: Scene, bbox: BBox, grid: Grid, stats: SceneStats | None = None) -> LiveImage:
    """Window of ``scene`` over ``grid`` as a registered GeoTIFF image. Repeat calls are served from the cache."""
    tif, meta_path, _ = _paths(scene, grid)
    stats = stats or probe_scene(scene, grid)
    store = get_image_store()

    if meta_path.exists() and tif.exists():
        cached = json.loads(meta_path.read_text())
        existing = store.get(cached.get("image_id", ""))
        if existing is not None and Path(existing.path).exists():
            return LiveImage(existing, scene, stats, True)
        info = store.add_file(tif, live_filename(scene))
        store.update_meta(info.id, live=cached["live"])
        meta_path.write_text(json.dumps({**cached, "image_id": info.id}))
        return LiveImage(store.require(info.id), scene, stats, True)

    t0 = time.perf_counter()
    _download(scene, grid, tif)
    live = {
        "source": scene.source, "scene_id": scene.id, "datetime": scene.datetime, "date": scene.date,
        "platform": scene.platform, "orbit_state": scene.orbit_state,
        "cloud_cover_scene": scene.cloud_cover, "cloud_pct_bbox": stats.cloud_pct, "valid_pct_bbox": stats.valid_pct,
        "catalogue": "Element84 Earth Search (Sentinel-2 L2A)" if scene.source == "sentinel-2"
        else "Microsoft Planetary Computer (Sentinel-1 RTC)",
        "bbox": bbox.as_list(), "pixel_size_m": grid.res, "bands": [n for n, _ in scene.stack()],
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "download_s": round(time.perf_counter() - t0, 1),
    }  # fmt: skip
    info = store.add_file(tif, live_filename(scene))
    store.update_meta(info.id, live=live)
    meta_path.write_text(json.dumps({"image_id": info.id, "live": live}))
    log.info(
        "live window fetched",
        extra={"scene": scene.id, "px": [grid.width, grid.height], "s": live["download_s"]},
    )
    return LiveImage(store.require(info.id), scene, stats, False)


def ensure_ok(stats: SceneStats, min_valid_pct: float) -> None:
    if stats.valid_pct < min_valid_pct:
        raise LiveError(
            422, "partial_coverage",
            f"This scene covers only {stats.valid_pct:.0f}% of your box (the box crosses the edge of the scene).",
        )  # fmt: skip
