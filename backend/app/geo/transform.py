"""Pixel <-> geographic conversion and GeoJSON building for Leaflet.

Georeferenced images: overlay coordinates are WGS84 ``[lon, lat]``.
Plain images: the *image CRS* is used, ``[x, height - y]`` so that Leaflet ``CRS.Simple`` shows the
image upright (Leaflet's y axis points up).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from rasterio import Affine
from rasterio.warp import transform as warp_transform

from app.geo.loader import ImageInfo
from app.geo.tiling import Detection


def _affine(info: ImageInfo) -> Affine:
    assert info.transform is not None
    return Affine(*info.transform)


def pixel_to_lonlat(info: ImageInfo, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates -> WGS84 lon/lat (requires a georeferenced image)."""
    if not (info.georeferenced and info.crs and info.transform):
        raise ValueError("image is not georeferenced")
    tf = _affine(info)
    cx, cy = tf @ (np.asarray(xs, dtype=float), np.asarray(ys, dtype=float))
    lon, lat = warp_transform(info.crs, "EPSG:4326", np.ravel(cx).tolist(), np.ravel(cy).tolist())
    return np.asarray(lon).reshape(np.shape(xs)), np.asarray(lat).reshape(np.shape(ys))


def to_map_coords(info: ImageInfo, pts: np.ndarray) -> list[list[float]]:
    """``(N, 2)`` pixel points -> GeoJSON positions for the image's map mode."""
    pts = np.asarray(pts, dtype=float)
    if info.map_mode == "geo":
        lon, lat = pixel_to_lonlat(info, pts[:, 0], pts[:, 1])
        return [[round(float(a), 7), round(float(b), 7)] for a, b in zip(lon, lat, strict=True)]
    return [[round(float(x), 2), round(float(info.height - y), 2)] for x, y in pts]


def polygon_feature(info: ImageInfo, pts: np.ndarray, properties: dict[str, Any]) -> dict[str, Any]:
    ring = to_map_coords(info, pts)
    ring.append(ring[0])
    return {
        "type": "Feature",
        "properties": properties,
        "geometry": {"type": "Polygon", "coordinates": [ring]},
    }


def detections_to_geojson(info: ImageInfo, dets: list[Detection]) -> dict[str, Any]:
    feats = []
    for i, d in enumerate(dets):
        props = {
            "id": i + 1,
            "class": d.cls,
            "confidence": round(d.conf, 3),
            "width_px": round(d.w, 1),
            "height_px": round(d.h, 1),
            "angle_deg": round(float(np.degrees(d.angle)), 1),
        }
        if info.pixel_size_m:
            props["length_m"] = round(max(d.w, d.h) * info.pixel_size_m, 1)
            props["width_m"] = round(min(d.w, d.h) * info.pixel_size_m, 1)
        feats.append(polygon_feature(info, d.corners(), props))
    return {"type": "FeatureCollection", "features": feats}


def pixels_to_hectares(info: ImageInfo, n_pixels: float) -> float | None:
    """Area in hectares of ``n_pixels`` pixels, or None if the image is not georeferenced."""
    if info.pixel_area_m2 is None:
        return None
    return float(n_pixels * info.pixel_area_m2 / 10_000.0)


def map_coords_to_pixels(info: ImageInfo, coords: list[list[float]]) -> np.ndarray:
    """Inverse of ``to_map_coords``: GeoJSON positions -> ``(N, 2)`` pixel coordinates."""
    pts = np.asarray(coords, dtype=float)
    if info.map_mode == "geo":
        assert info.crs is not None
        xs, ys = warp_transform("EPSG:4326", info.crs, pts[:, 0].tolist(), pts[:, 1].tolist())
        col, row = ~_affine(info) @ (np.asarray(xs), np.asarray(ys))
        return np.stack([np.asarray(col), np.asarray(row)], axis=1)
    return np.stack([pts[:, 0], info.height - pts[:, 1]], axis=1)
