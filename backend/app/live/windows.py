"""Read only the pixels inside a drawn box from cloud-optimised GeoTIFFs (HTTP range requests)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds

from app.live.errors import AreaTooLarge, InvalidRequest, LiveError, OfflineError
from app.live.models import BBox, Source
from app.live.stac import is_network_error

RESOLUTION_M = 10.0
MIN_SIDE_PX = 16

# GDAL settings that keep remote COG reads small and fast
_GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff",
    "GDAL_HTTP_TIMEOUT": "30",
    "GDAL_HTTP_MAX_RETRY": "2",
    "GDAL_HTTP_RETRY_DELAY": "1",
    "VSI_CACHE": "TRUE",
}


@dataclass(frozen=True)
class Grid:
    """Target pixel grid: a UTM zone, 10 m pixels snapped to multiples of 10 m (matches Sentinel-2's own grid)."""

    crs: str
    west: float
    north: float
    width: int
    height: int
    res: float = RESOLUTION_M

    @property
    def transform(self) -> Affine:
        return Affine(self.res, 0.0, self.west, 0.0, -self.res, self.north)

    def key(self) -> str:
        return f"{self.crs}_{self.west:.0f}_{self.north:.0f}_{self.width}x{self.height}_{self.res:g}"


def bbox_area_km2(b: BBox) -> float:
    lat = math.radians((b.south + b.north) / 2)
    return abs(b.east - b.west) * 111.32 * math.cos(lat) * abs(b.north - b.south) * 110.57


def validate_bbox(b: BBox, max_area_km2: float) -> float:
    if b.west >= b.east or b.south >= b.north:
        raise InvalidRequest("The box is empty: west must be less than east and south less than north.")
    area = bbox_area_km2(b)
    if area > max_area_km2:
        raise AreaTooLarge(area, max_area_km2)
    return area


def grid_for_bbox(b: BBox, max_area_km2: float) -> Grid:
    validate_bbox(b, max_area_km2)
    lon = (b.west + b.east) / 2
    zone = int((lon + 180) // 6) + 1
    epsg = (32600 if (b.south + b.north) / 2 >= 0 else 32700) + min(max(zone, 1), 60)
    crs = f"EPSG:{epsg}"
    minx, miny, maxx, maxy = transform_bounds(
        "EPSG:4326", crs, b.west, b.south, b.east, b.north, densify_pts=21
    )
    west = math.floor(minx / RESOLUTION_M) * RESOLUTION_M
    north = math.ceil(maxy / RESOLUTION_M) * RESOLUTION_M
    width = math.ceil((maxx - west) / RESOLUTION_M)
    height = math.ceil((north - miny) / RESOLUTION_M)
    if min(width, height) < MIN_SIDE_PX:
        raise InvalidRequest(
            f"The box is too small ({width * 10} m x {height * 10} m). Draw at least about {MIN_SIDE_PX * 10} m on each side."
        )
    return Grid(crs, west, north, width, height)


def sign_href(href: str, source: Source) -> str:
    """Sentinel-1 on Planetary Computer needs a short-lived SAS token; Sentinel-2 on AWS is public."""
    if source == "sentinel-1" and href.startswith("http"):
        import planetary_computer

        return str(planetary_computer.sign(href))
    return href


def read_window(
    href: str, grid: Grid, source: Source, resampling: Resampling = Resampling.bilinear
) -> np.ndarray:
    """Read one band on ``grid``. Integer bands keep their dtype with nodata as 0; float bands use NaN."""
    try:
        with rasterio.Env(**_GDAL_ENV), rasterio.open(sign_href(href, source)) as src:
            nodata = src.nodata
            is_float = np.issubdtype(np.dtype(src.dtypes[0]), np.floating)
            with WarpedVRT(
                src, crs=grid.crs, transform=grid.transform, width=grid.width, height=grid.height,
                resampling=resampling, src_nodata=nodata, nodata=(np.nan if is_float else (nodata or 0)),
            ) as vrt:  # fmt: skip
                arr = vrt.read(1)
    except LiveError:
        raise
    except Exception as exc:
        if is_network_error(exc):
            raise OfflineError("while reading the image window") from exc
        raise LiveError(
            502, "read_failed", f"Could not read the image window from the archive: {exc}"
        ) from exc
    return arr
