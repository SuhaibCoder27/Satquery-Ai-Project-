"""Can two images be compared? A cheap, read-only pre-flight check for the Change Intelligence Studio.

Nothing here reads pixels. It inspects the metadata of both images (size, CRS, footprint, bands) and reports what the
comparison would need to do. Alignment itself is done by ``read_aligned`` in ``analysis`` (a warp of the before image onto
the after image's grid); this module only says whether that is possible and what it will cost in accuracy.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.geo.analysis import INDEX_DEFS, check_coregistration, require_index_bands
from app.geo.loader import ImageError, ImageInfo

Level = Literal["ok", "warn", "error"]


class Check(BaseModel):
    id: str
    level: Level
    message: str


class ImageSummary(BaseModel):
    id: str
    filename: str
    kind: str
    sensor: str
    width: int
    height: int
    crs: str | None
    georeferenced: bool
    pixel_size_m: float | None
    bounds_wgs84: list[float] | None
    band_names: list[str]
    date: str | None = Field(
        None, description="Acquisition date, only when the image came from the live catalogues"
    )


class CompatReport(BaseModel):
    can_run: bool
    status: Literal["compatible", "compatible_with_warnings", "incompatible"]
    checks: list[Check]
    available_indices: list[str] = Field(description="Spectral indices computable on BOTH images")
    recommended_index: str | None = Field(None, description="What index=auto would use (ndvi or rgb)")
    before: ImageSummary
    after: ImageSummary


def summarise(info: ImageInfo) -> ImageSummary:
    live = info.extra.get("live") or {}
    return ImageSummary(
        id=info.id, filename=info.filename, kind=info.kind, sensor=info.sensor, width=info.width,
        height=info.height, crs=info.crs, georeferenced=info.georeferenced, pixel_size_m=info.pixel_size_m,
        bounds_wgs84=info.bounds_wgs84, band_names=info.band_names, date=live.get("date"),
    )  # fmt: skip


def _usable_indices(before: ImageInfo, after: ImageInfo) -> list[str]:
    out = []
    for index in INDEX_DEFS:
        try:
            for im in (before, after):
                require_index_bands(im, index)
        except ImageError:
            continue
        out.append(index)
    return out


def check_compatibility(before: ImageInfo, after: ImageInfo, index: str = "auto") -> CompatReport:
    """Compare the metadata of two images. ``index`` is the user's choice (``auto`` or ndvi / ndwi / ndbi / rgb)."""
    checks: list[Check] = []

    def add(cid: str, level: Level, message: str) -> None:
        checks.append(Check(id=cid, level=level, message=message))

    if before.id and before.id == after.id:
        add("same_image", "error", "The before and after images are the same file. Pick two different dates.")
    if "sar" in (before.kind, after.kind):
        if before.kind != after.kind:
            add(
                "sensor_mix",
                "error",
                "One image is SAR and the other is optical; they cannot be compared directly.",
            )
        else:
            add(
                "sar_pair", "error",
                "SAR pairs are not compared with spectral change detection. Use the flood-mapping question "
                "(for example 'map the flood') on the SAR image instead.",
            )  # fmt: skip
    elif before.kind != after.kind and "multispectral" in (before.kind, after.kind):
        add(
            "kind_mix", "warn",
            f"The images differ in type ({before.kind} vs {after.kind}); only an RGB comparison is possible.",
        )  # fmt: skip

    if before.georeferenced != after.georeferenced:
        add(
            "georef_mix", "error",
            "One image is georeferenced and the other is not, so they cannot be aligned. "
            "Use two GeoTIFFs, or two plain images of exactly the same area and size.",
        )  # fmt: skip
    elif before.georeferenced:
        add(
            "georef",
            "ok",
            "Both images are georeferenced, so the before image can be warped onto the after grid.",
        )
        if before.crs != after.crs:
            add(
                "crs", "warn",
                f"The images use different coordinate systems ({before.crs} vs {after.crs}); the before image "
                "will be reprojected onto the after image's grid with bilinear resampling.",
            )  # fmt: skip
    if before.georeferenced == after.georeferenced and (before.width, before.height) != (
        after.width,
        after.height,
    ):
        if after.georeferenced:
            add(
                "size", "warn",
                f"Image sizes differ ({before.width}x{before.height} vs {after.width}x{after.height}); "
                "the before image will be resampled to the after grid.",
            )  # fmt: skip
        # for plain images check_coregistration raises on an aspect-ratio mismatch and warns otherwise

    if not any(c.level == "error" and c.id in ("georef_mix", "same_image") for c in checks):
        try:
            for w in check_coregistration(before, after):
                add("coregistration", "warn", w)
            if before.georeferenced and after.georeferenced:
                add("overlap", "ok", "The footprints overlap enough to compare.")
        except ImageError as exc:
            add("coregistration", "error", str(exc))

    indices = [] if "sar" in (before.kind, after.kind) else _usable_indices(before, after)
    recommended: str | None = None
    if not any(c.level == "error" for c in checks):
        recommended = "ndvi" if "ndvi" in indices else "rgb"
        if index in INDEX_DEFS:
            if index not in indices:
                missing = []
                for im, label in ((before, "before"), (after, "after")):
                    try:
                        require_index_bands(im, index)
                    except ImageError as exc:
                        missing.append(f"{label} image: {exc}")
                add("index", "error", " ".join(missing))
            else:
                add("index", "ok", f"{index.upper()} can be computed on both images.")
        elif index == "rgb" or index == "auto":
            if indices:
                add(
                    "index",
                    "ok",
                    "Spectral indices available on both images: "
                    + ", ".join(i.upper() for i in indices)
                    + ".",
                )
            else:
                add(
                    "index", "warn",
                    "No spectral index can be computed on both images (a near-infrared band is needed), so the "
                    "comparison will use RGB colour differencing, which is less specific.",
                )  # fmt: skip
        add(
            "cloud_mask", "warn",
            "No cloud or shadow mask is applied: clouds, haze and shadows in either image can look like change. "
            "Only empty (nodata) pixels are excluded.",
        )  # fmt: skip

    can_run = not any(c.level == "error" for c in checks)
    status: Literal["compatible", "compatible_with_warnings", "incompatible"] = (
        "incompatible" if not can_run else "compatible_with_warnings" if any(c.level == "warn" for c in checks)
        else "compatible"
    )  # fmt: skip
    return CompatReport(
        can_run=can_run, status=status, checks=checks, available_indices=indices, recommended_index=recommended,
        before=summarise(before), after=summarise(after),
    )  # fmt: skip
