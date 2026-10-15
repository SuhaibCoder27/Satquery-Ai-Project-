"""Image upload, metadata and preview endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, File, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

from app.config import get_settings
from app.core.errors import APIError, NotFound
from app.core.suggestions import suggested_questions
from app.geo.loader import ImageError, ImageInfo
from app.geo.store import get_image_store

router = APIRouter(prefix="/images", tags=["images"])


class MapInfo(BaseModel):
    mode: str  # "geo" (WGS84, EPSG:3857 map) | "pixel" (Leaflet CRS.Simple)
    bounds: list[list[float]]  # [[south, west], [north, east]]


class ImageOut(BaseModel):
    id: str
    filename: str
    kind: str
    sensor: str
    width: int
    height: int
    band_count: int
    band_names: list[str]
    dtype: str
    crs: str | None
    georeferenced: bool
    pixel_size_m: float | None
    bounds_wgs84: list[float] | None
    is_sample: bool
    preview_url: str
    map: MapInfo
    suggested_questions: list[str]
    live: dict[str, Any] | None = None  # provenance of images fetched from the live catalogues


def to_out(info: ImageInfo) -> ImageOut:
    return ImageOut(
        id=info.id, filename=info.filename, kind=info.kind, sensor=info.sensor, width=info.width,
        height=info.height, band_count=info.band_count, band_names=info.band_names, dtype=info.dtype,
        crs=info.crs, georeferenced=info.georeferenced, pixel_size_m=info.pixel_size_m,
        bounds_wgs84=info.bounds_wgs84, is_sample=info.is_sample,
        preview_url=f"/api/images/{info.id}/preview",
        map=MapInfo(mode=info.map_mode, bounds=info.map_bounds()),
        suggested_questions=suggested_questions(info), live=info.extra.get("live"),
    )  # fmt: skip


@router.post("", response_model=ImageOut, status_code=201, summary="Upload a PNG/JPG/GeoTIFF")
async def upload_image(file: UploadFile = File(...)) -> ImageOut:
    limit = get_settings().max_upload_mb * 1024 * 1024
    chunks: list[bytes] = []
    size = 0
    while chunk := await file.read(1024 * 1024):
        size += len(chunk)
        if size > limit:
            raise APIError(
                413,
                "file_too_large",
                f"File is larger than the {get_settings().max_upload_mb} MB upload limit.",
            )
        chunks.append(chunk)
    if size == 0:
        raise APIError(400, "empty_file", "The uploaded file is empty.")
    try:
        info = get_image_store().add_bytes(b"".join(chunks), file.filename or "upload.png")
    except ImageError as exc:
        raise APIError(415, "unsupported_image", str(exc)) from exc
    return to_out(info)


@router.get("", response_model=list[ImageOut], summary="List known images")
def list_images(limit: int = Query(100, ge=1, le=500)) -> list[ImageOut]:
    return [to_out(i) for i in get_image_store().list(limit)]


@router.get("/{image_id}", response_model=ImageOut, summary="Image metadata")
def get_image(image_id: str) -> ImageOut:
    info = get_image_store().get(image_id)
    if not info:
        raise NotFound("Image", image_id)
    return to_out(info)


@router.get("/{image_id}/preview", summary="Display-ready PNG preview", response_class=Response)
def preview(image_id: str, max_px: int | None = Query(None, ge=64, le=8192)) -> Response:
    info = get_image_store().get(image_id)
    if not info:
        raise NotFound("Image", image_id)
    try:
        data = get_image_store().preview_png(info, max_px)
    except ImageError as exc:
        raise APIError(422, "preview_failed", str(exc)) from exc
    return Response(data, media_type="image/png", headers={"Cache-Control": "public, max-age=3600"})


@router.delete("/{image_id}", status_code=204, summary="Delete an uploaded image")
def delete_image(image_id: str) -> Response:
    if not get_image_store().delete(image_id):
        raise NotFound("Image", image_id)
    return Response(status_code=204)


def metadata_for_prompt(info: ImageInfo) -> dict[str, Any]:
    """Compact description of an image for the router prompt."""
    return {
        "kind": info.kind,
        "sensor": info.sensor,
        "bands": info.band_names,
        "georeferenced": info.georeferenced,
        "size_px": [info.width, info.height],
        "pixel_size_m": round(info.pixel_size_m, 3) if info.pixel_size_m else None,
    }
