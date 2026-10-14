"""Overlay layers (GeoJSON boxes, PNG masks/heatmaps)."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

from app.core.errors import NotFound
from app.geo.overlays import get_overlay

router = APIRouter(prefix="/overlays", tags=["overlays"])


@router.get("/{overlay_id}", summary="Overlay file (GeoJSON or RGBA PNG)", response_class=FileResponse)
def overlay(overlay_id: str) -> FileResponse:
    rec = get_overlay(overlay_id)
    if rec is None or not Path(rec.path).exists():
        raise NotFound("Overlay", overlay_id)
    media = "application/geo+json" if rec.kind == "geojson" else "image/png"
    return FileResponse(rec.path, media_type=media, headers={"Cache-Control": "public, max-age=86400"})
