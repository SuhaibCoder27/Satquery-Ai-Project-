"""Optional online mode: search / fetch Sentinel scenes for a drawn box, compare dates, watch areas."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Literal

from fastapi import APIRouter, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app.api.images import ImageOut, to_out
from app.config import get_settings
from app.core.errors import APIError, NotFound
from app.core.orchestrator import create_session, overlay_json
from app.db.models import WatchArea, WatchCheck
from app.live import service, watch
from app.live.fetch import LiveImage
from app.live.models import BBox, Scene, Source
from app.live.windows import bbox_area_km2

router = APIRouter(prefix="/live", tags=["live data (online)"])


def _require_enabled() -> None:
    if not get_settings().live_enabled:
        raise APIError(403, "live_disabled", "Live data is switched off (SATQUERY_LIVE_ENABLED=false).")


def _default_range() -> tuple[str, str]:
    today = date.today()
    return (today - timedelta(days=60)).isoformat(), today.isoformat()


class SearchRequest(BaseModel):
    source: Source = "sentinel-2"
    bbox: BBox
    start: str | None = None
    end: str | None = None
    max_cloud: float = Field(30.0, ge=0, le=100)
    limit: int = Field(20, ge=1, le=50)


class FetchRequest(BaseModel):
    source: Source = "sentinel-2"
    bbox: BBox
    scene_id: str | None = Field(None, description="Fetch this scene; omit to fetch the latest clear one.")
    end: str | None = Field(None, description="Latest allowed date for 'latest image' (default today).")
    max_cloud: float = Field(30.0, ge=0, le=100)


class CompareRequest(BaseModel):
    source: Source = "sentinel-2"
    bbox: BBox
    before_date: str | None = Field(
        None, description="Compare with the clearest scene within 15 days of this date."
    )
    before_scene_id: str | None = None
    after_scene_id: str | None = Field(None, description="Default: the latest clear scene.")
    max_cloud: float = Field(30.0, ge=0, le=100)
    index: Literal["auto", "ndvi", "ndwi", "ndbi", "rgb"] = "auto"


class SkippedOut(BaseModel):
    scene_id: str
    date: str
    reason: str


class FetchOut(BaseModel):
    image: ImageOut
    scene: Scene
    cloud_pct_bbox: float | None
    valid_pct_bbox: float
    from_cache: bool
    skipped: list[SkippedOut]


def _live_out(lr: service.LiveResult) -> FetchOut:
    li: LiveImage = lr.live
    return FetchOut(
        image=to_out(li.image), scene=li.scene, cloud_pct_bbox=li.stats.cloud_pct,
        valid_pct_bbox=li.stats.valid_pct, from_cache=li.from_cache,
        skipped=[SkippedOut(scene_id=s.scene_id, date=s.date, reason=s.reason) for s in lr.skipped],
    )  # fmt: skip


@router.get("/status", summary="Is live data available, and its limits (no network call)")
def status() -> dict[str, Any]:
    s = get_settings()
    return {
        "enabled": s.live_enabled,
        "max_area_km2": s.live_max_area_km2,
        "catalogues": {"sentinel-2": s.live_s2_stac_url, "sentinel-1": s.live_s1_stac_url},
        "scheduler": s.live_scheduler_enabled,
        "check_interval_h": s.live_check_interval_h,
        "pixel_size_m": 10,
    }


@router.post("/search", summary="List scenes covering a box (newest first)")
def search(req: SearchRequest) -> dict[str, Any]:
    _require_enabled()
    start, end = _default_range()
    scenes = service.search(
        req.source, req.bbox, req.start or start, req.end or end, req.max_cloud, req.limit
    )
    return {
        "scenes": [s.model_dump() for s in scenes],
        "count": len(scenes),
        "area_km2": round(bbox_area_km2(req.bbox), 1),
    }


@router.post(
    "/fetch",
    response_model=FetchOut,
    summary="Download just the box from one scene (or the latest clear one)",
)
def fetch(req: FetchRequest) -> FetchOut:
    _require_enabled()
    if req.scene_id:
        return _live_out(service.fetch_scene(req.source, req.scene_id, req.bbox, req.max_cloud))
    return _live_out(service.latest(req.source, req.bbox, req.end, req.max_cloud))


@router.post("/compare", summary="Fetch two dates of the same box and run change detection")
def compare(req: CompareRequest) -> dict[str, Any]:
    _require_enabled()
    r = service.compare(
        req.source, req.bbox, req.max_cloud, after_scene_id=req.after_scene_id,
        before_scene_id=req.before_scene_id, before_date=req.before_date, index=req.index,
    )  # fmt: skip
    session = create_session(
        r.after.image.id, r.before.image.id, f"Live: {r.before.scene.date} to {r.after.scene.date}"
    )
    return {
        "session_id": session.id,
        "after": to_out(r.after.image).model_dump(),
        "before": to_out(r.before.image).model_dump(),
        "after_scene": r.after.scene.model_dump(),
        "before_scene": r.before.scene.model_dump(),
        "tool": r.tool,
        "summary": r.result.summary,
        "metrics": r.result.metrics,
        "overlays": overlay_json(r.result),
        "limitations": r.result.limitations,
        "model_name": r.result.model_name,
        "model_version": r.result.model_version,
        "used_finetuned": r.result.used_finetuned,
        "latency_ms": r.result.latency_ms,
        "skipped": [s.__dict__ for s in r.skipped],
    }


# ---- watch areas -------------------------------------------------------------------------


class WatchIn(BaseModel):
    name: str = Field("", max_length=80)
    bbox: BBox
    index: Literal["ndvi", "ndwi", "ndbi"] = "ndwi"
    direction: Literal["increase", "decrease", "either"] = "increase"
    threshold_pct: float = Field(20.0, gt=0, le=1000)
    max_cloud: float = Field(20.0, ge=0, le=100)


class WatchPatch(BaseModel):
    name: str | None = None
    direction: Literal["increase", "decrease", "either"] | None = None
    threshold_pct: float | None = Field(None, gt=0, le=1000)
    max_cloud: float | None = Field(None, ge=0, le=100)
    enabled: bool | None = None


def _watch_out(w: WatchArea) -> dict[str, Any]:
    return {
        "id": w.id, "name": w.name, "bbox": w.bbox, "index": w.index, "direction": w.direction,
        "threshold_pct": w.threshold_pct, "max_cloud": w.max_cloud, "enabled": w.enabled,
        "rule": watch.describe_rule(w.index, w.direction, w.threshold_pct),
        "created_at": w.created_at.isoformat(),
        "last_checked_at": w.last_checked_at.isoformat() if w.last_checked_at else None,
        "last_scene_date": w.last_scene_date, "last_status": w.last_status, "last_error": w.last_error,
        "baseline": w.baseline,
    }  # fmt: skip


def _check_out(c: WatchCheck, name: str | None = None) -> dict[str, Any]:
    return {
        "id": c.id, "watch_id": c.watch_id, "watch_name": name, "scene_id": c.scene_id,
        "scene_date": c.scene_date, "value_ha": c.value_ha, "baseline_ha": c.baseline_ha,
        "change_pct": c.change_pct, "triggered": c.triggered, "acknowledged": c.acknowledged,
        "message": c.message, "image_id": c.image_id, "created_at": c.created_at.isoformat(),
        "overlays": [{**o, "url": f"/api/overlays/{o['id']}"} for o in c.overlays],
    }  # fmt: skip


@router.get("/watch", summary="List watch areas")
def list_watch() -> list[dict[str, Any]]:
    return [_watch_out(w) for w in watch.list_watches()]


@router.post("/watch", status_code=201, summary="Save a box with an alert rule")
def create_watch(body: WatchIn) -> dict[str, Any]:
    _require_enabled()
    return _watch_out(
        watch.create_watch(
            body.name, body.bbox, body.index, body.direction, body.threshold_pct, body.max_cloud
        )
    )


@router.patch("/watch/{watch_id}", summary="Edit a watch area")
def patch_watch(watch_id: str, body: WatchPatch) -> dict[str, Any]:
    w = watch.update_watch(watch_id, **body.model_dump(exclude_none=True))
    if w is None:
        raise NotFound("Watch area", watch_id)
    return _watch_out(w)


@router.delete("/watch/{watch_id}", status_code=204, summary="Delete a watch area and its history")
def delete_watch(watch_id: str) -> Response:
    if not watch.delete_watch(watch_id):
        raise NotFound("Watch area", watch_id)
    return Response(status_code=204)


@router.post("/watch/{watch_id}/check", summary="Check this watch area now")
def check_now(watch_id: str) -> dict[str, Any]:
    _require_enabled()
    if watch.get_watch(watch_id) is None:
        raise NotFound("Watch area", watch_id)
    c = watch.check_watch(watch_id)
    w = watch.get_watch(watch_id)
    assert w is not None
    return {"watch": _watch_out(w), "check": _check_out(c, w.name) if c else None}


@router.post("/watch/{watch_id}/reset-baseline", summary="Use the next clear scene as the new baseline")
def reset_watch_baseline(watch_id: str) -> dict[str, Any]:
    w = watch.reset_baseline(watch_id)
    if w is None:
        raise NotFound("Watch area", watch_id)
    return _watch_out(w)


@router.get("/watch/{watch_id}/checks", summary="History of checks for one watch area")
def watch_checks(watch_id: str, limit: int = Query(50, ge=1, le=200)) -> list[dict[str, Any]]:
    w = watch.get_watch(watch_id)
    if w is None:
        raise NotFound("Watch area", watch_id)
    return [_check_out(c, w.name) for c in watch.list_checks(watch_id, limit=limit)]


@router.get("/alerts", summary="Unacknowledged alerts from all watch areas")
def alerts() -> list[dict[str, Any]]:
    names = {w.id: w.name for w in watch.list_watches()}
    return [_check_out(c, names.get(c.watch_id)) for c in watch.list_checks(only_alerts=True)]


@router.post("/alerts/{check_id}/ack", status_code=204, summary="Dismiss an alert")
def ack_alert(check_id: str) -> Response:
    if not watch.acknowledge(check_id):
        raise NotFound("Alert", check_id)
    return Response(status_code=204)
