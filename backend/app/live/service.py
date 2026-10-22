"""High-level live operations used by the API and the watch scheduler."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from app.config import get_settings
from app.live import stac
from app.live.errors import InvalidRequest, LiveError, NoCloudFree, NoScenes
from app.live.fetch import LiveImage, SceneStats, ensure_ok, fetch_window, probe_scene
from app.live.models import BBox, Scene, Source
from app.live.windows import Grid, grid_for_bbox
from app.tools.base import ToolError, ToolResult, get_registry

LOOKBACK_DAYS = 60  # default window for "latest image"
BEFORE_WINDOW_DAYS = 15  # +- days around a requested "compare with" date


@dataclass
class Skipped:
    scene_id: str
    date: str
    reason: str


@dataclass
class LiveResult:
    live: LiveImage
    skipped: list[Skipped] = field(default_factory=list)


def make_grid(bbox: BBox) -> Grid:
    return grid_for_bbox(bbox, get_settings().live_max_area_km2)


def _usable(scene: Scene, grid: Grid, max_cloud: float) -> tuple[SceneStats | None, str | None]:
    """(stats, None) when the scene passes the cloud and coverage limits, else (stats, reason)."""
    stats = probe_scene(scene, grid)
    try:
        ensure_ok(stats, get_settings().live_min_valid_pct)
    except LiveError as exc:
        return stats, exc.message
    if stats.cloud_pct is not None and stats.cloud_pct > max_cloud:
        return stats, f"{stats.cloud_pct:.0f}% cloud inside the box"
    return stats, None


def first_usable(
    scenes: list[Scene], bbox: BBox, grid: Grid, max_cloud: float, max_tries: int = 8
) -> LiveResult:
    """Walk scenes in the given order and fetch the first one that is clear enough inside the box."""
    skipped: list[Skipped] = []
    best_cloud: float | None = None
    for sc in scenes[:max_tries]:
        stats, reason = _usable(sc, grid, max_cloud)
        if reason is None and stats is not None:
            return LiveResult(fetch_window(sc, bbox, grid, stats), skipped)
        skipped.append(Skipped(sc.id, sc.date, reason or "unusable"))
        if stats and stats.cloud_pct is not None:
            best_cloud = stats.cloud_pct if best_cloud is None else min(best_cloud, stats.cloud_pct)
    if best_cloud is not None or skipped:
        raise NoCloudFree(max_cloud, best_cloud)
    raise NoScenes("No scenes were found for this box and date range.")


def search(
    source: Source, bbox: BBox, start: str, end: str, max_cloud: float, limit: int = 20
) -> list[Scene]:
    make_grid(bbox)  # validates the box (size) before any network call
    scenes = stac.search_scenes(
        source, bbox, start, end, max_cloud=100.0 if source == "sentinel-1" else max_cloud, limit=limit
    )
    if not scenes:
        raise NoScenes(
            "No Sentinel scenes cover this box in the chosen dates"
            + (f" with under {max_cloud:.0f}% cloud" if source == "sentinel-2" else "")
            + ". Try a longer date range"
            + (" or a higher cloud limit." if source == "sentinel-2" else ".")
        )
    return scenes


def latest(
    source: Source, bbox: BBox, end: str | None, max_cloud: float, days: int = LOOKBACK_DAYS
) -> LiveResult:
    grid = make_grid(bbox)
    end_d = stac.parse_date(end, "end") if end else date.today()
    scenes = stac.search_scenes(
        source, bbox, (end_d - timedelta(days=days)).isoformat(), end_d.isoformat(), max_cloud=100.0, limit=20
    )
    if not scenes:
        raise NoScenes(
            f"No {source} scenes cover this box in the last {days} days. Try a different area or an earlier end date."
        )
    return first_usable(scenes, bbox, grid, max_cloud)


def fetch_scene(source: Source, scene_id: str, bbox: BBox, max_cloud: float = 100.0) -> LiveResult:
    grid = make_grid(bbox)
    scene = stac.get_scene(source, scene_id)
    stats, reason = _usable(scene, grid, max_cloud)
    if reason is not None:
        if stats is not None and stats.cloud_pct is not None and stats.cloud_pct > max_cloud:
            raise NoCloudFree(max_cloud, stats.cloud_pct)
        raise LiveError(422, "scene_unusable", reason)
    assert stats is not None
    return LiveResult(fetch_window(scene, bbox, grid, stats))


@dataclass
class CompareResult:
    after: LiveImage
    before: LiveImage
    tool: str
    result: ToolResult
    skipped: list[Skipped]


def compare(
    source: Source, bbox: BBox, max_cloud: float, *, after_scene_id: str | None = None,
    before_scene_id: str | None = None, before_date: str | None = None, index: str = "auto",
) -> CompareResult:  # fmt: skip
    """Fetch two dates of the same box on the same pixel grid and run change detection."""
    if not before_scene_id and not before_date:
        raise InvalidRequest("Pick a date (or a scene) to compare with.")
    grid = make_grid(bbox)

    skipped: list[Skipped] = []
    if after_scene_id:
        after = fetch_scene(source, after_scene_id, bbox, max_cloud).live
    else:
        r = latest(source, bbox, None, max_cloud)
        after, skipped = r.live, r.skipped

    if before_scene_id:
        before = fetch_scene(source, before_scene_id, bbox, max_cloud).live
    else:
        assert before_date is not None
        cands = stac.nearest_scenes(
            source, bbox, before_date, BEFORE_WINDOW_DAYS, 100.0 if source == "sentinel-1" else max_cloud
        )
        cands = [c for c in cands if c.id != after.scene.id and c.date != after.scene.date]
        if not cands:
            raise NoScenes(
                f"No other {source} scene within {BEFORE_WINDOW_DAYS} days of {before_date} covers this box. "
                "Try a different date."
            )
        rb = first_usable(cands, bbox, grid, max_cloud)
        before, skipped = rb.live, skipped + rb.skipped
    if before.scene.id == after.scene.id:
        raise InvalidRequest("Both dates resolved to the same scene; pick two different dates.")
    if before.scene.date > after.scene.date:  # keep chronological order whatever the user clicked
        before, after = after, before

    tool_name = "detect_change" if source == "sentinel-2" else "map_flood_sar"
    args: dict[str, Any] = {"before_image_id": before.image.id}
    if source == "sentinel-2":
        args["index"] = index
    try:
        result = get_registry().get(tool_name).run(after.image.id, **args)
    except ToolError as exc:
        raise LiveError(422, "compare_failed", str(exc)) from exc
    return CompareResult(after, before, tool_name, result, skipped)
