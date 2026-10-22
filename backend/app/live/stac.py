"""Search the free STAC catalogues (no pixels are downloaded here)."""

from __future__ import annotations

import time
from collections import OrderedDict
from datetime import date, datetime, timedelta
from typing import Any

from app.config import get_settings
from app.core.logging import get_logger
from app.live.errors import InvalidRequest, LiveError, NoScenes, OfflineError
from app.live.models import S1_COLLECTION, S1_STACK, S2_COLLECTION, S2_STACK, BBox, Scene, Source

log = get_logger("live.stac")

_SCENE_CACHE: OrderedDict[tuple[str, str], tuple[float, Scene]] = OrderedDict()
_SCENE_TTL_S = 3600.0


def _remember(scene: Scene) -> None:
    _SCENE_CACHE[(scene.source, scene.id)] = (time.time(), scene)
    while len(_SCENE_CACHE) > 500:
        _SCENE_CACHE.popitem(last=False)


def _catalogue(source: Source) -> tuple[str, str]:
    s = get_settings()
    return (
        (s.live_s2_stac_url, S2_COLLECTION) if source == "sentinel-2" else (s.live_s1_stac_url, S1_COLLECTION)
    )


def _open_client(url: str) -> Any:
    from pystac_client import Client

    return Client.open(url, timeout=get_settings().live_timeout_s)


def is_network_error(exc: BaseException) -> bool:
    import socket

    import requests

    if isinstance(exc, (FileNotFoundError, PermissionError)):
        return False
    return isinstance(
        exc,
        (
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            socket.gaierror,
            TimeoutError,
            OSError,
        ),
    )


def parse_date(text: str, field: str) -> date:
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        raise InvalidRequest(f"'{field}' must be a date like 2026-09-30.") from None


def date_range(start: str, end: str) -> str:
    a, b = parse_date(start, "start"), parse_date(end, "end")
    if a > b:
        raise InvalidRequest("The start date is after the end date.")
    return f"{a.isoformat()}T00:00:00Z/{b.isoformat()}T23:59:59Z"


def _item_to_scene(item: Any, source: Source) -> Scene | None:
    props = item.properties
    wanted = S2_STACK if source == "sentinel-2" else S1_STACK
    hrefs: dict[str, str] = {}
    for _, key in wanted:
        if key in item.assets:
            hrefs[key] = item.assets[key].href
    if len(hrefs) < len(wanted):
        return None  # incomplete item - skip rather than fail later
    if source == "sentinel-2" and "scl" in item.assets:
        hrefs["scl"] = item.assets["scl"].href
    thumb = None
    for k in ("thumbnail", "rendered_preview"):
        if k in item.assets:
            thumb = item.assets[k].href
            break
    when = item.datetime or datetime.fromisoformat(str(props["datetime"]).replace("Z", "+00:00"))
    cloud = props.get("eo:cloud_cover")
    return Scene(
        id=item.id, source=source, collection=item.collection_id or _catalogue(source)[1],
        datetime=when.isoformat(), date=when.date().isoformat(),
        cloud_cover=round(float(cloud), 1) if cloud is not None else None,
        thumbnail_url=thumb, footprint=list(item.bbox) if item.bbox else None,
        platform=props.get("platform"), orbit_state=props.get("sat:orbit_state"),
        hrefs=hrefs, boa_offset_applied=props.get("earthsearch:boa_offset_applied"),
        processing_baseline=props.get("s2:processing_baseline"),
    )  # fmt: skip


def search_scenes(
    source: Source, bbox: BBox, start: str, end: str, max_cloud: float = 100.0, limit: int = 20
) -> list[Scene]:
    """Scenes intersecting ``bbox`` in the date range, newest first. Raises ``OfflineError`` without internet."""
    url, collection = _catalogue(source)
    query: dict[str, Any] | None = {"eo:cloud_cover": {"lte": max_cloud}} if source == "sentinel-2" else None
    try:
        client = _open_client(url)
        search = client.search(
            collections=[collection], bbox=bbox.as_list(), datetime=date_range(start, end),
            query=query, max_items=limit * 3, sortby=[{"field": "properties.datetime", "direction": "desc"}],
        )  # fmt: skip
        items = list(search.items())
    except LiveError:
        raise
    except Exception as exc:
        if is_network_error(exc):
            raise OfflineError(type(exc).__name__) from exc
        log.warning("STAC search failed", extra={"source": source, "error": str(exc)})
        raise LiveError(502, "catalogue_error", f"The satellite catalogue returned an error: {exc}") from exc
    scenes: list[Scene] = []
    for it in items:
        sc = _item_to_scene(it, source)
        if sc is not None:
            _remember(sc)
            scenes.append(sc)
    scenes.sort(key=lambda s: s.datetime, reverse=True)
    return scenes[:limit]


def get_scene(source: Source, scene_id: str) -> Scene:
    """Resolve a scene id to hrefs on the server (clients never supply URLs)."""
    hit = _SCENE_CACHE.get((source, scene_id))
    if hit and time.time() - hit[0] < _SCENE_TTL_S:
        return hit[1]
    url, collection = _catalogue(source)
    try:
        items = list(_open_client(url).search(collections=[collection], ids=[scene_id]).items())
    except Exception as exc:
        if is_network_error(exc):
            raise OfflineError(type(exc).__name__) from exc
        raise LiveError(502, "catalogue_error", f"The satellite catalogue returned an error: {exc}") from exc
    scene = _item_to_scene(items[0], source) if items else None
    if scene is None:
        raise NoScenes(f"Scene '{scene_id}' was not found in the {source} catalogue.")
    _remember(scene)
    return scene


def nearest_scenes(
    source: Source, bbox: BBox, target: str, window_days: int, max_cloud: float
) -> list[Scene]:
    """Candidates within +-``window_days`` of ``target``, closest first."""
    t = parse_date(target, "date")
    scenes = search_scenes(
        source, bbox, (t - timedelta(days=window_days)).isoformat(), (t + timedelta(days=window_days)).isoformat(),
        max_cloud=max_cloud, limit=30,
    )  # fmt: skip
    scenes.sort(key=lambda s: abs((date.fromisoformat(s.date) - t).days))
    return scenes
