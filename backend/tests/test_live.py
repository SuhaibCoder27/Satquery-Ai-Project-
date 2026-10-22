"""Live satellite data: STAC search, window fetch, cloud check, caching, compare, watch areas.

No network: the STAC client is replaced by a fake that serves items whose asset hrefs are tiny local
GeoTIFFs, so the real windowing / warping / cloud / caching code runs end to end.
"""

from __future__ import annotations

import shutil
import uuid
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import rasterio
import requests
from fastapi.testclient import TestClient
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds

from app.config import get_settings
from app.live import fetch as live_fetch
from app.live import stac, watch, windows

BBOX = {"west": 77.500, "south": 13.000, "east": 77.520, "north": 13.020}  # ~2.2 x 2.2 km, UTM 43N
CRS = "EPSG:32643"
_REFL = {
    "water": {"B02": 600, "B03": 800, "B04": 500, "B08": 200, "B11": 100},
    "veg": {"B02": 400, "B03": 700, "B04": 400, "B08": 4000, "B11": 1800},
}


# --------------------------------------------------------------------------- fake catalogue
class FakeCatalogue:
    """Stands in for pystac_client.Client: serves registered items, filtered like a real search."""

    def __init__(self) -> None:
        self.items: list[Any] = []
        self.offline = False
        self.searches = 0

    def add(self, item: Any) -> None:
        self.items.append(item)

    def open(self, url: str) -> FakeCatalogue:
        if self.offline:
            raise requests.exceptions.ConnectionError("Name or service not known")
        return self

    def search(self, collections: list[str], bbox: Any = None, datetime: str | None = None,
               query: dict | None = None, ids: list[str] | None = None, **_: Any) -> Any:  # fmt: skip
        self.searches += 1
        out = [i for i in self.items if i.collection_id in collections]
        if ids:
            out = [i for i in out if i.id in ids]
        if datetime:
            a, b = datetime.split("/")
            lo = date.fromisoformat(a[:10])
            hi = date.fromisoformat(b[:10])
            out = [i for i in out if lo <= i.datetime.date() <= hi]
        if query and "eo:cloud_cover" in query:
            lim = query["eo:cloud_cover"]["lte"]
            out = [i for i in out if i.properties.get("eo:cloud_cover", 0) <= lim]
        return SimpleNamespace(items=lambda: iter(out))


@pytest.fixture
def cat(monkeypatch: pytest.MonkeyPatch) -> FakeCatalogue:
    c = FakeCatalogue()
    monkeypatch.setattr(stac, "_open_client", c.open)
    stac._SCENE_CACHE.clear()
    shutil.rmtree(get_settings().live_cache_dir, ignore_errors=True)
    return c


# --------------------------------------------------------------------------- synthetic scenes
def _raster(
    path: Path, data: np.ndarray, px: float, bounds: tuple[float, float, float, float], nodata: Any
) -> str:
    h, w = data.shape
    with rasterio.open(
        path, "w", driver="GTiff", height=h, width=w, count=1, dtype=str(data.dtype), crs=CRS,
        transform=from_origin(bounds[0], bounds[3], px, px), nodata=nodata,
    ) as dst:  # fmt: skip
        dst.write(data, 1)
    return str(path)


def _utm_bounds() -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = transform_bounds("EPSG:4326", CRS, *BBOX.values())
    pad = 1000.0
    return (np.floor(x0 / 20) * 20 - pad, np.floor(y0 / 20) * 20 - pad, x1 + pad, y1 + pad)


def make_s2_item(
    tmp: Path, days_ago: int, cloud_pct: float = 0.0, water_frac: float = 0.33, sid: str | None = None
) -> Any:
    sid = sid or f"S2X_{uuid.uuid4().hex[:8]}"
    d = tmp / sid
    d.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = _utm_bounds()
    w10, h10 = int((x1 - x0) / 10), int((y1 - y0) / 10)
    hrefs: dict[str, str] = {}
    water = np.zeros((h10, w10), bool)
    water[:, : int(w10 * water_frac)] = True
    for band, key, px in [
        ("B02", "blue", 10),
        ("B03", "green", 10),
        ("B04", "red", 10),
        ("B08", "nir", 10),
        ("B11", "swir16", 20),
    ]:
        step = px // 10
        wm = water[::step, ::step]
        arr = np.where(wm, _REFL["water"][band], _REFL["veg"][band]).astype(np.uint16)
        hrefs[key] = _raster(d / f"{key}.tif", arr, px, (x0, y0, x1, y1), 0)
    scl = np.full((h10 // 2, w10 // 2), 4, np.uint8)  # 4 = vegetation
    scl[: int(scl.shape[0] * cloud_pct / 100.0), :] = 9  # top rows cloudy
    hrefs["scl"] = _raster(d / "scl.tif", scl, 20, (x0, y0, x1, y1), 0)
    when = datetime.now(UTC).replace(hour=5, minute=25, microsecond=0) - timedelta(days=days_ago)
    assets = {k: SimpleNamespace(href=v) for k, v in hrefs.items()}
    assets["thumbnail"] = SimpleNamespace(href=f"https://example.invalid/{sid}.jpg")
    return SimpleNamespace(
        id=sid, collection_id="sentinel-2-l2a", datetime=when, bbox=[77.0, 12.5, 78.0, 13.5],
        properties={"eo:cloud_cover": cloud_pct, "platform": "sentinel-2c", "s2:processing_baseline": "05.11",
                    "earthsearch:boa_offset_applied": True, "datetime": when.isoformat()},
        assets=assets,
    )  # fmt: skip


def make_s1_item(tmp: Path, days_ago: int, flooded: bool = False) -> Any:
    sid = f"S1X_{uuid.uuid4().hex[:8]}"
    d = tmp / sid
    d.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = _utm_bounds()
    w10, h10 = int((x1 - x0) / 10), int((y1 - y0) / 10)
    rng = np.random.default_rng(3)
    vv = rng.normal(0.12, 0.01, (h10, w10)).astype(np.float32)  # land, linear power
    if flooded:
        vv[:, : w10 // 2] = rng.normal(0.004, 0.0005, (h10, w10 // 2))  # water: dark
    vh = (vv * 0.3).astype(np.float32)
    assets = {
        "vv": SimpleNamespace(href=_raster(d / "vv.tif", vv, 10, (x0, y0, x1, y1), -32768.0)),
        "vh": SimpleNamespace(href=_raster(d / "vh.tif", vh, 10, (x0, y0, x1, y1), -32768.0)),
        "rendered_preview": SimpleNamespace(href=f"https://example.invalid/{sid}.png"),
    }
    when = datetime.now(UTC).replace(hour=0, minute=39, microsecond=0) - timedelta(days=days_ago)
    return SimpleNamespace(
        id=sid, collection_id="sentinel-1-rtc", datetime=when, bbox=[77.0, 12.5, 78.0, 13.5],
        properties={"platform": "sentinel-1c", "sat:orbit_state": "descending", "datetime": when.isoformat()},
        assets=assets,
    )  # fmt: skip


@pytest.fixture
def tmp_scenes(tmp_root: Path) -> Path:
    d = tmp_root / "live_scenes"
    d.mkdir(exist_ok=True)
    return d


def post(client: TestClient, path: str, **body: Any) -> Any:
    return client.post(f"/api/live{path}", json=body)


# --------------------------------------------------------------------------- tests
def test_status_needs_no_network(client: TestClient) -> None:
    r = client.get("/api/live/status").json()
    assert r["enabled"] and r["max_area_km2"] > 0 and "sentinel-2" in r["catalogues"]


def test_search_lists_newest_first_and_hides_hrefs(
    client: TestClient, cat: FakeCatalogue, tmp_scenes: Path
) -> None:
    old, new = make_s2_item(tmp_scenes, 20, 5), make_s2_item(tmp_scenes, 3, 10)
    cat.add(old)
    cat.add(new)
    r = post(client, "/search", source="sentinel-2", bbox=BBOX, max_cloud=30)
    assert r.status_code == 200, r.text
    body = r.json()
    assert [s["id"] for s in body["scenes"]] == [new.id, old.id]
    s0 = body["scenes"][0]
    assert s0["cloud_cover"] == 10 and s0["thumbnail_url"].endswith(".jpg") and s0["source"] == "sentinel-2"
    assert "hrefs" not in s0 and "tif" not in r.text  # server-side asset URLs are never exposed


def test_search_cloud_filter_and_empty_message(
    client: TestClient, cat: FakeCatalogue, tmp_scenes: Path
) -> None:
    cat.add(make_s2_item(tmp_scenes, 3, 80))
    r = post(client, "/search", source="sentinel-2", bbox=BBOX, max_cloud=20)
    assert r.status_code == 404 and r.json()["error"]["code"] == "no_scenes"
    assert "cloud" in r.json()["error"]["message"]


def test_fetch_latest_skips_cloudy_scene_inside_box(
    client: TestClient, cat: FakeCatalogue, tmp_scenes: Path
) -> None:
    # Whole-scene cloud says 5% for both, but the newest one is cloudy over our box (SCL tells the truth).
    cloudy = make_s2_item(tmp_scenes, 2, cloud_pct=60)
    cloudy.properties["eo:cloud_cover"] = 5
    clear = make_s2_item(tmp_scenes, 9, cloud_pct=0)
    cat.add(cloudy)
    cat.add(clear)
    r = post(client, "/fetch", source="sentinel-2", bbox=BBOX, max_cloud=20)
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["scene"]["id"] == clear.id
    assert [s["scene_id"] for s in b["skipped"]] == [cloudy.id] and "cloud" in b["skipped"][0]["reason"]
    assert b["cloud_pct_bbox"] == 0 and b["valid_pct_bbox"] > 95
    img = b["image"]
    assert (
        img["sensor"] == "sentinel-2"
        and img["georeferenced"]
        and img["band_names"] == ["B02", "B03", "B04", "B08", "B11"]
    )
    live = img["live"]
    assert live["scene_id"] == clear.id and live["date"] == clear.datetime.date().isoformat()
    assert live["catalogue"].startswith("Element84") and live["bbox"] == list(BBOX.values())
    # the window, not the 4x4 km source tile, was saved at 10 m
    assert abs(img["pixel_size_m"] - 10) < 0.5 and 200 <= img["width"] <= 240
    assert client.get(img["preview_url"]).status_code == 200


def test_cloud_pct_is_measured_inside_the_box(
    client: TestClient, cat: FakeCatalogue, tmp_scenes: Path
) -> None:
    sc = make_s2_item(tmp_scenes, 4, cloud_pct=30)
    cat.add(sc)
    r = post(client, "/fetch", source="sentinel-2", bbox=BBOX, scene_id=sc.id, max_cloud=100)
    assert r.status_code == 200, r.text
    assert (
        10 < r.json()["cloud_pct_bbox"] < 30
    )  # padding around the box is clear, so less than the tile's 30%


def test_no_cloud_free_scene_message(client: TestClient, cat: FakeCatalogue, tmp_scenes: Path) -> None:
    for d in (2, 6):
        s = make_s2_item(tmp_scenes, d, cloud_pct=90)
        s.properties["eo:cloud_cover"] = 10
        cat.add(s)
    r = post(client, "/fetch", source="sentinel-2", bbox=BBOX, max_cloud=20)
    assert r.status_code == 404
    e = r.json()["error"]
    assert e["code"] == "no_cloud_free_scene" and "cloud" in e["message"] and "Sentinel-1" in e["message"]


def test_repeat_request_is_served_from_cache(
    client: TestClient, cat: FakeCatalogue, tmp_scenes: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sc = make_s2_item(tmp_scenes, 5)
    cat.add(sc)
    calls: list[str] = []
    real = live_fetch.read_window

    def counting(*a: Any, **k: Any) -> Any:
        calls.append(a[0])
        return real(*a, **k)

    monkeypatch.setattr(live_fetch, "read_window", counting)
    a = post(client, "/fetch", source="sentinel-2", bbox=BBOX, scene_id=sc.id, max_cloud=100).json()
    n_first = len(calls)
    assert n_first >= 6 and not a["from_cache"]  # SCL + 5 bands
    b = post(client, "/fetch", source="sentinel-2", bbox=BBOX, scene_id=sc.id, max_cloud=100).json()
    assert b["from_cache"] and b["image"]["id"] == a["image"]["id"] and len(calls) == n_first
    # after the image record is deleted the cached GeoTIFF is re-registered without downloading again
    assert client.delete(f"/api/images/{a['image']['id']}").status_code == 204
    c = post(client, "/fetch", source="sentinel-2", bbox=BBOX, scene_id=sc.id, max_cloud=100).json()
    assert c["from_cache"] and c["image"]["id"] != a["image"]["id"] and len(calls) == n_first


def test_area_too_large_is_rejected_before_any_network_call(client: TestClient, cat: FakeCatalogue) -> None:
    big = {"west": 77.0, "south": 12.5, "east": 77.6, "north": 13.1}
    for path in ("/search", "/fetch"):
        r = post(client, path, source="sentinel-2", bbox=big)
        assert r.status_code == 422 and r.json()["error"]["code"] == "area_too_large", path
        assert "Draw a smaller box" in r.json()["error"]["message"]
    assert cat.searches == 0


def test_tiny_and_inverted_boxes_rejected(client: TestClient, cat: FakeCatalogue) -> None:
    tiny = {"west": 77.5, "south": 13.0, "east": 77.5005, "north": 13.0005}
    assert (
        post(client, "/fetch", source="sentinel-2", bbox=tiny).json()["error"]["code"]
        == "invalid_live_request"
    )
    inv = {"west": 77.6, "south": 13.0, "east": 77.5, "north": 13.1}
    assert (
        post(client, "/search", source="sentinel-2", bbox=inv).json()["error"]["code"]
        == "invalid_live_request"
    )


def test_offline_gives_clear_message_and_503(client: TestClient, cat: FakeCatalogue) -> None:
    cat.offline = True
    r = post(client, "/search", source="sentinel-2", bbox=BBOX)
    assert r.status_code == 503
    e = r.json()["error"]
    assert e["code"] == "offline" and "internet" in e["message"] and "without internet" in e["message"]
    assert post(client, "/fetch", source="sentinel-2", bbox=BBOX).status_code == 503


def test_offline_does_not_affect_the_rest_of_the_app(client: TestClient, cat: FakeCatalogue) -> None:
    cat.offline = True
    assert client.get("/health").status_code == 200
    assert client.get("/api/images").status_code == 200
    assert client.get("/api/live/watch").status_code == 200


def test_sentinel1_fetch_keeps_linear_power_and_marks_sar(
    client: TestClient, cat: FakeCatalogue, tmp_scenes: Path
) -> None:
    sc = make_s1_item(tmp_scenes, 3)
    cat.add(sc)
    r = post(client, "/fetch", source="sentinel-1", bbox=BBOX)
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["cloud_pct_bbox"] is None  # radar has no clouds
    assert b["image"]["kind"] == "sar" and b["image"]["band_names"] == ["VV", "VH"]
    assert b["image"]["live"]["orbit_state"] == "descending"


def test_compare_runs_change_detection_on_two_dates(
    client: TestClient, cat: FakeCatalogue, tmp_scenes: Path
) -> None:
    now = make_s2_item(tmp_scenes, 2, water_frac=0.55)
    then = make_s2_item(tmp_scenes, 62, water_frac=0.25)
    cat.add(now)
    cat.add(then)
    before_date = then.datetime.date().isoformat()
    r = post(
        client,
        "/compare",
        source="sentinel-2",
        bbox=BBOX,
        before_date=before_date,
        index="ndwi",
        max_cloud=30,
    )
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["tool"] == "detect_change"
    assert b["before_scene"]["id"] == then.id and b["after_scene"]["id"] == now.id
    assert b["before"]["id"] != b["after"]["id"] and b["session_id"]
    assert b["metrics"] and b["overlays"] and b["overlays"][0]["url"].startswith("/api/overlays/")
    assert "ha" in b["summary"] or "hectare" in b["summary"].lower()
    # the tool's numbers are what is reported
    sess = client.get(f"/api/sessions/{b['session_id']}").json()
    assert sess["image"]["id"] == b["after"]["id"] and sess["before_image"]["id"] == b["before"]["id"]


def test_compare_needs_a_second_date_and_a_different_scene(
    client: TestClient, cat: FakeCatalogue, tmp_scenes: Path
) -> None:
    only = make_s2_item(tmp_scenes, 2)
    cat.add(only)
    assert (
        post(client, "/compare", source="sentinel-2", bbox=BBOX).json()["error"]["code"]
        == "invalid_live_request"
    )
    r = post(client, "/compare", source="sentinel-2", bbox=BBOX, before_date=only.datetime.date().isoformat())
    assert r.status_code == 404 and r.json()["error"]["code"] == "no_scenes"


def test_compare_sentinel1_uses_flood_mapping_with_before_image(
    client: TestClient, cat: FakeCatalogue, tmp_scenes: Path
) -> None:
    after = make_s1_item(tmp_scenes, 2, flooded=True)
    before = make_s1_item(tmp_scenes, 14, flooded=False)
    cat.add(after)
    cat.add(before)
    r = post(
        client, "/compare", source="sentinel-1", bbox=BBOX, before_date=before.datetime.date().isoformat()
    )
    assert r.status_code == 200, r.text
    assert r.json()["tool"] == "map_flood_sar" and r.json()["metrics"]


def test_live_can_be_switched_off(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(get_settings(), "live_enabled", False)
    r = post(client, "/search", source="sentinel-2", bbox=BBOX)
    assert r.status_code == 403 and r.json()["error"]["code"] == "live_disabled"


def test_windows_grid_is_snapped_and_sized() -> None:
    from app.live.models import BBox

    g = windows.grid_for_bbox(BBox(**BBOX), 400)
    assert g.crs == "EPSG:32643" and g.west % 10 == 0 and g.north % 10 == 0
    assert 200 <= g.width <= 230 and 200 <= g.height <= 230
    south = windows.grid_for_bbox(BBox(west=-60.0, south=-30.02, east=-59.98, north=-30.0), 400)
    assert south.crs == "EPSG:32721"  # southern hemisphere zone


# --------------------------------------------------------------------------- watch areas
def test_rule_evaluation_is_pure_arithmetic() -> None:
    assert watch.evaluate("ndwi", "increase", 20, 130.0, 100.0)[:2] == (True, 30.0)
    assert watch.evaluate("ndwi", "increase", 20, 110.0, 100.0)[0] is False
    assert watch.evaluate("ndwi", "increase", 20, 60.0, 100.0)[0] is False  # shrinkage ignored
    assert watch.evaluate("ndvi", "decrease", 20, 60.0, 100.0)[:2] == (True, -40.0)
    assert watch.evaluate("ndbi", "either", 20, 60.0, 100.0)[0] is True
    assert watch.evaluate("ndwi", "increase", 20, 5.0, 0.0)[0] is True  # baseline had no water at all


def test_watch_validation(client: TestClient) -> None:
    r = client.post("/api/live/watch", json={"name": "x", "bbox": BBOX, "index": "ndwi", "threshold_pct": -5})
    assert r.status_code == 422
    big = {"west": 77.0, "south": 12.5, "east": 77.6, "north": 13.1}
    r = client.post("/api/live/watch", json={"name": "x", "bbox": big})
    assert r.status_code == 422 and r.json()["error"]["code"] == "area_too_large"


def test_watch_baseline_then_alert_then_ack(client: TestClient, cat: FakeCatalogue, tmp_scenes: Path) -> None:
    first = make_s2_item(tmp_scenes, 20, water_frac=0.25)
    cat.add(first)
    w = client.post(
        "/api/live/watch",
        json={
            "name": "Reservoir",
            "bbox": BBOX,
            "index": "ndwi",
            "direction": "increase",
            "threshold_pct": 30,
            "max_cloud": 20,
        },
    )
    assert w.status_code == 201, w.text
    wid = w.json()["id"]
    assert "NDWI" in w.json()["rule"] and "30%" in w.json()["rule"]

    c1 = client.post(f"/api/live/watch/{wid}/check")
    assert c1.status_code == 200, c1.text
    chk = c1.json()["check"]
    assert chk["triggered"] is False and "Baseline set" in chk["message"] and chk["value_ha"] > 0
    baseline_ha = chk["value_ha"]
    assert c1.json()["watch"]["baseline"]["scene_id"] == first.id

    # nothing newer yet -> no new check row, clear status
    c2 = client.post(f"/api/live/watch/{wid}/check").json()
    assert c2["check"] is None and "no new scene" in c2["watch"]["last_status"]

    # a new scene with much more water arrives
    second = make_s2_item(tmp_scenes, 2, water_frac=0.60)
    cat.add(second)
    c3 = client.post(f"/api/live/watch/{wid}/check").json()["check"]
    assert c3["triggered"] is True and c3["scene_id"] == second.id
    assert c3["baseline_ha"] == baseline_ha and c3["change_pct"] > 30 and "ALERT" in c3["message"]
    assert c3["overlays"] and c3["overlays"][0]["url"].startswith("/api/overlays/")

    alerts = client.get("/api/live/alerts").json()
    assert [a["id"] for a in alerts] == [c3["id"]] and alerts[0]["watch_name"] == "Reservoir"
    assert client.post(f"/api/live/alerts/{c3['id']}/ack").status_code == 204
    assert client.get("/api/live/alerts").json() == []
    history = client.get(f"/api/live/watch/{wid}/checks").json()
    assert len(history) == 2

    assert client.post(f"/api/live/watch/{wid}/reset-baseline").json()["baseline"] is None
    assert client.delete(f"/api/live/watch/{wid}").status_code == 204
    assert client.get(f"/api/live/watch/{wid}/checks").status_code == 404


def test_watch_waits_for_a_clear_scene(client: TestClient, cat: FakeCatalogue, tmp_scenes: Path) -> None:
    cloudy = make_s2_item(tmp_scenes, 3, cloud_pct=90)
    cloudy.properties["eo:cloud_cover"] = 10
    cat.add(cloudy)
    wid = client.post("/api/live/watch", json={"name": "A", "bbox": BBOX, "max_cloud": 20}).json()["id"]
    r = client.post(f"/api/live/watch/{wid}/check").json()
    assert r["check"] is None and "too cloudy" in r["watch"]["last_status"]
    assert r["watch"]["baseline"] is None  # retried on the next run, not consumed


def test_watch_offline_records_error_and_scheduler_never_raises(
    client: TestClient, cat: FakeCatalogue
) -> None:
    wid = client.post("/api/live/watch", json={"name": "Off", "bbox": BBOX}).json()["id"]
    cat.offline = True
    assert client.post(f"/api/live/watch/{wid}/check").status_code == 503
    w = watch.get_watch(wid)
    assert w is not None and w.last_error and "internet" in w.last_error
    assert watch.run_due_checks() >= 0  # logs and carries on
    client.delete(f"/api/live/watch/{wid}")


def test_due_watches_respect_the_daily_interval(client: TestClient) -> None:
    wid = client.post("/api/live/watch", json={"name": "Due", "bbox": BBOX}).json()["id"]
    assert wid in [w.id for w in watch.due_watches()]  # never checked
    watch.update_watch(wid)
    from app.db.models import WatchArea
    from app.db.session import session_scope

    with session_scope() as s:
        w = s.get(WatchArea, wid)
        assert w is not None
        w.last_checked_at = datetime.now(UTC) - timedelta(hours=2)
        s.add(w)
        s.commit()
    assert wid not in [w.id for w in watch.due_watches()]
    assert wid in [w.id for w in watch.due_watches(datetime.now(UTC) + timedelta(hours=23))]
    client.delete(f"/api/live/watch/{wid}")


def test_openapi_documents_live_routes(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    for p in (
        "/api/live/search",
        "/api/live/fetch",
        "/api/live/compare",
        "/api/live/watch",
        "/api/live/alerts",
    ):
        assert p in paths
