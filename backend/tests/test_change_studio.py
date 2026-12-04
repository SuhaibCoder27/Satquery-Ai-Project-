"""Change Intelligence Studio: compatibility pre-flight, provenance/quality fields, area basis and the compare API.

All rasters are synthetic with known ground truth. These tests show the code measures what it should on constructed
inputs; they say nothing about accuracy on real imagery.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import rasterio
from rasterio.warp import transform as warp_xy

from app.geo.compat import check_compatibility
from app.geo.store import get_image_store
from app.tools.base import ToolError
from app.tools.change import ChangeTool

from .helpers import make_png, make_rgb_tif, make_s2_tif, make_sar_tif, scene_layout
from .test_api import parse_sse, upload

H, W = 60, 90


def add(path) -> str:
    return get_image_store().add_file(path).id


def info(path):
    return get_image_store().require(add(path))


def with_block(rows: int, kind_from: int = 1, kind_to: int = 2) -> np.ndarray:
    cm = scene_layout(H, W)
    cm[(cm == kind_from) & (np.arange(H)[:, None] < rows)] = kind_to
    return cm


def levels(report) -> dict[str, str]:
    return {c.id: c.level for c in report.checks}


# --- compatibility ----------------------------------------------------------------------------------------
def test_compatible_pair_reports_indices_and_the_cloud_mask_caveat(tmp_path):
    r = check_compatibility(
        info(make_s2_tif(tmp_path / "a.tif", H, W)), info(make_s2_tif(tmp_path / "b.tif", H, W, seed=3))
    )
    assert r.can_run and r.status == "compatible_with_warnings"
    assert r.available_indices == ["ndvi", "ndwi", "ndbi"] and r.recommended_index == "ndvi"
    assert levels(r)["cloud_mask"] == "warn"  # clouds are never silently ignored
    assert r.before.crs == "EPSG:32644" and r.after.georeferenced


def test_same_image_is_blocked(tmp_path):
    a = info(make_s2_tif(tmp_path / "a.tif", H, W))
    r = check_compatibility(a, a)
    assert not r.can_run and r.status == "incompatible" and levels(r)["same_image"] == "error"


def test_non_overlapping_footprints_are_blocked(tmp_path):
    a = info(make_s2_tif(tmp_path / "a.tif", H, W))
    far = info(make_s2_tif(tmp_path / "far.tif", H, W, origin=(900000.0, 2900000.0)))
    r = check_compatibility(far, a)
    assert not r.can_run and "do not overlap" in next(c.message for c in r.checks if c.id == "coregistration")


def test_same_dimensions_do_not_imply_alignment(tmp_path):
    """Identical pixel size and shape but a footprint shifted by 90% of the width: must not be accepted as aligned."""
    a = info(make_s2_tif(tmp_path / "a.tif", H, W))
    shifted = info(make_s2_tif(tmp_path / "s.tif", H, W, origin=(500000.0 + 0.9 * W * 10, 2500000.0)))
    r = check_compatibility(shifted, a)
    assert not r.can_run and levels(r)["coregistration"] == "error"
    near = info(make_s2_tif(tmp_path / "n.tif", H, W, origin=(500000.0 + 0.3 * W * 10, 2500000.0)))
    r2 = check_compatibility(near, a)
    assert r2.can_run and levels(r2)["coregistration"] == "warn"  # partial overlap is disclosed


def test_different_pixel_size_and_size_are_warned_not_hidden(tmp_path):
    a = info(make_s2_tif(tmp_path / "a.tif", H, W))
    coarse = info(make_s2_tif(tmp_path / "c.tif", H // 2, W // 2, pixel=20.0))
    r = check_compatibility(coarse, a)
    assert r.can_run and levels(r)["size"] == "warn" and levels(r)["coregistration"] == "warn"


def test_different_crs_is_reprojected_and_disclosed(tmp_path):
    a = info(make_s2_tif(tmp_path / "a.tif", H, W))
    x, y = warp_xy("EPSG:32644", "EPSG:32643", [500000.0], [2500000.0])
    other_zone = info(make_s2_tif(tmp_path / "z.tif", H, W, crs="EPSG:32643", origin=(x[0], y[0])))
    r = check_compatibility(other_zone, a)
    assert r.can_run and levels(r)["crs"] == "warn"
    assert "reprojected" in next(c.message for c in r.checks if c.id == "crs")


def test_georeferenced_and_plain_images_cannot_be_aligned(tmp_path):
    a = info(make_s2_tif(tmp_path / "a.tif", H, W))
    plain = info(make_png(tmp_path / "p.png", H, W))
    r = check_compatibility(plain, a)
    assert not r.can_run and levels(r)["georef_mix"] == "error"


def test_plain_images_need_matching_aspect_ratio(tmp_path):
    p1, p2 = info(make_png(tmp_path / "1.png", 80, 120)), info(make_png(tmp_path / "2.png", 120, 80))
    assert not check_compatibility(p1, p2).can_run
    ok = check_compatibility(p1, info(make_png(tmp_path / "3.png", 160, 240)))
    assert ok.can_run and ok.available_indices == [] and ok.recommended_index == "rgb"
    assert any("not georeferenced" in c.message for c in ok.checks)


def test_sar_is_routed_to_flood_mapping_not_spectral_change(tmp_path):
    s1, s2 = info(make_sar_tif(tmp_path / "s1.tif")), info(make_s2_tif(tmp_path / "a.tif", H, W))
    assert levels(check_compatibility(s1, s2))["sensor_mix"] == "error"
    pair = check_compatibility(s1, info(make_sar_tif(tmp_path / "s1b.tif")))
    assert not pair.can_run and "flood" in next(c.message for c in pair.checks if c.id == "sar_pair")


def test_requested_index_without_bands_is_an_actionable_error(tmp_path):
    rgbn_a = info(make_s2_tif(tmp_path / "a.tif", H, W, names=["B02", "B03", "B04", "B08"]))
    rgbn_b = info(make_s2_tif(tmp_path / "b.tif", H, W, names=["B02", "B03", "B04", "B08"], seed=2))
    assert check_compatibility(rgbn_a, rgbn_b, "ndvi").can_run
    bad = check_compatibility(rgbn_a, rgbn_b, "ndbi")
    assert not bad.can_run
    msg = next(c.message for c in bad.checks if c.id == "index")
    assert "SWIR" in msg or "shortwave" in msg
    assert (
        check_compatibility(rgbn_a, info(make_rgb_tif(tmp_path / "rgb.tif", H, W)), "ndvi").can_run is False
    )


# --- provenance, coverage, area ---------------------------------------------------------------------------
def test_change_result_carries_inputs_coverage_and_area_basis(tmp_path):
    before = add(make_s2_tif(tmp_path / "b.tif", H, W))
    after = add(make_s2_tif(tmp_path / "a.tif", H, W, layout=with_block(30), seed=5))
    r = ChangeTool().run(after, before_image_id=before, index="ndvi")
    m = r.metrics
    assert (m["total_pixels"], m["valid_pixels"], m["excluded_pixels"]) == (H * W, H * W, 0)
    assert m["valid_coverage_percent"] == 100.0
    assert m["crs"] == "EPSG:32644" and m["pixel_size_m"] == 10.0
    assert m["before_image"] == "b.tif" and m["after_image"] == "a.tif"
    assert m["before_date"] is None and m["after_date"] is None  # unknown dates are None, never invented
    assert len(m["bounds_wgs84"]) == 4 and "projected" in m["area_basis"]
    assert any("not a confirmed real-world event" in s for s in r.limitations)
    assert m["changed_hectares"] == pytest.approx(9.0)  # 900 px x 100 m2


def test_live_scene_dates_are_copied_from_provenance_only(tmp_path):
    before = add(make_s2_tif(tmp_path / "b.tif", H, W))
    after = add(make_s2_tif(tmp_path / "a.tif", H, W, seed=2))
    get_image_store().update_meta(before, live={"date": "2024-03-01"})
    get_image_store().update_meta(after, live={"date": "2025-03-05"})
    m = ChangeTool().run(after, before_image_id=before, index="ndvi").metrics
    assert (m["before_date"], m["after_date"]) == ("2024-03-01", "2025-03-05")


def _s2_with_nodata(path, nodata_block: tuple[int, int], layout=None):
    """4-band uint16 GeoTIFF where the top-left ``nodata_block`` (rows, cols) is nodata (0) in every band."""
    src = make_s2_tif(path, H, W, names=["B02", "B03", "B04", "B08"], layout=layout)
    with rasterio.open(src) as s:
        data, prof, names = s.read(), s.profile, [s.descriptions[i] for i in range(s.count)]
    data[:, : nodata_block[0], : nodata_block[1]] = 0
    prof.update(nodata=0)
    with rasterio.open(src, "w", **prof) as dst:
        dst.write(data)
        for i, n in enumerate(names, 1):
            dst.set_band_description(i, n)
    return src


def test_nodata_pixels_are_excluded_from_the_denominator_and_never_counted_as_change(tmp_path):
    before = add(_s2_with_nodata(tmp_path / "b.tif", (0, 0)))
    after = add(
        _s2_with_nodata(tmp_path / "a.tif", (10, 20), layout=with_block(60))
    )  # whole middle strip now built-up
    m = ChangeTool().run(after, before_image_id=before, index="ndvi").metrics
    assert m["excluded_pixels"] == 200 and m["valid_pixels"] == H * W - 200
    assert m["valid_coverage_percent"] == pytest.approx(100 * (H * W - 200) / (H * W), abs=0.01)
    # the nodata block lies in the water third, which does not change; every changed pixel is a valid one
    assert m["changed_pixels"] == 30 * 60 and m["percent_changed"] == pytest.approx(
        100 * 1800 / (H * W - 200), abs=0.01
    )


def test_identical_content_gives_an_empty_mask_without_errors(tmp_path):
    a = add(make_s2_tif(tmp_path / "a.tif", H, W, seed=11))
    b = add(make_s2_tif(tmp_path / "b.tif", H, W, seed=11))
    if a == b:  # content-addressed store: identical files are one image
        with pytest.raises(ToolError, match="same file"):
            ChangeTool().run(a, before_image_id=b)
        return
    r = ChangeTool().run(a, before_image_id=b, index="ndvi")
    assert r.metrics["changed_pixels"] == 0 and r.metrics["percent_changed"] == 0
    assert r.metrics["changed_hectares"] == 0 and r.overlays  # an empty mask is still a (blank) overlay


def test_geographic_crs_area_is_converted_to_metres_and_labelled_approximate(tmp_path):
    """EPSG:4326 pixels of 0.0001 degrees near 13 N: compared with an independent spherical-earth calculation."""
    deg, lat0, lon0 = 0.0001, 13.0, 77.5
    kw = {"crs": "EPSG:4326", "pixel": deg, "origin": (lon0, lat0)}
    before = add(make_s2_tif(tmp_path / "b.tif", H, W, **kw))
    after = add(make_s2_tif(tmp_path / "a.tif", H, W, layout=with_block(30), seed=5, **kw))
    r = ChangeTool().run(after, before_image_id=before, index="ndvi")
    px = r.metrics["changed_pixels"]
    assert px == 900
    lat_mid = lat0 - H * deg / 2
    R = 6_371_008.8
    ref_px_area = (
        R**2
        * math.radians(deg)
        * (math.sin(math.radians(lat_mid + deg / 2)) - math.sin(math.radians(lat_mid - deg / 2)))
    )
    assert r.metrics["changed_hectares"] == pytest.approx(px * ref_px_area / 10_000, rel=0.01)
    assert 10.0 < r.metrics["changed_hectares"] < 11.5  # ~10.8 m pixels, not "degrees as metres"
    assert r.metrics["area_basis"].startswith("approximate")
    assert any("approximate" in s for s in r.limitations)


def test_pair_in_different_utm_zones_is_reprojected_and_matches(tmp_path):
    x, y = warp_xy("EPSG:32644", "EPSG:32643", [500000.0], [2500000.0])
    after = add(make_s2_tif(tmp_path / "a.tif", H, W))
    before = add(make_s2_tif(tmp_path / "b.tif", H, W, crs="EPSG:32643", origin=(x[0], y[0])))
    r = ChangeTool().run(after, before_image_id=before, index="ndvi")
    assert r.metrics["crs"] == "EPSG:32644"  # results are on the after image's grid
    # the same scene in another projection: only a thin band along class borders may differ after resampling
    assert r.metrics["percent_changed"] < 15.0


def test_missing_model_weights_degrade_to_the_baseline(tmp_path):
    before = add(make_s2_tif(tmp_path / "b.tif", H, W))
    after = add(make_s2_tif(tmp_path / "a.tif", H, W, layout=with_block(30), seed=5))
    auto = ChangeTool().run(after, before_image_id=before, method="auto", index="ndvi")
    assert not auto.used_finetuned and auto.model_name == "Index differencing baseline"
    with pytest.raises(ToolError, match="No fine-tuned change model"):
        ChangeTool().run(after, before_image_id=before, method="model")


# --- API --------------------------------------------------------------------------------------------------
def test_compatibility_endpoint(client, tmp_path):
    a, b = (
        upload(client, make_s2_tif(tmp_path / "a.tif", H, W)),
        upload(client, make_s2_tif(tmp_path / "b.tif", H, W, seed=2)),
    )
    r = client.get(
        "/api/change/compatibility", params={"before_image_id": b["id"], "after_image_id": a["id"]}
    )
    assert r.status_code == 200
    body = r.json()
    assert body["can_run"] and body["recommended_index"] == "ndvi" and body["after"]["id"] == a["id"]
    missing = client.get(
        "/api/change/compatibility", params={"before_image_id": "nope", "after_image_id": a["id"]}
    )
    assert missing.status_code == 404
    assert (
        missing.json()["error"]["message"].count("was not found") == 1
    )  # no doubled "Image 'Image ...'" text
    assert client.get(
        "/api/change/compatibility", params={"before_image_id": b["id"], "after_image_id": a["id"], "index": "bogus"}
    ).status_code == 422  # fmt: skip


def test_compare_refuses_incompatible_images_before_streaming(client, tmp_path):
    a = upload(client, make_s2_tif(tmp_path / "a.tif", H, W))
    far = upload(client, make_s2_tif(tmp_path / "far.tif", H, W, origin=(900000.0, 2900000.0)))
    r = client.post("/api/change/compare", json={"before_image_id": far["id"], "after_image_id": a["id"]})
    assert r.status_code == 422 and r.json()["error"]["code"] == "incompatible_images"
    assert r.json()["error"]["details"]["can_run"] is False
    r2 = client.post("/api/change/compare", json={"before_image_id": a["id"], "after_image_id": a["id"]})
    assert r2.status_code == 422


def test_compare_streams_a_grounded_answer_and_supports_a_report(client, tmp_path):
    before = upload(client, make_s2_tif(tmp_path / "b.tif", H, W))
    after = upload(client, make_s2_tif(tmp_path / "a.tif", H, W, layout=with_block(30), seed=5))
    r = client.post(
        "/api/change/compare",
        json={"before_image_id": before["id"], "after_image_id": after["id"], "index": "ndvi"},
    )
    assert r.status_code == 200
    events = parse_sse(r.text)
    names = [n for n, _ in events]
    assert names[0] == "turn_started" and names[-1] == "answer_done" and "answer_replace" not in names
    ev = dict(events)
    assert ev["plan_created"]["router"] == "fallback"
    assert [st["tool"] for st in ev["plan_created"]["steps"]] == ["detect_change", "spectral_index"]
    assert ev["plan_created"]["steps"][0]["args"]["index"] == "ndvi"
    finished = [d for n, d in events if n == "tool_finished"]
    assert [f["status"] for f in finished] == ["ok", "ok"]
    tf = finished[0]
    assert tf["metrics"]["valid_coverage_percent"] == 100.0 and tf["overlays"][0]["layer_type"] == "change"
    assert {o["layer_type"] for o in finished[1]["overlays"]} == {
        "heatmap",
        "mask",
    }  # NDVI of the after image
    assert ev["answer_done"]["numbers_grounded"] is True
    assert client.get(tf["overlays"][0]["url"]).status_code == 200
    sid = ev["turn_started"]["session_id"]
    detail = client.get(f"/api/sessions/{sid}").json()
    assert detail["image"]["id"] == after["id"] and detail["before_image"]["id"] == before["id"]
    assert detail["title"].startswith("Change:") and detail["turns"][0]["status"] == "done"
    pdf = client.post(f"/api/reports/{sid}")
    assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"


def test_compare_threshold_is_passed_through_and_validated(client, tmp_path):
    before = upload(client, make_s2_tif(tmp_path / "b.tif", H, W))
    after = upload(client, make_s2_tif(tmp_path / "a.tif", H, W, layout=with_block(30), seed=5))
    body = {"before_image_id": before["id"], "after_image_id": after["id"], "index": "ndvi"}
    events = parse_sse(client.post("/api/change/compare", json={**body, "threshold": 0.95}).text)
    first = next(d for n, d in events if n == "tool_finished")
    assert first["metrics"]["changed_pixels"] == 0 and first["metrics"]["threshold"] == 0.95
    only = parse_sse(client.post("/api/change/compare", json={**body, "include_index_overlay": False}).text)
    assert [d["tool"] for n, d in only if n == "tool_finished"] == ["detect_change"]
    rgb = parse_sse(client.post("/api/change/compare", json={**body, "index": "rgb"}).text)
    assert [d["tool"] for n, d in rgb if n == "tool_finished"] == ["detect_change"]  # no index to map for RGB
    assert client.post("/api/change/compare", json={**body, "threshold": -1}).status_code == 422


def test_change_routes_are_documented(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert "/api/change/compatibility" in paths and "/api/change/compare" in paths
