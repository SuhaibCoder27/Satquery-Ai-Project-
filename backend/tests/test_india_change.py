"""India change evaluation: dataset validation, leakage guards, pre-registered protocol and metric arithmetic.

The rasters here are SYNTHETIC test fixtures (their manifest records say ``synthetic: true`` and are only accepted
because the tests pass ``allow_synthetic=True``). They exercise the code; they are not Indian imagery and prove nothing
about accuracy.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evaluation" / "scripts"))

import india_change as ic  # noqa: E402

from .helpers import make_s2_tif, scene_layout  # noqa: E402

H, W = 60, 90
# NDBI on the noisy low-reflectance fixture produces false alarms at the tool's default threshold; 0.4 is exact.
EXACT = {
    **ic.DEFAULT_SETTINGS,
    "urban_expansion": {**ic.DEFAULT_SETTINGS["urban_expansion"], "threshold": 0.4},
}
KINDS = {
    "urban_expansion": (1, 2),
    "vegetation_change": (1, 2),
    "water_change": (0, 1),
}  # scene_layout class from -> to


def make_pair(
    root: Path, sid: str, category: str, split: str, origin: tuple[float, float], rows: int = 30, **kw
) -> dict:
    """A before/after pair with a known changed block, its exact reference mask and a complete manifest record."""
    from app.geo.loader import inspect_image

    pair = root / "pairs" / sid
    pair.mkdir(parents=True, exist_ok=True)
    k0, k1 = KINDS[category]
    lb = scene_layout(H, W)
    la = lb.copy()
    truth = (lb == k0) & (np.arange(H)[:, None] < rows)
    la[truth] = k1
    make_s2_tif(pair / "before.tif", H, W, origin=origin, seed=1, crs=kw.get("crs", "EPSG:32644"))
    make_s2_tif(pair / "after.tif", H, W, origin=origin, layout=la, seed=5, crs=kw.get("crs", "EPSG:32644"))
    with rasterio.open(pair / "after.tif") as src:
        prof = {
            "driver": "GTiff",
            "height": H,
            "width": W,
            "count": 1,
            "dtype": "uint8",
            "crs": src.crs,
            "transform": src.transform,
            "nodata": 255,
        }
    ref = truth.astype(np.uint8)
    if kw.get("unlabelled"):
        ref[kw["unlabelled"]] = 255
    with rasterio.open(pair / "reference.tif", "w", **prof) as dst:
        dst.write(ref, 1)
    info = inspect_image(pair / "after.tif")
    w, s, e, n = info.bounds_wgs84
    sha = ic.file_sha256
    return {
        "id": sid, "category": category, "split": split, "control": False, "synthetic": True,
        "region": {"state": "Test", "place": "Fixture", "bbox_wgs84": [w - 0.001, s - 0.001, e + 0.001, n + 0.001]},
        "sensor": "sentinel-2",
        "before": {"path": f"pairs/{sid}/before.tif", "date": "2023-02-01", "product_id": "TEST_B", "sha256": sha(pair / "before.tif")},
        "after": {"path": f"pairs/{sid}/after.tif", "date": "2024-02-01", "product_id": "TEST_A", "sha256": sha(pair / "after.tif")},
        "reference": {"path": f"pairs/{sid}/reference.tif", "sha256": sha(pair / "reference.tif"), "kind": "human_annotation",
                      "source": "unit-test fixture", "annotators": ["tester"], "protocol": "test", "labelled_on": "2024-01-01"},
        "imagery_licence": "test", "attribution": "test", "reference_licence": "test",
        "preprocessing": {"level": "L2A", "bands": ["B02"], "resampling": "none", "coregistration": "none"},
        "limitations": {"cloud_before_pct": 0, "cloud_after_pct": 0, "shadows": "none", "registration": "exact", "seasonal": "same season"},
    }  # fmt: skip


def rewrite_reference(root: Path, rec: dict, mutate) -> None:
    p = root / rec["reference"]["path"]
    with rasterio.open(p) as src:
        data, prof = src.read(1), src.profile
    data = mutate(data)
    with rasterio.open(p, "w", **prof) as dst:
        dst.write(data, 1)
    rec["reference"]["sha256"] = ic.file_sha256(p)


@pytest.fixture
def ds(tmp_path):
    """dev: one pair per category; heldout: one urban and one vegetation pair, all at disjoint footprints."""
    root = tmp_path / "india"
    recs = [
        make_pair(root, "IN-URB-001", "urban_expansion", "dev", (500000.0, 2500000.0)),
        make_pair(root, "IN-VEG-001", "vegetation_change", "dev", (520000.0, 2500000.0)),
        make_pair(root, "IN-WAT-001", "water_change", "dev", (540000.0, 2500000.0)),
        make_pair(root, "IN-URB-002", "urban_expansion", "heldout", (560000.0, 2500000.0)),
        make_pair(root, "IN-VEG-002", "vegetation_change", "heldout", (580000.0, 2500000.0), rows=20),
    ]
    return root, recs


def errors_of(rep, sid):
    return " | ".join(rep["errors"].get(sid, []))


# --- metric arithmetic ---------------------------------------------------------------------------------------
def row(i, tp, fp, fn, cat="urban_expansion", status="ok", f1=None, lat=100.0, cov=100.0):
    s = 2 * tp + fp + fn
    return {"id": i, "category": cat, "status": status, "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None,
            "f1": f1 if f1 is not None else (2 * tp / s if s else None), "iou": tp / (tp + fp + fn) if tp + fp + fn else None,
            "fp_hectares": fp * 0.01, "fn_hectares": fn * 0.01, "valid_coverage_percent": cov, "tool_latency_ms": lat}  # fmt: skip


def test_aggregate_pools_pixels_and_averages_samples_separately():
    rows = [row("a", 90, 10, 10, lat=100), row("b", 10, 0, 90, lat=300)]
    agg = ic.aggregate(rows)
    assert agg["pooled"] == {
        "tp": 100,
        "fp": 10,
        "fn": 100,
        "precision": 0.9091,
        "recall": 0.5,
        "f1": 0.6452,
        "iou": 0.4762,
    }
    assert agg["macro"]["f1"] == pytest.approx(
        (0.9 + 2 * 10 / (2 * 10 + 90)) / 2, abs=1e-3
    )  # mean of 0.9 and 0.1818
    assert agg["false_positive_hectares"] == 0.1 and agg["false_negative_hectares"] == 1.0
    assert agg["latency_ms"]["median"] == 200.0 and agg["mean_valid_coverage_percent"] == 100.0


def test_failed_samples_are_counted_and_listed_never_dropped():
    rows = [row("a", 5, 0, 0), {"id": "b", "category": "flood", "status": "tool_error: needs SWIR"}]
    agg = ic.aggregate(rows)
    assert (agg["n_samples"], agg["n_ok"], agg["n_failed"]) == (2, 1, 1)
    assert agg["failed"] == [{"id": "b", "status": "tool_error: needs SWIR"}]


def test_undefined_scores_are_none_not_zero_or_one():
    agg = ic.aggregate([row("a", 0, 0, 0)])
    assert agg["pooled"]["f1"] is None and agg["macro"]["n_undefined_f1"] == 1


def test_bootstrap_is_deterministic_and_needs_enough_samples():
    assert ic.bootstrap_macro_f1([0.5, 0.6, 0.7, 0.8]) is None
    f = [0.4, 0.5, 0.6, 0.7, 0.9]
    a, b = ic.bootstrap_macro_f1(f), ic.bootstrap_macro_f1(f)
    assert a == b and min(f) <= a["low"] <= a["high"] <= max(f)


def test_annotator_agreement_hand_checked():
    a = np.array([[1, 1, 0, 0], [0, 0, 0, 255]], dtype=np.uint8)
    b = np.array([[1, 0, 0, 0], [0, 0, 1, 1]], dtype=np.uint8)
    out = ic.annotator_agreement(a, b)  # 7 pixels both labelled: tp 1, fp 1, fn 1, tn 4
    assert (
        out["n_pixels"] == 7
        and out["iou"] == pytest.approx(1 / 3, abs=1e-3)
        and out["kappa"] == pytest.approx(0.3, abs=1e-3)
    )
    assert ic.annotator_agreement(a, a)["kappa"] == 1.0


def test_claims_need_enough_pairs_per_category_and_in_total():
    few = {"urban_expansion": {"n_ok": 2}}
    c = ic.claims_for(few, 2)
    assert (
        not c["overall_reportable"]
        and not c["category_reportable"]["urban_expansion"]
        and len(c["reasons"]) == 2
    )
    enough = {k: {"n_ok": 3} for k in ("urban_expansion", "vegetation_change", "water_change", "flood")}
    assert ic.claims_for(enough, 12)["overall_reportable"] is True
    assert ic.claims_for(enough, 9)["overall_reportable"] is False  # total below the minimum
    assert "not a general accuracy claim" in c["note"]


def test_status_reports_the_gap_to_the_minimum_design(ds):
    _, recs = ds
    st = ic.status(recs)
    assert st["counts"]["urban_expansion"] == {"dev": 1, "heldout": 1} and st["heldout_total"] == 2
    assert (
        not st["ready_to_report"]
        and any("flood" in g for g in st["gaps"])
        and any("total held-out" in g for g in st["gaps"])
    )
    empty = ic.status([])
    assert empty["records"] == 0 and not empty["ready_to_report"] and len(empty["gaps"]) == 5


# --- validation ------------------------------------------------------------------------------------------------
def test_a_complete_fixture_dataset_validates(ds):
    root, recs = ds
    rep = ic.validate_dataset(recs, root, allow_synthetic=True)
    assert rep["ok"], rep["errors"]


def test_synthetic_data_is_rejected_as_real_data(ds):
    root, recs = ds
    rep = ic.validate_dataset(recs, root)  # no allow_synthetic: the default, and what the command line uses
    assert not rep["ok"] and all("synthetic data is not accepted" in errors_of(rep, r["id"]) for r in recs)


@pytest.mark.parametrize(
    ("mutate", "expect"),
    [
        (lambda r: r.update(id="IN-URB-1"), "id must look like"),
        (lambda r: r.update(category="flood"), "does not match category"),
        (lambda r: r.update(split="train"), "split must be one of"),
        (lambda r: r["reference"].update(kind="model_output"), "reference.kind"),
        (lambda r: r["reference"].update(annotators=[]), "annotators"),
        (lambda r: r["reference"].update(protocol=None), "reference.protocol is required"),
        (lambda r: r["after"].update(date="2022-01-01"), "earlier than"),
        (lambda r: r["after"].update(date="01/02/2024"), "ISO"),
        (lambda r: r["region"].update(bbox_wgs84=[10.0, 50.0, 11.0, 51.0]), "India's bounding box"),
        (lambda r: r.update(imagery_licence=" "), "imagery_licence must not be empty"),
        (lambda r: r["limitations"].pop("cloud_before_pct"), "limitations.cloud_before_pct"),
        (lambda r: r["preprocessing"].update(coregistration=""), "preprocessing.coregistration"),
        (lambda r: r.update(attribution=None), "required fields missing"),
        (lambda r: r.update(sensor="landsat"), "sensor must be one of"),
    ],
)
def test_each_rule_names_the_problem(ds, mutate, expect):
    root, recs = ds
    rec = copy.deepcopy(recs[0])
    mutate(rec)
    errs, _ = ic.validate_sample(rec, root, allow_synthetic=True)
    assert any(expect in e for e in errs), errs


def test_missing_and_modified_files_are_caught(ds):
    root, recs = ds
    (root / recs[0]["after"]["path"]).write_bytes(b"x")  # tampered after the manifest was written
    (root / recs[1]["reference"]["path"]).unlink()
    rep = ic.validate_dataset(recs, root, allow_synthetic=True)
    assert "sha256" in errors_of(rep, recs[0]["id"]) and "not found" in errors_of(rep, recs[1]["id"])


def test_reference_must_match_the_grid_and_use_only_the_defined_values(ds):
    root, recs = ds
    a, b = copy.deepcopy(recs[0]), copy.deepcopy(recs[1])
    rewrite_reference(root, a, lambda d: np.where(d == 1, 2, d).astype(np.uint8))
    p = root / b["reference"]["path"]
    with rasterio.open(p) as src:
        prof = {**src.profile, "height": H - 10}
    with rasterio.open(p, "w", **prof) as dst:
        dst.write(np.zeros((H - 10, W), dtype=np.uint8), 1)
    b["reference"]["sha256"] = ic.file_sha256(p)
    assert any("values must be" in e for e in ic.validate_sample(a, root, True)[0])
    assert any("differs from the after image" in e for e in ic.validate_sample(b, root, True)[0])


def test_an_empty_reference_is_an_error_unless_it_is_a_declared_control(ds):
    root, recs = ds
    rec = copy.deepcopy(recs[0])
    rewrite_reference(root, rec, lambda d: np.zeros_like(d))
    assert any("no changed pixels" in e for e in ic.validate_sample(rec, root, True)[0])
    rec["control"] = True
    assert ic.validate_sample(rec, root, True)[0] == []


def test_sensor_and_location_are_cross_checked(ds):
    root, recs = ds
    rec = copy.deepcopy(recs[0])
    rec["sensor"] = "sentinel-1"
    assert any("not SAR" in e for e in ic.validate_sample(rec, root, True)[0])
    abroad = make_pair(
        root, "IN-URB-009", "urban_expansion", "dev", (500000.0, 5000000.0), crs="EPSG:32631"
    )  # about 3 deg E, 45 deg N
    assert any(
        "India's bounding box" in e for e in ic.validate_sample(abroad, root, True)[0]
    )  # honest bbox: caught
    abroad["region"]["bbox_wgs84"] = [
        80.0,
        20.0,
        81.0,
        21.0,
    ]  # an India bbox typed for an image that is not there
    errs = ic.validate_sample(abroad, root, True)[0]
    assert any("not located in India" in e for e in errs) and any("does not intersect" in e for e in errs)


def test_georeferencing_is_required(ds):
    root, recs = ds
    from PIL import Image

    rec = copy.deepcopy(recs[0])
    p = root / rec["after"]["path"]
    Image.new("RGB", (W, H)).save(p.with_suffix(".png"))
    p.with_suffix(".png").replace(p.with_name("after.png"))
    rec["after"]["path"] = f"pairs/{rec['id']}/after.png"
    rec["after"]["sha256"] = ic.file_sha256(root / rec["after"]["path"])
    assert any("not georeferenced" in e for e in ic.validate_sample(rec, root, True)[0])


# --- leakage -----------------------------------------------------------------------------------------------------
def test_a_file_shared_across_dev_and_heldout_is_leakage(ds):
    root, recs = ds
    recs = copy.deepcopy(recs)
    src, dst = (
        root / "pairs" / "IN-URB-001" / "reference.tif",
        root / "pairs" / "IN-URB-002" / "reference.tif",
    )
    dst.write_bytes(src.read_bytes())  # the held-out label is a copy of a dev label
    recs[3]["reference"]["sha256"] = recs[0]["reference"]["sha256"]
    rep = ic.validate_dataset(recs, root, allow_synthetic=True)
    assert "leakage" in errors_of(rep, "IN-URB-001") and "leakage" in errors_of(rep, "IN-URB-002")


def test_overlapping_footprints_across_splits_are_spatial_leakage_but_not_within_a_split(ds):
    root, recs = ds
    near = make_pair(
        root, "IN-URB-003", "urban_expansion", "heldout", (500000.0, 2500000.0)
    )  # same place as dev IN-URB-001
    rep = ic.validate_dataset([*recs, near], root, allow_synthetic=True)
    assert "spatial leakage" in errors_of(rep, "IN-URB-003") and "spatial leakage" in errors_of(
        rep, "IN-URB-001"
    )
    same_split = make_pair(root, "IN-URB-004", "urban_expansion", "dev", (500000.0, 2500000.0))
    assert ic.validate_dataset([recs[0], same_split], root, allow_synthetic=True)["ok"]


def test_duplicate_ids_are_rejected(ds):
    root, recs = ds
    rep = ic.validate_dataset([recs[0], copy.deepcopy(recs[0])], root, allow_synthetic=True)
    assert "duplicate sample id" in errors_of(rep, recs[0]["id"])


# --- running the tools and scoring ---------------------------------------------------------------------------------
def test_dev_evaluation_recovers_the_known_change_and_reports_areas(ds):
    root, recs = ds
    out = ic.evaluate(recs, root, "dev", EXACT)
    assert len(out["rows"]) == 3
    for r in out["rows"]:
        assert r["status"] == "ok", r
        assert (r["tp"], r["fp"], r["fn"]) == (900, 0, 0) and r["f1"] == 1.0 and r["iou"] == 1.0
        assert r["fp_hectares"] == 0 and r["fn_hectares"] == 0 and r["valid_coverage_percent"] == 100.0
        assert r["labelled_percent"] == 100.0 and r["tool_latency_ms"] > 0
    assert out["overall"]["pooled"]["f1"] == 1.0
    assert not out["claims"]["overall_reportable"]  # three pairs: far too few to report
    assert set(out["by_category"]) == {"urban_expansion", "vegetation_change", "water_change"}


def test_missed_changes_and_false_alarms_are_measured_in_hectares(ds):
    root, recs = ds
    rec = copy.deepcopy(recs[0])

    def mutate(d):  # the annotator also marks 50 pixels the tool cannot see (10 m pixels: 0.01 ha each)
        d = d.copy()
        d[40:45, 0:10] = 1
        return d

    rewrite_reference(root, rec, mutate)
    row_ = ic.run_sample(rec, root, EXACT["urban_expansion"])
    assert (row_["tp"], row_["fp"], row_["fn"]) == (900, 0, 50)
    assert row_["fn_hectares"] == pytest.approx(0.5) and row_["recall"] == pytest.approx(900 / 950, abs=1e-3)


def test_unlabelled_pixels_are_excluded_from_scoring(ds):
    root, recs = ds
    rec = copy.deepcopy(recs[0])
    rewrite_reference(
        root, rec, lambda d: np.where(np.arange(H)[:, None] < 10, 255, d).astype(np.uint8)
    )  # top 10 rows unlabelled
    r = ic.run_sample(rec, root, EXACT["urban_expansion"])
    assert (
        r["tp"] == 20 * 30 and r["fp"] == 0 and r["fn"] == 0
    )  # the 10 unlabelled rows of the 30-row change are not scored
    assert r["labelled_percent"] == pytest.approx(100 * 50 / 60, abs=0.01)


def test_a_tool_that_cannot_run_is_recorded_as_a_failure(ds):
    root, recs = ds
    r = ic.run_sample(
        recs[0], root, ic.DEFAULT_SETTINGS["flood"]
    )  # flood mapping needs SAR; this pair is optical
    assert r["status"].startswith("tool_error") and "SAR" in r["status"]
    agg = ic.aggregate([r])
    assert agg["n_failed"] == 1 and agg["failed"][0]["id"] == recs[0]["id"] and agg["pooled"]["f1"] is None


def test_default_threshold_false_alarms_are_visible_in_the_scores(ds):
    root, recs = ds
    r = ic.run_sample(recs[0], root, ic.DEFAULT_SETTINGS["urban_expansion"])
    assert r["tp"] == 900 and r["fn"] == 0 and r["fp"] > 100  # noise on the low-reflectance class
    assert r["precision"] < 0.9 and r["fp_hectares"] == pytest.approx(r["fp"] * 0.01)


# --- the pre-registered protocol -----------------------------------------------------------------------------------
def test_heldout_evaluation_needs_a_frozen_protocol(ds, tmp_path):
    _, recs = ds
    with pytest.raises(SystemExit, match="No frozen protocol"):
        ic.check_protocol(recs, tmp_path / "missing.json")


def test_frozen_protocol_binds_settings_samples_and_labels(ds, tmp_path):
    root, recs = ds
    path = tmp_path / "protocol.json"
    proto = ic.freeze_protocol(recs, ic.DEFAULT_SETTINGS, "fixed_defaults", path)
    assert ic.check_protocol(recs, path)["protocol_sha256"] == proto["protocol_sha256"]
    assert proto["heldout_ids"] == ["IN-URB-002", "IN-VEG-002"] and proto["dev_ids"] == [
        "IN-URB-001",
        "IN-VEG-001",
        "IN-WAT-001",
    ]

    changed = copy.deepcopy(recs)  # a held-out label edited AFTER freezing, e.g. after peeking at a score
    rewrite_reference(root, changed[3], lambda d: np.where(d == 1, 0, d).astype(np.uint8))
    with pytest.raises(SystemExit, match="Held-out samples or labels changed"):
        ic.check_protocol(changed, path)

    tampered = json.loads(path.read_text())
    tampered["settings"]["urban_expansion"]["threshold"] = 0.05  # settings edited after freezing
    path.write_text(json.dumps(tampered))
    with pytest.raises(SystemExit, match="edited after it was frozen"):
        ic.check_protocol(recs, path)


def test_adding_a_sample_after_freezing_invalidates_the_protocol(ds, tmp_path):
    root, recs = ds
    path = tmp_path / "p.json"
    ic.freeze_protocol(recs, ic.DEFAULT_SETTINGS, "fixed_defaults", path)
    extra = make_pair(root, "IN-WAT-002", "water_change", "dev", (600000.0, 2500000.0))
    with pytest.raises(SystemExit, match="dev set changed"):
        ic.check_protocol([*recs, extra], path)


def test_freeze_rejects_unknown_selection_and_incomplete_settings(ds, tmp_path):
    _, recs = ds
    with pytest.raises(ValueError, match="selection"):
        ic.freeze_protocol(recs, ic.DEFAULT_SETTINGS, "peeked", tmp_path / "x.json")
    with pytest.raises(ValueError, match="missing category"):
        ic.freeze_protocol(
            recs, {"flood": ic.DEFAULT_SETTINGS["flood"]}, "fixed_defaults", tmp_path / "x.json"
        )


def test_tuning_never_opens_a_heldout_file(ds):
    root, recs = ds
    for r in recs:  # destroy every held-out file: tuning must not notice
        if r["split"] == "heldout":
            for k in ("before", "after", "reference"):
                (root / r[k]["path"]).unlink()
    out = ic.tune(recs, root)
    assert out["uses"] == "dev samples only" and out["dev_ids"] == ["IN-URB-001", "IN-VEG-001", "IN-WAT-001"]
    assert set(out["proposed_settings"]) == set(ic.CATEGORIES)
    assert out["proposed_settings"]["flood"] == ic.DEFAULT_SETTINGS["flood"]  # no dev flood sample: unchanged
    assert all(t["pooled_f1"] is not None for t in out["trials"]["urban_expansion"])
    assert (
        out["proposed_settings"]["urban_expansion"]["threshold"] == 0.4
    )  # the first grid value that removes the noise
    assert (
        out["proposed_settings"]["vegetation_change"]["threshold"] is None
    )  # the default is already perfect: kept


# --- preparation helpers -------------------------------------------------------------------------------------------
def test_rasterize_burns_polygons_onto_the_after_grid(tmp_path):
    from rasterio.warp import transform as wx

    after = make_s2_tif(tmp_path / "a.tif", H, W)  # 10 m pixels, origin (500000, 2500000)
    xs, ys = (
        [500100.0, 500300.0, 500300.0, 500100.0, 500100.0],
        [2499900.0, 2499900.0, 2499700.0, 2499700.0, 2499900.0],
    )
    lon, lat = wx(
        "EPSG:32644", "EPSG:4326", xs, ys
    )  # a 20 x 20 pixel block, drawn in lon/lat as an annotator would
    gj = tmp_path / "c.geojson"
    gj.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {},
                        "geometry": {"type": "Polygon", "coordinates": [list(zip(lon, lat, strict=True))]},
                    }
                ],
            }
        )
    )
    out = tmp_path / "ref.tif"
    counts = ic.rasterize_reference(gj, after, out)
    assert (
        abs(counts["changed"] - 400) <= 40
        and counts["unlabelled"] == 0
        and counts["changed"] + counts["unchanged"] == H * W
    )

    half = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        list(
                            zip(
                                *wx(
                                    "EPSG:32644",
                                    "EPSG:4326",
                                    [500000.0, 500450.0, 500450.0, 500000.0, 500000.0],
                                    [2500000.0, 2500000.0, 2499400.0, 2499400.0, 2500000.0],
                                ),
                                strict=True,
                            )
                        )
                    ],
                },
            }
        ],
    }
    va = tmp_path / "valid.geojson"
    va.write_text(json.dumps(half))
    c2 = ic.rasterize_reference(gj, after, out, va)
    assert abs(c2["unlabelled"] - H * W // 2) <= 100 and c2["changed"] > 0
    with rasterio.open(out) as src:
        assert set(np.unique(src.read(1)).tolist()) <= {0, 1, 255}


def test_scaffold_prepares_a_pair_but_leaves_every_human_field_empty(tmp_path):
    root = tmp_path / "india"
    b, a = make_s2_tif(tmp_path / "b.tif", H, W, seed=1), make_s2_tif(tmp_path / "a.tif", H, W, seed=2)
    draft = ic.scaffold(
        root,
        "IN-URB-001",
        "urban_expansion",
        "dev",
        b,
        a,
        "2023-02-01",
        "2024-02-01",
        "sentinel-2",
        "Test",
        "Fixture",
    )
    pair = root / "pairs" / "IN-URB-001"
    assert (pair / "before.tif").exists() and (pair / "reference_template.tif").exists()
    with rasterio.open(pair / "reference_template.tif") as src:
        assert (src.read(1) == 255).all()  # nothing is labelled until a person labels it
    assert (
        draft["reference"]["kind"] is None
        and draft["before"]["product_id"] is None
        and draft["limitations"]["shadows"] is None
    )
    assert (
        draft["before"]["sha256"] == ic.file_sha256(pair / "before.tif")
        and draft["attribution"] == "Copernicus Sentinel data 2024"
    )
    errs, _ = ic.validate_sample(draft, root)
    assert errs, "a draft must not pass validation"
    with pytest.raises(FileExistsError):
        ic.scaffold(
            root,
            "IN-URB-001",
            "urban_expansion",
            "dev",
            b,
            a,
            "2023-02-01",
            "2024-02-01",
            "sentinel-2",
            "Test",
            "Fixture",
        )
    with pytest.raises(ValueError, match="match the category"):
        ic.scaffold(
            root,
            "IN-VEG-001",
            "urban_expansion",
            "dev",
            b,
            a,
            "2023-02-01",
            "2024-02-01",
            "sentinel-2",
            "Test",
            "Fixture",
        )


def test_with_no_manifest_the_dataset_is_simply_empty(tmp_path):
    assert ic.load_manifest(tmp_path) == []
    assert ic.main(["--root", str(tmp_path), "evaluate", "--split", "dev"]) == 2  # says so, writes no results
