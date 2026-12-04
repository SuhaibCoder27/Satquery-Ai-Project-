"""India change-detection evaluation: dataset validation, pre-registered protocol and scoring on REAL labelled pairs.

Usage (details in docs/INDIA_DATASET.md):
  python evaluation/scripts/india_change.py status                     # counts and the gap to the minimum design
  python evaluation/scripts/india_change.py validate                   # every rule below, nothing is run
  python evaluation/scripts/india_change.py scaffold --id IN-URB-001 ...   # prepare a pair folder (human fills the rest)
  python evaluation/scripts/india_change.py rasterize --geojson c.geojson --like after.tif --out reference.tif
  python evaluation/scripts/india_change.py tune                       # DEV samples only: proposes settings
  python evaluation/scripts/india_change.py freeze --settings s.json   # writes the protocol BEFORE held-out is scored
  python evaluation/scripts/india_change.py evaluate --split dev|heldout

Rules this script enforces (so they do not depend on discipline):
  * No synthetic sample is accepted as real data (``synthetic: true`` is an error; only the tests may allow it).
  * A reference mask must be a human annotation or a published dataset, never an output of this project's tools.
  * Reference labels, model outputs and evaluation code stay separate: tuning never opens a held-out file, and a
    held-out evaluation needs a frozen protocol whose hashes still match the samples and labels on disk.
  * Dev and held-out samples may not share a file or a footprint (spatial leakage).
  * With too few samples the report says so and marks the numbers as not reportable.

Results are written to evaluation/results/india_change_*.json and are kept apart from the synthetic results in
evaluation/results/change_synthetic.json (see eval_change.py), which say nothing about real imagery.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import sys
import tempfile
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from common import REPO, RESULTS, now_iso, write_result
from eval_change import mask_scores, predicted_mask

DATA_ROOT = REPO / "data" / "india_change"
MANIFEST = "manifest.jsonl"
PROTOCOL_PATH = REPO / "evaluation" / "results" / "india_change_protocol.json"

INDIA_BBOX = (
    68.0,
    6.5,
    97.5,
    37.5,
)  # west, south, east, north: generous bounding box of India (a sanity check, not a border)
CATEGORIES = {"urban_expansion": "URB", "vegetation_change": "VEG", "water_change": "WAT", "flood": "FLD"}
SPLITS = ("dev", "heldout")
SENSORS = ("sentinel-2", "sentinel-1")
REFERENCE_KINDS = ("human_annotation", "published_dataset")  # a model output is never a reference
UNLABELLED = 255
ID_RE = re.compile(r"^IN-(URB|VEG|WAT|FLD)-\d{3}$")
MIN_PER_CATEGORY = 3  # a design choice for "enough to say anything per category", not a statistical guarantee
MIN_TOTAL = 10
BOOTSTRAP_MIN_N = 5
DEFAULT_SETTINGS: dict[str, dict[str, Any]] = {
    "urban_expansion": {"tool": "detect_change", "index": "ndbi", "threshold": None},
    "vegetation_change": {"tool": "detect_change", "index": "ndvi", "threshold": None},
    "water_change": {"tool": "detect_change", "index": "ndwi", "threshold": None},
    "flood": {"tool": "map_flood_sar", "index": None, "threshold": None},
}
TUNE_GRID = (None, 0.1, 0.15, 0.2, 0.3, 0.4)
REQUIRED_TOP = ("id", "category", "split", "region", "sensor", "before", "after", "reference", "imagery_licence",
                "attribution", "reference_licence", "preprocessing", "limitations", "synthetic")  # fmt: skip


# ------------------------------------------------------------------------------------------------ small helpers
def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_manifest(root: Path = DATA_ROOT) -> list[dict[str, Any]]:
    p = root / MANIFEST
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _get(rec: dict[str, Any], dotted: str) -> Any:
    cur: Any = rec
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _bbox_intersects(a: list[float], b: list[float]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _day_gap(a: str, b: str) -> int:
    return (date.fromisoformat(b) - date.fromisoformat(a)).days


def _season_gap_days(a: str, b: str) -> int:
    d = abs(date.fromisoformat(a).timetuple().tm_yday - date.fromisoformat(b).timetuple().tm_yday)
    return min(d, 365 - d)


# ------------------------------------------------------------------------------------------------ validation
def validate_sample(
    rec: dict[str, Any], root: Path, allow_synthetic: bool = False
) -> tuple[list[str], list[str]]:
    """Errors (the sample cannot be used) and warnings (usable, but state them) for one manifest record."""
    from app.geo.compat import check_compatibility
    from app.geo.loader import ImageError, inspect_image

    errors: list[str] = []
    warns: list[str] = []
    missing = [k for k in REQUIRED_TOP if rec.get(k) is None]
    if missing:
        return [f"required fields missing or null: {', '.join(missing)}"], warns

    m = ID_RE.match(str(rec["id"]))
    if not m:
        errors.append("id must look like IN-URB-001 (IN-URB|VEG|WAT|FLD-nnn)")
    elif CATEGORIES.get(rec["category"]) != m.group(1):
        errors.append(f"id prefix {m.group(1)} does not match category {rec['category']}")
    if rec["category"] not in CATEGORIES:
        errors.append(f"category must be one of {sorted(CATEGORIES)}")
    if rec["split"] not in SPLITS:
        errors.append(f"split must be one of {SPLITS}")
    if rec["sensor"] not in SENSORS:
        errors.append(f"sensor must be one of {SENSORS}")
    if rec["synthetic"] is not False and not allow_synthetic:
        errors.append("synthetic data is not accepted as real data (synthetic must be false)")
    for k in ("imagery_licence", "attribution", "reference_licence"):
        if not str(rec[k]).strip():
            errors.append(f"{k} must not be empty")
    ref = rec["reference"]
    if ref.get("kind") not in REFERENCE_KINDS:
        errors.append(
            f"reference.kind must be one of {REFERENCE_KINDS} (labels made by this project's tools are not a reference)"
        )
    for k in ("source", "protocol", "labelled_on", "path", "sha256"):
        if not ref.get(k):
            errors.append(f"reference.{k} is required")
    if ref.get("kind") == "human_annotation" and not ref.get("annotators"):
        errors.append("reference.annotators is required for a human annotation")
    region = rec["region"]
    if not region.get("state") or not region.get("place") or not region.get("bbox_wgs84"):
        errors.append("region needs state, place (city or district level) and bbox_wgs84")
    for side in ("before", "after"):
        for k in ("path", "date", "sha256", "product_id"):
            if not rec[side].get(k):
                errors.append(f"{side}.{k} is required")
    for k in ("level", "bands", "resampling", "coregistration"):
        if rec["preprocessing"].get(k) in (None, "", []):
            errors.append(f"preprocessing.{k} is required")
    for k in ("cloud_before_pct", "cloud_after_pct", "shadows", "registration", "seasonal"):
        if k not in rec["limitations"] or rec["limitations"][k] is None:
            errors.append(f"limitations.{k} is required (write 'unknown' if it is not known)")
    if errors:
        return errors, warns

    try:
        gap = _day_gap(rec["before"]["date"], rec["after"]["date"])
        if gap <= 0:
            errors.append("before.date must be earlier than after.date")
        elif (
            _season_gap_days(rec["before"]["date"], rec["after"]["date"]) > 45 and rec["category"] != "flood"
        ):
            warns.append(
                "the two dates are in different seasons: vegetation and water differences can be seasonal, not change"
            )
    except ValueError:
        errors.append("dates must be ISO yyyy-mm-dd")
    bb = region["bbox_wgs84"]
    if len(bb) != 4 or not (
        INDIA_BBOX[0] <= bb[0] < bb[2] <= INDIA_BBOX[2] and INDIA_BBOX[1] <= bb[1] < bb[3] <= INDIA_BBOX[3]
    ):
        errors.append("region.bbox_wgs84 must be [west, south, east, north] inside India's bounding box")

    paths = {k: root / rec[k]["path"] for k in ("before", "after", "reference")}
    for k, p in paths.items():
        if not p.exists():
            errors.append(f"{k} file not found: {rec[k]['path']}")
        elif file_sha256(p) != rec[k]["sha256"]:
            errors.append(
                f"{k} file does not match its recorded sha256 (it changed after the manifest was written)"
            )
    if errors:
        return errors, warns

    try:
        before, after = inspect_image(paths["before"]), inspect_image(paths["after"])
    except ImageError as exc:
        return [f"image unreadable: {exc}"], warns
    for label, im in (("before", before), ("after", after)):
        if not im.georeferenced:
            errors.append(f"{label} image is not georeferenced")
        elif im.pixel_size_m and im.pixel_size_m > 20:
            warns.append(f"{label} pixel size is {im.pixel_size_m:.1f} m: coarse for small changes")
    if rec["sensor"] == "sentinel-1" and after.kind != "sar":
        errors.append("sensor is sentinel-1 but the after image is not SAR")
    if rec["sensor"] == "sentinel-2" and after.kind == "sar":
        errors.append("sensor is sentinel-2 but the after image is SAR")
    if after.georeferenced and after.bounds_wgs84:
        w, s, e, n = after.bounds_wgs84
        if not (
            INDIA_BBOX[0] <= (w + e) / 2 <= INDIA_BBOX[2] and INDIA_BBOX[1] <= (s + n) / 2 <= INDIA_BBOX[3]
        ):
            errors.append("the after image is not located in India")
        if not _bbox_intersects(after.bounds_wgs84, bb):
            errors.append("region.bbox_wgs84 does not intersect the after image footprint")
    if rec["category"] != "flood":
        report = check_compatibility(before, after, "auto")
        errors += [c.message for c in report.checks if c.level == "error"]
        warns += [
            c.message
            for c in report.checks
            if c.level == "warn" and c.id in ("crs", "size", "coregistration")
        ]

    try:
        import rasterio

        with rasterio.open(paths["reference"]) as src:
            ref_shape, ref_count = (src.height, src.width), src.count
            arr = src.read(1)
    except Exception as exc:  # unreadable raster
        return [*errors, f"reference unreadable: {type(exc).__name__}"], warns
    if ref_count != 1:
        errors.append("reference must have exactly one band")
    if ref_shape != (after.height, after.width):
        errors.append(
            f"reference grid {ref_shape[1]}x{ref_shape[0]} differs from the after image {after.width}x{after.height}"
        )
    bad = set(np.unique(arr).tolist()) - {0, 1, UNLABELLED}
    if bad:
        errors.append(
            f"reference values must be 0 (no change), 1 (change) or {UNLABELLED} (unlabelled); found {sorted(bad)[:5]}"
        )
    elif ref_shape == (after.height, after.width):
        labelled = float((arr != UNLABELLED).mean())
        changed = int((arr == 1).sum())
        if labelled < 0.9:
            warns.append(f"only {labelled:.0%} of the reference is labelled")
        if changed == 0 and not rec.get("control"):
            errors.append(
                "the reference has no changed pixels (set control: true only for a deliberate no-change control)"
            )
    return errors, warns


def validate_dataset(
    records: list[dict[str, Any]], root: Path = DATA_ROOT, allow_synthetic: bool = False
) -> dict[str, Any]:
    errors: dict[str, list[str]] = {}
    warns: dict[str, list[str]] = {}
    seen: set[str] = set()
    for i, rec in enumerate(records):
        sid = str(rec.get("id") or f"record#{i + 1}")
        e, w = validate_sample(rec, root, allow_synthetic)
        if sid in seen:
            e.append("duplicate sample id")
        seen.add(sid)
        if e:
            errors[sid] = e
        if w:
            warns[sid] = w
    usable = [r for r in records if str(r.get("id")) not in errors]
    # leakage: no shared file and no overlapping footprint across the dev / held-out boundary
    by_hash: dict[str, list[dict[str, Any]]] = {}
    for r in usable:
        for k in ("before", "after", "reference"):
            by_hash.setdefault(r[k]["sha256"], []).append(r)
    for h, rs in by_hash.items():
        if len({x["split"] for x in rs}) > 1:
            for x in rs:
                errors.setdefault(x["id"], []).append(
                    f"file {h[:12]} is shared between dev and heldout samples (leakage)"
                )
    for a in usable:
        for b in usable:
            if (
                a["id"] < b["id"]
                and a["split"] != b["split"]
                and _bbox_intersects(a["region"]["bbox_wgs84"], b["region"]["bbox_wgs84"])
            ):
                for x, y in ((a, b), (b, a)):
                    errors.setdefault(x["id"], []).append(
                        f"footprint overlaps {y['id']} in the other split (spatial leakage)"
                    )
    return {"ok": not errors, "n_records": len(records), "errors": errors, "warnings": warns}


# ------------------------------------------------------------------------------------------------ status
def status(records: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {c: {s: 0 for s in SPLITS} for c in CATEGORIES}
    for r in records:
        if r.get("category") in counts and r.get("split") in SPLITS:
            counts[r["category"]][r["split"]] += 1
    held = {c: v["heldout"] for c, v in counts.items()}
    gaps = [
        f"{c}: {n} held-out pair(s), at least {MIN_PER_CATEGORY} needed to report it"
        for c, n in held.items()
        if n < MIN_PER_CATEGORY
    ]
    total_held = sum(held.values())
    if total_held < MIN_TOTAL:
        gaps.append(f"total held-out pairs: {total_held}, at least {MIN_TOTAL} needed")
    return {
        "generated_at": now_iso(), "records": len(records), "counts": counts, "heldout_total": total_held,
        "minimum_per_category": MIN_PER_CATEGORY, "minimum_total": MIN_TOTAL, "gaps": gaps,
        "ready_to_report": not gaps,
    }  # fmt: skip


# ------------------------------------------------------------------------------------------------ metrics
def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Pooled (micro) and per-sample (macro) scores over the samples that ran; failures are counted, never dropped."""
    ok = [r for r in rows if r["status"] == "ok"]
    tp, fp, fn = (sum(r[k] for r in ok) for k in ("tp", "fp", "fn"))

    def ratio(a: int, b: int) -> float | None:
        return round(a / b, 4) if b else None

    def mean(key: str) -> float | None:
        vals = [r[key] for r in ok if r.get(key) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    lat = [r["tool_latency_ms"] for r in ok if r.get("tool_latency_ms") is not None]
    return {
        "n_samples": len(rows), "n_ok": len(ok), "n_failed": len(rows) - len(ok),
        "failed": [{"id": r["id"], "status": r["status"]} for r in rows if r["status"] != "ok"],
        "pooled": {"tp": tp, "fp": fp, "fn": fn, "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
                   "f1": ratio(2 * tp, 2 * tp + fp + fn), "iou": ratio(tp, tp + fp + fn)},
        "macro": {"precision": mean("precision"), "recall": mean("recall"), "f1": mean("f1"), "iou": mean("iou"),
                  "n_undefined_f1": sum(1 for r in ok if r["f1"] is None)},
        "false_positive_hectares": round(sum(r["fp_hectares"] or 0 for r in ok), 2),
        "false_negative_hectares": round(sum(r["fn_hectares"] or 0 for r in ok), 2),
        "mean_valid_coverage_percent": mean("valid_coverage_percent"),
        "latency_ms": {"median": round(float(np.median(lat)), 1), "p95": round(float(np.percentile(lat, 95)), 1)} if lat else None,
    }  # fmt: skip


def bootstrap_macro_f1(f1s: list[float], draws: int = 2000, seed: int = 0) -> dict[str, Any] | None:
    """95% percentile interval of the mean per-sample F1, resampling samples. None when there are too few samples."""
    if len(f1s) < BOOTSTRAP_MIN_N:
        return None
    rng = np.random.default_rng(seed)
    arr = np.asarray(f1s, dtype=float)
    means = rng.choice(arr, size=(draws, len(arr)), replace=True).mean(axis=1)
    return {"low": round(float(np.percentile(means, 2.5)), 4), "high": round(float(np.percentile(means, 97.5)), 4),
            "draws": draws, "seed": seed, "unit": "samples"}  # fmt: skip


def annotator_agreement(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """IoU and Cohen's kappa between two annotators' masks over the pixels both labelled (an upper bound on any model)."""
    valid = (a != UNLABELLED) & (b != UNLABELLED)
    ta, tb = (a == 1) & valid, (b == 1) & valid
    s = mask_scores(ta, tb, valid)
    n = int(valid.sum())
    if n == 0:
        return {"iou": None, "kappa": None, "n_pixels": 0}
    po = (s["tp"] + s["tn"]) / n
    pa, pb = float(ta[valid].mean()), float(tb[valid].mean())
    pe = pa * pb + (1 - pa) * (1 - pb)
    kappa = None if math.isclose(pe, 1.0) else round((po - pe) / (1 - pe), 4)
    return {"iou": s["iou"], "kappa": kappa, "n_pixels": n}


def claims_for(by_category: dict[str, dict[str, Any]], total_ok: int) -> dict[str, Any]:
    reasons: list[str] = []
    per_cat = {}
    for c, agg in by_category.items():
        n = agg["n_ok"]
        per_cat[c] = n >= MIN_PER_CATEGORY
        if n < MIN_PER_CATEGORY:
            reasons.append(f"{c}: {n} scored pair(s) (< {MIN_PER_CATEGORY}), not reportable")
    if total_ok < MIN_TOTAL:
        reasons.append(
            f"{total_ok} scored held-out pair(s) in total (< {MIN_TOTAL}), overall figures are not reportable"
        )
    return {"overall_reportable": total_ok >= MIN_TOTAL and all(per_cat.values()) and bool(per_cat), "category_reportable": per_cat,
            "reasons": reasons, "note": "Descriptive results on a small, hand-selected sample of Indian pairs; not a general accuracy claim."}  # fmt: skip


# ------------------------------------------------------------------------------------------------ protocol
def heldout_digest(records: list[dict[str, Any]]) -> str:
    rows = sorted(
        (r["id"], r["before"]["sha256"], r["after"]["sha256"], r["reference"]["sha256"])
        for r in records
        if r["split"] == "heldout"
    )
    return canonical_sha256(rows)


def code_digest() -> str:
    files = [REPO / "backend" / "app" / "tools" / "change.py", REPO / "backend" / "app" / "tools" / "flood.py",
             REPO / "backend" / "app" / "geo" / "analysis.py", REPO / "evaluation" / "scripts" / "eval_change.py",
             Path(__file__)]  # fmt: skip
    return canonical_sha256([file_sha256(f) for f in files if f.exists()])


def freeze_protocol(
    records: list[dict[str, Any]], settings: dict[str, Any], selection: str, out: Path = PROTOCOL_PATH
) -> dict[str, Any]:
    if selection not in ("fixed_defaults", "tuned_on_dev"):
        raise ValueError("selection must be 'fixed_defaults' or 'tuned_on_dev'")
    for c in CATEGORIES:
        if c not in settings:
            raise ValueError(f"settings are missing category {c}")
    body = {"settings": settings, "selection": selection, "dev_ids": sorted(r["id"] for r in records if r["split"] == "dev"),
            "heldout_ids": sorted(r["id"] for r in records if r["split"] == "heldout"), "heldout_digest": heldout_digest(records),
            "code_digest": code_digest()}  # fmt: skip
    proto = {"frozen_at": now_iso(), **body, "protocol_sha256": canonical_sha256(body)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(proto, indent=2), encoding="utf-8")
    return proto


def check_protocol(records: list[dict[str, Any]], path: Path = PROTOCOL_PATH) -> dict[str, Any]:
    """The frozen protocol, or an error explaining why a held-out evaluation may not run."""
    if not path.exists():
        raise SystemExit(
            "No frozen protocol. Tune on dev samples if you wish, then run `freeze` BEFORE the held-out evaluation."
        )
    proto = json.loads(path.read_text(encoding="utf-8"))
    body = {
        k: proto[k]
        for k in ("settings", "selection", "dev_ids", "heldout_ids", "heldout_digest", "code_digest")
    }
    if canonical_sha256(body) != proto["protocol_sha256"]:
        raise SystemExit(
            "The protocol file was edited after it was frozen. Freeze again (this is recorded as a new protocol)."
        )
    if (
        sorted(r["id"] for r in records if r["split"] == "heldout") != proto["heldout_ids"]
        or heldout_digest(records) != proto["heldout_digest"]
    ):
        raise SystemExit(
            "Held-out samples or labels changed after the protocol was frozen. Freeze again; earlier numbers are void."
        )
    if sorted(r["id"] for r in records if r["split"] == "dev") != proto["dev_ids"]:
        raise SystemExit("The dev set changed after the protocol was frozen. Freeze again.")
    if code_digest() != proto["code_digest"]:
        raise SystemExit("The evaluation or tool code changed after the protocol was frozen. Freeze again.")
    return proto


# ------------------------------------------------------------------------------------------------ running the tools
def run_sample(rec: dict[str, Any], root: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Run the configured tool on one pair and score its mask against the reference (valid = labelled pixels)."""
    import rasterio
    from app.geo.store import get_image_store
    from app.geo.transform import pixels_to_hectares
    from app.tools.base import ToolError
    from app.tools.change import ChangeTool
    from app.tools.flood import FloodTool

    store = get_image_store()
    base: dict[str, Any] = {"id": rec["id"], "category": rec["category"], "status": "ok", "tool": cfg["tool"],
                            "index": cfg.get("index"), "threshold": cfg.get("threshold")}  # fmt: skip
    after = store.add_file(root / rec["after"]["path"], copy=False)
    before = store.add_file(root / rec["before"]["path"], copy=False)
    with rasterio.open(root / rec["reference"]["path"]) as src:
        ref = src.read(1)
    base.update(crs=after.crs, pixel_size_m=after.pixel_size_m, width=after.width, height=after.height,
                before_date=rec["before"]["date"], after_date=rec["after"]["date"], sensor=rec["sensor"])  # fmt: skip
    try:
        if cfg["tool"] == "detect_change":
            args: dict[str, Any] = {"before_image_id": before.id, "index": cfg["index"]}
            if cfg.get("threshold") is not None:
                args["threshold"] = cfg["threshold"]
            res = ChangeTool().run(after.id, **args)
        else:
            res = FloodTool().run(after.id)
    except ToolError as exc:
        return {**base, "status": f"tool_error: {exc}"}
    pred = predicted_mask(res.overlays[0].id)
    if pred.shape != ref.shape:
        return {**base, "status": "grid_mismatch"}
    valid = ref != UNLABELLED
    s = mask_scores(pred, ref == 1, valid)
    return {
        **base, **s,
        "fp_hectares": pixels_to_hectares(after, s["fp"]), "fn_hectares": pixels_to_hectares(after, s["fn"]),
        "valid_coverage_percent": res.metrics.get("valid_coverage_percent", 100.0 if cfg["tool"] != "detect_change" else None),
        "labelled_percent": round(100.0 * float(valid.mean()), 2), "tool_latency_ms": res.latency_ms,
        "model_name": res.model_name, "used_finetuned": res.used_finetuned, "limitations": res.limitations,
        "sample_limitations": rec["limitations"],
    }  # fmt: skip


def evaluate(
    records: list[dict[str, Any]], root: Path, split: str, settings: dict[str, Any]
) -> dict[str, Any]:
    rows = [run_sample(r, root, settings[r["category"]]) for r in records if r["split"] == split]
    by_cat = {
        c: aggregate([r for r in rows if r["category"] == c])
        for c in CATEGORIES
        if any(r["category"] == c for r in rows)
    }
    by_cat_f1 = {
        c: [r["f1"] for r in rows if r["category"] == c and r["status"] == "ok" and r["f1"] is not None]
        for c in by_cat
    }
    for c, agg in by_cat.items():
        agg["macro_f1_bootstrap_ci"] = bootstrap_macro_f1(by_cat_f1[c])
    overall = aggregate(rows)
    overall["macro_f1_bootstrap_ci"] = bootstrap_macro_f1([f for v in by_cat_f1.values() for f in v])
    groups: dict[str, int] = {}
    for r in rows:
        key = f"{r.get('sensor')} @ {r.get('pixel_size_m') and round(r['pixel_size_m'], 1)} m, {r.get('crs')}"
        groups[key] = groups.get(key, 0) + 1
    return {"rows": rows, "by_category": by_cat, "overall": overall, "resolution_and_crs_groups": groups,
            "claims": claims_for(by_cat, overall["n_ok"])}  # fmt: skip


def tune(records: list[dict[str, Any]], root: Path) -> dict[str, Any]:
    """Pick, per category, the threshold with the best pooled F1 on DEV samples. Held-out samples are never read."""
    dev = [r for r in records if r["split"] == "dev"]
    proposal: dict[str, Any] = {}
    detail: dict[str, list[dict[str, Any]]] = {}
    for cat, base in DEFAULT_SETTINGS.items():
        samples = [r for r in dev if r["category"] == cat]
        if not samples or base["tool"] != "detect_change":
            proposal[cat] = dict(base)
            detail[cat] = []
            continue
        trials = []
        for thr in TUNE_GRID:
            cfg = {**base, "threshold": thr}
            agg = aggregate([run_sample(r, root, cfg) for r in samples])
            trials.append({"threshold": thr, "pooled_f1": agg["pooled"]["f1"], "n_ok": agg["n_ok"]})
        scored = [t for t in trials if t["pooled_f1"] is not None]
        best = (
            max(scored, key=lambda t: t["pooled_f1"]) if scored else None
        )  # ties keep the earliest, i.e. the tool default
        proposal[cat] = {**base, "threshold": best["threshold"] if best else None}
        detail[cat] = trials
    return {
        "proposed_settings": proposal,
        "trials": detail,
        "dev_ids": sorted(r["id"] for r in dev),
        "uses": "dev samples only",
    }


# ------------------------------------------------------------------------------------------------ preparation helpers
def rasterize_reference(
    geojson: Path, like: Path, out: Path, valid_geojson: Path | None = None
) -> dict[str, int]:
    """Burn an annotator's change polygons onto the AFTER image's grid: 1 inside, 0 elsewhere, 255 outside the labelled area."""
    import rasterio
    from rasterio.features import rasterize
    from rasterio.warp import transform_geom

    with rasterio.open(like) as src:
        shape, tf, crs = (src.height, src.width), src.transform, src.crs

    def shapes(path: Path) -> list[Any]:
        feats = json.loads(path.read_text(encoding="utf-8")).get("features", [])
        return [transform_geom("EPSG:4326", crs, f["geometry"]) for f in feats if f.get("geometry")]

    change = rasterize(
        [(g, 1) for g in shapes(geojson)], out_shape=shape, transform=tf, fill=0, dtype="uint8"
    )
    if valid_geojson is not None:
        inside = rasterize(
            [(g, 1) for g in shapes(valid_geojson)], out_shape=shape, transform=tf, fill=0, dtype="uint8"
        )
        change = np.where(inside == 1, change, UNLABELLED).astype(np.uint8)
    with rasterio.open(
        out,
        "w",
        driver="GTiff",
        height=shape[0],
        width=shape[1],
        count=1,
        dtype="uint8",
        crs=crs,
        transform=tf,
        nodata=UNLABELLED,
    ) as dst:
        dst.write(change, 1)
    return {
        "changed": int((change == 1).sum()),
        "unchanged": int((change == 0).sum()),
        "unlabelled": int((change == UNLABELLED).sum()),
    }


def scaffold(root: Path, sample_id: str, category: str, split: str, before: Path, after: Path, before_date: str, after_date: str,
             sensor: str, state: str, place: str) -> dict[str, Any]:  # fmt: skip
    """Create pairs/<id>/ with copies of the two images, their sha256, a blank reference template and a DRAFT record.

    Everything a human must supply (reference provenance, product ids, limitations, licence of the reference) is left
    null, so ``validate`` keeps failing until it is filled in. Nothing is guessed.
    """
    import rasterio
    from app.geo.loader import inspect_image

    if not ID_RE.match(sample_id) or CATEGORIES.get(category) != sample_id.split("-")[1]:
        raise ValueError("sample id must match the category, e.g. IN-URB-001 for urban_expansion")
    pair = root / "pairs" / sample_id
    if pair.exists():
        raise FileExistsError(f"{pair} already exists; refusing to overwrite")
    pair.mkdir(parents=True)
    shutil.copy2(before, pair / "before.tif")
    shutil.copy2(after, pair / "after.tif")
    info = inspect_image(pair / "after.tif")
    with rasterio.open(pair / "after.tif") as src:
        profile = {"driver": "GTiff", "height": src.height, "width": src.width, "count": 1, "dtype": "uint8", "crs": src.crs,
                   "transform": src.transform, "nodata": UNLABELLED}  # fmt: skip
    with rasterio.open(pair / "reference_template.tif", "w", **profile) as dst:
        dst.write(np.full((profile["height"], profile["width"]), UNLABELLED, dtype=np.uint8), 1)
    sentinel = sensor in SENSORS
    draft = {
        "id": sample_id, "category": category, "split": split, "control": False, "synthetic": False,
        "region": {"state": state, "place": place, "bbox_wgs84": [round(v, 5) for v in (info.bounds_wgs84 or [])] or None},
        "sensor": sensor,
        "before": {"path": f"pairs/{sample_id}/before.tif", "date": before_date, "product_id": None, "sha256": file_sha256(pair / "before.tif")},
        "after": {"path": f"pairs/{sample_id}/after.tif", "date": after_date, "product_id": None, "sha256": file_sha256(pair / "after.tif")},
        "reference": {"path": f"pairs/{sample_id}/reference.tif", "sha256": None, "kind": None, "source": None, "annotators": [],
                      "protocol": None, "labelled_on": None},
        "imagery_licence": "Copernicus Sentinel data licence (free, full and open; attribution required)" if sentinel else None,
        "attribution": f"Copernicus Sentinel data {after_date[:4]}" if sentinel else None,
        "reference_licence": None,
        "preprocessing": {"level": None, "bands": info.band_names, "resampling": None, "coregistration": None},
        "limitations": {"cloud_before_pct": None, "cloud_after_pct": None, "shadows": None, "registration": None, "seasonal": None},
    }  # fmt: skip
    (pair / "draft_record.json").write_text(json.dumps(draft, indent=2), encoding="utf-8")
    return draft


# ------------------------------------------------------------------------------------------------ command line
def _prepare_environment() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="satquery_indiachange_"))
    os.environ["SATQUERY_DATA_DIR"] = str(tmp / "data")  # never touch the user's database or uploads
    os.environ["SATQUERY_LIVE_SCHEDULER_ENABLED"] = "false"
    os.environ["SATQUERY_USE_LLM_COMPOSER"] = "false"
    from app.db.session import init_db

    init_db()


def _load_valid(root: Path) -> list[dict[str, Any]]:
    records = load_manifest(root)
    rep = validate_dataset(records, root)
    if not rep["ok"]:
        for sid, errs in rep["errors"].items():
            print(f"{sid}: " + "; ".join(errs))
        raise SystemExit(
            f"{len(rep['errors'])} sample(s) failed validation; fix them first (python india_change.py validate)."
        )
    return records


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=DATA_ROOT)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("validate")
    sub.add_parser("tune")
    p = sub.add_parser("freeze")
    p.add_argument(
        "--settings", type=Path, help="JSON of per-category settings (default: the fixed defaults)"
    )
    p.add_argument("--tuned", action="store_true", help="the settings came from `tune` on dev samples")
    p = sub.add_parser("evaluate")
    p.add_argument("--split", choices=SPLITS, required=True)
    p = sub.add_parser("rasterize")
    p.add_argument("--geojson", type=Path, required=True)
    p.add_argument("--like", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--valid-area", type=Path)
    p = sub.add_parser("scaffold")
    for name in (
        "id",
        "category",
        "split",
        "before",
        "after",
        "before-date",
        "after-date",
        "sensor",
        "state",
        "place",
    ):
        p.add_argument(f"--{name}", required=True)
    a = ap.parse_args(argv)
    root: Path = a.root

    if a.cmd == "status":
        st = status(load_manifest(root))
        write_result("india_change_status", st)
        print(json.dumps(st, indent=2))
        return 0
    if a.cmd == "validate":
        rep = validate_dataset(load_manifest(root), root)
        print(json.dumps(rep, indent=2))
        return 0 if rep["ok"] else 1
    if a.cmd == "rasterize":
        print(rasterize_reference(a.geojson, a.like, a.out, a.valid_area))
        return 0
    if a.cmd == "scaffold":
        _prepare_environment()
        draft = scaffold(
            root,
            a.id,
            a.category,
            a.split,
            Path(a.before),
            Path(a.after),
            a.before_date,
            a.after_date,
            a.sensor,
            a.state,
            a.place,
        )
        print(f"wrote pairs/{a.id}/ (draft_record.json has null fields only a person can fill in)")
        print(json.dumps({k: v for k, v in draft.items() if v is None}, indent=2))
        return 0

    records = load_manifest(root)
    if not records:
        print(
            f"No samples in {root / MANIFEST}. Nothing was evaluated and no accuracy can be reported.\nSee docs/INDIA_DATASET.md."
        )
        return 2
    records = _load_valid(root)
    _prepare_environment()
    if a.cmd == "tune":
        out = tune(records, root)
        write_result("india_change_tuning", {"generated_at": now_iso(), **out})
        print(json.dumps(out["proposed_settings"], indent=2))
        return 0
    if a.cmd == "freeze":
        settings = json.loads(a.settings.read_text(encoding="utf-8")) if a.settings else DEFAULT_SETTINGS
        proto = freeze_protocol(records, settings, "tuned_on_dev" if a.tuned else "fixed_defaults")
        print(f"protocol frozen at {proto['frozen_at']}, sha256 {proto['protocol_sha256'][:16]}")
        return 0
    proto = None
    settings = DEFAULT_SETTINGS
    if a.split == "heldout":
        proto = check_protocol(records)
        settings = proto["settings"]
    t0 = time.perf_counter()
    result = evaluate(records, root, a.split, settings)
    name = f"india_change_{a.split}"
    prev = RESULTS / f"{name}.json"
    run_index = (json.loads(prev.read_text(encoding="utf-8")).get("run_index", 0) + 1) if prev.exists() else 1
    write_result(name, {
        "generated_at": now_iso(), "platform": platform.platform(), "split": a.split, "run_index": run_index,
        "data_kind": "REAL Indian satellite pairs with human or published reference masks",
        "separate_from": "evaluation/results/change_synthetic.json (synthetic, says nothing about real imagery)",
        "protocol_sha256": proto["protocol_sha256"] if proto else None,
        "protocol_note": "frozen before scoring" if proto else "dev run: settings may have been changed freely; not a final result",
        "settings": settings, "wall_seconds": round(time.perf_counter() - t0, 1), **result,
        "limitations": [
            "Predicted pixels where the tool had no valid data count as 'no change'; tool-valid coverage is reported per sample.",
            "Reference masks come from the sources listed per sample in the manifest; their own error bounds the achievable score.",
            "No cloud or shadow mask is applied by the tool.",
            "Scores are per pixel at the sensor's native resolution; small changes below one pixel cannot be scored.",
        ],
    })  # fmt: skip
    print(json.dumps({"overall": result["overall"]["pooled"], "claims": result["claims"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
