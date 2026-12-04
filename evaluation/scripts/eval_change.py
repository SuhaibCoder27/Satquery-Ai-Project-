"""Change detection scored against known masks: precision, recall, F1 and IoU.

Usage:  python evaluation/scripts/eval_change.py [--out-name change_synthetic]

WHAT THIS MEASURES. The real ``detect_change`` tool is run on GENERATED Sentinel-2-like rasters in which the changed
pixels are known exactly (a block of vegetation replaced by built-up land, optionally with nodata or a second
projection). The predicted mask is read back from the overlay the tool saved and compared with the known mask.

WHAT THIS DOES NOT MEASURE. The scenes are synthetic, with flat class reflectances plus small noise: they test that the
code finds, sizes and reports a change correctly when the signal is clean. They say NOTHING about accuracy on real
Sentinel or Indian imagery (clouds, seasons, mis-registration, mixed pixels). Real accuracy needs labelled real pairs
(LEVIR-CD, OSCD, or the Indian set) and is deliberately reported as ``null`` here. Writes evaluation/results/<name>.json.
"""

from __future__ import annotations

import argparse
import os
import platform
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from common import now_iso, write_result  # noqa: F401  (also puts backend/ on sys.path)

H, W = 60, 90


def mask_scores(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray | None = None) -> dict[str, Any]:
    """Pixel-wise confusion counts and precision / recall / F1 / IoU of boolean masks, over ``valid`` pixels only.

    A ratio whose denominator is zero (nothing predicted, nothing true) is ``None``, not 0 or 1: it is undefined.
    """
    pred, truth = pred.astype(bool), truth.astype(bool)
    if pred.shape != truth.shape:
        raise ValueError(f"mask shapes differ: {pred.shape} vs {truth.shape}")
    if valid is not None:
        pred, truth = pred & valid, truth & valid
        n_valid = int(valid.sum())
    else:
        n_valid = pred.size
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    tn = n_valid - tp - fp - fn

    def ratio(a: int, b: int) -> float | None:
        return round(a / b, 4) if b else None

    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "iou": ratio(tp, tp + fp + fn),
    }  # fmt: skip


def predicted_mask(overlay_id: str) -> np.ndarray:
    """The changed-pixel mask the tool saved: every pixel the overlay paints (alpha > 0)."""
    from app.geo.overlays import get_overlay
    from PIL import Image

    rec = get_overlay(overlay_id)
    assert rec is not None
    with Image.open(rec.path) as im:
        return np.asarray(im.convert("RGBA"))[:, :, 3] > 0


def _layout(rows: int) -> tuple[np.ndarray, np.ndarray]:
    """After-image class layout (vegetation turned built-up in the top ``rows`` of the middle third) and its truth mask."""
    from tests.helpers import scene_layout

    cm = scene_layout(H, W)
    truth = (cm == 1) & (np.arange(H)[:, None] < rows)
    cm = cm.copy()
    cm[truth] = 2
    return cm, truth


def run_case(
    workdir: Path, name: str, rows: int, index: str, threshold: float | None, **extra: Any
) -> dict[str, Any]:
    from app.geo.store import get_image_store
    from app.tools.change import ChangeTool
    from tests.helpers import make_s2_tif

    store = get_image_store()
    layout, truth = _layout(rows)
    before = store.add_file(make_s2_tif(workdir / f"{name}_b.tif", H, W, seed=1), copy=False).id
    after = store.add_file(make_s2_tif(workdir / f"{name}_a.tif", H, W, layout=layout, seed=2), copy=False).id
    args: dict[str, Any] = {"before_image_id": before, "index": index}
    if threshold is not None:
        args["threshold"] = threshold
    res = ChangeTool().run(after, **args)
    pred = predicted_mask(res.overlays[0].id)
    out = {
        "case": name,
        "rows_changed": rows,
        "index": index,
        "threshold": threshold,
        **mask_scores(pred, truth),
    }
    out["tool_changed_pixels"] = res.metrics["changed_pixels"]
    out["tool_changed_hectares"] = res.metrics["changed_hectares"]
    out["true_hectares"] = round(int(truth.sum()) * 100 / 10_000, 2)  # 10 m pixels
    return out | extra


def run_scenarios(workdir: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for rows in (10, 30, 60):
        for index, thr in (("ndvi", None), ("ndvi", 0.1), ("ndvi", 0.5), ("rgb", None)):
            cases.append(run_case(workdir, f"block{rows}_{index}_{thr}", rows, index, thr))
    return cases


def summarise(cases: list[dict[str, Any]]) -> dict[str, Any]:
    def mean(key: str, sel: list[dict[str, Any]]) -> float | None:
        vals = [c[key] for c in sel if c[key] is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    return {
        "n_cases": len(cases),
        "mean_precision": mean("precision", cases), "mean_recall": mean("recall", cases),
        "mean_f1": mean("f1", cases), "mean_iou": mean("iou", cases),
        "cases_with_f1_below_0_99": [c["case"] for c in cases if c["f1"] is None or c["f1"] < 0.99],
    }  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-name", default="change_synthetic")
    a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="satquery_evalchange_"))
    os.environ["SATQUERY_DATA_DIR"] = str(tmp / "data")  # never touch the user's database or uploads
    os.environ["SATQUERY_LIVE_SCHEDULER_ENABLED"] = "false"

    from app.db.session import init_db

    init_db()
    cases = run_scenarios(tmp)
    summary = summarise(cases)
    write_result(
        a.out_name,
        {
            "generated_at": now_iso(),
            "platform": platform.platform(),
            "data_kind": "SYNTHETIC (generated rasters with exactly known changed pixels)",
            "interpretation": (
                "Shows the change pipeline finds, sizes and reports a clean, known change correctly. It is NOT a "
                "measure of accuracy on real satellite imagery and must not be quoted as one."
            ),
            "real_world_accuracy": None,
            "real_world_note": "Not evaluated: needs labelled real pairs (LEVIR-CD / OSCD / the Indian test set).",
            "summary": summary,
            "cases": cases,
        },
    )
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
