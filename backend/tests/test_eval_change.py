"""The change-detection scorer: metric arithmetic on hand-made masks, and the synthetic scenarios end to end."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evaluation" / "scripts"))

import eval_change as ec  # noqa: E402


def m(rows: list[str]) -> np.ndarray:
    return np.array([[c == "#" for c in r] for r in rows])


def test_scores_on_a_hand_checked_example():
    truth = m(["####....", "........"])  # 4 true pixels
    pred = m(["##..##..", "........"])  # 2 hit, 2 false alarms, 2 misses
    s = ec.mask_scores(pred, truth)
    assert (s["tp"], s["fp"], s["fn"], s["tn"]) == (2, 2, 2, 10)
    assert s["precision"] == 0.5 and s["recall"] == 0.5 and s["f1"] == 0.5
    assert s["iou"] == pytest.approx(2 / 6, abs=1e-4)


def test_perfect_and_disjoint_masks():
    a = m(["##..", "...."])
    assert ec.mask_scores(a, a)["iou"] == 1.0
    s = ec.mask_scores(a, m(["..##", "...."]))
    assert s["f1"] == 0.0 and s["iou"] == 0.0 and s["recall"] == 0.0


def test_empty_masks_are_undefined_not_perfect():
    z = np.zeros((3, 3), bool)
    s = ec.mask_scores(z, z)
    assert s["precision"] is None and s["recall"] is None and s["f1"] is None and s["iou"] is None
    assert s["tn"] == 9
    only_missed = ec.mask_scores(z, m(["#..", "...", "..."]))
    assert only_missed["recall"] == 0.0 and only_missed["precision"] is None


def test_invalid_pixels_are_excluded_from_scoring():
    truth, pred = m(["##", "##"]), m(["#.", ".."])
    valid = m(["#.", "#."])  # only the left column counts
    s = ec.mask_scores(pred, truth, valid)
    assert (s["tp"], s["fp"], s["fn"], s["tn"]) == (1, 0, 1, 0)


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError):
        ec.mask_scores(np.zeros((2, 2), bool), np.zeros((3, 3), bool))


def test_scenarios_run_the_real_tool_and_recover_a_clean_change(tmp_path):
    cases = ec.run_scenarios(tmp_path)
    assert len(cases) == 12
    by = {c["case"]: c for c in cases}
    c = by["block30_ndvi_None"]
    assert (c["tp"], c["fp"], c["fn"]) == (900, 0, 0) and c["f1"] == 1.0 and c["iou"] == 1.0
    assert c["tool_changed_hectares"] == c["true_hectares"] == 9.0
    # a too-low threshold turns noise into false alarms: recall stays perfect, precision drops (a real sensitivity)
    low = by["block30_ndvi_0.1"]
    assert low["recall"] == 1.0 and low["fp"] > 0 and low["precision"] < 1.0
    # a higher threshold, still below the true index difference, removes them
    assert by["block30_ndvi_0.5"]["fp"] == 0 and by["block30_ndvi_0.5"]["f1"] == 1.0
    summary = ec.summarise(cases)
    assert summary["n_cases"] == 12 and "block30_ndvi_0.1" in summary["cases_with_f1_below_0_99"]
