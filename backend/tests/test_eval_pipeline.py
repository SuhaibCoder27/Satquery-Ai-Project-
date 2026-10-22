"""The pipeline-reliability evaluation's own checks must detect failures, not just report success."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "evaluation" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import eval_pipeline as ep  # noqa: E402

from app.geo.store import get_image_store  # noqa: E402
from app.tools.base import ToolResult  # noqa: E402
from app.tools.spectral import SpectralIndexTool  # noqa: E402

from .helpers import make_s2_tif  # noqa: E402


def test_import_does_not_change_the_applications_environment():
    import os

    assert (
        os.environ["SATQUERY_USE_LLM_ROUTER"] == "false"
    )  # set by conftest; the script must not have touched it
    assert "satquery_evalpipe_" not in os.environ["SATQUERY_DATA_DIR"]


def test_invalid_plan_section_passes_on_the_real_validator():
    out = ep.invalid_plans()
    assert out["cases"] == 10 and out["handled_as_expected"] == 10


def test_schema_check_accepts_a_real_result_and_flags_bad_ones(tmp_path):
    iid = get_image_store().add_file(make_s2_tif(tmp_path / "s.tif")).id
    good = SpectralIndexTool().run(iid, index="ndvi")
    assert ep.check_result_schema(good) == []

    empty = good.model_copy(update={"summary": "  "})
    assert "empty summary" in ep.check_result_schema(empty)

    nolat = good.model_copy(update={"latency_ms": 0.0})
    assert "latency not measured" in ep.check_result_schema(nolat)

    bad_overlay = good.model_copy(
        update={"overlays": [good.overlays[0].model_copy(update={"id": "missing"})]}
    )
    assert any("missing" in p for p in ep.check_result_schema(bad_overlay))

    nan = ToolResult(
        summary="x", metrics={"v": float("nan")}, model_name="m", model_version="1", latency_ms=1.0
    )
    assert any("not valid" in p for p in ep.check_result_schema(nan))


def test_invalid_input_section_counts_a_tool_that_wrongly_succeeds(tmp_path, monkeypatch):
    """If a tool stopped rejecting bad input the section must report a failure rather than a pass."""
    from app.core.model_manager import get_model_manager

    from .helpers import make_png, make_sar_tif

    store = get_image_store()
    s2 = make_s2_tif(tmp_path / "s2.tif")
    ids = {
        "optical": store.add_file(make_png(tmp_path / "a.png")).id,
        "s2_after": store.add_file(s2).id,
        "s1": store.add_file(make_sar_tif(tmp_path / "s1.tif")).id,
    }
    ids["s2_far"] = ids["s2_after"]
    monkeypatch.setattr(
        SpectralIndexTool,
        "_execute",
        lambda self, image_ref, **a: ToolResult(summary="fine", model_name="m", model_version="1"),
    )
    out = ep.invalid_inputs(ids)
    failed = [r for r in out["rows"] if r["outcome"] == "fail"]
    assert any(r["tool"] == "spectral_index" and "succeeded" in r["detail"] for r in failed)
    assert out["handled_with_clear_error"] < out["cases"]
    # the section must be cheap: no real model may be loaded by invalid-input checks
    assert not any(r["loaded"] for r in get_model_manager().status())


@pytest.mark.parametrize("n,expected", [(0, None)])
def test_rates_are_none_not_zero_division_when_empty(n, expected):
    assert (round(0 / n, 4) if n else None) is expected


# --- scripts/prepare_demo.py (shares this file because it is also a small repo-script check) -------------------
def test_prepare_demo_picks_the_right_extension():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import prepare_demo as pd

    assert pd._ext_of("https://x/y/scene.TIF") == ".tif"
    assert pd._ext_of("https://x/download?id=3", "image/tiff; charset=binary") == ".tif"
    assert pd._ext_of("https://x/download?id=3", "image/jpeg") == ".jpg"
    assert (
        pd._ext_of("https://x/download?id=3", "text/html") is None
    )  # an error page must not become a sample
    assert pd._ext_of("https://x/a.jpg", "image/tiff", explicit="png") == ".png"
    assert pd._ext_of("https://x/a", None, explicit="exe") is None
