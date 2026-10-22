"""Routing regressions found while auditing the rule-based router (docs/PROJECT_AUDIT.md section 4)."""

from __future__ import annotations

import pytest

from app.geo.loader import ImageInfo
from app.router.fallback import _confidence_in, fallback_plan
from app.router.plan import RouteContext
from app.router.validate import PlanRejected, validate_plan
from app.tools.base import get_registry


def _img(kind: str, names: list[str], sensor: str = "unknown", geo: bool = False) -> ImageInfo:
    return ImageInfo(
        filename="x", path="x", kind=kind, sensor=sensor, width=100, height=100,
        band_count=len(names), band_names=names, dtype="uint8", georeferenced=geo,
    )  # fmt: skip


RGB = RouteContext(image=_img("rgb", ["R", "G", "B"]))
MS = RouteContext(image=_img("multispectral", ["B02", "B03", "B04", "B08", "B11"], "sentinel-2", True))
SAR = RouteContext(image=_img("sar", ["VV", "VH"], "sentinel-1", True))
PAIR = RouteContext(image=_img("rgb", ["R", "G", "B"]), before_image=_img("rgb", ["R", "G", "B"]))


def tools(question: str, ctx: RouteContext) -> list[str]:
    return [s.tool for s in fallback_plan(question, ctx).steps]


@pytest.mark.parametrize(
    ("question", "ctx", "expected"),
    [
        ("How many ships and how many planes?", RGB, ["detect_objects"]),
        ("Count the vessels, then describe the scene", RGB, ["detect_objects", "describe_scene"]),
        ("What is the NDVI?", MS, ["spectral_index"]),
        ("Show me the water", MS, ["spectral_index"]),
        ("Show me the water", SAR, ["map_flood_sar"]),
        ("Show me the water", RGB, ["segment_land_cover"]),
        ("What changed since the earlier image?", PAIR, ["detect_change"]),
        ("how many ships? how many ships?", RGB, ["detect_objects"]),  # no duplicate execution
        ("hello", RGB, ["describe_scene"]),
        ("What colour is the roof of the largest building?", RGB, ["answer_visual_question"]),
    ],
)
def test_common_questions(question, ctx, expected):
    assert tools(question, ctx) == expected


@pytest.mark.parametrize("q", ["what is the weather", "How many people live here?", "Who owns this land?"])
def test_unanswerable_questions_run_no_tools(q):
    plan = fallback_plan(q, RGB)
    assert plan.steps == [] and plan.unanswerable


def test_stated_confidence_is_passed_to_the_detector():
    plan = fallback_plan("Detect aircraft with confidence above 0.9", RGB)
    assert plan.steps[0].args == {"classes": ["plane"], "confidence": 0.9}
    plan = fallback_plan("find ships with at least 60% confidence", RGB)
    assert plan.steps[0].args["confidence"] == pytest.approx(0.6)


@pytest.mark.parametrize(
    "q", ["find 5 tennis courts", "How many ships are there?", "confidence of the model?"]
)
def test_numbers_that_are_not_confidence_are_not_invented(q):
    assert _confidence_in(q) is None
    assert "confidence" not in (fallback_plan(q, RGB).steps[0].args if fallback_plan(q, RGB).steps else {})


def test_llm_plan_with_nonexistent_tool_and_arguments_is_repaired_or_rejected():
    reg = get_registry()
    raw = {
        "plan": [
            {"tool": "launch_missiles", "args": {}},
            {"tool": "detect_objects", "args": {"classes": ["ship"], "confidence": 0.77, "bogus": 1}},
            {"tool": "detect_objects", "args": {"classes": ["ship"]}},
        ]
    }
    plan = validate_plan(raw, reg, RGB, "How many ships are there?")
    assert [s.tool for s in plan.steps] == ["detect_objects"]
    assert plan.steps[0].args == {"classes": ["ship"]}  # invented 0.77 and unknown 'bogus' removed
    assert any("unknown tool" in i for i in plan.issues) and any("duplicate" in i for i in plan.issues)


@pytest.mark.parametrize("raw", ["not json", [], {"plan": "x"}, {"plan": [{"tool": "nope"}]}])
def test_unusable_llm_plans_are_rejected_so_the_rule_router_takes_over(raw):
    with pytest.raises(PlanRejected):
        validate_plan(raw, get_registry(), RGB, "How many ships are there?")


def test_plan_is_capped_at_four_steps():
    raw = {"plan": [{"tool": "spectral_index", "args": {"index": i}} for i in ("ndvi", "ndwi", "ndbi")]
           + [{"tool": "describe_scene"}, {"tool": "segment_land_cover"}]}  # fmt: skip
    plan = validate_plan(raw, get_registry(), MS, "analyse")
    assert len(plan.steps) == 4
