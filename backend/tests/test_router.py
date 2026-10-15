"""Router: rule-based fallback cases, plan validation, LLM routing with a mocked Ollama."""

from __future__ import annotations

import json

import pytest

from app.geo.loader import ImageInfo
from app.router import llm_router
from app.router.fallback import fallback_plan
from app.router.plan import RouteContext
from app.router.validate import PlanRejected, validate_plan
from app.tools.base import get_registry


def info(kind: str, bands: list[str], georef: bool = True) -> ImageInfo:
    return ImageInfo(
        id="i", filename="x.tif", path="x.tif", kind=kind, width=100, height=100, band_count=len(bands),
        band_names=bands, dtype="uint8", georeferenced=georef, pixel_size_m=0.5 if georef else None,
        pixel_area_m2=0.25 if georef else None,
    )  # fmt: skip


RGB = info("rgb", ["R", "G", "B"])
S2 = info("multispectral", ["B02", "B03", "B04", "B08", "B11"])
SAR = info("sar", ["VV", "VH"])


def tools(plan) -> list[str]:
    return [s.tool for s in plan.steps]


@pytest.mark.parametrize(
    ("question", "image", "before", "expected"),
    [
        ("How many ships are in the harbour?", RGB, None, ["detect_objects"]),
        ("count the planes at the airport", RGB, None, ["detect_objects"]),
        ("Where are the storage tanks?", RGB, None, ["detect_objects"]),
        ("How many cars and trucks can you see?", RGB, None, ["detect_objects"]),
        ("What percentage of the image is water?", RGB, None, ["segment_land_cover"]),
        ("How much farmland is there in hectares?", RGB, None, ["segment_land_cover"]),
        ("Show the land cover breakdown", RGB, None, ["segment_land_cover"]),
        ("Compute NDVI", S2, None, ["spectral_index"]),
        ("How healthy is the vegetation?", S2, None, ["spectral_index"]),
        ("How much water area is there?", S2, None, ["spectral_index"]),
        ("How much built-up area is there?", S2, None, ["spectral_index"]),
        ("What changed between the two dates?", S2, S2, ["detect_change"]),
        ("Has the city expanded since 2019?", S2, S2, ["detect_change"]),
        ("Which areas are flooded?", SAR, None, ["map_flood_sar"]),
        ("How much area is inundated?", SAR, None, ["map_flood_sar"]),
        ("how much water is there", SAR, None, ["map_flood_sar"]),
        ("Describe this image", RGB, None, ["describe_scene"]),
        ("What is in this scene?", RGB, None, ["describe_scene"]),
        ("Is there a bridge near the river?", RGB, None, ["detect_objects"]),
        ("How much of the area is urban?", RGB, None, ["segment_land_cover"]),
        ("Is the picture taken at night?", RGB, None, ["answer_visual_question"]),
    ],
)
def test_fallback_single_intent(question, image, before, expected):
    plan = fallback_plan(question, RouteContext(image=image, before_image=before))
    assert tools(plan) == expected, plan


def test_fallback_compound_questions():
    ctx = RouteContext(image=S2, before_image=S2)
    p = fallback_plan("Count the ships and check if the water area changed since 2022", ctx)
    assert tools(p) == ["detect_objects", "detect_change"]
    assert p.steps[0].args["classes"] == ["ship"] and p.steps[1].args["index"] == "ndwi"
    p = fallback_plan("How much water and forest is there?", RouteContext(image=RGB))
    assert tools(p) == ["segment_land_cover"]
    assert set(p.steps[0].args["classes"]) == {"water", "forest"}
    p = fallback_plan("how many planes and how many ships", RouteContext(image=RGB))
    assert tools(p) == ["detect_objects"] and p.steps[0].args["classes"] == ["plane", "ship"]
    p = fallback_plan("Describe the scene and count the vehicles", RouteContext(image=RGB))
    assert tools(p) == ["describe_scene", "detect_objects"]


@pytest.mark.parametrize(
    "question",
    [
        "What will the weather be tomorrow?",
        "How many people live here?",
        "Who owns this land?",
        "what is the price of this plot",
    ],
)
def test_fallback_unanswerable(question):
    p = fallback_plan(question, RouteContext(image=RGB))
    assert p.unanswerable and not p.steps


def test_fallback_without_before_image_still_plans_change():
    p = fallback_plan("What changed since last year?", RouteContext(image=S2))
    assert tools(p) == ["detect_change"]  # the tool itself explains that a second image is needed


# --- validation ----------------------------------------------------------------
def v(raw, question="how many ships?", image=RGB):
    return validate_plan(raw, get_registry(), RouteContext(image=image), question)


def test_validate_repairs_tool_names_and_args():
    p = v(
        {
            "plan": [
                {"tool": "detect_object", "args": {"classes": "ship, plane", "confidence": "0.4", "bogus": 1}}
            ]
        },
        "how many ships and planes, confidence 0.4?",
    )
    assert tools(p) == ["detect_objects"]
    assert p.steps[0].args == {"classes": ["ship", "plane"], "confidence": 0.4}
    assert any("repaired" in i for i in p.issues) and any("bogus" in i for i in p.issues)


def test_validate_fills_required_args():
    p = v({"plan": [{"tool": "answer_visual_question", "args": {}}]}, "is there a stadium?")
    assert p.steps[0].args["question"] == "is there a stadium?"
    p = v({"plan": [{"tool": "spectral_index", "args": {}}]}, "how green is it", S2)
    assert p.steps[0].args["index"] == "ndvi"
    p = v(
        {
            "plan": [
                {"tool": "spectral_index", "args": {"index": "ndwi"}},
                {"tool": "detect_objects", "args": {}},
            ]
        }
    )
    assert tools(p) == ["spectral_index", "detect_objects"]


def test_validate_drops_bad_steps_and_duplicates():
    p = v({"plan": [{"tool": "teleport"}, {"tool": "describe_scene"}, {"tool": "describe_scene"}, "junk"]})
    assert tools(p) == ["describe_scene"] and len(p.issues) == 3
    p = v({"plan": [{"tool": "spectral_index", "args": {"index": "evi"}}]}, "how green is the crop", S2)
    assert p.steps[0].args["index"] == "ndvi"  # invalid enum removed, then inferred from the question


def test_validate_rejects_and_unanswerable():
    with pytest.raises(PlanRejected):
        v({"plan": []})
    with pytest.raises(PlanRejected):
        v({"plan": [{"tool": "teleport"}]})
    with pytest.raises(PlanRejected):
        v("not a dict")
    p = v({"plan": [], "unanswerable": "Weather cannot be seen."})
    assert p.unanswerable and not p.steps


def test_validate_truncates_long_plans():
    classes = ["ship", "plane", "bridge", "harbor", "roundabout", "helicopter"]
    steps = [{"tool": "detect_objects", "args": {"classes": [c]}} for c in classes]
    q = "ship plane bridge harbor roundabout helicopter"
    assert len(v({"plan": steps}, q).steps) == 4


# --- LLM routing with mocked Ollama -------------------------------------------------
@pytest.fixture
def llm_on(monkeypatch):
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), "use_llm_router", True)
    monkeypatch.setattr(llm_router, "check_available", lambda: (True, ""))


def test_llm_plan_is_used_when_valid(llm_on, monkeypatch):
    reply = {"plan": [{"tool": "detect_objects", "args": {"classes": ["ship"]}}], "unanswerable": None}
    monkeypatch.setattr(llm_router, "chat_json", lambda msgs: json.dumps(reply))
    p = llm_router.route("how many ships", RouteContext(image=RGB), get_registry())
    assert p.source == "llm" and tools(p) == ["detect_objects"] and p.fallback_reason is None


def test_invalid_json_falls_back(llm_on, monkeypatch):
    monkeypatch.setattr(llm_router, "chat_json", lambda msgs: "Sure! {not json")
    p = llm_router.route("how many ships", RouteContext(image=RGB), get_registry())
    assert p.source == "fallback" and "invalid JSON" in p.fallback_reason and tools(p) == ["detect_objects"]


def test_rejected_plan_falls_back(llm_on, monkeypatch):
    monkeypatch.setattr(llm_router, "chat_json", lambda msgs: json.dumps({"plan": [{"tool": "nope"}]}))
    p = llm_router.route("describe this", RouteContext(image=RGB), get_registry())
    assert p.source == "fallback" and "rejected" in p.fallback_reason


def test_ollama_down_and_timeout_fall_back(monkeypatch):
    from app.config import get_settings
    from app.router.ollama import LLMUnavailable

    monkeypatch.setattr(get_settings(), "use_llm_router", True)
    monkeypatch.setattr(llm_router, "check_available", lambda: (False, "Ollama not reachable"))
    p = llm_router.route("how many ships", RouteContext(image=RGB), get_registry())
    assert p.source == "fallback" and "not reachable" in p.fallback_reason

    def boom(msgs):
        raise LLMUnavailable("ReadTimeout")

    monkeypatch.setattr(llm_router, "check_available", lambda: (True, ""))
    monkeypatch.setattr(llm_router, "chat_json", boom)
    p = llm_router.route("how many ships", RouteContext(image=RGB), get_registry())
    assert p.source == "fallback" and "ReadTimeout" in p.fallback_reason


def test_router_disabled_uses_rules():
    p = llm_router.route("how many ships", RouteContext(image=RGB), get_registry())
    assert p.source == "fallback" and "disabled" in p.fallback_reason


def test_prompt_contains_tools_examples_and_metadata():
    from app.router.prompt import build_messages

    msgs = build_messages("count ships", RouteContext(image=S2, before_image=S2), get_registry())
    system = msgs[0]["content"]
    assert all(n in system for n in get_registry().names())
    last = json.loads(msgs[-1]["content"])
    assert last["image"]["bands"][3] == "B08" and last["image"]["second_image_available"] is True
    assert len(msgs) > 10  # few-shot turns


def test_validate_removes_invented_optional_args():
    q = "Count the ships"
    raw = {
        "plan": [
            {
                "tool": "detect_objects",
                "args": {"classes": ["ship", "helicopter", "swimming_pool"], "confidence": 0.9},
            },
            {"tool": "detect_change", "args": {"index": "ndwi", "threshold": 0.5, "method": "baseline"}},
        ]
    }
    p = v(raw, q)
    assert p.steps[0].args == {"classes": ["ship"]}
    assert p.steps[1].args == {"index": "ndwi"}
    # a number the user stated is kept
    p = v(
        {"plan": [{"tool": "detect_objects", "args": {"confidence": 0.5}}]}, "count ships with confidence 0.5"
    )
    assert p.steps[0].args == {"confidence": 0.5}
    # classes not in the question are dropped entirely
    assert (
        v({"plan": [{"tool": "detect_objects", "args": {"classes": ["plane"]}}]}, "what is here?")
        .steps[0]
        .args
        == {}
    )
