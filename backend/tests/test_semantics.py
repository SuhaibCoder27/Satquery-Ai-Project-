"""Meaning check for numbers: an average stays an average, a threshold a threshold, a count a count."""

from __future__ import annotations

import pytest

from app.composer import composer as comp_mod
from app.composer.composer import compose_stream
from app.composer.numcheck import allowed_numbers, find_violations
from app.composer.semantics import claims_in, complete_prefix, roles_from_keys, semantic_issues
from app.composer.template import compose_template, results_payload
from app.config import get_settings
from app.core.orchestrator import create_session, run_turn
from app.geo.store import get_image_store
from app.router.executor import StepOutcome
from app.router.plan import Plan, ToolCall
from app.tools.base import ToolResult
from app.tools.change import ChangeTool
from app.tools.flood import FloodTool
from app.tools.spectral import SpectralIndexTool

from .helpers import make_s2_tif, make_sar_tif

# the metrics shape of detect_objects as produced in a real run on the harbour sample
DETECT_PAYLOAD = [
    {
        "tool": "detect_objects",
        "status": "ok",
        "summary": "Detected 172 object(s): 172 ship (confidence >= 0.25, 6 tile(s)).",
        "metrics": {
            "total": 172,
            "counts": {"ship": 172},
            "confidence_threshold": 0.25,
            "avg_confidence": 0.762,
            "avg_confidence_by_class": {"ship": 0.762},
            "tiles_processed": 6,
        },
        "limitations": [],
    }
]
SPECTRAL_PAYLOAD = [
    {
        "tool": "spectral_index",
        "status": "ok",
        "summary": (
            "NDVI (vegetation): mean 0.41, range -0.31 to 0.82. 33.33% of valid pixels have NDVI > 0.3 "
            "(vegetation), covering 18 ha."
        ),
        "metrics": {
            "index": "NDVI", "threshold": 0.3, "mean": 0.41, "median": 0.44, "min": -0.31, "max": 0.82,
            "valid_pixels": 5400, "pixels_above_threshold": 1800, "percent_above_threshold": 33.33,
            "hectares_above_threshold": 18.0, "total_hectares": 54.0,
        },
        "limitations": [],
    }
]  # fmt: skip


def issues(text: str, payload=DETECT_PAYLOAD, question: str = "") -> list[str]:
    return semantic_issues(text, payload, question)


# --- the reported defect ----------------------------------------------------------------------
def test_average_confidence_is_not_a_minimum():
    bad = "172 ships were detected with a confidence score of 0.762 or higher [detect_objects]."
    out = issues(bad)
    assert len(out) == 1 and "0.762" in out[0] and "lower bound" in out[0] and "avg" in out[0]
    assert find_violations(bad, allowed_numbers(DETECT_PAYLOAD)) == []  # the old guard alone let this through


@pytest.mark.parametrize(
    "good",
    [
        "172 ships were detected with an average confidence of 0.762 [detect_objects].",
        "The mean confidence was 0.762.",
        "Confidence averaged 0.762 across the ships.",
        "On average the confidence is 0.762.",
        "The average confidence is 0.76.",  # rounding to fewer decimals keeps the meaning
    ],
)
def test_average_phrasing_is_accepted(good):
    assert issues(good) == []


@pytest.mark.parametrize(
    "bad",
    [
        "Confidence was at least 0.762.",
        "Ships were found with confidence above 0.762.",
        "Confidence of 0.762 or more.",
        "The minimum confidence was 0.762.",
        "The highest confidence was 0.762.",
        "Confidence was below 0.762.",
        "The confidence threshold was 0.762.",
    ],
)
def test_an_average_cannot_be_restated_as_a_bound_extreme_or_threshold(bad):
    assert issues(bad), bad


# --- thresholds -------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "good",
    [
        "Only detections with confidence above 0.25 were kept.",
        "The confidence threshold is 0.25.",
        "Detections at or above a threshold of 0.25.",
        "Confidence 0.25 or higher was required.",
    ],
)
def test_threshold_may_be_used_as_a_cutoff(good):
    assert issues(good) == []


def test_threshold_cannot_be_called_an_average():
    assert issues("The average confidence was 0.25.")


def test_percent_above_threshold_is_a_percentage_not_a_threshold():
    assert roles_from_keys(["metrics", "percent_above_threshold"]) == {"percent"}
    assert roles_from_keys(["metrics", "hectares_above_threshold"]) == {"hectares"}
    assert roles_from_keys(["metrics", "pixels_above_threshold"]) == {"count"}
    assert issues("The threshold was 33.33.", SPECTRAL_PAYLOAD)


# --- counts -----------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "good",
    ["There are 172 ships.", "172 ships are in the harbour [detect_objects].", "Detected 172 objects."],
)
def test_exact_counts_are_accepted(good):
    assert issues(good) == []


@pytest.mark.parametrize(
    "bad",
    [
        "At least 172 ships are in the harbour.",
        "More than 172 ships were found.",
        "172 or more ships were found.",
        "Fewer than 172 ships were found.",
        "About 172 ships are present.",
        "Roughly 172 ships are present.",
    ],
)
def test_a_count_cannot_become_a_bound_or_an_estimate(bad):
    assert issues(bad), bad


# --- percentages and areas --------------------------------------------------------------------
def test_percent_and_hectares_must_keep_their_units():
    assert issues("33.33% of valid pixels are vegetation, covering 18 ha.", SPECTRAL_PAYLOAD) == []
    assert (
        issues("About 33% of the scene is vegetation.", SPECTRAL_PAYLOAD) == []
    )  # rounding + hedging of a measurement
    assert issues("Vegetation covers 33.33 hectares.", SPECTRAL_PAYLOAD)  # a percentage called hectares
    assert issues("Vegetation covers 18% of the scene.", SPECTRAL_PAYLOAD)  # hectares called a percentage
    assert issues("Vegetation covers 18 ha.", SPECTRAL_PAYLOAD) == []


# --- ranges and extremes ----------------------------------------------------------------------
def test_ranges_must_use_the_reported_minimum_and_maximum():
    assert issues("NDVI ranges from -0.31 to 0.82.", SPECTRAL_PAYLOAD) == []
    assert issues("Values span between -0.31 and 0.82.", SPECTRAL_PAYLOAD) == []
    assert issues("The range is -0.31 to 0.82.", SPECTRAL_PAYLOAD) == []
    assert issues("NDVI has a minimum of -0.31 and a maximum of 0.82.", SPECTRAL_PAYLOAD) == []
    assert issues("The range is 0.41 to 0.82.", SPECTRAL_PAYLOAD)  # the mean is not the lower end
    assert issues("The range is 0.44 to 0.82.", SPECTRAL_PAYLOAD)  # neither is the median
    assert issues("The minimum is 0.82.", SPECTRAL_PAYLOAD)  # the maximum called a minimum
    assert issues("The mean NDVI was 0.82.", SPECTRAL_PAYLOAD)  # the maximum called a mean


def test_a_transition_is_not_mistaken_for_a_range():
    payload = [{"tool": "detect_change", "status": "ok", "summary": "Built-up area grew from 12 ha to 20 ha.",
                "metrics": {"before_hectares": 12.0, "after_hectares": 20.0}}]  # fmt: skip
    assert issues("Built-up area grew from 12 ha to 20 ha.", payload) == []


def test_dates_are_not_mistaken_for_ranges_or_numbers():
    assert claims_in("The scene from 2025-03-01 is clear.") == []  # a date carries no numeric claim
    assert issues("The scene from 2025-03-01 is clear.") == []


# --- rounding, signs, questions -----------------------------------------------------------------
def test_rounding_and_sign_do_not_change_the_verdict():
    assert issues("The average confidence is 0.8.") == []  # 0.762 rounded to one decimal
    assert issues("The average confidence is 0.762.") == []
    assert issues("The average confidence is −0.762.") == []  # sign-insensitive, as in numcheck


def test_a_bound_stated_in_the_question_may_be_repeated():
    q = "Which ships have confidence above 0.9?"
    assert issues("No ships were found with confidence above 0.9.", DETECT_PAYLOAD, q) == []


def test_unqualified_numbers_and_unknown_numbers_are_left_to_the_grounding_guard():
    assert issues("There are 172 ships.") == []
    assert (
        issues("There are 999 ships at least.") == []
    )  # 999 is not in the results: numcheck's job, not this module's
    assert find_violations("There are 999 ships at least.", allowed_numbers(DETECT_PAYLOAD)) == ["999"]


# --- by construction: the deterministic template always passes ----------------------------------
def _template_for(result: ToolResult, tool: str) -> tuple[str, list[dict]]:
    out = StepOutcome(step=1, tool=tool, args={}, status="ok", result=result)
    return compose_template(Plan(steps=[ToolCall(tool=tool)]), [out]), results_payload([out])


def test_template_answers_from_real_tools_pass_the_meaning_check(tmp_path):
    store = get_image_store()
    s2 = store.add_file(make_s2_tif(tmp_path / "a.tif")).id
    s2_before = store.add_file(make_s2_tif(tmp_path / "b.tif", seed=5)).id
    sar = store.add_file(make_sar_tif(tmp_path / "s.tif")).id
    sar_before = store.add_file(make_sar_tif(tmp_path / "s0.tif", water_cols=(0, 12))).id
    runs = [
        ("spectral_index", SpectralIndexTool().run(s2, index="ndvi")),
        ("spectral_index", SpectralIndexTool().run(s2, index="ndwi", threshold=0.1)),
        ("detect_change", ChangeTool().run(s2, before_image_id=s2_before, index="ndvi")),
        ("map_flood_sar", FloodTool().run(sar)),
        ("map_flood_sar", FloodTool().run(sar, before_image_id=sar_before)),
    ]
    for tool, res in runs:
        text, payload = _template_for(res, tool)
        assert semantic_issues(text, payload) == [], (tool, text)
        assert semantic_issues(res.summary, payload) == [], (tool, res.summary)


def test_template_for_detection_passes():
    res = ToolResult(
        summary=DETECT_PAYLOAD[0]["summary"], metrics=DETECT_PAYLOAD[0]["metrics"],
        model_name="YOLO11-OBB", model_version="1",
    )  # fmt: skip
    text, payload = _template_for(res, "detect_objects")
    assert semantic_issues(text, payload) == []


# --- streaming behaviour inside the composer -------------------------------------------------------
@pytest.fixture
def llm(monkeypatch):
    monkeypatch.setattr(get_settings(), "use_llm_composer", True)
    monkeypatch.setattr(comp_mod, "check_available", lambda: (True, ""))

    def install(tokens):
        monkeypatch.setattr(comp_mod, "chat_stream", lambda msgs: iter(tokens))

    return install


def _detect_outcome() -> StepOutcome:
    res = ToolResult(
        summary=DETECT_PAYLOAD[0]["summary"], metrics=DETECT_PAYLOAD[0]["metrics"],
        model_name="YOLO11-OBB", model_version="1",
    )  # fmt: skip
    return StepOutcome(step=1, tool="detect_objects", args={}, status="ok", result=res)


def compose(tokens, llm):
    llm(tokens)
    events = list(
        compose_stream("how many ships?", Plan(steps=[ToolCall(tool="detect_objects")]), [_detect_outcome()])
    )
    return events, events[-1][1]


def test_misworded_average_is_replaced_by_the_template_and_never_edited(llm):
    tokens = [
        "172 ships are in the harbour. ",
        "Detected with a confidence score ",
        "of 0.762 ",
        "or higher ",
        "[detect_objects].",
    ]
    events, done = compose(tokens, llm)
    assert done.composer == "template" and "changed the meaning of a number" in (done.note or "")
    assert any(k == "replace" for k, _ in events)
    assert "or higher" not in done.text and "Detected 172 object(s)" in done.text
    assert semantic_issues(done.text, results_payload([_detect_outcome()])) == []


def test_correct_wording_is_kept_even_when_the_number_and_its_qualifier_are_split_across_tokens(llm):
    tokens = ["There are ", "172 ships ", "with an average ", "confidence of 0.", "762 ", "[detect_objects]."]
    events, done = compose(tokens, llm)
    assert done.composer == "llm", done.note
    assert "average confidence of 0.762" in done.text and not any(k == "replace" for k, _ in events)


def test_meaning_error_in_the_last_unfinished_sentence_is_caught_at_the_end(llm):
    events, done = compose(
        ["There are 172 ships, ", "at least 172 [detect_objects]"], llm
    )  # no final full stop
    assert done.composer == "template" and any(k == "replace" for k, _ in events)


def test_complete_prefix_holds_back_the_unfinished_sentence():
    assert complete_prefix("One. Two is 0.76") == "One."
    assert complete_prefix("No sentence yet 0.7") == ""
    assert complete_prefix("A 0.5 or higher.\nB") == "A 0.5 or higher.\n"


# --- the whole turn and the unchanged response contract --------------------------------------------
def test_turn_with_a_misworded_llm_answer_returns_the_template_with_the_same_event_contract(tmp_path, llm):
    image = get_image_store().add_file(make_s2_tif(tmp_path / "scene.tif"))
    mean = SpectralIndexTool().run(image.id, index="ndvi").metrics["mean"]  # a real number from the tool
    llm(["The mean NDVI was ", f"at least {mean} ", "[spectral_index]."])
    sess = create_session(image.id, None)
    events = list(run_turn(sess.id, "Compute NDVI for this scene"))
    names = [e["event"] for e in events]
    assert names[0] == "turn_started" and "answer_replace" in names and names[-1] == "answer_done"
    done = events[-1]["data"]
    assert set(done) >= {
        "turn_id",
        "answer",
        "composer",
        "composer_note",
        "numbers_grounded",
        "latency_ms",
        "composer_ms",
    }
    assert done["composer"] == "template" and done["numbers_grounded"] is True
    assert "meaning" in done["composer_note"] and "at least" not in done["answer"]
