"""Evaluation tooling: query-set integrity, scoring helpers, labelling CLI helpers, 'no invented numbers' behaviour."""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "evaluation" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import label_india  # noqa: E402
import qa_eval  # noqa: E402
from eval_router import score_plan, summarise  # noqa: E402

from app.router.plan import Plan, ToolCall  # noqa: E402
from app.tools.base import get_registry  # noqa: E402


def queries() -> list[dict]:
    return [
        json.loads(line)
        for line in (REPO / "evaluation" / "router_queries.jsonl").read_text(encoding="utf-8").splitlines()
    ]


def test_router_query_set_integrity():
    qs = queries()
    assert len(qs) == 200
    assert len({q["id"] for q in qs}) == 200 and len({q["question"] for q in qs}) >= 195
    assert set(Counter(q["category"] for q in qs)) == {"simple", "compound", "tricky", "unanswerable"}
    names = set(get_registry().names())
    for q in qs:
        assert q["image_kind"] in ("rgb", "multispectral", "sar")
        assert set(q["expected_tools"]) <= names
        assert bool(q["unanswerable"]) == (not q["expected_tools"])
        assert q["category"] != "unanswerable" or q["unanswerable"]


def plan_of(*tools: tuple[str, dict], unanswerable: str | None = None) -> Plan:
    return Plan(steps=[ToolCall(tool=t, args=a) for t, a in tools], unanswerable=unanswerable)


def test_score_plan_variants():
    q = {"expected_tools": ["detect_objects"], "expected_args": {"classes": ["ship"]}, "unanswerable": False}
    ok = score_plan(q, plan_of(("detect_objects", {"classes": ["ship"]})))
    assert ok == {"tool_set": True, "exact": True, "args": True, "has_args": True}
    bad_args = score_plan(q, plan_of(("detect_objects", {"classes": ["plane"]})))
    assert bad_args["tool_set"] and not bad_args["args"]
    wrong_tool = score_plan(q, plan_of(("segment_land_cover", {})))
    assert not wrong_tool["tool_set"]
    un = {"expected_tools": [], "expected_args": {}, "unanswerable": True}
    assert score_plan(un, plan_of(unanswerable="no"))["tool_set"]
    assert not score_plan(un, plan_of(("describe_scene", {})))["tool_set"]
    # same tool twice: set-accuracy is lenient, exact is not
    two = {"expected_tools": ["spectral_index", "spectral_index"], "expected_args": {}, "unanswerable": False}
    one_plan = plan_of(("spectral_index", {"index": "ndvi"}))
    s = score_plan(two, one_plan)
    assert s["tool_set"] and not s["exact"]
    rows = [{"q": q, "score": ok, "ms": 5.0}, {"q": q, "score": wrong_tool, "ms": 7.0}]
    sm = summarise(rows)
    assert sm["tool_set_accuracy"] == 0.5 and sm["mean_latency_ms"] == 6.0 and sm["n"] == 2


@pytest.mark.parametrize(
    ("text", "num"),
    [
        ("There are 12 ships", 12.0),
        ("three boats", 3.0),
        ("about 8.5%", 8.5),
        ("no ships", 0.0),
        ("lots", None),
        ("1,5", 1.5),
    ],
)
def test_parse_number(text, num):
    assert qa_eval.parse_number(text) == num


@pytest.mark.parametrize(
    ("text", "val"), [("Yes, there is", True), ("no", False), ("None visible", False), ("maybe", None)]
)
def test_parse_yes_no(text, val):
    assert qa_eval.parse_yes_no(text) is val


def test_scoring_by_type():
    count = {"type": "count", "answer": 12}
    assert qa_eval.score(count, 12.0)["correct"] and not qa_eval.score(count, 11.0)["correct"]
    assert qa_eval.score(count, 11.0)["error"] == 1.0
    assert qa_eval.score(count, None) == {"answered": False, "correct": False, "error": None}
    pres = {"type": "presence", "answer": "yes"}
    assert qa_eval.score(pres, True)["correct"] and not qa_eval.score(pres, False)["correct"]
    area = {"type": "area", "answer": 30.0}
    assert qa_eval.score(area, 38.0)["correct"] and not qa_eval.score(area, 41.0)["correct"]


def test_extract_routed_uses_tool_metrics_only():
    det = ("detect_objects", {"total": 14, "counts": {"ship": 12, "plane": 2}})
    assert qa_eval.extract_routed({"type": "count", "class": "ship"}, [det]) == 12.0
    assert qa_eval.extract_routed({"type": "count"}, [det]) == 14.0
    assert qa_eval.extract_routed({"type": "presence", "class": "bridge"}, [det]) is False
    seg = ("segment_land_cover", {"percent_by_class": {"water": 8.5}})
    assert qa_eval.extract_routed({"type": "area", "target": "water"}, [seg]) == 8.5
    assert qa_eval.extract_routed({"type": "area", "target": "forest"}, [seg]) == 0.0
    assert qa_eval.extract_routed({"type": "presence", "target": "water"}, [seg]) is True
    assert (
        qa_eval.extract_routed({"type": "count", "class": "ship"}, [seg]) is None
    )  # wrong tool -> no answer
    assert (
        qa_eval.extract_routed(
            {"type": "area", "target": "water"}, [("map_flood_sar", {"percent_water": 33.0})]
        )
        == 33.0
    )


def test_aggregate_and_overall():
    rows = []
    for truth, pred in [(10, 10.0), (5, 4.0)]:
        qa = {"type": "count", "answer": truth}
        rows.append({"qa": qa, "routed": {"score": qa_eval.score(qa, pred), "ms": 10.0}})
    agg = qa_eval.aggregate(rows, "routed")["count"]
    assert agg == {
        "accuracy": 0.5,
        "answered_rate": 1.0,
        "mean_abs_error": 0.5,
        "mean_latency_ms": 10.0,
        "n": 2,
    }
    assert qa_eval.overall(rows, "routed")["n"] == 2


def test_load_qa_validates(tmp_path):
    good = tmp_path / "qa.jsonl"
    good.write_text(
        json.dumps({"image": "a.jpg", "question": "q", "type": "count", "class": "ship", "answer": 3}) + "\n"
    )
    assert len(qa_eval.load_qa(good)) == 1
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"image": "a.jpg", "question": "q", "type": "weird", "answer": 3}) + "\n")
    with pytest.raises(ValueError):
        qa_eval.load_qa(bad)


def test_label_helpers(tmp_path):
    e = label_india.build_entry("p.jpg", "count", "ship", "12")
    assert e == {
        "image": "p.jpg",
        "question": "How many ships are there?",
        "type": "count",
        "class": "ship",
        "answer": 12,
    }
    assert label_india.build_entry("p.jpg", "presence", "bridge", "Y")["answer"] == "yes"
    a = label_india.build_entry("f.jpg", "area", "water", "8.5")
    assert a["target"] == "water" and a["answer"] == 8.5
    with pytest.raises(ValueError):
        label_india.build_entry("f.jpg", "area", "water", "180")
    with pytest.raises(ValueError):
        label_india.build_entry("f.jpg", "area", "lava", "5")
    out = tmp_path / "qa.jsonl"
    label_india.append(out, e)
    label_india.append(out, a)
    assert len(qa_eval.load_qa(out)) == 2


def test_scripts_refuse_without_labels_and_write_nothing(tmp_path):
    missing = tmp_path / "none.jsonl"
    for script in ("eval_routed_vs_florence.py", "score_india.py"):
        r = subprocess.run(
            [sys.executable, str(SCRIPTS / script), "--qa", str(missing)],
            capture_output=True,
            text=True,
            cwd=REPO,
        )
        assert r.returncode == 2 and "Nothing was written" in r.stdout
