"""Composer: number grounding guard, template composer, LLM composer with a fake Ollama, orchestrator turn."""

from __future__ import annotations

import pytest
from sqlmodel import select

from app.composer import composer as comp_mod
from app.composer.composer import compose_stream
from app.composer.numcheck import (
    allowed_numbers,
    extract_numbers,
    find_violations,
    find_violations_streaming,
)
from app.composer.template import compose_template, results_payload
from app.core.orchestrator import create_session, run_turn
from app.db.models import ToolRun, Turn
from app.db.session import session_scope
from app.geo.store import get_image_store
from app.router.executor import StepOutcome
from app.router.ollama import LLMUnavailable
from app.router.plan import Plan, ToolCall
from app.tools.base import ToolResult

from .helpers import make_s2_tif


def ok(
    tool: str, summary: str, metrics: dict, finetuned: bool = False, limits: list[str] | None = None
) -> StepOutcome:
    return StepOutcome(
        step=1, tool=tool, args={}, status="ok",
        result=ToolResult(summary=summary, metrics=metrics, model_name="YOLO11-OBB (yolo11n-obb.pt)", used_finetuned=finetuned, limitations=limits or []),
    )  # fmt: skip


DETECT = ok(
    "detect_objects",
    "Detected 12 object(s): 9 ship, 3 harbor (confidence >= 0.25, 1 tile(s)).",
    {"total": 12, "counts": {"ship": 9, "harbor": 3}, "avg_confidence": 0.731},
    limits=["Pretrained YOLO11-OBB (DOTA) weights."],
)
PLAN = Plan(steps=[ToolCall(tool="detect_objects")])


# --- number extraction / guard ---------------------------------------------------------
def test_extract_numbers_ignores_citations_ids_and_list_markers():
    text = "1. Found 12 ships [detect_objects] using YOLO11-OBB on Sentinel-2 B08 data, 37.5% water, -9.0 ha, 1,234 px."
    vals = [v for v, _, _ in extract_numbers(text)]
    assert vals == [12.0, 37.5, -9.0, 1234.0]


def test_guard_accepts_exact_and_rounded_rejects_invented():
    allowed = allowed_numbers(results_payload([DETECT]), "how many ships in 2022?")
    assert find_violations("There are 12 objects: 9 ship and 3 harbor, avg confidence 0.73.", allowed) == []
    assert find_violations("Roughly 2022 was the year", allowed) == []  # number from the question
    assert find_violations("That is 75% ships", allowed) == ["75"]
    assert find_violations("There are 13 objects", allowed) == ["13"]
    assert find_violations("A net -9.0 ha loss", allowed_numbers([{"x": 9.0}])) == []  # sign-insensitive


def test_streaming_guard_waits_for_number_to_finish():
    allowed = allowed_numbers(results_payload([DETECT]))
    assert find_violations_streaming("There are 1", allowed) == []  # may become 12
    assert find_violations_streaming("There are 13 ", allowed) == ["13"]


# --- template ---------------------------------------------------------------------------
def test_template_uses_only_tool_numbers():
    text = compose_template(PLAN, [DETECT])
    assert "Detected 12 object(s)" in text and "[detect_objects, pretrained model]" in text
    assert "Limitations: Pretrained YOLO11-OBB" in text
    assert find_violations(text, allowed_numbers(results_payload([DETECT]))) == []


def test_template_reports_errors_and_unanswerable():
    err = StepOutcome(step=1, tool="spectral_index", args={}, status="error", error="NDVI needs a NIR band.")
    text = compose_template(PLAN, [err])
    assert "spectral_index could not run: NDVI needs a NIR band." in text
    un = compose_template(Plan(unanswerable="Weather cannot be seen in an image"), [])
    assert un.startswith("Weather cannot be seen in an image.") and "Try asking" in un


# --- LLM composer with a fake Ollama ----------------------------------------------------------
@pytest.fixture
def llm(monkeypatch):
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), "use_llm_composer", True)
    monkeypatch.setattr(comp_mod, "check_available", lambda: (True, ""))

    def install(tokens):
        monkeypatch.setattr(comp_mod, "chat_stream", lambda msgs: iter(tokens))

    return install


def run(outcomes=None, question="how many ships?"):
    events = list(compose_stream(question, PLAN, outcomes or [DETECT]))
    done = events[-1][1]
    streamed = "".join(p for k, p in events if k == "token")
    return events, done, streamed


def test_llm_answer_is_streamed_when_grounded(llm):
    llm(["There are ", "9 ships", " and 3 harbors", " [detect_objects]."])
    events, done, streamed = run()
    assert done.composer == "llm" and done.text == streamed
    assert done.text.startswith("There are 9 ships and 3 harbors [detect_objects].")
    assert done.text.endswith("Sources: detect_objects (pretrained model).")
    assert not any(k == "replace" for k, _ in events)


@pytest.mark.parametrize(
    "tokens",
    [
        ["There are ", "15 ", "ships."],  # invented count
        ["Ships make up ", "75", "% of objects."],  # computed percentage
        [
            "There are ",
            "9 ships",
            " and 3 harbors, ",
            "twelve",
            " in total, about 20 vessels.",
        ],  # late invention
    ],
)
def test_ungrounded_numbers_never_reach_the_final_answer(llm, tokens):
    llm(tokens)
    events, done, _ = run()
    assert done.composer == "template" and done.note
    assert find_violations(done.text, allowed_numbers(results_payload([DETECT]), "how many ships?")) == []
    assert any(k == "replace" for k, _ in events) or not any(k == "token" for k, _ in events)


def test_template_used_when_ollama_unavailable_or_fails(llm, monkeypatch):
    monkeypatch.setattr(comp_mod, "check_available", lambda: (False, "Ollama not reachable"))
    _, done, streamed = run()
    assert done.composer == "template" and "not reachable" in done.note and streamed == ""
    monkeypatch.setattr(comp_mod, "check_available", lambda: (True, ""))

    def broken(msgs):
        yield "There are 9 "
        raise LLMUnavailable("ReadTimeout")

    monkeypatch.setattr(comp_mod, "chat_stream", broken)
    events, done, _ = run()
    assert done.composer == "template" and any(k == "replace" for k, _ in events)


def test_composer_disabled_and_unanswerable_use_template():
    _, done, _ = run()
    assert done.composer == "template" and "disabled" in done.note
    events = list(compose_stream("weather?", Plan(unanswerable="Not visible in imagery."), []))
    assert events[-1][1].text.startswith("Not visible in imagery.")


# --- orchestrator end-to-end (real tool on a synthetic image) ----------------------------------------
def test_run_turn_persists_everything(tmp_path):
    image = get_image_store().add_file(make_s2_tif(tmp_path / "scene.tif"))
    sess = create_session(image.id, None)
    events = list(run_turn(sess.id, "Compute NDVI for this scene"))
    names = [e["event"] for e in events]
    assert names[0] == "turn_started" and names[1] == "plan_created"
    assert names.index("tool_started") < names.index("tool_finished") < names.index("answer_done")
    plan = next(e for e in events if e["event"] == "plan_created")["data"]
    assert plan["router"] == "fallback" and plan["steps"][0]["tool"] == "spectral_index"
    fin = next(e for e in events if e["event"] == "tool_finished")["data"]
    assert (
        fin["status"] == "ok"
        and len(fin["overlays"]) == 2
        and fin["overlays"][0]["url"].startswith("/api/overlays/")
    )
    done = next(e for e in events if e["event"] == "answer_done")["data"]
    assert done["numbers_grounded"] is True and done["composer"] == "template"
    assert "".join(e["data"]["text"] for e in events if e["event"] == "answer_token") == done["answer"]
    with session_scope() as db:
        turn = db.exec(select(Turn).where(Turn.session_id == sess.id)).one()
        runs = db.exec(select(ToolRun).where(ToolRun.turn_id == turn.id)).all()
    assert turn.status == "done" and turn.answer == done["answer"] and turn.router_used == "fallback"
    assert turn.plan["steps"][0]["tool"] == "spectral_index" and turn.latency_ms > 0
    assert len(runs) == 1 and runs[0].status == "ok" and runs[0].result["metrics"]["index"] == "NDVI"


def test_run_turn_tool_error_and_unknown_session(tmp_path):
    image = get_image_store().add_file(make_s2_tif(tmp_path / "scene.tif"))
    sess = create_session(image.id, None)
    events = list(
        run_turn(sess.id, "What changed since 2020?")
    )  # no second image -> tool error, turn still completes
    fin = next(e for e in events if e["event"] == "tool_finished")["data"]
    assert fin["status"] == "error" and "two images" in fin["error"]
    assert (
        next(e for e in events if e["event"] == "answer_done")["data"]["answer"].count("could not run") == 1
    )
    assert list(run_turn("nope", "hi"))[0]["event"] == "error"


def test_time_budget_skips_remaining_steps(tmp_path, monkeypatch):
    from app.config import get_settings

    image = get_image_store().add_file(make_s2_tif(tmp_path / "scene.tif"))
    sess = create_session(image.id, None)
    monkeypatch.setattr(get_settings(), "chat_timeout_s", -1.0)  # budget already exhausted
    events = list(run_turn(sess.id, "Compute NDVI"))
    fin = next(e for e in events if e["event"] == "tool_finished")["data"]
    assert fin["status"] == "error" and "time budget" in fin["error"]
    assert next(e for e in events if e["event"] == "answer_done")["data"]["answer"]
