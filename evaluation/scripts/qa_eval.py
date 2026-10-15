"""Question-answer evaluation machinery (counting / presence / area): routed system vs Florence-2 alone.

QA file format (JSONL), one object per line - created with label_india.py:
  {"image": "harbour_01.jpg", "question": "How many ships are there?", "type": "count",    "class": "ship",  "answer": 12}
  {"image": "harbour_01.jpg", "question": "Is there a bridge?",       "type": "presence", "class": "bridge","answer": "no"}
  {"image": "farm_03.jpg",    "question": "What percentage of the image is water?", "type": "area", "target": "water", "answer": 8.5}
``image`` is relative to the QA file. Area answers are percentages of the image (0-100).
"""

from __future__ import annotations

import json
import re
import statistics
import time
from pathlib import Path
from typing import Any

QTYPES = ("count", "presence", "area")
AREA_TOLERANCE_PP = 10.0  # an area answer counts as correct within +/- 10 percentage points

_WORDS = {
    w: i
    for i, w in enumerate(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
            "twenty",
        ]
    )
}


def load_qa(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for i, r in enumerate(rows, 1):
        if r.get("type") not in QTYPES or "image" not in r or "question" not in r or "answer" not in r:
            raise ValueError(f"{path}:{i}: each line needs image, question, type in {QTYPES}, answer")
    return rows


def parse_number(text: str) -> float | None:
    """First number in free text (digits, or number words up to twenty); 'no'/'none' -> 0."""
    t = text.lower()
    m = re.search(r"-?\d+(?:[.,]\d+)?", t)
    if m:
        return float(m.group(0).replace(",", "."))
    for w, v in _WORDS.items():
        if re.search(rf"\b{w}\b", t):
            return float(v)
    if re.search(r"\b(no|none|nothing)\b", t):
        return 0.0
    return None


def parse_yes_no(text: str) -> bool | None:
    t = text.lower().strip()
    if re.match(r"^(yes|yeah|yep|true|present)\b", t):
        return True
    if re.match(r"^(no|nope|false|none|absent)\b", t):
        return False
    return None


def truth_value(qa: dict[str, Any]) -> float | bool:
    if qa["type"] == "presence":
        return str(qa["answer"]).strip().lower() in ("yes", "true", "1", "y")
    return float(qa["answer"])


def extract_routed(qa: dict[str, Any], results: list[tuple[str, dict[str, Any]]]) -> float | bool | None:
    """Pull the answer out of tool *metrics* (never from generated text). ``results`` = [(tool, metrics)]."""
    by_tool = {t: m for t, m in results}
    cls, target = qa.get("class"), qa.get("target")
    if "detect_objects" in by_tool and (qa["type"] == "count" or (qa["type"] == "presence" and cls)):
        m = by_tool["detect_objects"]
        n = float(m["counts"].get(cls, 0)) if cls else float(m["total"])
        return n if qa["type"] == "count" else n > 0
    area = None
    if "segment_land_cover" in by_tool:
        area = by_tool["segment_land_cover"].get("percent_by_class", {}).get(target)
        area = 0.0 if area is None and target else area
    elif "spectral_index" in by_tool:
        area = by_tool["spectral_index"].get("percent_above_threshold")
    elif "map_flood_sar" in by_tool:
        area = by_tool["map_flood_sar"].get("percent_water")
    if area is None:
        return None
    if qa["type"] == "area":
        return float(area)
    if qa["type"] == "presence":
        return float(area) >= 1.0
    return None


def extract_florence(qa: dict[str, Any], text: str) -> float | bool | None:
    if qa["type"] == "presence":
        return parse_yes_no(text)
    return parse_number(text)


def score(qa: dict[str, Any], pred: float | bool | None) -> dict[str, Any]:
    truth = truth_value(qa)
    if pred is None:
        return {"answered": False, "correct": False, "error": None}
    if qa["type"] == "presence":
        return {"answered": True, "correct": bool(pred) == bool(truth), "error": None}
    err = abs(float(pred) - float(truth))
    ok = err < 1e-9 if qa["type"] == "count" else err <= AREA_TOLERANCE_PP
    return {"answered": True, "correct": ok, "error": err}


def aggregate(rows: list[dict[str, Any]], system: str) -> dict[str, dict[str, Any]]:
    """Per question type: accuracy, answered rate, mean absolute error, mean latency."""
    out: dict[str, dict[str, Any]] = {}
    for t in QTYPES:
        sub = [r for r in rows if r["qa"]["type"] == t]
        if not sub:
            continue
        errs = [r[system]["score"]["error"] for r in sub if r[system]["score"]["error"] is not None]
        out[t] = {
            "accuracy": sum(r[system]["score"]["correct"] for r in sub) / len(sub),
            "answered_rate": sum(r[system]["score"]["answered"] for r in sub) / len(sub),
            "mean_abs_error": statistics.fmean(errs) if errs else None,
            "mean_latency_ms": statistics.fmean(r[system]["ms"] for r in sub),
            "n": len(sub),
        }
    return out


def overall(rows: list[dict[str, Any]], system: str) -> dict[str, Any]:
    return {
        "accuracy": sum(r[system]["score"]["correct"] for r in rows) / len(rows),
        "mean_latency_ms": statistics.fmean(r[system]["ms"] for r in rows),
        "n": len(rows),
    }


# ----------------------------------------------------------------------------- runners (use the real app)
def run_routed(image_id: str, qa: dict[str, Any], use_llm: bool) -> dict[str, Any]:
    from app.geo.store import get_image_store
    from app.router.executor import execute_plan
    from app.router.fallback import fallback_plan
    from app.router.llm_router import route
    from app.router.plan import RouteContext
    from app.tools.base import get_registry

    info = get_image_store().require(image_id)
    ctx = RouteContext(image=info)
    reg = get_registry()
    t0 = time.perf_counter()
    plan = route(qa["question"], ctx, reg) if use_llm else fallback_plan(qa["question"], ctx)
    results = [
        (o.tool, o.result.metrics)
        for o in execute_plan(plan, image_id, None, reg)
        if o.status == "ok" and o.result
    ]
    ms = (time.perf_counter() - t0) * 1000
    pred = extract_routed(qa, results)
    return {
        "tools": [s.tool for s in plan.steps],
        "pred": pred,
        "ms": ms,
        "score": score(qa, pred),
    }


def run_florence(image_id: str, qa: dict[str, Any]) -> dict[str, Any]:
    from app.core.model_manager import get_model_manager
    from app.geo.store import get_image_store
    from app.tools.base import get_registry
    from app.tools.florence import MODEL_KEY, _scene_rgb

    get_registry()
    info = get_image_store().require(image_id)
    lm = get_model_manager().get(MODEL_KEY)
    rgb, _ = _scene_rgb(info)
    t0 = time.perf_counter()
    text = lm.obj.text(lm.obj.generate(qa["question"], rgb, 32))
    ms = (time.perf_counter() - t0) * 1000
    pred = extract_florence(qa, text)
    return {
        "text": text,
        "pred": pred,
        "ms": ms,
        "score": score(qa, pred),
        "finetuned": lm.finetuned,
    }


def register_images(qa_rows: list[dict[str, Any]], base: Path) -> dict[str, str]:
    from app.db.session import init_db
    from app.geo.store import get_image_store

    init_db()
    ids: dict[str, str] = {}
    store = get_image_store()
    for r in qa_rows:
        if r["image"] not in ids:
            ids[r["image"]] = store.add_file(base / r["image"], copy=False).id
    return ids
