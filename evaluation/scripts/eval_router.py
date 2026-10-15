"""Tool-selection accuracy of the LLM router vs the rule-based fallback on evaluation/router_queries.jsonl.

Usage:  python evaluation/scripts/eval_router.py [--limit N] [--no-llm]
Needs Ollama running with the configured model for the LLM system (otherwise only the rules are scored and
the result file says so). Writes evaluation/results/router_accuracy.json and a chart PNG.
"""

from __future__ import annotations

import argparse
import os
import statistics
import time
from typing import Any

import common  # noqa: F401  (sets sys.path)
from common import (
    REPO,
    RESULTS,
    bar_chart,
    load_jsonl,
    now_iso,
    synthetic_info,
    write_result,
)


def score_plan(q: dict[str, Any], plan: Any) -> dict[str, bool]:
    pred = sorted(s.tool for s in plan.steps)
    exp = sorted(q["expected_tools"])
    unans_ok = bool(plan.unanswerable) == bool(q["unanswerable"])
    tool_set = set(pred) == set(exp) and unans_ok
    exact = pred == exp and unans_ok
    args_ok = True
    ea = q.get("expected_args") or {}
    if ea and tool_set:
        if "index" in ea:
            got = {s.args.get("index") for s in plan.steps if s.tool in ("spectral_index", "detect_change")}
            args_ok &= ea["index"] in got
        if ea.get("classes"):
            got_c = {c for s in plan.steps if s.tool == "detect_objects" for c in s.args.get("classes", [])}
            seg_c = {
                c for s in plan.steps if s.tool == "segment_land_cover" for c in s.args.get("classes", [])
            }
            args_ok &= set(ea["classes"]) == (got_c or seg_c)
    return {
        "tool_set": tool_set,
        "exact": exact,
        "args": args_ok if ea else True,
        "has_args": bool(ea and tool_set),
    }


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    arg_rows = [r for r in rows if r["score"]["has_args"]]
    un = [r for r in rows if r["q"]["unanswerable"]]
    return {
        "tool_set_accuracy": round(sum(r["score"]["tool_set"] for r in rows) / n, 4),
        "exact_plan_accuracy": round(sum(r["score"]["exact"] for r in rows) / n, 4),
        "args_accuracy": round(sum(r["score"]["args"] for r in arg_rows) / len(arg_rows), 4)
        if arg_rows
        else None,
        "unanswerable_accuracy": round(sum(r["score"]["tool_set"] for r in un) / len(un), 4) if un else None,
        "mean_latency_ms": round(statistics.fmean(r["ms"] for r in rows), 1),
        "n": n,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only the first N queries (quick check)")
    ap.add_argument("--no-llm", action="store_true", help="score only the rule-based fallback")
    a = ap.parse_args()
    os.environ["SATQUERY_USE_LLM_ROUTER"] = "true"

    from app.config import get_settings
    from app.router.fallback import fallback_plan
    from app.router.llm_router import route
    from app.router.ollama import check_available
    from app.router.plan import RouteContext
    from app.tools.base import get_registry

    queries = load_jsonl(REPO / "evaluation" / "router_queries.jsonl")[: a.limit]
    registry = get_registry()
    settings = get_settings()
    llm_ok, why = (False, "skipped (--no-llm)") if a.no_llm else check_available(force=True)
    print(f"{len(queries)} queries | LLM router: {'available' if llm_ok else 'NOT available: ' + why}")

    systems: dict[str, list[dict[str, Any]]] = {"rule_fallback": []}
    if llm_ok:
        systems["llm_router"] = []
    fallbacks_in_llm = 0
    for i, q in enumerate(queries, 1):
        info = synthetic_info(q["image_kind"])
        ctx = RouteContext(
            image=info,
            before_image=synthetic_info(q["image_kind"]) if q["has_second_image"] else None,
        )
        t0 = time.perf_counter()
        plan = fallback_plan(q["question"], ctx)
        ms = (time.perf_counter() - t0) * 1000
        systems["rule_fallback"].append({"q": q, "plan": plan, "ms": ms, "score": score_plan(q, plan)})
        if llm_ok:
            t0 = time.perf_counter()
            plan = route(q["question"], ctx, registry)
            ms = (time.perf_counter() - t0) * 1000
            if plan.source == "fallback":
                fallbacks_in_llm += 1
            systems["llm_router"].append({"q": q, "plan": plan, "ms": ms, "score": score_plan(q, plan)})
        if i % 10 == 0:
            print(f"  {i}/{len(queries)}")

    out_systems = {name: summarise(rows) for name, rows in systems.items()}
    if llm_ok:
        out_systems["llm_router"]["fell_back_to_rules"] = fallbacks_in_llm
    cats = sorted({q["category"] for q in queries})
    by_cat: dict[str, dict[str, Any]] = {}
    for c in cats:
        entry: dict[str, Any] = {"n": sum(q["category"] == c for q in queries)}
        for name, rows in systems.items():
            sub = [r for r in rows if r["q"]["category"] == c]
            entry[f"{name}_accuracy"] = round(sum(r["score"]["tool_set"] for r in sub) / len(sub), 4)
        by_cat[c] = entry
    failures = {
        name: [
            {"id": r["q"]["id"], "question": r["q"]["question"], "expected": r["q"]["expected_tools"] or "unanswerable",
             "predicted": [s.tool for s in r["plan"].steps] or ("unanswerable" if r["plan"].unanswerable else [])}
            for r in rows if not r["score"]["tool_set"]
        ][:40]
        for name, rows in systems.items()
    }  # fmt: skip
    write_result(
        "router_accuracy",
        {
            "generated_at": now_iso(),
            "n_queries": len(queries),
            "router_model": settings.ollama_model if llm_ok else None,
            "llm_router_status": "evaluated" if llm_ok else f"not evaluated: {why}",
            "labels": "authored by the project team (evaluation/scripts/build_router_queries.py), not by either router",
            "systems": out_systems,
            "by_category": by_cat,
            "failures": failures,
        },
    )
    series = {n.replace("_", " "): [by_cat[c][f"{n}_accuracy"] for c in cats] for n in systems}
    bar_chart(
        RESULTS / "router_accuracy_by_category.png",
        "Tool-selection accuracy by question category",
        cats,
        series,
        "accuracy",
        1.05,
    )
    for name, s in out_systems.items():
        print(name, s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
