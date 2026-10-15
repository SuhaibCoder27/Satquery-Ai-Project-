"""Score the routed system on the India test set (labelled with label_india.py).

Usage:  python evaluation/scripts/score_india.py [--qa data/india_samples/qa.jsonl] [--llm] [--limit N]
Writes evaluation/results/india_scores.json (per question type: accuracy, answered rate, MAE, latency).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import qa_eval
from common import REPO, RESULTS, bar_chart, now_iso, write_result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", type=Path, default=REPO / "data" / "india_samples" / "qa.jsonl")
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if a.llm:
        os.environ["SATQUERY_USE_LLM_ROUTER"] = "true"
    if not a.qa.exists():
        print(
            f"No labelled QA file at {a.qa}. Create one with: python evaluation/scripts/label_india.py\nNothing was written."
        )
        return 2
    qa_rows = qa_eval.load_qa(a.qa)[: a.limit]
    ids = qa_eval.register_images(qa_rows, a.qa.parent)
    rows = []
    for i, qa in enumerate(qa_rows, 1):
        res = qa_eval.run_routed(ids[qa["image"]], qa, a.llm)
        rows.append({"qa": qa, "routed": res})
        print(
            f"{i}/{len(qa_rows)} {qa['type']:8} truth={qa['answer']!s:6} pred={res['pred']!s:8} tools={res['tools']}"
        )
    by = qa_eval.aggregate(rows, "routed")
    write_result(
        "india_scores",
        {
            "generated_at": now_iso(),
            "qa_file": str(a.qa),
            "n_images": len(ids),
            "n_questions": len(rows),
            "router": "ollama" if a.llm else "rule-based",
            "area_tolerance_percentage_points": qa_eval.AREA_TOLERANCE_PP,
            "by_type": by,
            "systems": {"routed": qa_eval.overall(rows, "routed")},
        },
    )
    bar_chart(
        RESULTS / "india_scores.png",
        "India test set: routed system accuracy by question type",
        list(by),
        {"accuracy": [by[t]["accuracy"] for t in by]},
        "accuracy",
        1.05,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
