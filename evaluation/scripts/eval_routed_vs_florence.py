"""Key experiment: the routed system (router + specialist tools) vs Florence-2 alone on the same questions.

Usage:  python evaluation/scripts/eval_routed_vs_florence.py [--qa data/india_samples/qa.jsonl] [--llm] [--limit N]
Needs a labelled QA file (create one with label_india.py). Without it the script stops - it never invents numbers.
Writes evaluation/results/routed_vs_florence.json and a chart PNG.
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
    ap.add_argument(
        "--llm",
        action="store_true",
        help="use the Ollama router (default: rule-based router, deterministic)",
    )
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if a.llm:
        os.environ["SATQUERY_USE_LLM_ROUTER"] = "true"
    if not a.qa.exists():
        print(
            f"No labelled QA file at {a.qa}.\n"
            "Put images in data/india_samples/ and create questions with:  python evaluation/scripts/label_india.py\n"
            "Nothing was written."
        )
        return 2
    rows_qa = qa_eval.load_qa(a.qa)[: a.limit]
    ids = qa_eval.register_images(rows_qa, a.qa.parent)
    from app.config import get_settings

    rows = []
    for i, qa in enumerate(rows_qa, 1):
        iid = ids[qa["image"]]
        routed = qa_eval.run_routed(iid, qa, a.llm)
        flo = qa_eval.run_florence(iid, qa)
        rows.append({"qa": qa, "routed": routed, "florence": flo})
        print(
            f"{i}/{len(rows_qa)} {qa['type']:8} truth={qa['answer']!s:6} routed={routed['pred']!s:8} florence={flo['pred']!s:8}"
        )
    r_by, f_by = qa_eval.aggregate(rows, "routed"), qa_eval.aggregate(rows, "florence")
    types = list(r_by)
    data = {
        "generated_at": now_iso(),
        "qa_file": str(a.qa.relative_to(REPO)) if a.qa.is_relative_to(REPO) else str(a.qa),
        "n_questions": len(rows),
        "router": "ollama " + get_settings().ollama_model if a.llm else "rule-based",
        "area_tolerance_percentage_points": qa_eval.AREA_TOLERANCE_PP,
        "florence_weights": "fine-tuned" if rows and rows[0]["florence"]["finetuned"] else "pretrained",
        "by_type": {
            t: {
                "routed_accuracy": r_by[t]["accuracy"],
                "florence_accuracy": f_by[t]["accuracy"],
                "n": r_by[t]["n"],
            }
            for t in types
        },
        "mean_abs_error_by_type": {
            t: {
                "routed_mae": r_by[t]["mean_abs_error"],
                "florence_mae": f_by[t]["mean_abs_error"],
            }
            for t in types
            if r_by[t]["mean_abs_error"] is not None or f_by[t]["mean_abs_error"] is not None
        },
        "systems": {
            "routed": qa_eval.overall(rows, "routed"),
            "florence_alone": qa_eval.overall(rows, "florence"),
        },
    }
    write_result("routed_vs_florence", data)
    bar_chart(
        RESULTS / "routed_vs_florence.png",
        "Routed system vs Florence-2 alone: answer accuracy",
        types,
        {
            "routed system": [r_by[t]["accuracy"] for t in types],
            "Florence-2 alone": [f_by[t]["accuracy"] for t in types],
        },
        "accuracy",
        1.05,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
