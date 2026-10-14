"""Deterministic template composer (fallback). Uses only tool summaries, so numbers are always grounded."""

from __future__ import annotations

from typing import Any

from app.router.executor import StepOutcome
from app.router.plan import Plan

HELP = (
    "Try asking about objects to count (ships, planes, vehicles), land-cover areas, vegetation / water / built-up "
    "indices, changes between two images, or flooding on a SAR image."
)


def results_payload(outcomes: list[StepOutcome]) -> list[dict[str, Any]]:
    """Structured tool results as given to the LLM composer and to the number guard."""
    rows: list[dict[str, Any]] = []
    for o in outcomes:
        if o.status == "ok" and o.result is not None:
            r = o.result
            rows.append(
                {
                    "tool": o.tool,
                    "status": "ok",
                    "summary": r.summary,
                    "metrics": r.metrics,
                    "limitations": r.limitations,
                    "model": r.model_name,
                    "weights": "fine-tuned" if r.used_finetuned else "pretrained",
                    "overlay_layers": [ov.label for ov in r.overlays],
                }
            )
        else:
            rows.append({"tool": o.tool, "status": "error", "error": o.error or "unknown error"})
    return rows


def _sentence(text: str) -> str:
    text = text.strip()
    return text if not text or text[-1] in ".!?)" else text + "."


def compose_template(plan: Plan, outcomes: list[StepOutcome]) -> str:
    if plan.unanswerable:
        return f"{_sentence(plan.unanswerable)} {HELP}"
    parts: list[str] = []
    notes: list[str] = []
    for o in outcomes:
        if o.status == "ok" and o.result is not None:
            r = o.result
            badge = "fine-tuned model" if r.used_finetuned else "pretrained model"
            parts.append(f"{_sentence(r.summary)} [{o.tool}, {badge}]")
            for lim in r.limitations:
                if lim not in notes:
                    notes.append(lim)
        else:
            parts.append(f"{o.tool} could not run: {_sentence(o.error or 'unknown error')} [{o.tool}]")
    if not parts:
        return "No analysis could be run for this question. " + HELP
    text = "\n\n".join(parts)
    if notes:
        text += "\n\nLimitations: " + " ".join(_sentence(n) for n in notes[:3])
    return text
