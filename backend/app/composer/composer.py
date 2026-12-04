"""LLM composer: writes the answer ONLY from tool results; numbers are verified; template fallback."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass

from app.composer.numcheck import allowed_numbers, find_violations, find_violations_streaming
from app.composer.semantics import complete_prefix, facts_from, semantic_issues
from app.composer.template import compose_template, results_payload
from app.config import get_settings
from app.core.logging import get_logger
from app.router.executor import StepOutcome
from app.router.ollama import LLMUnavailable, chat_stream, check_available
from app.router.plan import Plan

log = get_logger("composer")

SYSTEM = """You write the final answer for a remote-sensing assistant. You are given the user's question and the
TOOL RESULTS (JSON) produced by specialist tools. Rules:
1. Use ONLY facts and numbers from the tool results. Copy every number EXACTLY as written (same digits and units).
   Never compute, round, convert, add, subtract, average or estimate numbers yourself. If a number you want is not
   in the results, leave it out.
2. After each fact, cite the tool that produced it in square brackets, e.g. [detect_objects].
3. If a tool has status "error", say briefly that it could not run and why (copy its error message), and do not guess its result.
4. Mention important limitations (e.g. pretrained model, coarse resolution, not georeferenced).
5. Be concise: at most 5 sentences, plain text, no lists, no headings. Do not number items.
6. Answer the question directly first, then give supporting details.
7. Keep the MEANING of each number. A value named avg_*, mean or median is an AVERAGE: say "average" and never "at least",
   "or higher", "above" or "minimum" about it. A value named *_threshold is a cut-off setting, not a measured result.
   Counts are exact: never write "at least", "about" or "more than" before a count. min and max values are the lowest and
   highest measured values. Percent values are percentages, hectares values are areas. When unsure how to phrase a number,
   copy the wording of the tool's own summary."""


@dataclass
class Composition:
    text: str
    composer: str  # llm | template
    note: str | None = None  # why the template was used
    verified: bool = True


def _messages(question: str, payload: list[dict]) -> list[dict[str, str]]:
    user = f"QUESTION: {question}\n\nTOOL RESULTS:\n{json.dumps(payload, ensure_ascii=False)}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def _sources_footer(outcomes: list[StepOutcome]) -> str:
    """Deterministic provenance line (tool names + weights badge); adds no numbers."""
    parts = []
    for o in outcomes:
        if o.status == "ok" and o.result is not None:
            parts.append(f"{o.tool} ({'fine-tuned' if o.result.used_finetuned else 'pretrained'} model)")
        else:
            parts.append(f"{o.tool} (failed)")
    return "\n\nSources: " + ", ".join(parts) + "." if parts else ""


def compose_stream(
    question: str, plan: Plan, outcomes: list[StepOutcome]
) -> Iterator[tuple[str, str | Composition]]:
    """Yield ``("token", text)`` while the LLM writes, then ``("done", Composition)``.

    If the LLM is unavailable or writes a number that no tool produced, a ``("replace", text)`` item may
    precede ``done`` and the template answer is used instead.
    """
    payload = results_payload(outcomes)
    template = compose_template(plan, outcomes)
    s = get_settings()

    def fallback(reason: str, replace: bool) -> Iterator[tuple[str, str | Composition]]:
        if replace:
            yield "replace", template
        yield "done", Composition(template, "template", reason)

    if plan.unanswerable or not outcomes:
        yield from fallback("no tool results to summarise", False)
        return
    if not s.use_llm_composer:
        yield from fallback("LLM composer disabled in settings", False)
        return
    ok, why = check_available()
    if not ok:
        yield from fallback(why, False)
        return

    allowed = allowed_numbers(payload, question)
    facts = facts_from(payload) + facts_from(question)
    text = ""
    try:
        for tok in chat_stream(_messages(question, payload)):
            text += tok
            if find_violations_streaming(text, allowed):
                log.warning(
                    "composer wrote an ungrounded number; using template", extra={"partial": text[-80:]}
                )
                yield from fallback("LLM wrote a number that no tool produced", bool(text))
                return
            # meaning check on finished sentences only (the words after a number decide what it claims)
            if issues := semantic_issues(complete_prefix(text), payload, question, facts):
                log.warning(
                    "composer changed the meaning of a number; using template", extra={"issue": issues[0]}
                )
                yield from fallback(f"LLM changed the meaning of a number: {issues[0]}", bool(text))
                return
            yield "token", tok
    except LLMUnavailable as exc:
        yield from fallback(f"Ollama call failed: {exc}", bool(text))
        return
    text = text.strip()
    bad = find_violations(text, allowed)
    if bad or not text:
        yield from fallback("LLM output failed verification" if bad else "LLM returned an empty answer", True)
        return
    if issues := semantic_issues(text, payload, question, facts):
        yield from fallback(f"LLM changed the meaning of a number: {issues[0]}", True)
        return
    footer = _sources_footer(outcomes)
    if footer:
        yield "token", footer
        text += footer
    yield "done", Composition(text, "llm")
