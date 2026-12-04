"""Meaning check for numbers in a composed answer.

``numcheck`` proves that every number in an answer appears in the tool results. That is not enough: the number 0.762
(an *average* confidence) passes it even in "a confidence score of 0.762 or higher". This module checks the **role** a
sentence gives a number against the role the tools gave it.

* Facts: every number in the tool results, with the roles its metric name implies (``avg_confidence`` is an average,
  ``confidence_threshold`` a threshold, ``counts.ship`` a count, ``percent_*`` a percentage, ``*_hectares`` an area)
  or that the wording of a tool's own summary implies ("mean 0.5", "range -0.2 to 0.9", "confidence >= 0.25", "33%").
* Claims: the role the answer text gives a number, read from the words right next to it ("average", "at least",
  "or higher", "minimum", "threshold of", "between ... and ...", "%", "ha").
* A claim is rejected when the number exists in the results but **none** of its facts has a compatible role
  (an average used as a lower bound, a count used with "at least", a percentage called hectares, ...).
  Numbers with no claim are left alone; numbers that are not in the results at all are ``numcheck``'s job.

Nothing here rewrites an answer. A rejected answer is replaced as a whole by the deterministic template, which is
built from the tools' own summaries and therefore passes this check by construction.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from app.composer.numcheck import _clean

# --------------------------------------------------------------------------------------------- roles
# claim kind -> fact roles that make the claim legitimate
COMPATIBLE: dict[str, frozenset[str]] = {
    "lower": frozenset({"threshold", "min", "range_lo"}),  # "above X", "X or higher", "at least X"
    "upper": frozenset({"threshold", "max", "range_hi"}),  # "below X", "X or lower", "at most X"
    "avg": frozenset({"avg"}),
    "min": frozenset({"min", "range_lo"}),
    "max": frozenset({"max", "range_hi"}),
    "threshold": frozenset({"threshold"}),
    "percent": frozenset({"percent"}),
    "hectares": frozenset({"hectares"}),
    "range_lo": frozenset({"min", "range_lo"}),
    "range_hi": frozenset({"max", "range_hi"}),
    # hedging ("about", "roughly") is fine for measured values but changes the meaning of an exact count
    "approx": frozenset({"avg", "min", "max", "threshold", "percent", "hectares", "range_lo", "range_hi"}),
}
LABEL = {
    "lower": 'a lower bound ("or higher" / "at least" / "above")',
    "upper": 'an upper bound ("or lower" / "at most" / "below")',
    "avg": "an average",
    "min": "a minimum",
    "max": "a maximum",
    "threshold": "a threshold",
    "percent": "a percentage",
    "hectares": "an area in hectares",
    "range_lo": "the lower end of a range",
    "range_hi": "the upper end of a range",
    "approx": 'approximate ("about" / "roughly"), but it is an exact count',
}

_KEY_ROLES: list[tuple[frozenset[str], str]] = [
    (frozenset({"avg", "mean", "average", "median"}), "avg"),
    (frozenset({"min", "minimum", "lowest"}), "min"),
    (frozenset({"max", "maximum", "highest"}), "max"),
    (frozenset({"threshold", "thr", "cutoff"}), "threshold"),
    (frozenset({"percent", "pct", "percentage", "fraction", "share", "ratio", "proportion"}), "percent"),
    (frozenset({"hectares", "ha", "area"}), "hectares"),
    (
        frozenset({"total", "count", "counts", "pixels", "objects", "detections", "n", "num", "number"}),
        "count",
    ),
]
_COMPARATIVE = frozenset({"above", "below", "over", "under", "exceeding", "beyond"})


def roles_from_keys(keys: list[str]) -> set[str]:
    """Roles implied by the last metric names on the path to a number (``["metrics", "avg_confidence"]``)."""
    roles: set[str] = set()
    for key in keys[-2:]:
        toks = {t.lower() for t in re.split(r"[^A-Za-z0-9]+|(?<=[a-z])(?=[A-Z])", key) if t}
        for words, role in _KEY_ROLES:
            if toks & words:
                roles.add(role)
        if toks & _COMPARATIVE:  # "percent_above_threshold" is a percentage, not a threshold
            roles.discard("threshold")
    return roles


# --------------------------------------------------------------------------------------------- text tokens
_TOK = re.compile(r"[A-Za-z]+(?:'[a-z]+)?|[-−]?\d[\d,]*(?:\.\d+)?|%|>=|<=|≥|≤|≈|[<>~]")
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")

LOWER_PRE = ("above", "over", "exceeding", "exceeds", "at least", "more than", "greater than", "higher than",
             "no less than", "not less than", "minimum of", ">", ">=", "≥")  # fmt: skip
LOWER_POST = (
    "or higher",
    "or more",
    "or greater",
    "or above",
    "and above",
    "and over",
    "and higher",
    "and more",
)
UPPER_PRE = ("below", "under", "at most", "less than", "lower than", "fewer than", "no more than", "not more than",
             "maximum of", "up to", "<", "<=", "≤")  # fmt: skip
UPPER_POST = ("or lower", "or less", "or fewer", "or below", "and below", "and under", "and lower")
AVG_WORDS = frozenset({"average", "averages", "averaging", "avg", "mean", "median"})
MIN_WORDS = frozenset({"minimum", "min", "lowest"})
APPROX_WORDS = frozenset(
    {"about", "around", "roughly", "approximately", "approx", "nearly", "almost", "circa", "≈", "~"}
)
MAX_WORDS = frozenset({"maximum", "max", "highest"})
THRESHOLD_WORDS = frozenset({"threshold", "cutoff", "cut-off"})
RANGE_WORDS = frozenset({"range", "ranging", "ranges", "spanning", "spans", "between", "varies", "varying"})


@dataclass
class Claim:
    value: float
    dec: int
    raw: str
    kinds: set[str] = field(default_factory=set)


def _num(tok: str) -> tuple[float, int] | None:
    body = tok.replace(",", "").replace("−", "-")
    try:
        v = float(body)
    except ValueError:
        return None
    return v, (len(body.split(".")[1]) if "." in body else 0)


def _is_num(tok: str) -> bool:
    return _num(tok) is not None and bool(re.match(r"[-−]?\d", tok))


def _joined(toks: list[str]) -> str:
    return " ".join(t.lower() for t in toks)


def claims_in(text: str) -> list[Claim]:
    """Numbers in ``text`` with the role(s) the surrounding words give them."""
    out: list[Claim] = []
    text = _DATE.sub(" DATE ", _clean(text))
    text = re.sub(r"(?<=\d)\s*[–—-]\s*(?=\d)", " to ", text)  # "0.2-0.9" reads as a range
    for sentence in _SENTENCE.split(text):
        toks = _TOK.findall(sentence)
        for i, tok in enumerate(toks):
            parsed = _num(tok) if _is_num(tok) else None
            if parsed is None:
                continue
            before, after = toks[max(0, i - 4) : i], toks[i + 1 : i + 4]
            for j in range(
                len(before) - 1, -1, -1
            ):  # a qualifier belongs to the nearest number: stop at the previous one
                if _is_num(before[j]):
                    before = before[j + 1 :]
                    break
            claim = Claim(parsed[0], parsed[1], tok)
            pre2, pre1 = _joined(before[-2:]), _joined(before[-1:])
            post2 = _joined(after[:2])
            if any(pre2.endswith(p) or pre1 == p for p in LOWER_PRE) or any(
                post2.startswith(p) for p in LOWER_POST
            ):
                claim.kinds.add("lower")
            if any(pre2.endswith(p) or pre1 == p for p in UPPER_PRE) or any(
                post2.startswith(p) for p in UPPER_POST
            ):
                claim.kinds.add("upper")
            if {t.lower() for t in before[-3:]} & AVG_WORDS or (
                after and after[0].lower() in {"on"} and "average" in post2
            ):
                claim.kinds.add("avg")
            if {t.lower() for t in before[-2:]} & APPROX_WORDS:
                claim.kinds.add("approx")
            if {t.lower() for t in before[-4:]} & MIN_WORDS:
                claim.kinds.add("min")
            if {t.lower() for t in before[-4:]} & MAX_WORDS:
                claim.kinds.add("max")
            if {t.lower() for t in before[-3:]} & THRESHOLD_WORDS:
                claim.kinds.add("threshold")
            if after and after[0].lower() in {"%", "percent", "per"}:
                claim.kinds.add("percent")
            if after and after[0].lower() in {"ha", "hectare", "hectares"}:
                claim.kinds.add("hectares")
            # "range -0.2 to 0.9", "between 0.2 and 0.9": the number before / after the joining word
            if len(after) >= 2 and after[0].lower() in {"to", "and"} and _is_num(after[1]):
                lead = {t.lower() for t in toks[max(0, i - 3) : i]}
                if lead & RANGE_WORDS:
                    claim.kinds.add("range_lo")
            if len(before) >= 2 and before[-1].lower() in {"to", "and"} and _is_num(before[-2]):
                lead = {t.lower() for t in toks[max(0, i - 5) : i - 1]}
                if lead & RANGE_WORDS:
                    claim.kinds.add("range_hi")
            out.append(claim)
    return out


# --------------------------------------------------------------------------------------------- facts
@dataclass
class Fact:
    value: float
    roles: set[str]


_KIND_TO_ROLES = {
    "lower": {"threshold"}, "upper": {"threshold"}, "avg": {"avg"}, "min": {"min"}, "max": {"max"},
    "threshold": {"threshold"}, "percent": {"percent"}, "hectares": {"hectares"},
    "range_lo": {"range_lo", "min"}, "range_hi": {"range_hi", "max"}, "approx": set(),
}  # fmt: skip


def _text_facts(text: str) -> list[Fact]:
    facts = []
    for c in claims_in(text):
        roles: set[str] = set()
        for k in c.kinds:
            roles |= _KIND_TO_ROLES[k]
        facts.append(Fact(c.value, roles))
    return facts


def facts_from(value: Any, path: tuple[str, ...] = ()) -> list[Fact]:
    """Facts for every number in a nested tool-result structure."""
    if isinstance(value, bool) or value is None:
        return []
    if isinstance(value, int | float):
        return [Fact(float(value), roles_from_keys(list(path)))]
    if isinstance(value, str):
        return _text_facts(value)
    if isinstance(value, dict):
        return [f for k, v in value.items() for f in facts_from(v, (*path, str(k)))]
    if isinstance(value, list | tuple):
        return [f for v in value for f in facts_from(v, path)]
    return []


def _same(fact: float, claim: Claim) -> bool:
    a, x = abs(fact), abs(claim.value)
    return abs(a - x) < 1e-9 or abs(round(a, claim.dec) - x) < 1e-9


def semantic_issues(
    text: str, payload: list[dict[str, Any]], question: str = "", facts: list[Fact] | None = None
) -> list[str]:
    """Human-readable problems where a number's described role contradicts the tool results ([] = consistent).

    ``facts`` may be passed in (``facts_from(payload) + facts_from(question)``) to avoid rebuilding them per call.
    """
    if facts is None:
        facts = facts_from(payload) + _text_facts(question)
    issues: list[str] = []
    claims = claims_in(text)
    for c in claims:
        matches = [f for f in facts if _same(f.value, c)]
        if not matches:
            continue  # not in the results at all: numcheck reports that
        for kind in sorted(c.kinds):
            if not any(f.roles & COMPATIBLE[kind] for f in matches):
                have = sorted({r for f in matches for r in f.roles}) or ["a plain value"]
                issues.append(
                    f"{c.raw} is described as {LABEL[kind]}, but the tools report it as {', '.join(have)}"
                )
    lo = [c for c in claims if "range_lo" in c.kinds]
    hi = [c for c in claims if "range_hi" in c.kinds]
    for a, b in zip(lo, hi, strict=False):
        if a.value > b.value:
            issues.append(f"the range {a.raw} to {b.raw} is reversed")
    return issues


def complete_prefix(text: str) -> str:
    """The part of a streamed answer made of finished sentences (words after a number are still unknown)."""
    cut = max((m.end() for m in re.finditer(r"[.!?](?=\s)|\n", text)), default=0)
    return text[:cut]
