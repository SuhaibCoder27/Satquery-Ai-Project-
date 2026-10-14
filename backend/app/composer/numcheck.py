"""Grounding guard: every number in a composed answer must come from a tool result (or the question)."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

_ID_RE = re.compile(r"\b[A-Za-z]+[-_]?\d+(?:\.\d+)?[A-Za-z0-9-]*")  # YOLO11-OBB, B08, Sentinel-2, qwen2.5
_CITE_RE = re.compile(r"\[[^\]]*\]")
_LIST_RE = re.compile(r"(?m)^\s*\d+[.)]\s+")
_NUM_RE = re.compile(r"(?<![\w.])[-−]?\d[\d,]*(?:\.\d+)?")


def _clean(text: str) -> str:
    text = _CITE_RE.sub(" ", text)
    text = _LIST_RE.sub("", text)
    return _ID_RE.sub(" ", text)


def extract_numbers(text: str) -> list[tuple[float, int, str]]:
    """(value, decimals, raw) for each number in ``text`` (citations, list markers, identifiers ignored)."""
    out: list[tuple[float, int, str]] = []
    for m in _NUM_RE.finditer(_clean(text)):
        raw = m.group(0)
        body = raw.replace(",", "").replace("−", "-")
        try:
            val = float(body)
        except ValueError:
            continue
        dec = len(body.split(".")[1]) if "." in body else 0
        out.append((val, dec, raw))
    return out


def numbers_in_value(value: Any) -> Iterable[float]:
    """All numeric leaves of a nested structure plus numbers embedded in its strings."""
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, int | float):
        yield float(value)
    elif isinstance(value, str):
        for v, _, _ in extract_numbers(value):
            yield v
    elif isinstance(value, dict):
        for v in value.values():
            yield from numbers_in_value(v)
    elif isinstance(value, list | tuple):
        for v in value:
            yield from numbers_in_value(v)


def allowed_numbers(results: list[dict[str, Any]], question: str = "") -> set[float]:
    allowed: set[float] = set()
    for r in results:
        allowed.update(numbers_in_value(r))
    allowed.update(v for v, _, _ in extract_numbers(question))
    return allowed


def _matches(x: float, dec: int, allowed: set[float]) -> bool:
    ax = abs(x)
    for a in allowed:
        aa = abs(a)
        if abs(aa - ax) < 1e-9 or abs(round(aa, dec) - ax) < 1e-9:
            return True
    return False


def find_violations(text: str, allowed: set[float]) -> list[str]:
    """Raw number strings in ``text`` that do not appear (exactly or rounded) in ``allowed``."""
    return [raw for v, d, raw in extract_numbers(text) if not _matches(v, d, allowed)]


def find_violations_streaming(partial: str, allowed: set[float]) -> list[str]:
    """Like ``find_violations`` but ignores a number still being typed at the end of ``partial``."""
    if partial and (partial[-1].isdigit() or partial[-1] in ".,-"):
        partial = re.sub(r"[-−]?\d[\d,]*\.?\d*$", "", partial)
    return find_violations(partial, allowed)
