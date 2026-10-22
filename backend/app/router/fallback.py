"""Rule-based router (keywords + regex). Used when Ollama is unavailable, slow or returns invalid JSON.

It handles compound questions by splitting into clauses and merging the intents found.
"""

from __future__ import annotations

import re
from typing import Any

from app.router.plan import Plan, RouteContext, ToolCall
from app.tools.vocab import DOTA_CLASSES, LANDCOVER_SYNONYMS, OBJECT_SYNONYMS

_UNANSWERABLE = re.compile(
    r"\b(weather|forecast|tomorrow|next (year|month|week)|predict|will (it|the)|population|how many people|"
    r"who (owns|built|lives)|price|cost|worth|legal|ownership|name of the|what year was|when was this|"
    r"gdp|revenue|salary|income|election|temperature|rainfall (next|tomorrow)|"
    r"owner|mayor|language|tourists?|visitors?|drinkable|safe (to|for)|how old|age of|who is|"
    r"(in|by) (20[3-9]\d|2[1-9]\d\d)|look like in)\b",
    re.I,
)
_COUNT = re.compile(r"\b(how many|count|number of|total number|tally|enumerate)\b", re.I)
_DETECT_VERB = re.compile(
    r"\b(detect|find|locate|where (is|are)|show (me )?(all )?(the )?|identify|spot)\b", re.I
)
_AREA = re.compile(
    r"\b(how much|percent|percentage|proportion|fraction|share|(total |surface |land )?area (of|covered)|"
    r"(built-?up|water|forest|green|farm\w*|crop\w*|urban) areas?|hectares?|ha|coverage|covered|extent|"
    r"acres?|square (km|metres|meters)|sq\.? ?km|land cover|land use|composition|breakdown)\b",
    re.I,
)
_CHANGE = re.compile(
    r"\b(change[sd]?|since|compared|comparison|compare|before and after|between|growth|grew|grown|expansion|expanded|"
    r"expand|shrunk|shrink|lost|loss|gain(ed)?|new construction|newly|deforest\w*|urbani[sz]ation|difference|"
    r"increase[sd]?|decrease[sd]?|receded|recede)\b",
    re.I,
)
_TEMPORAL = re.compile(
    r"\b(since|before|after|compared|change[sd]?|over time|earlier|previous(ly)?|last (year|month)|(19|20)\d\d)\b",
    re.I,
)
_FLOOD = re.compile(r"\b(flood\w*|inundat\w*|submerg\w*|overflow\w*|waterlog\w*|deluge)\b", re.I)
_DESCRIBE = re.compile(
    r"\b(describe|description|caption|what (is|does|do) (this|the) (image|picture|scene|photo|area|place|region)|"
    r"what('s| is) (in|shown|visible|on)|overview|summari[sz]e|tell me about|what kind of|what type of)\b",
    re.I,
)
_INDEX_WORDS = {
    "ndvi": re.compile(
        r"\b(ndvi|vegetation (index|health)|greenness|crop health|plant health|green cover|vigou?r)\b", re.I
    ),
    "ndwi": re.compile(r"\b(ndwi|water index|moisture)\b", re.I),
    "ndbi": re.compile(r"\b(ndbi|built-?up index)\b", re.I),
}
_WATER = re.compile(r"\b(water|lake|lakes|river|rivers|pond|ponds|reservoir|sea|wetland)\b", re.I)
_VEG = re.compile(
    r"\b(vegetation|green|greenery|forest|trees?|crops?|cropland|farm\w*|agricultur\w*|canopy|plants?)\b",
    re.I,
)
_BUILT = re.compile(
    r"\b(built-?up|urban|buildings?|construction|settlements?|houses?|city|concrete|roads?)\b", re.I
)
_SPLIT = re.compile(r"\s*(?:;|,|\band then\b|\bthen\b|\band also\b|\balso\b|\bplus\b|\band\b)\s*", re.I)

_OBJECT_WORDS = sorted(OBJECT_SYNONYMS, key=len, reverse=True)
_OBJECT_RE = re.compile(r"\b(" + "|".join(re.escape(w) for w in _OBJECT_WORDS) + r")\b", re.I)


_CONF = re.compile(
    r"\b(?:confidence|conf|certainty|score)\b\D{0,25}?(\d*\.\d+|\d{1,3}\s?%|[01])(?![\d.])", re.I
)


def _confidence_in(text: str) -> float | None:
    """A confidence threshold the user stated ("confidence above 0.9", "at least 60% confidence")."""
    m = _CONF.search(text)
    if m is None:
        m2 = re.search(r"(\d{1,3})\s?%\s+(?:confidence|certain\w*)", text, re.I)
        if m2 is None:
            return None
        raw = m2.group(1) + "%"
    else:
        raw = m.group(1)
    value = float(raw.rstrip("% ").strip()) / (100.0 if raw.endswith("%") else 1.0)
    return value if 0.0 < value < 1.0 else None


def _objects_in(text: str) -> list[str]:
    out: list[str] = []
    for m in _OBJECT_RE.finditer(text):
        cls = OBJECT_SYNONYMS[m.group(1).lower()]
        if cls in DOTA_CLASSES and cls not in out:
            out.append(cls)
    return out


def _landcover_in(text: str) -> list[str]:
    out: list[str] = []
    for w, cls in LANDCOVER_SYNONYMS.items():
        if re.search(rf"\b{re.escape(w)}\b", text, re.I) and cls not in out:
            out.append(cls)
    return out


def _index_for(text: str, ctx: RouteContext) -> str | None:
    for name, rx in _INDEX_WORDS.items():
        if rx.search(text):
            return name
    if _WATER.search(text):
        return "ndwi"
    if _VEG.search(text):
        return "ndvi"
    if _BUILT.search(text):
        return "ndbi"
    return None


def _intents(clause: str, full: str, ctx: RouteContext) -> list[ToolCall]:
    """Tool calls suggested by one clause (``full`` is the whole question, for context)."""
    img = ctx.image
    spectral_ok = img.kind == "multispectral" and img.has("nir")
    calls: list[ToolCall] = []

    def add(tool: str, **args: Any) -> None:
        calls.append(ToolCall(tool=tool, args={k: v for k, v in args.items() if v not in (None, [], "")}))

    objs = _objects_in(clause)
    idx = _index_for(clause, ctx)

    if _CHANGE.search(clause) and (ctx.before_image is not None or _TEMPORAL.search(full)):
        if img.kind == "sar" and (_WATER.search(full) or _FLOOD.search(full)):
            add("map_flood_sar")
        else:
            add("detect_change", index=idx or ("ndvi" if spectral_ok else "auto"))
        return calls

    if _FLOOD.search(clause) or (img.kind == "sar" and (_WATER.search(clause) or _AREA.search(clause))):
        add("map_flood_sar")
        return calls

    explicit = next((n for n, rx in _INDEX_WORDS.items() if rx.search(clause)), None)
    if explicit:
        add("spectral_index", index=explicit)
        return calls

    if objs and (_COUNT.search(clause) or _DETECT_VERB.search(clause)):
        add("detect_objects", classes=objs, confidence=_confidence_in(full))
        return calls

    if not objs and (
        _AREA.search(clause)
        or (idx and re.search(r"\b(how|show|map|where|extent|is there|are there)\b", clause, re.I))
    ):
        if spectral_ok and idx:
            add("spectral_index", index=idx)
        else:
            lc = _landcover_in(clause)
            add("segment_land_cover", classes=lc)
        return calls

    if objs:
        add("detect_objects", classes=objs, confidence=_confidence_in(full))
        return calls

    if _DESCRIBE.search(clause):
        add("describe_scene")
        return calls
    if _COUNT.search(clause):  # "how many ..." with no recognised object: let the detector count everything
        add("detect_objects")
    return calls


def _merge(calls: list[ToolCall], call: ToolCall) -> None:
    for ex in calls:
        if ex.tool == call.tool:
            if ex.tool == "spectral_index" and ex.args.get("index") != call.args.get("index"):
                continue  # different index -> separate step
            for k, v in call.args.items():
                if isinstance(v, list) and isinstance(ex.args.get(k), list):
                    ex.args[k] = sorted(set(ex.args[k]) | set(v))
                elif k not in ex.args:
                    ex.args[k] = v
            return
    calls.append(call)


def _inherit(clause: str, prev: ToolCall | None, ctx: RouteContext) -> ToolCall | None:
    """A clause without its own verb ("... and forest") reuses the previous intent with new targets."""
    if prev is None:
        return None
    if prev.tool == "detect_objects" and (objs := _objects_in(clause)):
        return ToolCall(tool="detect_objects", args={"classes": objs})
    if prev.tool == "segment_land_cover" and (lc := _landcover_in(clause)):
        return ToolCall(tool="segment_land_cover", args={"classes": lc})
    if prev.tool == "spectral_index" and (idx := _index_for(clause, ctx)):
        return ToolCall(tool="spectral_index", args={"index": idx})
    return None


def fallback_plan(question: str, ctx: RouteContext, reason: str | None = None) -> Plan:
    q = question.strip()
    if _UNANSWERABLE.search(q):
        return Plan(
            source="fallback",
            fallback_reason=reason,
            unanswerable=(
                "This question needs information that is not in the image (for example forecasts, ownership, "
                "population or prices), so SatQuery cannot answer it."
            ),
        )
    clauses = [c for c in _SPLIT.split(q) if c.strip()] or [q]
    calls: list[ToolCall] = []
    prev: ToolCall | None = None
    for clause in clauses:
        found = _intents(clause, q, ctx)
        if not found and (inh := _inherit(clause, prev, ctx)):
            found = [inh]
        for call in found:
            _merge(calls, call)
            prev = call
    if not calls:
        if re.search(r"\b(is|are|does|do|can|any|which|what|who|how)\b", q, re.I):
            calls.append(ToolCall(tool="answer_visual_question", args={"question": q}))
        else:
            calls.append(ToolCall(tool="describe_scene"))
    return Plan(steps=calls[:4], source="fallback", fallback_reason=reason)
