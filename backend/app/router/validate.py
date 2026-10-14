"""Validate and repair an LLM (or any) plan against the tool registry and its JSON schemas."""

from __future__ import annotations

import difflib
import re
from typing import Any

from app.router.plan import Plan, RouteContext, ToolCall
from app.tools.base import ToolRegistry

MAX_STEPS = 4


class PlanRejected(Exception):
    """The plan cannot be repaired."""


def _coerce(value: Any, spec: dict[str, Any]) -> Any:
    """Coerce ``value`` to the schema type or raise ValueError."""
    t = spec.get("type")
    if t == "number":
        if isinstance(value, bool):
            raise ValueError("bool is not a number")
        return float(value)
    if t == "integer":
        return int(value)
    if t == "string":
        if not isinstance(value, str | int | float):
            raise ValueError("not a string")
        v = str(value).strip()
        if "enum" in spec:
            low = v.lower().replace(" ", "_")
            for e in spec["enum"]:
                if low == str(e).lower():
                    return e
            raise ValueError(f"'{v}' not in {spec['enum']}")
        return v
    if t == "array":
        items = value if isinstance(value, list) else [x.strip() for x in str(value).split(",") if x.strip()]
        sub = spec.get("items", {})
        return [_coerce(x, sub) for x in items]
    return value


def _infer_index(question: str) -> str | None:
    q = question.lower()
    for name in ("ndvi", "ndwi", "ndbi"):
        if name in q:
            return name
    if re.search(r"vegetat|green|crop|forest|tree|farm|canopy", q):
        return "ndvi"
    if re.search(r"water|lake|river|pond|reservoir|wet", q):
        return "ndwi"
    if re.search(r"built|urban|construct|building|settle|city|concrete", q):
        return "ndbi"
    return None


def validate_plan(raw: Any, registry: ToolRegistry, ctx: RouteContext, question: str) -> Plan:
    """Build a clean ``Plan`` from raw JSON; unknown tools are repaired or dropped, args are coerced.

    Raises ``PlanRejected`` if nothing usable remains and the plan is not an explicit "unanswerable".
    """
    if not isinstance(raw, dict):
        raise PlanRejected("plan is not a JSON object")
    issues: list[str] = []
    steps_raw = raw.get("plan", raw.get("steps", []))
    if not isinstance(steps_raw, list):
        raise PlanRejected("'plan' is not a list")
    unanswerable = raw.get("unanswerable")
    if unanswerable in (None, False, "", "null", "none"):
        unanswerable = None
    elif not isinstance(unanswerable, str):
        unanswerable = "This question cannot be answered from the image with the available tools."

    steps: list[ToolCall] = []
    seen: set[str] = set()
    for i, item in enumerate(steps_raw):
        if not isinstance(item, dict):
            issues.append(f"step {i + 1}: not an object, dropped")
            continue
        name = str(item.get("tool", item.get("name", ""))).strip()
        if not registry.has(name):
            close = difflib.get_close_matches(name, registry.names(), n=1, cutoff=0.75)
            if not close:
                issues.append(f"step {i + 1}: unknown tool '{name}', dropped")
                continue
            issues.append(f"step {i + 1}: tool '{name}' repaired to '{close[0]}'")
            name = close[0]
        tool = registry.get(name)
        args_raw = item.get("args", item.get("arguments", {}))
        args_raw = args_raw if isinstance(args_raw, dict) else {}
        props: dict[str, Any] = tool.input_schema.get("properties", {})
        args: dict[str, Any] = {}
        for k, v in args_raw.items():
            if k not in props:
                issues.append(f"{name}: unknown argument '{k}' removed")
                continue
            if v is None or k == "method":
                if k == "method":
                    issues.append(f"{name}: 'method' is chosen automatically, removed")
                continue
            try:
                args[k] = _coerce(v, props[k])
            except (ValueError, TypeError) as exc:
                issues.append(f"{name}: argument '{k}' invalid ({exc}), removed")
        qnums = [float(n.replace(",", "")) for n in re.findall(r"-?\d[\d,]*\.?\d*", question)]
        for k in [k for k, v in args.items() if props[k].get("type") == "number"]:
            if not any(abs(args[k] - n) < 1e-9 or abs(args[k] * 100 - n) < 1e-9 for n in qnums):
                issues.append(f"{name}: '{k}' was not stated by the user, removed")
                del args[k]
        args = tool.sanitize_args(args, question)
        for req in tool.input_schema.get("required", []):
            if req in args:
                continue
            if req == "question":
                args[req] = question
                issues.append(f"{name}: missing 'question' filled from the user's question")
            elif req == "index" and (idx := _infer_index(question)):
                args[req] = idx
                issues.append(f"{name}: missing 'index' inferred as {idx}")
            else:
                issues.append(f"step {i + 1}: {name} is missing required argument '{req}', dropped")
                break
        else:
            sig = name + repr(sorted(args.items(), key=lambda kv: kv[0]))
            if sig in seen:
                issues.append(f"step {i + 1}: duplicate of an earlier step, dropped")
                continue
            seen.add(sig)
            steps.append(ToolCall(tool=name, args=args))

    if len(steps) > MAX_STEPS:
        issues.append(f"plan truncated to {MAX_STEPS} steps")
        steps = steps[:MAX_STEPS]
    if not steps and not unanswerable:
        raise PlanRejected("; ".join(issues) or "plan has no usable steps")
    if unanswerable:
        steps = []
    return Plan(steps=steps, source="llm", unanswerable=unanswerable, issues=issues)
