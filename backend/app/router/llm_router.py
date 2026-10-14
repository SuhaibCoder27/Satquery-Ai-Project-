"""Router entry point: LLM plan -> validation -> rule-based fallback on any failure."""

from __future__ import annotations

import json
import time

from app.config import get_settings
from app.core.logging import get_logger
from app.router.fallback import fallback_plan
from app.router.ollama import LLMUnavailable, chat_json, check_available
from app.router.plan import Plan, RouteContext
from app.router.prompt import build_messages
from app.router.validate import PlanRejected, validate_plan
from app.tools.base import ToolRegistry

log = get_logger("router")


def route(question: str, ctx: RouteContext, registry: ToolRegistry) -> Plan:
    """Plan tool calls for ``question``. Never raises: falls back to rules and records why."""
    t0 = time.perf_counter()
    s = get_settings()
    reason: str | None = None
    if not s.use_llm_router:
        reason = "LLM router disabled in settings"
    else:
        ok, why = check_available()
        if not ok:
            reason = why
        else:
            try:
                raw = chat_json(build_messages(question, ctx, registry))
                plan = validate_plan(json.loads(raw), registry, ctx, question)
                plan.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                return plan
            except LLMUnavailable as exc:
                reason = f"Ollama call failed: {exc}"
            except json.JSONDecodeError:
                reason = "router LLM returned invalid JSON"
            except PlanRejected as exc:
                reason = f"router LLM plan rejected: {exc}"
    log.info("using rule-based router", extra={"reason": reason})
    plan = fallback_plan(question, ctx, reason)
    plan.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    return plan
