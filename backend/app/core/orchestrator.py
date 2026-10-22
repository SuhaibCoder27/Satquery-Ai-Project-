"""One chat turn: route -> execute -> compose, persisting everything and emitting stream events."""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator
from typing import Any

from app.composer.composer import Composition, compose_stream
from app.composer.numcheck import allowed_numbers, find_violations
from app.composer.template import results_payload
from app.config import get_settings
from app.core.logging import get_logger
from app.db.models import ChatSession, ToolRun, Turn
from app.db.session import session_scope
from app.geo.overlays import attach_to_turn
from app.geo.store import get_image_store
from app.router.executor import StepOutcome, execute_plan
from app.router.llm_router import route
from app.router.plan import RouteContext
from app.tools.base import ToolResult, get_registry

log = get_logger("orchestrator")

Event = dict[str, Any]


def overlay_json(result: ToolResult) -> list[dict[str, Any]]:
    return [{**o.model_dump(), "url": f"/api/overlays/{o.id}"} for o in result.overlays]


def outcome_event(o: StepOutcome) -> Event:
    data: Event = {
        "step": o.step,
        "tool": o.tool,
        "args": o.args,
        "status": o.status,
        "latency_ms": o.latency_ms,
    }
    if o.result is not None:
        r = o.result
        data.update(
            summary=r.summary, metrics=r.metrics, overlays=overlay_json(r), model_name=r.model_name,
            model_version=r.model_version, used_finetuned=r.used_finetuned, limitations=r.limitations,
            tool_latency_ms=r.latency_ms,
        )  # fmt: skip
    if o.error:
        data["error"] = o.error
    return data


def create_session(image_id: str, before_image_id: str | None, title: str = "") -> ChatSession:
    store = get_image_store()
    store.require(image_id)
    if before_image_id:
        store.require(before_image_id)
    s = ChatSession(id=uuid.uuid4().hex[:12], image_id=image_id, other_image_id=before_image_id, title=title)
    with session_scope() as db:
        db.add(s)
        db.commit()
    return s


def run_turn(session_id: str, question: str) -> Iterator[Event]:
    """Generator of ``{"event": name, "data": {...}}`` dicts for one question."""
    t_start = time.perf_counter()
    t_deadline = time.monotonic() + get_settings().chat_timeout_s
    store, registry = get_image_store(), get_registry()
    with session_scope() as db:
        sess = db.get(ChatSession, session_id)
        if sess is None:
            yield {"event": "error", "data": {"message": f"Session '{session_id}' was not found."}}
            return
        if not sess.title:
            sess.title = question[:60]
            db.add(sess)
            db.commit()
        image_id, before_id = sess.image_id, sess.other_image_id
    turn_id = uuid.uuid4().hex[:12]
    with session_scope() as db:
        db.add(Turn(id=turn_id, session_id=session_id, question=question))
        db.commit()
    yield {"event": "turn_started", "data": {"turn_id": turn_id, "session_id": session_id}}

    def finish(status: str, **fields: Any) -> None:
        with session_scope() as db:
            t = db.get(Turn, turn_id)
            if t:
                t.status = status
                t.latency_ms = round((time.perf_counter() - t_start) * 1000, 1)
                for k, v in fields.items():
                    setattr(t, k, v)
                db.add(t)
                db.commit()

    try:
        image = store.require(image_id)
        ctx = RouteContext(image=image, before_image=store.get(before_id) if before_id else None)

        # 1. route
        plan = route(question, ctx, registry)
        with session_scope() as db:
            t = db.get(Turn, turn_id)
            if t:
                t.plan, t.router_used, t.router_ms = plan.model_dump(), plan.source, plan.latency_ms
                db.add(t)
                db.commit()
        yield {
            "event": "plan_created",
            "data": {
                "router": plan.source, "fallback_reason": plan.fallback_reason, "issues": plan.issues,
                "unanswerable": plan.unanswerable, "latency_ms": plan.latency_ms,
                "steps": [{"step": i, "tool": c.tool, "args": c.args} for i, c in enumerate(plan.steps, 1)],
            },
        }  # fmt: skip

        # 2. execute
        outcomes: dict[int, StepOutcome] = {}
        run_ids: dict[int, str] = {}
        overlay_ids: list[str] = []
        for o in execute_plan(plan, image_id, before_id, registry, deadline=t_deadline):
            outcomes[o.step] = o
            if o.status == "running":
                run_ids[o.step] = uuid.uuid4().hex[:12]
                with session_scope() as db:
                    db.add(
                        ToolRun(
                            id=run_ids[o.step],
                            turn_id=turn_id,
                            step=o.step,
                            tool_name=o.tool,
                            args=o.args,
                            status="running",
                        )
                    )
                    db.commit()
                yield {"event": "tool_started", "data": {"step": o.step, "tool": o.tool, "args": o.args}}
                continue
            with session_scope() as db:
                tr = db.get(ToolRun, run_ids[o.step])
                if tr:
                    tr.status, tr.error, tr.latency_ms = o.status, o.error, o.latency_ms
                    tr.result = o.result.model_dump() if o.result else {}
                    db.add(tr)
                    db.commit()
            if o.result:
                overlay_ids += [ov.id for ov in o.result.overlays]
            yield {"event": "tool_finished", "data": outcome_event(o)}
        attach_to_turn(overlay_ids, turn_id)
        ordered = [outcomes[k] for k in sorted(outcomes)]

        # 3. compose
        t_comp = time.perf_counter()
        answer = ""
        comp: Composition | None = None
        for kind, payload in compose_stream(question, plan, ordered):
            if kind == "token":
                answer += str(payload)
                yield {"event": "answer_token", "data": {"text": payload}}
            elif kind == "replace":
                answer = str(payload)
                yield {"event": "answer_replace", "data": {"text": answer}}
            else:
                comp = payload  # type: ignore[assignment]
        assert comp is not None
        if comp.composer == "template" and answer != comp.text:  # template used without a prior replace
            answer = comp.text
            for chunk in _chunks(answer):
                yield {"event": "answer_token", "data": {"text": chunk}}
        comp_ms = round((time.perf_counter() - t_comp) * 1000, 1)
        grounded = not find_violations(answer, allowed_numbers(results_payload(ordered), question))
        total_ms = round((time.perf_counter() - t_start) * 1000, 1)
        finish("done", answer=answer, composer_used=comp.composer, composer_ms=comp_ms)
        yield {
            "event": "answer_done",
            "data": {
                "turn_id": turn_id, "answer": answer, "composer": comp.composer, "composer_note": comp.note,
                "numbers_grounded": grounded, "latency_ms": total_ms, "composer_ms": comp_ms,
            },
        }  # fmt: skip
    except Exception as exc:
        log.exception("turn failed", extra={"turn_id": turn_id})
        finish("error", error=type(exc).__name__)
        yield {
            "event": "error",
            "data": {
                "message": "The analysis failed unexpectedly. Please try again.",
                "detail": type(exc).__name__,
            },
        }


def _chunks(text: str, size: int = 6) -> Iterator[str]:
    """Word-group chunks so template answers also appear progressively."""
    words = text.split(" ")
    for i in range(0, len(words), size):
        yield " ".join(words[i : i + size]) + (" " if i + size < len(words) else "")


_ = get_settings
