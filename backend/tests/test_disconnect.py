"""A client that goes away (the browser's Cancel / Stop button, a closed tab) must stop the server-side work.

Found in browser validation: after the stream was dropped a 20 megapixel comparison kept computing for ~20 s, held a
tool slot meanwhile, and its turn stayed "running" in the database forever.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from typing import Any

import pytest

from app.api.streaming import stream_events
from app.core.cancel import BoundedRunner, ToolCancelled, check_cancelled
from app.core.orchestrator import create_session, run_turn
from app.db.models import ChatSession, ToolRun, Turn
from app.db.session import abandon_stale_turns, session_scope
from app.geo.store import get_image_store
from app.router import executor
from app.router.plan import Plan, ToolCall
from app.tools.base import ToolRegistry

from .helpers import make_png
from .test_cancel import QuickTool, SlowRasterTool, cooperative


def turn_status(session_id: str) -> tuple[str, str | None]:
    with session_scope() as db:
        t = db.query(Turn).filter(Turn.session_id == session_id).one()  # type: ignore[attr-defined]
        return t.status, t.error


@pytest.fixture
def registry(monkeypatch):
    executor.reset_runner()
    reg = ToolRegistry()
    reg.register(SlowRasterTool())
    reg.register(QuickTool())
    monkeypatch.setattr("app.core.orchestrator.get_registry", lambda: reg)
    SlowRasterTool.stopped_early = False
    yield reg
    executor.reset_runner()


# --- the runner -------------------------------------------------------------------------------------------
def test_runner_stops_a_running_job_when_the_caller_cancels():
    r = BoundedRunner(1, queue_wait_s=1.0)
    gone = threading.Event()
    threading.Timer(0.2, gone.set).start()
    t0 = time.monotonic()
    with pytest.raises(ToolCancelled, match="cancelled"):
        r.run(cooperative, 30.0, timeout=60, cancel=gone)
    assert time.monotonic() - t0 < 2.0, (
        "the caller must be released promptly, not after the job's own deadline"
    )
    assert r.wait_idle(2.0), "the abandoned job must stop at its next check and free its slot"
    assert r.run(cooperative, 0.01, timeout=2) == "done"


def test_runner_without_a_cancel_event_behaves_as_before():
    r = BoundedRunner(1)
    assert r.run(lambda: "ok", timeout=2) == "ok"


# --- the turn ---------------------------------------------------------------------------------------------
def test_cancelling_during_a_tool_stops_the_tool_and_marks_the_turn_cancelled(registry, tmp_path):
    iid = get_image_store().add_file(make_png(tmp_path / "t.png")).id
    sid = create_session(iid, None).id
    gone = threading.Event()
    threading.Timer(0.3, gone.set).start()
    t0 = time.monotonic()
    events = list(
        run_turn(sid, "q", fixed_plan=Plan(steps=[ToolCall(tool="slow_raster")]), cancel_event=gone)
    )
    names = [e["event"] for e in events]
    assert "answer_done" not in names and "answer_token" not in names, (
        "no answer is composed for a cancelled turn"
    )
    assert time.monotonic() - t0 < 3.0
    assert executor.get_runner().wait_idle(3.0)
    assert SlowRasterTool.stopped_early, "the tool itself must have been told to stop"
    status, error = turn_status(sid)
    assert status == "cancelled" and error and "cancel" in error.lower()
    with session_scope() as db:
        runs = db.query(ToolRun).all()  # type: ignore[attr-defined]
        assert not any(r.status == "running" for r in runs), "no tool run may stay 'running'"


def test_closing_the_event_stream_marks_the_turn_cancelled(registry, tmp_path):
    iid = get_image_store().add_file(make_png(tmp_path / "c.png")).id
    sid = create_session(iid, None).id
    gen = run_turn(sid, "q", fixed_plan=Plan(steps=[ToolCall(tool="quick")]))
    assert next(gen)["event"] == "turn_started"
    gen.close()  # what happens to an abandoned stream
    status, _ = turn_status(sid)
    assert status == "cancelled"


def test_a_finished_turn_is_still_done(registry, tmp_path):
    iid = get_image_store().add_file(make_png(tmp_path / "d.png")).id
    sid = create_session(iid, None).id
    events = list(run_turn(sid, "q", fixed_plan=Plan(steps=[ToolCall(tool="quick")])))
    assert events[-1]["event"] == "answer_done"
    assert turn_status(sid)[0] == "done"


# --- the stream wrapper -----------------------------------------------------------------------------------
def test_stream_wrapper_signals_cancel_when_the_consumer_is_cancelled():
    seen: dict[str, Any] = {}

    def factory(cancel: threading.Event):
        def gen():
            try:
                for i in range(10_000):
                    if cancel.is_set():
                        seen["saw_flag"] = True
                        return
                    time.sleep(0.02)
                    yield {"event": "tick", "data": {"i": i}}
            finally:
                seen["ended"] = True  # reached on return, on close() and on exhaustion alike

        return gen()

    async def main() -> None:
        got: list[str] = []

        async def consume() -> None:
            async for chunk in stream_events(factory):
                got.append(chunk)

        task = asyncio.create_task(consume())
        await asyncio.sleep(0.3)
        task.cancel()  # Starlette cancels the response task when the client disconnects
        with contextlib.suppress(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.5)
        assert got and got[0].startswith("event: tick\ndata: ")

    asyncio.run(main())
    assert seen.get("ended"), (
        "the producer must be stopped (flag seen, or closed) after the consumer is cancelled"
    )


def test_stream_wrapper_delivers_every_event_to_a_patient_consumer():
    def factory(cancel: threading.Event):
        return iter([{"event": "a", "data": {"n": 1}}, {"event": "b", "data": {"n": 2}}])

    async def main() -> list[str]:
        return [c async for c in stream_events(factory)]

    out = asyncio.run(main())
    assert out == ['event: a\ndata: {"n": 1}\n\n', 'event: b\ndata: {"n": 2}\n\n']


# --- turns orphaned by a restart --------------------------------------------------------------------------
def test_turns_left_running_by_a_stopped_server_are_closed_at_start_up(tmp_path):
    iid = get_image_store().add_file(make_png(tmp_path / "s.png")).id
    s = create_session(iid, None)
    with session_scope() as db:
        db.add(Turn(id="orphan000001", session_id=s.id, question="q", status="running"))
        db.add(Turn(id="finished0001", session_id=s.id, question="q", status="done", answer="a"))
        db.commit()
    assert abandon_stale_turns() >= 1
    with session_scope() as db:
        o, f = db.get(Turn, "orphan000001"), db.get(Turn, "finished0001")
        assert o is not None and f is not None
        assert o.status == "error" and "interrupted" in (o.error or "").lower()
        assert f.status == "done" and f.answer == "a"  # completed work is never touched
        assert db.get(ChatSession, s.id) is not None


def test_check_cancelled_helper_is_still_importable():
    check_cancelled()
