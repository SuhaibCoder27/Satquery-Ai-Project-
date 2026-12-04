"""Timeout, cancellation, bounded concurrency and shutdown behaviour of tool execution."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from app.config import get_settings
from app.core.cancel import BoundedRunner, Busy, JobTimeout, ToolCancelled, check_cancelled
from app.geo.loader import read_bands
from app.geo.store import get_image_store
from app.router import executor
from app.router.plan import Plan, ToolCall
from app.tools.base import Tool, ToolRegistry, ToolResult

from .helpers import make_png


def cooperative(seconds: float) -> str:
    """A job that checks for cancellation like a tile loop does."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        check_cancelled()
        time.sleep(0.01)
    return "done"


def stubborn(seconds: float) -> str:
    """A job that cannot be interrupted (like one long model forward pass)."""
    time.sleep(seconds)
    return "done"


def test_check_cancelled_is_a_noop_outside_a_job():
    check_cancelled()


def test_result_and_exception_propagate():
    r = BoundedRunner(1)
    assert r.run(lambda x: x * 2, 21, timeout=2) == 42
    with pytest.raises(ValueError, match="boom"):
        r.run(lambda: (_ for _ in ()).throw(ValueError("boom")), timeout=2)
    assert r.running == 0


def test_cooperative_job_is_stopped_and_frees_its_slot():
    r = BoundedRunner(1, queue_wait_s=1.0)
    with pytest.raises(JobTimeout):
        r.run(cooperative, 30.0, timeout=0.1)
    assert r.wait_idle(2.0), "the timed-out job should stop at its next check"
    assert r.run(cooperative, 0.01, timeout=2) == "done"  # a later request still succeeds


def test_repeated_timeouts_do_not_exhaust_the_pool():
    r = BoundedRunner(2, queue_wait_s=2.0)
    for _ in range(8):
        with pytest.raises(JobTimeout):
            r.run(cooperative, 30.0, timeout=0.05)
    assert r.wait_idle(2.0)
    assert r.run(lambda: "ok", timeout=2) == "ok"


def test_uninterruptible_jobs_are_bounded_and_new_work_is_rejected_not_queued():
    r = BoundedRunner(2, queue_wait_s=0.2)
    for _ in range(2):
        with pytest.raises(JobTimeout):
            r.run(stubborn, 1.0, timeout=0.05)
    assert r.running == 2  # abandoned jobs still hold their slots, so nothing more can start
    threads_before = threading.active_count()
    t0 = time.monotonic()
    with pytest.raises(Busy):
        r.run(lambda: "never", timeout=1)
    assert time.monotonic() - t0 < 1.0  # rejected after the short wait, not after the stubborn jobs end
    assert threading.active_count() <= threads_before  # no extra thread was spawned for the rejected job
    assert r.wait_idle(3.0)  # once the stubborn jobs really finish, capacity returns
    assert r.run(lambda: "ok", timeout=2) == "ok"


def test_concurrency_never_exceeds_the_slot_count():
    r = BoundedRunner(2, queue_wait_s=10.0)
    active, peak, lock = 0, 0, threading.Lock()

    def job() -> None:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.05)
        with lock:
            active -= 1

    ts = [threading.Thread(target=lambda: r.run(job, timeout=5)) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert peak <= 2


def test_cancel_all_at_shutdown_stops_running_jobs():
    r = BoundedRunner(2)
    results: list[str] = []

    def call() -> None:
        try:
            r.run(cooperative, 30.0, timeout=10)
        except ToolCancelled:
            results.append("cancelled")

    ts = [threading.Thread(target=call) for _ in range(2)]
    [t.start() for t in ts]
    time.sleep(0.2)
    assert r.cancel_all() == 2
    [t.join(timeout=3) for t in ts]
    assert results == ["cancelled", "cancelled"] and r.wait_idle(2.0)


# --- through the real executor ------------------------------------------------------------------------
class SlowRasterTool(Tool):
    """Reads real raster windows in a loop, like a tiled tool; stops when cancelled."""

    name = "slow_raster"
    description = "test tool"
    input_schema: dict[str, Any] = {"type": "object", "properties": {}}
    stopped_early = False

    def _execute(self, image_ref: str, **args: Any) -> ToolResult:
        info = get_image_store().require(image_ref)
        try:
            for _ in range(2000):
                read_bands(info, [0], window=(0, 0, 8, 8))  # raises ToolCancelled after a timeout
                time.sleep(0.01)
        except ToolCancelled:
            SlowRasterTool.stopped_early = True
            raise
        return ToolResult(summary="finished", model_name="t", model_version="1")


class QuickTool(Tool):
    name = "quick"
    description = "test tool"
    input_schema: dict[str, Any] = {"type": "object", "properties": {}}

    def _execute(self, image_ref: str, **args: Any) -> ToolResult:
        return ToolResult(summary="quick ok", model_name="t", model_version="1")


def test_executor_times_out_cancels_the_tool_and_serves_the_next_request(monkeypatch, tmp_path):
    monkeypatch.setattr(get_settings(), "tool_timeout_s", 0.3)
    executor.reset_runner()
    reg = ToolRegistry()
    reg.register(SlowRasterTool())
    reg.register(QuickTool())
    iid = get_image_store().add_file(make_png(tmp_path / "t.png")).id
    SlowRasterTool.stopped_early = False

    slow = list(executor.execute_plan(Plan(steps=[ToolCall(tool="slow_raster")]), iid, None, reg))
    assert slow[-1].status == "error" and "timed out" in (slow[-1].error or "")
    assert executor.get_runner().wait_idle(3.0)
    assert SlowRasterTool.stopped_early, "the timed-out tool should have been told to stop"

    ok = list(executor.execute_plan(Plan(steps=[ToolCall(tool="quick")]), iid, None, reg))
    assert ok[-1].status == "ok" and ok[-1].result is not None
    executor.reset_runner()


def test_executor_reports_busy_when_slots_are_exhausted(monkeypatch, tmp_path):
    monkeypatch.setattr(get_settings(), "tool_slots", 1)
    monkeypatch.setattr(get_settings(), "tool_queue_wait_s", 0.1)
    executor.reset_runner()
    reg = ToolRegistry()
    reg.register(QuickTool())
    iid = get_image_store().add_file(make_png(tmp_path / "b.png")).id
    release = threading.Event()
    holder = threading.Thread(target=lambda: executor.get_runner().run(release.wait, 5, timeout=10))
    holder.start()
    time.sleep(0.1)
    out = list(executor.execute_plan(Plan(steps=[ToolCall(tool="quick")]), iid, None, reg))
    assert out[-1].status == "error" and "busy" in (out[-1].error or "").lower()
    release.set()
    holder.join(timeout=3)
    assert executor.get_runner().wait_idle(2.0)
    out = list(executor.execute_plan(Plan(steps=[ToolCall(tool="quick")]), iid, None, reg))
    assert out[-1].status == "ok"
    executor.reset_runner()


# --- shared model objects must not be entered concurrently ------------------------------------------------
class _ProbeYolo:
    """Fake YOLO that records how many predict() calls overlap in time."""

    names = {0: "plane", 1: "ship"}

    def __init__(self):
        self.active = 0
        self.peak = 0
        self._lock = threading.Lock()

    def predict(self, img, **kw):
        with self._lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        time.sleep(0.05)
        with self._lock:
            self.active -= 1
        from types import SimpleNamespace

        import numpy as np

        a = np.zeros((0, 7))
        return [SimpleNamespace(obb=None, rows=a)]


def test_two_detections_never_run_predict_on_the_shared_model_at_the_same_time(tmp_path):
    """A timed-out detection that is still finishing must not overlap with the next request's predict() call."""
    from app.core.model_manager import LoadedModel, ModelSpec, get_model_manager, reset_model_manager
    from app.tools import detect
    from app.tools.base import reset_registry

    probe = _ProbeYolo()
    mm = get_model_manager()
    mm.register(
        ModelSpec(
            detect.MODEL_KEY, "probe", "test",
            lambda: LoadedModel(probe, "probe", "0", False, "cpu", {"names": probe.names}),
            lambda: (False, ""),
        )
    )  # fmt: skip
    mm.unload(detect.MODEL_KEY)
    try:
        iid = (
            get_image_store().add_file(make_png(tmp_path / "big.png", 1000, 2200)).id
        )  # several tiles per call
        runner = BoundedRunner(2, queue_wait_s=10.0)
        threads = [
            threading.Thread(target=lambda: runner.run(detect.DetectTool().run, iid, timeout=30))
            for _ in range(2)
        ]
        [t.start() for t in threads]
        [t.join(timeout=30) for t in threads]
        assert probe.peak == 1, "predict() on the shared model overlapped between two jobs"
    finally:
        reset_model_manager()
        reset_registry()


def test_a_burst_of_callers_while_all_slots_are_stuck_creates_no_extra_work():
    """30 simultaneous requests against 2 stuck jobs: every one is rejected cleanly, none starts a worker thread."""
    r = BoundedRunner(2, queue_wait_s=0.2)
    for _ in range(2):
        with pytest.raises(JobTimeout):
            r.run(stubborn, 1.5, timeout=0.05)
    assert r.running == 2
    base = sum(t.name == "tool-job" for t in threading.enumerate())
    outcomes: list[str] = []
    lock = threading.Lock()

    def caller() -> None:
        try:
            r.run(lambda: "ran", timeout=1)
            res = "ran"
        except Busy:
            res = "busy"
        with lock:
            outcomes.append(res)

    ts = [threading.Thread(target=caller) for _ in range(30)]
    t0 = time.monotonic()
    [t.start() for t in ts]
    peak_workers = max(sum(t.name == "tool-job" for t in threading.enumerate()) for _ in range(20))
    [t.join(timeout=5) for t in ts]
    assert outcomes.count("busy") == 30 and "ran" not in outcomes
    assert peak_workers <= base, "rejected callers must not spawn worker threads"
    assert time.monotonic() - t0 < 1.4  # all rejected together after the short wait, not one after another
    assert r.wait_idle(3.0) and r.run(lambda: "ok", timeout=2) == "ok"


def test_the_late_result_of_an_abandoned_job_never_reaches_a_later_request():
    r = BoundedRunner(2, queue_wait_s=1.0)
    with pytest.raises(JobTimeout):
        r.run(lambda: (time.sleep(0.3), "STALE")[1], timeout=0.05)
    assert r.run(lambda: "fresh", timeout=2) == "fresh"
    assert r.wait_idle(2.0)  # the abandoned job finished and its value was dropped
    assert r.run(lambda: "fresh-2", timeout=2) == "fresh-2"
