"""Plan executor: runs tool calls in order with timeouts and yields progress events."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from app.config import get_settings
from app.core.cancel import BoundedRunner, Busy, JobTimeout, ToolCancelled
from app.core.logging import get_logger
from app.geo.store import get_image_store
from app.router.plan import Plan
from app.tools.base import ToolError, ToolRegistry, ToolResult

log = get_logger("executor")
_runner: BoundedRunner | None = None


def get_runner() -> BoundedRunner:
    """Process-wide bounded runner (slot count and queue wait come from the settings)."""
    global _runner
    if _runner is None:
        s = get_settings()
        _runner = BoundedRunner(s.tool_slots, s.tool_queue_wait_s)
    return _runner


def reset_runner() -> None:
    global _runner
    _runner = None


@dataclass
class StepOutcome:
    step: int
    tool: str
    args: dict[str, Any]
    status: str = "pending"  # running | ok | error
    result: ToolResult | None = None
    error: str | None = None
    latency_ms: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


def inject_args(
    tool_name: str, args: dict[str, Any], registry: ToolRegistry, before_image_id: str | None
) -> dict[str, Any]:
    """Add session context (second image) to a tool call."""
    out = dict(args)
    tool = registry.get(tool_name)
    if before_image_id:
        if tool.needs_second_image:
            out["before_image_id"] = before_image_id
        elif tool_name == "map_flood_sar":
            b = get_image_store().get(before_image_id)
            if b is not None and b.kind == "sar":
                out["before_image_id"] = before_image_id
    return out


def execute_plan(
    plan: Plan,
    image_id: str,
    before_image_id: str | None,
    registry: ToolRegistry,
    deadline: float | None = None,
    cancel_event: threading.Event | None = None,
) -> Iterator[StepOutcome]:
    """Yield a ``running`` outcome before each tool and a final ``ok``/``error`` outcome after it.

    ``cancel_event`` is set when the client has gone away: the running tool is asked to stop and later steps are skipped.
    """
    timeout = get_settings().tool_timeout_s
    for i, call in enumerate(plan.steps, start=1):
        if cancel_event is not None and cancel_event.is_set():
            return
        args = inject_args(call.tool, call.args, registry, before_image_id)
        out = StepOutcome(step=i, tool=call.tool, args=call.args, status="running")
        yield out
        if deadline is not None and time.monotonic() > deadline:
            out.status = "error"
            out.error = (
                f"{call.tool} was skipped because the time budget for this question "
                f"({get_settings().chat_timeout_s:.0f} s) was used up by earlier steps."
            )
            yield out
            continue
        t0 = time.perf_counter()
        try:
            out.result = get_runner().run(
                registry.get(call.tool).run, image_id, timeout=timeout, cancel=cancel_event, **args
            )
            out.status = "ok"
        except JobTimeout:
            out.status, out.error = (
                "error",
                f"{call.tool} timed out after {timeout:.0f} s and was asked to stop. Try a smaller image.",
            )
        except Busy as exc:
            out.status, out.error = "error", str(exc)
        except ToolCancelled as exc:
            out.status, out.error = "error", f"{call.tool} was cancelled: {exc}."
        except ToolError as exc:
            out.status, out.error = "error", str(exc)
        except Exception as exc:  # a tool bug must not kill the whole turn
            log.exception("tool crashed", extra={"tool": call.tool})
            out.status, out.error = (
                "error",
                f"{call.tool} failed unexpectedly ({type(exc).__name__}). See the backend log.",
            )
        out.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        yield out
