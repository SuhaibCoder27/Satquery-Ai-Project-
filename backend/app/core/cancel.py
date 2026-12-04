"""Cooperative cancellation and bounded execution for tool calls.

Python cannot safely kill a running thread, and ``Future.cancel()`` does nothing once a job has started. So a
timed-out tool is *asked* to stop: a ``CancelToken`` is set and long-running code calls ``check_cancelled()`` at
safe points (every raster read, hence every tile of every tool). A single model forward pass cannot be
interrupted; it finishes, then the next check stops the job.

``BoundedRunner`` counts every job that is *actually running*, including timed-out ones that have not stopped yet,
so abandoned jobs can never pile up: when all slots are busy a new job waits a short time and is then rejected
with ``Busy`` instead of queueing without limit.
"""

from __future__ import annotations

import contextvars
import threading
import time
from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")


class ToolCancelled(Exception):
    """Raised inside a tool when its time budget ran out or the server is shutting down."""


class Busy(Exception):
    """All execution slots are occupied (possibly by timed-out jobs that are still finishing)."""


class JobTimeout(Exception):
    """The job exceeded its time budget (it has been asked to stop; it may take a moment to do so)."""


class CancelToken:
    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()


_current: contextvars.ContextVar[CancelToken | None] = contextvars.ContextVar("cancel_token", default=None)


def check_cancelled() -> None:
    """Call at safe points inside long loops; a no-op outside a ``BoundedRunner`` job."""
    tok = _current.get()
    if tok is not None and tok.cancelled:
        raise ToolCancelled("it ran out of time or the server is stopping")


class BoundedRunner:
    def __init__(self, slots: int, queue_wait_s: float = 30.0) -> None:
        self.slots = slots
        self.queue_wait_s = queue_wait_s
        self._sem = threading.BoundedSemaphore(slots)
        self._lock = threading.Lock()
        self._tokens: set[CancelToken] = set()

    @property
    def running(self) -> int:
        """Jobs occupying a slot (including timed-out ones that have not stopped yet)."""
        with self._lock:
            return len(self._tokens)

    def run(
        self,
        fn: Callable[..., T],
        *args: Any,
        timeout: float,
        cancel: threading.Event | None = None,
        **kwargs: Any,
    ) -> T:
        """Run ``fn`` in a worker thread. ``cancel`` is set when the caller no longer wants the result (the client
        disconnected): the job is then asked to stop and ``ToolCancelled`` is raised at once."""
        if not self._sem.acquire(timeout=self.queue_wait_s):
            raise Busy("The server is busy with other analyses. Please try again in a moment.")
        token = CancelToken()
        with self._lock:
            self._tokens.add(token)
        box: dict[str, Any] = {}
        done = threading.Event()

        def target() -> None:
            _current.set(token)
            try:
                box["value"] = fn(*args, **kwargs)
            except BaseException as exc:  # noqa: BLE001 - re-raised in the caller's thread
                box["error"] = exc
            finally:
                with self._lock:
                    self._tokens.discard(token)
                self._sem.release()  # the slot is freed only when the work has really stopped
                done.set()

        threading.Thread(target=target, daemon=True, name="tool-job").start()
        deadline = time.monotonic() + timeout
        while not done.wait(max(0.0, min(0.1, deadline - time.monotonic()))):
            if cancel is not None and cancel.is_set():
                token.cancel()
                raise ToolCancelled("the request was cancelled")
            if time.monotonic() >= deadline:
                token.cancel()
                raise JobTimeout()
        if "error" in box:
            raise box["error"]
        return box["value"]  # type: ignore[no-any-return]

    def cancel_all(self) -> int:
        """Ask every running job to stop (used at shutdown). Returns how many were signalled."""
        with self._lock:
            toks = list(self._tokens)
        for t in toks:
            t.cancel()
        return len(toks)

    def wait_idle(self, timeout: float) -> bool:
        """Wait until no job occupies a slot; True if idle within ``timeout`` seconds."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.running == 0:
                return True
            time.sleep(0.02)
        return self.running == 0
