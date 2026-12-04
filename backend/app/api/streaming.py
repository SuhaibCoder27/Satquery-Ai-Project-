"""Server-Sent Events from a blocking event generator, with cancellation when the client goes away.

``run_turn`` is a blocking generator (it waits for tool jobs), so it is driven from a worker thread. When the client
disconnects, Starlette cancels the task that is iterating this stream. The cancellation is delivered immediately
(``abandon_on_cancel``), the shared ``cancel`` event is set, and the running tool is asked to stop at its next raster
read. Without this the server kept computing for the rest of the job and the turn stayed "running" forever.
"""

from __future__ import annotations

import json
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import suppress
from typing import Any

import anyio.to_thread

Event = dict[str, Any]
_END = object()


def format_event(ev: Event) -> str:
    return f"event: {ev['event']}\ndata: {json.dumps(ev['data'], default=str)}\n\n"


def _next(events: Iterator[Event], cancel: threading.Event) -> Any:
    """Advance the generator; if the client left meanwhile, close it here (same thread, so it is not 'executing')."""
    try:
        return next(events, _END)
    finally:
        if cancel.is_set():
            close = getattr(events, "close", None)
            if close is not None:
                with suppress(ValueError):
                    close()


async def stream_events(make_events: Callable[[threading.Event], Iterator[Event]]) -> AsyncIterator[str]:
    cancel = threading.Event()
    events = make_events(cancel)
    try:
        while True:
            ev = await anyio.to_thread.run_sync(_next, events, cancel, abandon_on_cancel=True)
            if ev is _END:
                break
            yield format_event(ev)
    finally:
        cancel.set()  # no-op after a normal finish; after a disconnect it stops the running job
        close = getattr(events, "close", None)
        if close is not None:
            with suppress(
                ValueError
            ):  # ValueError: still executing in the worker thread, which closes it itself
                close()
