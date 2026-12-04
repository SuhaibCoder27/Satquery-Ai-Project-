"""SQLite engine and session helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import event
from sqlalchemy.engine import Engine
from sqlmodel import Session, create_engine

from app.config import get_settings
from app.db import models  # noqa: F401  (register tables)

_engine: Engine | None = None


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        url = get_settings().db_url
        _engine = create_engine(url, connect_args={"check_same_thread": False})
        if url.startswith("sqlite"):

            @event.listens_for(_engine, "connect")
            def _pragmas(dbapi_conn, _):  # type: ignore[no-untyped-def]
                cur = dbapi_conn.cursor()
                cur.execute("PRAGMA journal_mode=WAL")
                cur.execute("PRAGMA foreign_keys=ON")
                cur.close()

    return _engine


def reset_engine() -> None:
    global _engine
    if _engine is not None:
        _engine.dispose()
    _engine = None


def init_db() -> None:
    """Create tables, or upgrade an existing database in place (see ``app.db.migrate``)."""
    from app.db.migrate import upgrade

    upgrade(get_engine())


def abandon_stale_turns() -> int:
    """Close turns (and tool runs) still marked "running" by a server that stopped; returns how many turns.

    Called once at start-up, when no analysis can possibly be running. Finished turns are never touched.
    """
    from sqlmodel import select

    from app.db.models import ToolRun, Turn

    note = "Interrupted: the server stopped or the connection was lost before this analysis finished."
    with Session(get_engine(), expire_on_commit=False) as s:
        turns = s.exec(select(Turn).where(Turn.status == "running")).all()
        for t in turns:
            t.status, t.error = "error", note
            s.add(t)
        for r in s.exec(select(ToolRun).where(ToolRun.status == "running")).all():
            r.status, r.error = "error", note
            s.add(r)
        s.commit()
    return len(turns)


@contextmanager
def session_scope() -> Iterator[Session]:
    with Session(get_engine(), expire_on_commit=False) as s:
        yield s


def get_session() -> Iterator[Session]:
    with Session(get_engine(), expire_on_commit=False) as s:
        yield s
