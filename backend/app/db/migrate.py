"""Safe, dependency-free schema upgrades for the SQLite database.

``SQLModel.metadata.create_all`` creates missing *tables* but never changes existing ones, so a column added in a
later release would make old databases fail at the first query. ``upgrade`` closes that gap for the only kind of
change this project has made so far (adding tables and adding columns):

1. missing tables are created;
2. missing columns are added with ``ALTER TABLE ... ADD COLUMN`` when that is safe (nullable, or with a plain
   default value). Before the first change, the SQLite file is copied to ``<name>.bak-<timestamp>``;
3. a version number is stored in ``schema_info`` (a database that has none is stamped as the baseline, version 1,
   after step 2, so existing user data is adopted in place, never recreated);
4. a new column that is NOT NULL without a plain default is *not* guessed at: ``SchemaMismatch`` explains what
   to do and the database is left untouched. Changed column types, renames and drops are NOT detected.

Recovery: stop the app and copy the ``.bak-*`` file back over ``satquery.db`` (docs/ARCHITECTURE.md).
If the schema ever needs renames, drops or data rewrites, adopt Alembic at that point, stamping version 1 as the base.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import Column, inspect, text
from sqlalchemy.engine import Engine
from sqlmodel import SQLModel

from app.core.logging import get_logger
from app.db import models  # noqa: F401  (registers the tables on SQLModel.metadata)

log = get_logger("migrate")

SCHEMA_VERSION = 1  # 1 = the tables and columns of Phase 9
_INFO = "schema_info"


class SchemaMismatch(RuntimeError):
    """The database differs from the models in a way that cannot be upgraded automatically."""


def _literal(col: Column[Any]) -> str | None:
    """SQL literal for a plain scalar default, else None."""
    d = col.default
    if d is None or not getattr(d, "is_scalar", False):
        return None
    v = d.arg  # type: ignore[attr-defined]
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, int | float):
        return repr(v)
    if isinstance(v, str):
        return "'" + v.replace("'", "''") + "'"
    return None


def _sqlite_file(engine: Engine) -> Path | None:
    if engine.dialect.name != "sqlite":
        return None
    db = engine.url.database
    return Path(db) if db and db != ":memory:" else None


def backup_sqlite(engine: Engine) -> Path | None:
    """Copy the database file (consistently, via the sqlite backup API) next to itself."""
    src = _sqlite_file(engine)
    if src is None or not src.exists():
        return None
    dest = src.with_name(f"{src.name}.bak-{datetime.now(UTC):%Y%m%d-%H%M%S}")
    with sqlite3.connect(src) as a, sqlite3.connect(dest) as b:
        a.backup(b)
    log.info("database backed up before upgrade", extra={"backup": dest.name})
    return dest


def pending_columns(engine: Engine) -> list[tuple[str, Column[Any]]]:
    """(table, column) pairs that exist in the models but not in the database."""
    insp = inspect(engine)
    out: list[tuple[str, Column[Any]]] = []
    for table in SQLModel.metadata.sorted_tables:
        if not insp.has_table(table.name):
            continue
        have = {c["name"] for c in insp.get_columns(table.name)}
        out += [(table.name, c) for c in table.columns if c.name not in have]
    return out


def get_version(engine: Engine) -> int | None:
    if not inspect(engine).has_table(_INFO):
        return None
    with engine.connect() as conn:
        row = conn.execute(text(f"SELECT value FROM {_INFO} WHERE key = 'version'")).first()
    return int(row[0]) if row else None


def _set_version(engine: Engine, version: int) -> None:
    with engine.begin() as conn:
        conn.execute(text(f"CREATE TABLE IF NOT EXISTS {_INFO} (key VARCHAR PRIMARY KEY, value VARCHAR)"))
        conn.execute(
            text(f"INSERT OR REPLACE INTO {_INFO} (key, value) VALUES ('version', :v)"), {"v": str(version)}
        )


def upgrade(engine: Engine) -> dict[str, Any]:
    """Create/upgrade the schema in place. Returns a report (used by tests and the startup log)."""
    existing = get_version(engine)
    if existing is not None and existing > SCHEMA_VERSION:
        raise SchemaMismatch(
            f"The database is schema version {existing}, newer than this app supports ({SCHEMA_VERSION}). "
            "Update the app or restore an older database backup."
        )
    insp = inspect(engine)
    had_tables = any(insp.has_table(t.name) for t in SQLModel.metadata.sorted_tables)
    pending = pending_columns(engine)
    unsafe = [f"{t}.{c.name}" for t, c in pending if not (c.nullable or _literal(c) is not None)]
    if unsafe:
        raise SchemaMismatch(
            "These new columns are NOT NULL without a plain default and cannot be added to an existing "
            f"table automatically: {', '.join(unsafe)}. Give them a default or migrate manually; "
            "the database was not changed."
        )
    backup = backup_sqlite(engine) if (pending and had_tables) else None
    added: list[str] = []
    for table, col in pending:
        ddl = f'ALTER TABLE "{table}" ADD COLUMN "{col.name}" {col.type.compile(engine.dialect)}'
        lit = _literal(col)
        if lit is not None:
            ddl += f" DEFAULT {lit}"
        if not col.nullable and lit is not None:
            ddl += " NOT NULL"
        with engine.begin() as conn:
            conn.execute(text(ddl))
        added.append(f"{table}.{col.name}")
    SQLModel.metadata.create_all(engine)  # new tables (never touches existing ones)
    _set_version(engine, SCHEMA_VERSION)
    report = {
        "version_before": existing,
        "version_after": SCHEMA_VERSION,
        "adopted_existing_database": existing is None and had_tables,
        "columns_added": added,
        "backup": backup.name if backup else None,
    }
    if added or report["adopted_existing_database"]:
        log.info("database schema upgraded", extra=report)
    return report
