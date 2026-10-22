"""Schema upgrade behaviour: fresh database, adoption of an existing one, additive upgrade, refusal of risky changes."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text
from sqlmodel import Field, SQLModel

from app.db import migrate
from app.db.migrate import SCHEMA_VERSION, SchemaMismatch, get_version, upgrade


def engine_for(path: Path):
    return create_engine(f"sqlite:///{path.as_posix()}")


def test_fresh_database_gets_all_tables_and_version(tmp_path):
    eng = engine_for(tmp_path / "fresh.db")
    rep = upgrade(eng)
    assert rep["version_before"] is None and rep["version_after"] == SCHEMA_VERSION
    assert rep["columns_added"] == [] and rep["backup"] is None and not rep["adopted_existing_database"]
    tables = {r[0] for r in sqlite3.connect(tmp_path / "fresh.db").execute("select name from sqlite_master")}
    assert {"images", "sessions", "turns", "tool_runs", "overlays", "watch_areas", "watch_checks"} <= tables
    assert get_version(eng) == SCHEMA_VERSION


def test_upgrade_is_idempotent(tmp_path):
    eng = engine_for(tmp_path / "x.db")
    upgrade(eng)
    again = upgrade(eng)
    assert again["version_before"] == SCHEMA_VERSION and again["columns_added"] == []


def test_existing_unversioned_database_is_adopted_with_data_intact(tmp_path):
    db = tmp_path / "old.db"
    eng = engine_for(db)
    SQLModel.metadata.create_all(eng)  # what Phase 0 to 9 did: tables, no version table
    with eng.begin() as c:
        c.execute(
            text(
                "insert into sessions (id, image_id, title, created_at) values ('s1','i1','keep me','2026-01-01')"
            )
        )
    # sessions.image_id has a foreign key to images; sqlite does not enforce it on this connection
    rep = upgrade(eng)
    assert rep["adopted_existing_database"] and rep["columns_added"] == [] and rep["backup"] is None
    with eng.connect() as c:
        assert c.execute(text("select title from sessions where id='s1'")).scalar() == "keep me"


def test_missing_column_is_added_with_backup_and_data_preserved(tmp_path):
    db = tmp_path / "older.db"
    eng = engine_for(db)
    SQLModel.metadata.create_all(eng)
    with eng.begin() as c:
        c.execute(
            text(
                "insert into images (id, filename, path, kind, width, height, band_count, band_names, "
                "georeferenced, is_sample, meta, created_at) values "
                "('i1','a.png','p','rgb',10,10,3,'[]',0,0,'{}','2026-01-01')"
            )
        )
        c.execute(
            text("alter table images drop column sensor")
        )  # simulate a database from before 'sensor' existed
    assert any(t == "images" and col.name == "sensor" for t, col in migrate.pending_columns(eng))
    rep = upgrade(eng)
    assert rep["columns_added"] == ["images.sensor"]
    assert rep["backup"] and (tmp_path / rep["backup"]).exists()
    with eng.connect() as c:
        assert c.execute(text("select filename from images where id='i1'")).scalar() == "a.png"
        assert c.execute(text("select sensor from images where id='i1'")).scalar() in (None, "unknown")
    # the backup is the pre-upgrade file: it still lacks the column
    cols = [r[1] for r in sqlite3.connect(tmp_path / rep["backup"]).execute("pragma table_info(images)")]
    assert "sensor" not in cols and "filename" in cols


def test_not_null_column_without_default_is_refused_and_database_untouched(tmp_path, monkeypatch):
    db = tmp_path / "risky.db"
    eng = engine_for(db)
    SQLModel.metadata.create_all(eng)

    class Risky(SQLModel, table=True):
        __tablename__ = "risky_things"
        id: str = Field(primary_key=True)

    with eng.begin() as c:
        c.execute(text("create table risky_things (id varchar primary key)"))
    # add a required column to the model after the table already exists
    from sqlalchemy import Column, String

    col = Column("must_have", String, nullable=False)
    Risky.__table__.append_column(col)  # type: ignore[attr-defined]
    try:
        before = db.read_bytes()
        with pytest.raises(SchemaMismatch, match="risky_things.must_have"):
            upgrade(eng)
        assert get_version(eng) is None
        assert not list(tmp_path.glob("*.bak-*"))
        assert db.read_bytes() == before
    finally:
        SQLModel.metadata.remove(Risky.__table__)  # type: ignore[attr-defined]


def test_database_from_a_newer_app_is_refused(tmp_path):
    eng = engine_for(tmp_path / "new.db")
    upgrade(eng)
    with eng.begin() as c:
        c.execute(
            text("update schema_info set value = :v where key='version'"), {"v": str(SCHEMA_VERSION + 1)}
        )
    with pytest.raises(SchemaMismatch, match="newer"):
        upgrade(eng)


def test_real_application_database_upgrade_path(client):
    """The app's own database (created by init_db at test start) is already versioned and consistent."""
    from app.db.session import get_engine

    assert get_version(get_engine()) == SCHEMA_VERSION
    assert migrate.pending_columns(get_engine()) == []
