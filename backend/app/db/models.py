"""SQLModel tables: images, chat sessions/turns, tool runs, overlays."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, Column
from sqlmodel import Field, SQLModel


def utcnow() -> datetime:
    return datetime.now(UTC)


class ImageRecord(SQLModel, table=True):
    __tablename__ = "images"

    id: str = Field(primary_key=True)
    filename: str
    path: str
    kind: str  # rgb | multispectral | sar | grayscale
    sensor: str | None = None  # sentinel-2 | sentinel-1 | unknown
    width: int
    height: int
    band_count: int
    band_names: list[str] = Field(default_factory=list, sa_column=Column(JSON))
    crs: str | None = None
    georeferenced: bool = False
    pixel_size_m: float | None = None
    bounds_wgs84: list[float] | None = Field(default=None, sa_column=Column(JSON))  # [w, s, e, n]
    meta: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    is_sample: bool = False
    created_at: datetime = Field(default_factory=utcnow)


class ChatSession(SQLModel, table=True):
    __tablename__ = "sessions"

    id: str = Field(primary_key=True)
    image_id: str = Field(foreign_key="images.id", index=True)
    other_image_id: str | None = Field(default=None, foreign_key="images.id")
    title: str = ""
    created_at: datetime = Field(default_factory=utcnow)


class Turn(SQLModel, table=True):
    __tablename__ = "turns"

    id: str = Field(primary_key=True)
    session_id: str = Field(foreign_key="sessions.id", index=True)
    question: str
    answer: str = ""
    status: str = "running"  # running | done | error
    error: str | None = None
    plan: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    router_used: str = ""  # llm | fallback
    composer_used: str = ""  # llm | template
    latency_ms: float = 0.0
    router_ms: float = 0.0
    composer_ms: float = 0.0
    created_at: datetime = Field(default_factory=utcnow)


class ToolRun(SQLModel, table=True):
    __tablename__ = "tool_runs"

    id: str = Field(primary_key=True)
    turn_id: str = Field(foreign_key="turns.id", index=True)
    step: int
    tool_name: str
    args: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    status: str = "pending"  # pending | running | ok | error
    error: str | None = None
    result: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    latency_ms: float = 0.0
    created_at: datetime = Field(default_factory=utcnow)


class OverlayRecord(SQLModel, table=True):
    __tablename__ = "overlays"

    id: str = Field(primary_key=True)
    turn_id: str | None = Field(default=None, foreign_key="turns.id", index=True)
    kind: str  # geojson | png
    layer_type: str  # boxes | mask | heatmap | change
    label: str
    path: str
    meta: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    created_at: datetime = Field(default_factory=utcnow)


class WatchArea(SQLModel, table=True):
    """A saved box plus an alert rule that the daily scheduler evaluates on every new Sentinel-2 scene."""

    __tablename__ = "watch_areas"

    id: str = Field(primary_key=True)
    name: str
    bbox: list[float] = Field(default_factory=list, sa_column=Column(JSON))  # [w, s, e, n]
    index: str = "ndwi"  # ndvi | ndwi | ndbi
    direction: str = "increase"  # increase | decrease | either
    threshold_pct: float = 20.0  # alert when the area changes by more than this vs the baseline
    max_cloud: float = 20.0
    enabled: bool = True
    created_at: datetime = Field(default_factory=utcnow)
    last_checked_at: datetime | None = None
    last_scene_id: str | None = None
    last_scene_date: str | None = None
    last_status: str = "never checked"
    last_error: str | None = None
    baseline: dict[str, Any] | None = Field(default=None, sa_column=Column(JSON))  # value_ha, scene_id, date


class WatchCheck(SQLModel, table=True):
    __tablename__ = "watch_checks"

    id: str = Field(primary_key=True)
    watch_id: str = Field(foreign_key="watch_areas.id", index=True)
    scene_id: str
    scene_date: str
    value_ha: float | None = None
    baseline_ha: float | None = None
    change_pct: float | None = None
    triggered: bool = False
    acknowledged: bool = False
    message: str = ""
    image_id: str | None = None
    overlays: list[dict[str, Any]] = Field(default_factory=list, sa_column=Column(JSON))
    metrics: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    created_at: datetime = Field(default_factory=utcnow)
