"""Overlay storage: GeoJSON and PNG layers on disk, indexed in SQLite, referenced by id."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from app.config import get_settings
from app.db.models import OverlayRecord
from app.db.session import session_scope
from app.geo.render import png_bytes
from app.tools.base import LegendItem, OverlayRef


def save_geojson(
    fc: dict[str, Any],
    layer_type: str,
    label: str,
    legend: list[LegendItem] | None = None,
    opacity: float = 0.9,
) -> OverlayRef:
    oid = uuid.uuid4().hex[:12]
    path = get_settings().overlays_dir / f"{oid}.json"
    path.write_text(json.dumps(fc), encoding="utf-8")
    return _record(oid, "geojson", layer_type, label, path, legend, opacity)


def save_png(
    rgba: np.ndarray,
    layer_type: str,
    label: str,
    legend: list[LegendItem] | None = None,
    opacity: float = 0.7,
) -> OverlayRef:
    oid = uuid.uuid4().hex[:12]
    path = get_settings().overlays_dir / f"{oid}.png"
    path.write_bytes(png_bytes(rgba))
    return _record(oid, "png", layer_type, label, path, legend, opacity)


def _record(
    oid: str,
    kind: str,
    layer_type: str,
    label: str,
    path: Path,
    legend: list[LegendItem] | None,
    opacity: float,
) -> OverlayRef:
    legend = legend or []
    with session_scope() as s:
        s.add(
            OverlayRecord(
                id=oid, kind=kind, layer_type=layer_type, label=label, path=str(path),
                meta={"legend": [x.model_dump() for x in legend], "opacity": opacity},
            )
        )  # fmt: skip
        s.commit()
    return OverlayRef(id=oid, kind=kind, layer_type=layer_type, label=label, legend=legend, opacity=opacity)


def get_overlay(oid: str) -> OverlayRecord | None:
    with session_scope() as s:
        return s.get(OverlayRecord, oid)


def attach_to_turn(overlay_ids: list[str], turn_id: str) -> None:
    if not overlay_ids:
        return
    with session_scope() as s:
        for oid in overlay_ids:
            rec = s.get(OverlayRecord, oid)
            if rec:
                rec.turn_id = turn_id
                s.add(rec)
        s.commit()
