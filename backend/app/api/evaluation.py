"""Evaluation results written by evaluation/scripts/* (read-only; nothing here is computed on the fly)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter
from fastapi.responses import FileResponse

from app.config import get_settings
from app.core.errors import NotFound

router = APIRouter(prefix="/evaluation", tags=["evaluation"])

HOW_TO_RUN = [
    "python evaluation/scripts/eval_router.py",
    "python evaluation/scripts/eval_routed_vs_florence.py",
    "python evaluation/scripts/benchmark_latency.py",
    "python evaluation/scripts/score_india.py",
]


@router.get("/results", summary="All evaluation/results/*.json files and chart PNG names")
def results() -> dict[str, Any]:
    d = get_settings().results_dir
    files: list[dict[str, Any]] = []
    for p in sorted(d.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {"error": "file could not be parsed"}
        files.append(
            {
                "name": p.stem,
                "modified": datetime.fromtimestamp(p.stat().st_mtime, UTC).isoformat(),
                "data": data,
            }
        )
    charts = [p.name for p in sorted(d.glob("*.png"))]
    return {"files": files, "charts": charts, "how_to_run": HOW_TO_RUN}


@router.get(
    "/charts/{name}", summary="A chart PNG produced by an evaluation script", response_class=FileResponse
)
def chart(name: str) -> FileResponse:
    p = (get_settings().results_dir / name).resolve()
    if p.parent != get_settings().results_dir.resolve() or p.suffix != ".png" or not p.exists():
        raise NotFound("Chart", name)
    return FileResponse(p, media_type="image/png")
