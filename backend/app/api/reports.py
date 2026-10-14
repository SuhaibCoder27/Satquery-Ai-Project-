"""PDF reports."""

from __future__ import annotations

from fastapi import APIRouter, Query
from fastapi.responses import FileResponse

from app.core.errors import NotFound
from app.reports.pdf import build_report

router = APIRouter(prefix="/reports", tags=["reports"])


@router.post(
    "/{session_id}", summary="Generate a PDF report for a session (or one turn)", response_class=FileResponse
)
def create_report(session_id: str, turn_id: str | None = Query(None)) -> FileResponse:
    path = build_report(session_id, turn_id)
    if path is None:
        raise NotFound("Session", session_id)
    return FileResponse(path, media_type="application/pdf", filename=f"satquery_report_{session_id}.pdf")
