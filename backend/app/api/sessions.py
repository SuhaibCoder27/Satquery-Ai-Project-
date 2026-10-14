"""Session history."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Query
from fastapi.responses import Response
from pydantic import BaseModel
from sqlmodel import col, func, select

from app.api.images import ImageOut, to_out
from app.core.errors import NotFound
from app.db.models import ChatSession, OverlayRecord, ToolRun, Turn
from app.db.session import session_scope
from app.geo.store import get_image_store

router = APIRouter(prefix="/sessions", tags=["sessions"])


class SessionSummary(BaseModel):
    id: str
    title: str
    created_at: datetime
    turn_count: int
    image: ImageOut | None
    before_image: ImageOut | None


class ToolRunOut(BaseModel):
    step: int
    tool: str
    args: dict[str, Any]
    status: str
    error: str | None
    latency_ms: float
    result: dict[str, Any]


class OverlayOut(BaseModel):
    id: str
    kind: str
    layer_type: str
    label: str
    url: str
    legend: list[dict[str, Any]]
    opacity: float


class TurnOut(BaseModel):
    id: str
    question: str
    answer: str
    status: str
    error: str | None
    plan: dict[str, Any]
    router_used: str
    composer_used: str
    latency_ms: float
    router_ms: float
    composer_ms: float
    created_at: datetime
    tool_runs: list[ToolRunOut]
    overlays: list[OverlayOut]


class SessionDetail(SessionSummary):
    turns: list[TurnOut]


def _images(sess: ChatSession) -> tuple[ImageOut | None, ImageOut | None]:
    store = get_image_store()
    a = store.get(sess.image_id)
    b = store.get(sess.other_image_id) if sess.other_image_id else None
    return (to_out(a) if a else None, to_out(b) if b else None)


@router.get("", response_model=list[SessionSummary], summary="List sessions (newest first)")
def list_sessions(limit: int = Query(50, ge=1, le=200)) -> list[SessionSummary]:
    with session_scope() as db:
        rows = db.exec(select(ChatSession).order_by(col(ChatSession.created_at).desc()).limit(limit)).all()
        out = []
        for s in rows:
            n = db.exec(select(func.count()).select_from(Turn).where(Turn.session_id == s.id)).one()
            img, before = _images(s)
            out.append(
                SessionSummary(
                    id=s.id,
                    title=s.title,
                    created_at=s.created_at,
                    turn_count=int(n),
                    image=img,
                    before_image=before,
                )
            )
    return out


@router.get(
    "/{session_id}", response_model=SessionDetail, summary="Session with turns, tool runs and overlays"
)
def get_session(session_id: str) -> SessionDetail:
    with session_scope() as db:
        s = db.get(ChatSession, session_id)
        if s is None:
            raise NotFound("Session", session_id)
        turns = db.exec(
            select(Turn).where(Turn.session_id == session_id).order_by(col(Turn.created_at))
        ).all()
        out_turns: list[TurnOut] = []
        for t in turns:
            runs = db.exec(select(ToolRun).where(ToolRun.turn_id == t.id).order_by(col(ToolRun.step))).all()
            ovs = db.exec(select(OverlayRecord).where(OverlayRecord.turn_id == t.id)).all()
            out_turns.append(
                TurnOut(
                    id=t.id, question=t.question, answer=t.answer, status=t.status, error=t.error, plan=t.plan,
                    router_used=t.router_used, composer_used=t.composer_used, latency_ms=t.latency_ms,
                    router_ms=t.router_ms, composer_ms=t.composer_ms, created_at=t.created_at,
                    tool_runs=[
                        ToolRunOut(step=r.step, tool=r.tool_name, args=r.args, status=r.status, error=r.error, latency_ms=r.latency_ms, result=r.result)
                        for r in runs
                    ],
                    overlays=[
                        OverlayOut(
                            id=o.id, kind=o.kind, layer_type=o.layer_type, label=o.label, url=f"/api/overlays/{o.id}",
                            legend=list(o.meta.get("legend", [])), opacity=float(o.meta.get("opacity", 0.7)),
                        )
                        for o in ovs
                    ],
                )
            )  # fmt: skip
        img, before = _images(s)
        return SessionDetail(
            id=s.id,
            title=s.title,
            created_at=s.created_at,
            turn_count=len(out_turns),
            image=img,
            before_image=before,
            turns=out_turns,
        )


@router.delete("/{session_id}", status_code=204, summary="Delete a session and its history")
def delete_session(session_id: str) -> Response:
    with session_scope() as db:
        s = db.get(ChatSession, session_id)
        if s is None:
            raise NotFound("Session", session_id)
        for t in db.exec(select(Turn).where(Turn.session_id == session_id)).all():
            for r in db.exec(select(ToolRun).where(ToolRun.turn_id == t.id)).all():
                db.delete(r)
            for o in db.exec(select(OverlayRecord).where(OverlayRecord.turn_id == t.id)).all():
                db.delete(o)
            db.flush()  # children first: SQLite enforces foreign keys
            db.delete(t)
            db.flush()
        db.delete(s)
        db.commit()
    return Response(status_code=204)
