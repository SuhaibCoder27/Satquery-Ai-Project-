"""POST /api/chat: one question, streamed as Server-Sent Events."""

from __future__ import annotations

from collections.abc import Iterator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.api.streaming import format_event, stream_events
from app.core.errors import APIError, NotFound
from app.core.orchestrator import Event, create_session, run_turn
from app.db.models import ChatSession
from app.db.session import session_scope
from app.geo.loader import ImageError

router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    question: str = Field(
        min_length=1, max_length=1000, description="Natural-language question about the image"
    )
    session_id: str | None = Field(None, description="Continue an existing session")
    image_id: str | None = Field(None, description="Image to analyse (required when starting a session)")
    before_image_id: str | None = Field(
        None, description="Optional earlier image for change detection / flood comparison"
    )


def sse(events: Iterator[Event]) -> Iterator[str]:
    for ev in events:
        yield format_event(ev)


@router.post(
    "/chat",
    summary="Ask a question (Server-Sent Events)",
    response_class=StreamingResponse,
    responses={
        200: {
            "description": (
                "`text/event-stream` with events: `turn_started`, `plan_created`, `tool_started`, `tool_finished`, "
                "`answer_token`, optional `answer_replace`, `answer_done` (or `error`)."
            ),
            "content": {"text/event-stream": {}},
        }
    },
)
def chat(req: ChatRequest) -> StreamingResponse:
    question = req.question.strip()
    if not question:
        raise APIError(422, "validation_error", "The question must not be empty.")
    if req.session_id:
        with session_scope() as db:
            sess = db.get(ChatSession, req.session_id)
        if sess is None:
            raise NotFound("Session", req.session_id)
        session_id = sess.id
    else:
        if not req.image_id:
            raise APIError(400, "image_required", "Provide image_id (or an existing session_id).")
        try:
            session_id = create_session(req.image_id, req.before_image_id).id
        except ImageError as exc:
            raise APIError(404, "not_found", str(exc)) from exc
    return StreamingResponse(
        stream_events(lambda cancel: run_turn(session_id, question, cancel_event=cancel)),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )
