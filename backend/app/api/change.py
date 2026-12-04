"""Change Intelligence Studio: pre-flight compatibility check and a deterministic two-image comparison.

``POST /api/change/compare`` streams the same Server-Sent Events as ``/api/chat`` (so the trace, saved sessions,
history and PDF reports work unchanged) but skips the LLM router: the user picked both images, the index and the
threshold, so the plan is fixed to one ``detect_change`` call.
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.api.streaming import stream_events
from app.core.errors import APIError
from app.core.orchestrator import create_session, run_turn
from app.geo.analysis import INDEX_DEFS
from app.geo.compat import CompatReport, check_compatibility
from app.geo.loader import ImageError
from app.geo.store import get_image_store
from app.router.plan import Plan, ToolCall

router = APIRouter(prefix="/change", tags=["change"])

IndexName = Literal["auto", "ndvi", "ndwi", "ndbi", "rgb"]


def _pair(before_id: str, after_id: str):  # type: ignore[no-untyped-def]
    store = get_image_store()
    try:
        return store.require(before_id), store.require(after_id)
    except ImageError as exc:
        raise APIError(404, "not_found", str(exc)) from exc


@router.get("/compatibility", response_model=CompatReport, summary="Can these two images be compared?")
def compatibility(before_image_id: str, after_image_id: str, index: IndexName = "auto") -> CompatReport:
    before, after = _pair(before_image_id, after_image_id)
    return check_compatibility(before, after, index)


class CompareRequest(BaseModel):
    before_image_id: str
    after_image_id: str
    index: IndexName = "auto"
    threshold: float | None = Field(
        None, gt=0, le=2, description="Minimum index difference counted as change"
    )
    method: Literal["auto", "baseline", "model"] = "auto"
    include_index_overlay: bool = Field(
        True,
        description="Also map the spectral index of the after image (when the index is NDVI / NDWI / NDBI)",
    )


@router.post(
    "/compare",
    summary="Compare two images (Server-Sent Events, same events as /api/chat)",
    response_class=StreamingResponse,
)
def compare(req: CompareRequest) -> StreamingResponse:
    before, after = _pair(req.before_image_id, req.after_image_id)
    report = check_compatibility(before, after, req.index)
    if not report.can_run:
        errors = [c.message for c in report.checks if c.level == "error"]
        raise APIError(422, "incompatible_images", " ".join(errors), details=report.model_dump())
    args: dict[str, object] = {"index": req.index, "method": req.method}
    if req.threshold is not None:
        args["threshold"] = req.threshold
    steps = [ToolCall(tool="detect_change", args=args)]
    resolved = report.recommended_index if req.index == "auto" else req.index
    if req.include_index_overlay and resolved in INDEX_DEFS:
        steps.append(ToolCall(tool="spectral_index", args={"index": resolved}))
    plan = Plan(
        steps=steps,
        source="fallback",
        fallback_reason="Comparison started from the Change Studio: tool and settings were chosen by the user.",
    )
    try:
        session_id = create_session(
            after.id, before.id, title=f"Change: {before.filename} -> {after.filename}"[:60]
        ).id
    except ImageError as exc:
        raise APIError(404, "not_found", str(exc)) from exc
    question = (
        f"What changed between {before.filename} (before) and {after.filename} (after)? "
        f"Compare them using {req.index if req.index != 'auto' else 'the best available'} differencing."
    )
    return StreamingResponse(
        stream_events(lambda cancel: run_turn(session_id, question, fixed_plan=plan, cancel_event=cancel)),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )
