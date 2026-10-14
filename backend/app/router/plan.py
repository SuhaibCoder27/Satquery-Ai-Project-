"""Plan and routing-context types."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.geo.loader import ImageInfo


class ToolCall(BaseModel):
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)


class Plan(BaseModel):
    steps: list[ToolCall] = Field(default_factory=list)
    source: Literal["llm", "fallback"] = "fallback"
    unanswerable: str | None = None  # reason when the question cannot be answered with the available tools
    issues: list[str] = Field(default_factory=list)  # repairs / rejections, shown in the trace
    fallback_reason: str | None = None
    latency_ms: float = 0.0


class RouteContext(BaseModel):
    """What the router knows about the session."""

    image: ImageInfo
    before_image: ImageInfo | None = None

    def image_summary(self) -> dict[str, Any]:
        i = self.image
        out: dict[str, Any] = {
            "kind": i.kind,
            "sensor": i.sensor,
            "bands": i.band_names,
            "georeferenced": i.georeferenced,
            "size_px": [i.width, i.height],
            "pixel_size_m": round(i.pixel_size_m, 2) if i.pixel_size_m else None,
            "second_image_available": self.before_image is not None,
        }
        if self.before_image:
            out["second_image"] = {"kind": self.before_image.kind, "bands": self.before_image.band_names}
        return out
