"""Tool contract shared by every specialist: schema, ToolResult and the registry."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field


class ToolError(Exception):
    """Raised when a tool cannot run on the given input. The message is shown to the user."""


class LegendItem(BaseModel):
    label: str
    color: str  # CSS colour


class OverlayRef(BaseModel):
    """Reference to a stored overlay layer (GeoJSON or PNG)."""

    id: str
    kind: str  # "geojson" | "png"
    layer_type: str  # boxes | mask | heatmap | change
    label: str
    legend: list[LegendItem] = Field(default_factory=list)
    opacity: float = 0.7


class ToolResult(BaseModel):
    summary: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    overlays: list[OverlayRef] = Field(default_factory=list)
    latency_ms: float = 0.0
    model_name: str = ""
    model_version: str = ""
    used_finetuned: bool = False
    limitations: list[str] = Field(default_factory=list)


class Tool(ABC):
    """A specialist. Subclasses set the class attributes and implement ``_execute``."""

    name: str
    description: str  # shown to the router LLM, so write it as guidance for choosing the tool
    input_schema: dict[str, Any]  # JSON schema of the *extra* args (image id is implicit)
    model_key: str | None = None  # key in the ModelManager, if the tool uses a model
    needs_second_image: bool = False
    uses_band_names: bool = False  # True when results depend on which band is NIR / SWIR / VV ...

    def sanitize_args(self, args: dict[str, Any], question: str) -> dict[str, Any]:
        """Hook: drop planner-invented argument values that the user did not ask for."""
        return args

    @abstractmethod
    def _execute(self, image_ref: str, **args: Any) -> ToolResult: ...

    def run(self, image_ref: str, **args: Any) -> ToolResult:
        """Run the tool, measuring latency. ``image_ref`` is an image id in the image store."""
        from app.geo.loader import ImageError

        t0 = time.perf_counter()
        try:
            result = self._execute(image_ref, **args)
        except ImageError as exc:
            raise ToolError(str(exc)) from exc
        result.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        if self.uses_band_names:
            self._note_inferred_bands(image_ref, result)
        if self.model_key:
            from app.core.model_manager import get_model_manager

            get_model_manager().record(self.model_key, result.latency_ms)
        return result

    @staticmethod
    def _note_inferred_bands(image_ref: str, result: ToolResult) -> None:
        from app.geo.store import get_image_store

        info = get_image_store().get(image_ref)
        if info is not None and info.extra.get("bands_inferred"):
            result.limitations.append(
                f"The file has no band descriptions, so band names ({', '.join(info.band_names)}) were assumed "
                f"from the band count. Results are only valid if the bands really are in that order."
            )

    def spec(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> Tool:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool name: {tool.name}")
        self._tools[tool.name] = tool
        return tool

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError:
            raise KeyError(f"unknown tool '{name}'") from None

    def has(self, name: str) -> bool:
        return name in self._tools

    def names(self) -> list[str]:
        return list(self._tools)

    def all(self) -> list[Tool]:
        return list(self._tools.values())

    def specs(self) -> list[dict[str, Any]]:
        return [t.spec() for t in self._tools.values()]

    def prompt_block(self) -> str:
        """Tool descriptions as they appear in the router prompt."""
        lines = []
        for t in self._tools.values():
            props = t.input_schema.get("properties", {})
            args = ", ".join(
                f"{k}: {v.get('type', 'any')}" + (f" in {v['enum']}" if "enum" in v else "")
                for k, v in props.items()
            )
            lines.append(f"- {t.name}({args}): {t.description}")
        return "\n".join(lines)


_registry: ToolRegistry | None = None


def get_registry() -> ToolRegistry:
    """Global registry, built on first use."""
    global _registry
    if _registry is None:
        from app.tools import build_registry

        _registry = build_registry()
    return _registry


def reset_registry() -> None:
    global _registry
    _registry = None
