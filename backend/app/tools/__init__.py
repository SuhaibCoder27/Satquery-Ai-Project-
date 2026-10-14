"""Specialist tools. ``build_registry`` wires every tool and registers its model."""

from __future__ import annotations

from app.tools.base import ToolRegistry


def build_registry() -> ToolRegistry:
    from app.tools import change, detect, flood, florence, segment
    from app.tools.spectral import SpectralIndexTool

    for mod in (detect, segment, florence, change, flood):
        mod.register_model()
    reg = ToolRegistry()
    for tool in (
        florence.DescribeSceneTool(),
        florence.VQATool(),
        detect.DetectTool(),
        segment.SegmentTool(),
        SpectralIndexTool(),
        change.ChangeTool(),
        flood.FloodTool(),
    ):
        reg.register(tool)
    return reg
