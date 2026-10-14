"""Specialist tools. ``build_registry`` wires every tool and registers its model."""

from __future__ import annotations

from app.tools.base import ToolRegistry


def build_registry() -> ToolRegistry:
    reg = ToolRegistry()
    return reg
