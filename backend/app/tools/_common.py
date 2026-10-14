"""Helpers shared by tools."""

from __future__ import annotations

import os
from pathlib import Path

from app.config import get_settings
from app.geo.loader import ImageInfo
from app.geo.store import get_image_store
from app.tools.base import ToolError


def load_info(image_ref: str) -> ImageInfo:
    info = get_image_store().get(image_ref)
    if info is None:
        raise ToolError(f"Image '{image_ref}' was not found. Upload it again or choose a sample image.")
    return info


def num(x: float | int | None, nd: int = 2) -> float | int | None:
    """Round for metrics so the summary text and the metrics table show identical numbers."""
    if x is None:
        return None
    if isinstance(x, int):
        return x
    return round(float(x), nd)


def models_path(*parts: str) -> Path:
    return get_settings().models_dir.joinpath(*parts)


def display_pixel_size(info: ImageInfo) -> str:
    return f"{info.pixel_size_m:.1f} m/px" if info.pixel_size_m else "unknown pixel size"


def use_offline_hub_if_cached(model_id: str) -> None:
    """If a HF model is already in the local cache, avoid network lookups (fully offline operation)."""
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(model_id, "config.json")
        if isinstance(cached, str):
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
    except Exception:
        pass
