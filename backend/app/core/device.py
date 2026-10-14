"""Hardware profile resolution: ``lite`` (CPU) vs ``gpu`` (CUDA when available)."""

from __future__ import annotations

from functools import lru_cache

from app.config import get_settings


@lru_cache
def cuda_available() -> bool:
    try:
        import torch  # type: ignore[import-not-found]

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def resolved_profile() -> str:
    """``auto`` -> ``gpu`` if CUDA is available else ``lite``."""
    p = get_settings().profile
    if p == "auto":
        return "gpu" if cuda_available() else "lite"
    if p == "gpu" and not cuda_available():
        return "lite"
    return p


def torch_device() -> str:
    return "cuda" if resolved_profile() == "gpu" else "cpu"
