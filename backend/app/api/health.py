from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from app import __version__
from app.config import get_settings
from app.core.device import cuda_available, resolved_profile

router = APIRouter(tags=["system"])


@router.get("/health", summary="Liveness and environment summary")
def health() -> dict[str, Any]:
    s = get_settings()
    return {
        "status": "ok",
        "version": __version__,
        "profile": resolved_profile(),
        "cuda": cuda_available(),
        "demo_mode": s.demo_mode,
        "router_model": s.ollama_model,
    }
