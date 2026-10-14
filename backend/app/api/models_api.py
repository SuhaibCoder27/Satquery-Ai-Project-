"""Model and LLM status."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from app.config import get_settings
from app.core.device import cuda_available, resolved_profile
from app.core.errors import NotFound
from app.core.model_manager import get_model_manager
from app.router.ollama import check_available
from app.tools.base import get_registry

router = APIRouter(prefix="/models", tags=["models"])


class WarmupRequest(BaseModel):
    keys: list[str] | None = None


@router.get("/status", summary="Loaded models, device, fine-tuned vs pretrained, latency; LLM availability")
def status() -> dict[str, Any]:
    get_registry()  # make sure models are registered
    s = get_settings()
    ok, reason = check_available(force=True)
    return {
        "profile": resolved_profile(),
        "cuda": cuda_available(),
        "models": get_model_manager().status(),
        "llm": {
            "provider": "ollama",
            "model": s.ollama_model,
            "url": s.ollama_url,
            "available": ok,
            "reason": reason or None,
            "router_enabled": s.use_llm_router,
            "composer_enabled": s.use_llm_composer,
        },
        "tools": [t.spec() for t in get_registry().all()],
    }


@router.post("/warmup", summary="Load models into memory now (slow the first time)")
def warmup(req: WarmupRequest | None = None) -> dict[str, str]:
    mm = get_model_manager()
    get_registry()
    keys = req.keys if req and req.keys else None
    for k in keys or []:
        if not mm.has(k):
            raise NotFound("Model", k)
    return mm.warm_up(keys)
