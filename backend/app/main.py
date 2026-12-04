"""FastAPI application entry point."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api import health
from app.config import get_settings
from app.core.device import resolved_profile
from app.core.errors import install_error_handlers
from app.core.logging import get_logger, setup_logging
from app.db.session import abandon_stale_turns, init_db

log = get_logger("main")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_json)
    init_db()
    if stale := abandon_stale_turns():
        log.warning("closed turns left running by an earlier run", extra={"turns": stale})
    from app.core.model_manager import get_model_manager
    from app.tools.base import get_registry

    get_registry()  # build tools (registers models with the manager)
    log.info(
        "satquery started",
        extra={"profile": resolved_profile(), "demo_mode": settings.demo_mode, "version": __version__},
    )
    if settings.demo_mode:
        import threading

        from app.router.ollama import warm_up as warm_up_llm

        def _warm() -> None:
            log.info("llm warm-up", extra={"ok": warm_up_llm()})
            log.info("model warm-up finished", extra=get_model_manager().warm_up())

        threading.Thread(target=_warm, daemon=True, name="warmup").start()
    scheduler: asyncio.Task[None] | None = None
    if settings.live_enabled and settings.live_scheduler_enabled:
        from app.live.watch import scheduler_loop

        scheduler = asyncio.create_task(scheduler_loop(), name="watch-scheduler")
    yield
    if scheduler is not None:
        scheduler.cancel()
    from app.router.executor import get_runner

    stopped = get_runner().cancel_all()  # running tool jobs stop at their next raster read
    if stopped:
        log.info("shutdown: asked running tool jobs to stop", extra={"jobs": stopped})


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="SatQuery AI",
        version=__version__,
        description=(
            "Interactive vision-language assistant for multimodal remote sensing analysis. "
            "A local LLM router plans specialist tool calls; every number comes from a tool."
        ),
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    install_error_handlers(app)
    app.include_router(health.router)

    from app.api import (
        change,
        chat,
        evaluation,
        images,
        live,
        models_api,
        overlays,
        reports,
        samples,
        sessions,
    )

    for r in (images, chat, sessions, overlays, models_api, samples, reports, evaluation, live, change):
        app.include_router(r.router, prefix="/api")

    return app


setup_logging(get_settings().log_level, get_settings().log_json)
app = create_app()
