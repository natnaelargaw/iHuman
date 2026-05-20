"""Application entry point.

Wires together all layers:
  1. Reads configuration
  2. Configures structured logging
  3. Builds the FastAPI application with lifespan management
  4. Registers routes and exception handlers
  5. Starts uvicorn (when run directly)

Nothing domain-specific lives here — this file is pure plumbing.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.adapters.inbound.http.error_handlers import EXCEPTION_HANDLERS
from src.adapters.inbound.http.router import router
from src.infrastructure.config import get_settings
from src.infrastructure.logging_config import configure_logging

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Runs once at startup and once at shutdown.

    Eager model pre-warm is intentionally deferred to first request (lazy init)
    so the container starts fast and health probes pass immediately.
    Override by calling get_person_detector() here if instant-ready warm-up
    is preferred.
    """
    settings = get_settings()
    logger.info(
        "service starting",
        extra={
            "env": settings.app_env,
            "yolo_model": str(settings.yolo_model_path),
            "input_size": settings.yolo_input_size,
        },
    )
    yield
    logger.info("service shutting down")


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(level=settings.log_level, fmt=settings.log_format)

    app = FastAPI(
        title="Human Presence Detection Service",
        description=(
            "Local-first AI backend for person detection and open-vocabulary "
            "image classification using ONNX Runtime."
        ),
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # Register domain → HTTP exception translations
    for exc_type, handler in EXCEPTION_HANDLERS.items():
        app.add_exception_handler(exc_type, handler)  # type: ignore[arg-type]

    # CORS — tighten in production
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if settings.app_env != "production" else [],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    app.include_router(router)
    return app


app = create_app()


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        workers=1,          # single worker for shared ONNX session
        log_config=None,    # structlog owns all logging
        reload=get_settings().app_env == "development",
    )
