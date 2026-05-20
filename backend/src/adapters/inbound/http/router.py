"""FastAPI router — the thin HTTP boundary layer.

Responsibilities:
  - Parse and validate HTTP input (file upload, JSON body, form fields)
  - Delegate to use cases via injected dependencies
  - Translate domain results into HTTP responses
  - Never contain business logic

All endpoints are async; CPU-bound work is pushed to thread pools inside the
use cases via asyncio.to_thread / run_in_executor.
"""
from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.responses import JSONResponse

from src.adapters.inbound.http.schemas import (
    HealthResponse,
    ImageURLRequest,
    ImageURLPromptRequest,
    PersonDetectionResponse,
    PromptDetectionResponse,
)
from src.application.detect_person import DetectPersonUseCase
from src.application.detect_prompt import DetectByPromptUseCase
from src.infrastructure.config import Settings, get_settings
from src.infrastructure.container import (
    get_detect_person_use_case,
    get_detect_prompt_use_case,
)
from src.infrastructure.health import build_health_report

logger = logging.getLogger(__name__)

router = APIRouter()


# ── Person detection ──────────────────────────────────────────────────────────


@router.post(
    "/v1/detect/person",
    response_model=PersonDetectionResponse,
    summary="Detect person in uploaded image",
    tags=["detection"],
)
async def detect_person_upload(
    file: Annotated[UploadFile, File(description="Image file (JPEG, PNG, WebP)")],
    use_case: Annotated[DetectPersonUseCase, Depends(get_detect_person_use_case)],
) -> PersonDetectionResponse:
    """Detect whether a person is present in a multipart-uploaded image."""
    content = await file.read()
    media_type = file.content_type or "application/octet-stream"

    result = await use_case.from_upload(content=content, media_type=media_type)

    return PersonDetectionResponse(
        contains_person=result.contains_person,
        confidence=result.confidence,
        model=result.model,
        latency_ms=result.latency_ms,
    )


@router.post(
    "/v1/detect/person/url",
    response_model=PersonDetectionResponse,
    summary="Detect person in image from URL",
    tags=["detection"],
)
async def detect_person_url(
    body: ImageURLRequest,
    use_case: Annotated[DetectPersonUseCase, Depends(get_detect_person_use_case)],
) -> PersonDetectionResponse:
    """Detect whether a person is present in an image fetched from a URL."""
    result = await use_case.from_url(url=str(body.image_url))

    return PersonDetectionResponse(
        contains_person=result.contains_person,
        confidence=result.confidence,
        model=result.model,
        latency_ms=result.latency_ms,
    )


# ── Promptable detection ──────────────────────────────────────────────────────


@router.post(
    "/v1/detect/prompt",
    response_model=PromptDetectionResponse,
    summary="Open-vocabulary prompt-based detection",
    tags=["detection"],
)
async def detect_by_prompt(
    file: Annotated[UploadFile, File(description="Image file (JPEG, PNG, WebP)")],
    prompt: Annotated[
        str,
        Form(
            min_length=1,
            max_length=256,
            description="Natural-language query, e.g. 'contains a dog'",
        ),
    ],
    use_case: Annotated[DetectByPromptUseCase, Depends(get_detect_prompt_use_case)],
) -> PromptDetectionResponse:
    """Detect whether an image matches an open-vocabulary text prompt.

    The underlying model (CLIP / MobileCLIP / SigLIP) is swappable via config
    without touching this endpoint.
    """
    content = await file.read()
    media_type = file.content_type or "application/octet-stream"

    result = await use_case.execute(
        content=content,
        media_type=media_type,
        prompt=prompt,
    )

    return PromptDetectionResponse(
        matched=result.matched,
        confidence=result.confidence,
        prompt=result.prompt,
        model=result.model,
        latency_ms=result.latency_ms,
    )


@router.post(
    "/v1/detect/prompt/url",
    response_model=PromptDetectionResponse,
    summary="Open-vocabulary prompt-based detection from URL",
    tags=["detection"],
)
async def detect_by_prompt_url(
    body: ImageURLPromptRequest,
    use_case: Annotated[DetectByPromptUseCase, Depends(get_detect_prompt_use_case)],
) -> PromptDetectionResponse:
    """Detect whether an image fetched from a URL matches a natural-language prompt."""
    result = await use_case.from_url(url=str(body.image_url), prompt=body.prompt)
    return PromptDetectionResponse(
        matched=result.matched,
        confidence=result.confidence,
        prompt=result.prompt,
        model=result.model,
        latency_ms=result.latency_ms,
    )


# ── Health ────────────────────────────────────────────────────────────────────


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service health and readiness",
    tags=["ops"],
)
async def health_check(
    settings: Annotated[Settings, Depends(get_settings)],
) -> JSONResponse:
    """Returns service health including model availability, memory, and uptime.

    HTTP 200 = service is up (models may be degraded).
    HTTP 503 = service is not ready to serve requests.
    """
    report = build_health_report(settings)
    status_code = 200 if report.status in ("healthy", "degraded") else 503

    logger.debug("health check", extra={"status": report.status})

    return JSONResponse(
        status_code=status_code,
        content=HealthResponse(
            status=report.status,
            uptime_seconds=report.uptime_seconds,
            version=report.version,
            environment=report.environment,
            models=[m.__dict__ for m in report.models],
            memory_mb=report.memory_mb,
            cpu_percent=report.cpu_percent,
            python_version=report.python_version,
            platform=report.platform,
        ).model_dump(),
    )
