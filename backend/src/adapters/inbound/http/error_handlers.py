"""FastAPI exception handlers — translate domain errors to HTTP responses.

Each handler maps one domain exception to the right HTTP status code and a
consistent ErrorResponse body. No domain logic lives here.
"""
from __future__ import annotations

import logging

from fastapi import Request
from fastapi.responses import JSONResponse

from src.adapters.inbound.http.schemas import ErrorResponse
from src.domain.exceptions import (
    ImageDecodeError,
    ImageFetchError,
    ImageTooLargeError,
    ImageValidationError,
    InferenceError,
    ModelNotReadyError,
    UnsupportedMediaTypeError,
)

logger = logging.getLogger(__name__)


def _json_error(status: int, error: str, detail: str | None = None, code: str | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content=ErrorResponse(error=error, detail=detail, code=code).model_dump(),
    )


async def handle_unsupported_media_type(
    _: Request, exc: UnsupportedMediaTypeError
) -> JSONResponse:
    return _json_error(
        415,
        "Unsupported media type",
        detail=str(exc),
        code="UNSUPPORTED_MEDIA_TYPE",
    )


async def handle_image_too_large(_: Request, exc: ImageTooLargeError) -> JSONResponse:
    return _json_error(
        413,
        "Image too large",
        detail=str(exc),
        code="IMAGE_TOO_LARGE",
    )


async def handle_image_decode_error(_: Request, exc: ImageDecodeError) -> JSONResponse:
    return _json_error(
        422,
        "Invalid image",
        detail=str(exc),
        code="IMAGE_DECODE_ERROR",
    )


async def handle_image_validation_error(
    _: Request, exc: ImageValidationError
) -> JSONResponse:
    return _json_error(422, "Image validation failed", detail=str(exc), code="VALIDATION_ERROR")


async def handle_image_fetch_error(_: Request, exc: ImageFetchError) -> JSONResponse:
    return _json_error(
        502,
        "Failed to fetch image from URL",
        detail=str(exc),
        code="IMAGE_FETCH_ERROR",
    )


async def handle_model_not_ready(_: Request, exc: ModelNotReadyError) -> JSONResponse:
    logger.error("model not ready: %s", exc)
    return _json_error(
        503,
        "Model not ready",
        detail=str(exc),
        code="MODEL_NOT_READY",
    )


async def handle_inference_error(_: Request, exc: InferenceError) -> JSONResponse:
    logger.exception("inference error: %s", exc)
    return _json_error(
        500,
        "Inference failed",
        detail=str(exc),
        code="INFERENCE_ERROR",
    )


async def handle_value_error(_: Request, exc: ValueError) -> JSONResponse:
    return _json_error(422, "Invalid input", detail=str(exc), code="INVALID_INPUT")


async def handle_unhandled_exception(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("unhandled exception on %s %s", request.method, request.url)
    return _json_error(500, "Internal server error", code="INTERNAL_ERROR")


EXCEPTION_HANDLERS: dict[type[Exception], object] = {
    UnsupportedMediaTypeError: handle_unsupported_media_type,
    ImageTooLargeError: handle_image_too_large,
    ImageDecodeError: handle_image_decode_error,
    ImageValidationError: handle_image_validation_error,
    ImageFetchError: handle_image_fetch_error,
    ModelNotReadyError: handle_model_not_ready,
    InferenceError: handle_inference_error,
    ValueError: handle_value_error,
    Exception: handle_unhandled_exception,
}
