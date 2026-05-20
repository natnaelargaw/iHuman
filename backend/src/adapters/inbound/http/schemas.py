"""Pydantic v2 request / response schemas for the HTTP layer.

These are boundary types only — they must never leak into the domain.
Serialisation concerns live here; domain logic lives in entities.py.
"""
from __future__ import annotations

from pydantic import BaseModel, Field, HttpUrl, field_validator


# ── Request schemas ───────────────────────────────────────────────────────────


class ImageURLRequest(BaseModel):
    """Payload for /v1/detect/person/url"""

    image_url: HttpUrl = Field(..., description="Publicly accessible image URL")


class ImageURLPromptRequest(BaseModel):
    """Payload for /v1/detect/prompt/url"""

    image_url: HttpUrl = Field(..., description="Publicly accessible image URL")
    prompt: str = Field(..., min_length=1, max_length=256, description="Natural-language detection query")


class PromptDetectRequest(BaseModel):
    """Payload for the prompt field in /v1/detect/prompt (multipart form)."""

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=256,
        description="Natural-language detection query, e.g. 'contains a dog'",
    )

    @field_validator("prompt")
    @classmethod
    def strip_prompt(cls, v: str) -> str:
        return v.strip()


# ── Response schemas ──────────────────────────────────────────────────────────


class PersonDetectionResponse(BaseModel):
    """Response for POST /v1/detect/person and POST /v1/detect/person/url"""

    contains_person: bool
    confidence: float = Field(..., ge=0.0, le=1.0)
    model: str
    latency_ms: float


class PromptDetectionResponse(BaseModel):
    """Response for POST /v1/detect/prompt"""

    matched: bool
    confidence: float = Field(..., ge=0.0, le=1.0)
    prompt: str
    model: str
    latency_ms: float


class HealthModelStatus(BaseModel):
    name: str
    path: str
    loaded: bool
    file_exists: bool
    size_mb: float | None = None


class HealthResponse(BaseModel):
    status: str
    uptime_seconds: float
    version: str
    environment: str
    models: list[HealthModelStatus]
    memory_mb: float
    cpu_percent: float
    python_version: str
    platform: str


class ErrorResponse(BaseModel):
    error: str
    detail: str | None = None
    code: str | None = None
