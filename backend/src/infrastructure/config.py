"""Centralised settings loaded from environment / .env file.

Pydantic-settings v2 validates and coerces all values at startup, giving
clear error messages before the service binds to any port.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Service identity ──────────────────────────────────────────────────
    app_env: str = Field("development", description="deployment environment")
    log_level: str = Field("INFO", description="root log level")
    log_format: str = Field("json", description="'json' or 'text'")

    # ── Promptable model selection ────────────────────────────────────────
    prompt_model: str = Field(
        "siglip",
        description="Which model to use for /v1/detect/prompt — 'siglip' or 'clip'",
    )

    # ── Model paths ───────────────────────────────────────────────────────
    yolo_model_path: Path = Field(
        Path("models/yolov8n.onnx"),
        description="Path to YOLOv8n / YOLOv9-tiny ONNX file",
    )

    # SigLIP SO400M-patch14-384 (default prompt model)
    siglip_vision_model_path: Path = Field(
        Path("models/siglip_vision.onnx"),
        description="Path to SigLIP vision encoder ONNX",
    )
    siglip_text_model_path: Path = Field(
        Path("models/siglip_text.onnx"),
        description="Path to SigLIP text encoder ONNX",
    )
    siglip_tokenizer_path: Path = Field(
        Path("models/siglip_tokenizer.model"),
        description="Path to SigLIP SentencePiece tokenizer model file",
    )

    # CLIP ViT-B/32 (legacy fallback, set PROMPT_MODEL=clip to activate)
    clip_vision_model_path: Path = Field(
        Path("models/clip_vision.onnx"),
        description="Path to CLIP vision encoder ONNX",
    )
    clip_text_model_path: Path = Field(
        Path("models/clip_text.onnx"),
        description="Path to CLIP text encoder ONNX",
    )
    clip_tokenizer_path: Path = Field(
        Path("models/clip_tokenizer.json"),
        description="Path to CLIP tokenizer JSON (HuggingFace tokenizers format)",
    )

    # ── Inference tuning ──────────────────────────────────────────────────
    person_confidence_threshold: float = Field(
        0.45, ge=0.0, le=1.0, description="Min YOLO score to declare a person present"
    )
    yolo_input_size: int = Field(
        640, description="Square input resolution for YOLO (640 or 320)"
    )
    onnx_intra_op_threads: int = Field(
        1, ge=1, description="ONNX intra-op thread count — keep 1 for mobile parity"
    )
    onnx_inter_op_threads: int = Field(
        1, ge=1, description="ONNX inter-op thread count"
    )

    # ── HTTP / Security ───────────────────────────────────────────────────
    max_image_bytes: int = Field(
        10 * 1024 * 1024, description="Max accepted image payload in bytes"
    )
    url_fetch_timeout_seconds: float = Field(
        10.0, gt=0, description="HTTP timeout for URL image fetches"
    )
    url_max_redirects: int = Field(
        3, ge=0, description="Max HTTP redirects when fetching image URLs"
    )

    # ── Promptable detection ──────────────────────────────────────────────
    prompt_confidence_threshold: float = Field(
        0.025, ge=0.0, le=1.0,
        description=(
            "Min sigmoid score to declare a match. SigLIP uses sigmoid(cos·scale+bias); "
            "correct matches typically score 0.03–0.10 and non-matches ~0.000–0.005. "
            "Use 0.03 for SigLIP; for CLIP cosine-similarity scoring use 0.25."
        ),
    )
    prompt_max_length: int = Field(
        256, description="Maximum accepted prompt character count"
    )

    @field_validator("prompt_model")
    @classmethod
    def _validate_prompt_model(cls, v: str) -> str:
        allowed = {"siglip", "clip"}
        lower = v.lower()
        if lower not in allowed:
            raise ValueError(f"prompt_model must be one of {allowed}")
        return lower

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in allowed:
            raise ValueError(f"log_level must be one of {allowed}")
        return upper

    @field_validator("log_format")
    @classmethod
    def _validate_log_format(cls, v: str) -> str:
        if v.lower() not in {"json", "text"}:
            raise ValueError("log_format must be 'json' or 'text'")
        return v.lower()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached singleton. Override in tests via dependency injection."""
    return Settings()
