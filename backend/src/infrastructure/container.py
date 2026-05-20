"""Dependency injection container.

Provides single instances of all port implementations, wired from Settings.
Uses functools.lru_cache for lazy, thread-safe singleton construction —
no heavyweight DI framework required.

Tests override these functions via FastAPI's dependency_overrides mechanism.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

from src.adapters.outbound.clip_detector import CLIPONNXDetector, FallbackPromptableDetector
from src.adapters.outbound.siglip_detector import SigLIPONNXDetector
from src.adapters.outbound.image_validator import OpenCVImageValidator
from src.adapters.outbound.url_image_fetcher import HTTPImageFetcher
from src.adapters.outbound.yolo_detector import YOLOPersonDetector
from src.application.detect_person import DetectPersonUseCase
from src.application.detect_prompt import DetectByPromptUseCase
from src.domain.ports import ImageFetcherPort, ImageValidatorPort, PersonDetectorPort, PromptableDetectorPort
from src.infrastructure.config import Settings, get_settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_person_detector(settings: Settings | None = None) -> PersonDetectorPort:
    cfg = settings or get_settings()
    return YOLOPersonDetector(
        model_path=cfg.yolo_model_path,
        confidence_threshold=cfg.person_confidence_threshold,
        input_size=cfg.yolo_input_size,
        intra_op_threads=cfg.onnx_intra_op_threads,
        inter_op_threads=cfg.onnx_inter_op_threads,
    )


@lru_cache(maxsize=1)
def get_promptable_detector(settings: Settings | None = None) -> PromptableDetectorPort:
    cfg = settings or get_settings()

    if cfg.prompt_model == "siglip":
        return _build_siglip_detector(cfg)
    return _build_clip_detector(cfg)


def _build_siglip_detector(cfg: Settings) -> PromptableDetectorPort:
    siglip_files: list[Path] = [
        cfg.siglip_vision_model_path,
        cfg.siglip_text_model_path,
        cfg.siglip_tokenizer_path,
    ]
    if not all(p.exists() for p in siglip_files):
        missing = [str(p) for p in siglip_files if not p.exists()]
        logger.warning(
            "SigLIP model files not found — promptable detection unavailable",
            extra={"missing": missing},
        )
        return FallbackPromptableDetector()

    return SigLIPONNXDetector(
        vision_model_path=cfg.siglip_vision_model_path,
        text_model_path=cfg.siglip_text_model_path,
        tokenizer_path=cfg.siglip_tokenizer_path,
        confidence_threshold=cfg.prompt_confidence_threshold,
        intra_op_threads=cfg.onnx_intra_op_threads,
        inter_op_threads=cfg.onnx_inter_op_threads,
    )


def _build_clip_detector(cfg: Settings) -> PromptableDetectorPort:
    clip_files: list[Path] = [
        cfg.clip_vision_model_path,
        cfg.clip_text_model_path,
        cfg.clip_tokenizer_path,
    ]
    if not all(p.exists() for p in clip_files):
        missing = [str(p) for p in clip_files if not p.exists()]
        logger.warning(
            "CLIP model files not found — promptable detection unavailable",
            extra={"missing": missing},
        )
        return FallbackPromptableDetector()

    return CLIPONNXDetector(
        vision_model_path=cfg.clip_vision_model_path,
        text_model_path=cfg.clip_text_model_path,
        tokenizer_path=cfg.clip_tokenizer_path,
        confidence_threshold=cfg.prompt_confidence_threshold,
        intra_op_threads=cfg.onnx_intra_op_threads,
        inter_op_threads=cfg.onnx_inter_op_threads,
    )


@lru_cache(maxsize=1)
def get_image_validator(settings: Settings | None = None) -> ImageValidatorPort:
    cfg = settings or get_settings()
    return OpenCVImageValidator(max_bytes=cfg.max_image_bytes)


@lru_cache(maxsize=1)
def get_image_fetcher(settings: Settings | None = None) -> ImageFetcherPort:
    cfg = settings or get_settings()
    return HTTPImageFetcher(
        max_bytes=cfg.max_image_bytes,
        timeout_seconds=cfg.url_fetch_timeout_seconds,
        max_redirects=cfg.url_max_redirects,
    )


def get_detect_person_use_case() -> DetectPersonUseCase:
    """Factory called per-request by FastAPI's DI system."""
    return DetectPersonUseCase(
        detector=get_person_detector(),
        image_validator=get_image_validator(),
        image_fetcher=get_image_fetcher(),
    )


def get_detect_prompt_use_case() -> DetectByPromptUseCase:
    """Factory called per-request by FastAPI's DI system."""
    return DetectByPromptUseCase(
        detector=get_promptable_detector(),
        image_validator=get_image_validator(),
        image_fetcher=get_image_fetcher(),
        max_prompt_length=get_settings().prompt_max_length,
    )
