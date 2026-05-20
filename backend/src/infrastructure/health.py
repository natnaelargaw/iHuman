"""Health check logic — separated from the HTTP router for testability."""
from __future__ import annotations

import logging
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path

import psutil

from src.infrastructure.config import Settings

logger = logging.getLogger(__name__)

_SERVICE_START_TIME = time.time()


@dataclass
class ModelStatus:
    name: str
    path: str
    loaded: bool
    file_exists: bool
    size_mb: float | None = None


@dataclass
class HealthReport:
    status: str          # "healthy" | "degraded" | "unhealthy"
    uptime_seconds: float
    version: str
    environment: str
    models: list[ModelStatus] = field(default_factory=list)
    memory_mb: float = 0.0
    cpu_percent: float = 0.0
    python_version: str = ""
    platform: str = ""


def build_health_report(settings: Settings) -> HealthReport:
    """Collect runtime observability data for the /health endpoint."""
    process = psutil.Process()
    mem_mb = process.memory_info().rss / (1024 * 1024)
    cpu = process.cpu_percent(interval=0.05)
    uptime = time.time() - _SERVICE_START_TIME

    models = _check_models(settings)
    all_loaded = all(m.file_exists for m in models if m.name == "yolo")
    status = "healthy" if all_loaded else "degraded"

    return HealthReport(
        status=status,
        uptime_seconds=round(uptime, 1),
        version="0.1.0",
        environment=settings.app_env,
        models=models,
        memory_mb=round(mem_mb, 1),
        cpu_percent=round(cpu, 1),
        python_version=platform.python_version(),
        platform=platform.platform(),
    )


def _check_models(settings: Settings) -> list[ModelStatus]:
    candidates = [
        ("yolo", settings.yolo_model_path),
        ("clip_vision", settings.clip_vision_model_path),
        ("clip_text", settings.clip_text_model_path),
    ]
    result: list[ModelStatus] = []
    for name, path in candidates:
        exists = Path(path).exists()
        size_mb: float | None = None
        if exists:
            try:
                size_mb = round(Path(path).stat().st_size / (1024 * 1024), 1)
            except OSError:
                pass
        result.append(
            ModelStatus(
                name=name,
                path=str(path),
                loaded=exists,
                file_exists=exists,
                size_mb=size_mb,
            )
        )
    return result
