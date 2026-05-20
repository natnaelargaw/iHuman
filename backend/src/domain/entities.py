"""Core domain entities.

Pure data structures with validation. No framework, no infrastructure imports.
Dependency direction: nothing imports from outside this layer.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ImageData:
    """Immutable container for raw image bytes and its declared media type."""

    content: bytes
    media_type: str
    size_bytes: int = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "size_bytes", len(self.content))

    @property
    def is_empty(self) -> bool:
        return self.size_bytes == 0


@dataclass(frozen=True)
class PersonDetectionResult:
    """Result of a single person-presence inference pass."""

    contains_person: bool
    confidence: float   # [0.0, 1.0]
    model: str
    latency_ms: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Confidence out of range [0,1]: {self.confidence}")
        if self.latency_ms < 0:
            raise ValueError(f"Latency cannot be negative: {self.latency_ms}")


@dataclass(frozen=True)
class PromptDetectionResult:
    """Result of open-vocabulary, prompt-driven detection."""

    matched: bool
    confidence: float   # [0.0, 1.0]
    prompt: str
    model: str
    latency_ms: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Confidence out of range [0,1]: {self.confidence}")
        if not self.prompt:
            raise ValueError("Prompt must not be empty")
        if self.latency_ms < 0:
            raise ValueError(f"Latency cannot be negative: {self.latency_ms}")
