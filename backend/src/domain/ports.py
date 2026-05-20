"""Domain port interfaces (outbound).

These are the contracts the domain requires from the outside world.
All adapters must implement exactly these protocols — nothing more.

Using `typing.Protocol` instead of ABC gives structural subtyping:
adapters don't need to import from the domain to satisfy the contract.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from src.domain.entities import ImageData, PersonDetectionResult, PromptDetectionResult


@runtime_checkable
class PersonDetectorPort(Protocol):
    """Detects human presence in an image.

    Implementations may use YOLO, MobileNet SSD, or any equivalent detector.
    Must be synchronous — callers wrap in a thread-pool when needed.
    """

    @property
    def model_name(self) -> str:
        """Human-readable identifier for observability / response metadata."""
        ...

    def detect(self, image: ImageData) -> PersonDetectionResult:
        """Run inference and return a result.

        Raises:
            ModelNotReadyError: model file is missing or failed to load.
            ImageDecodeError: image bytes cannot be decoded.
        """
        ...


@runtime_checkable
class PromptableDetectorPort(Protocol):
    """Open-vocabulary detector driven by a free-text prompt.

    Designed to be swapped out as better mobile multimodal models arrive
    (MobileCLIP, SigLIP, NanoOWL, YOLO-World, Florence-tiny …).
    """

    @property
    def model_name(self) -> str: ...

    def detect(self, image: ImageData, prompt: str) -> PromptDetectionResult:
        """Score how well the image matches the given natural-language prompt.

        Raises:
            ModelNotReadyError: model file is missing or failed to load.
            ImageDecodeError: image bytes cannot be decoded.
            ValueError: prompt is empty or exceeds maximum length.
        """
        ...


@runtime_checkable
class ImageFetcherPort(Protocol):
    """Fetches image bytes from a remote URL."""

    def fetch(self, url: str) -> ImageData:
        """Download and return image data.

        Raises:
            ImageFetchError: network failure or non-image content-type.
            ImageTooLargeError: response body exceeds configured size cap.
        """
        ...


@runtime_checkable
class ImageValidatorPort(Protocol):
    """Validates raw bytes are a well-formed, supported image."""

    def validate(self, content: bytes, media_type: str) -> ImageData:
        """Validate and wrap bytes in an ImageData value object.

        Raises:
            UnsupportedMediaTypeError: MIME type not in the allowed set.
            ImageTooLargeError: byte count exceeds the configured ceiling.
            ImageDecodeError: bytes cannot be decoded as an image.
        """
        ...
