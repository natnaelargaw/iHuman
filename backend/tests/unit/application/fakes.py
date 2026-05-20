"""In-memory fakes for all ports.

These satisfy the Protocol contracts without touching disk, network, or models.
Tests instantiate whichever fakes they need and inject them directly.
"""
from __future__ import annotations

from src.domain.entities import ImageData, PersonDetectionResult, PromptDetectionResult
from src.domain.exceptions import ImageDecodeError, ImageTooLargeError, ModelNotReadyError


class FakePersonDetector:
    def __init__(self, result: PersonDetectionResult) -> None:
        self._result = result
        self.calls: list[ImageData] = []

    @property
    def model_name(self) -> str:
        return "fake-person-detector"

    def detect(self, image: ImageData) -> PersonDetectionResult:
        self.calls.append(image)
        return self._result


class FailingPersonDetector:
    """Raises ModelNotReadyError on every detect call."""

    @property
    def model_name(self) -> str:
        return "failing-detector"

    def detect(self, image: ImageData) -> PersonDetectionResult:
        raise ModelNotReadyError("failing-detector", "intentional test failure")


class FakePromptableDetector:
    def __init__(self, result: PromptDetectionResult) -> None:
        self._result = result
        self.calls: list[tuple[ImageData, str]] = []

    @property
    def model_name(self) -> str:
        return "fake-clip"

    def detect(self, image: ImageData, prompt: str) -> PromptDetectionResult:
        self.calls.append((image, prompt))
        return self._result


class FakeImageValidator:
    """Returns a fixed ImageData; optionally raises on demand."""

    def __init__(
        self,
        image: ImageData | None = None,
        raise_exc: Exception | None = None,
    ) -> None:
        self._image = image or ImageData(content=b"fake", media_type="image/jpeg")
        self._raise = raise_exc
        self.calls: list[tuple[bytes, str]] = []

    def validate(self, content: bytes, media_type: str) -> ImageData:
        self.calls.append((content, media_type))
        if self._raise is not None:
            raise self._raise
        return self._image


class FakeImageFetcher:
    def __init__(
        self,
        image: ImageData | None = None,
        raise_exc: Exception | None = None,
    ) -> None:
        self._image = image or ImageData(content=b"fetched", media_type="image/jpeg")
        self._raise = raise_exc
        self.calls: list[str] = []

    def fetch(self, url: str) -> ImageData:
        self.calls.append(url)
        if self._raise is not None:
            raise self._raise
        return self._image
