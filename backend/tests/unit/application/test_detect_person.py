"""Use-case tests for DetectPersonUseCase.

All collaborators are fakes — no ONNX, no OpenCV, no network.
"""
from __future__ import annotations

import pytest

from src.application.detect_person import DetectPersonUseCase
from src.domain.entities import ImageData, PersonDetectionResult
from src.domain.exceptions import ImageDecodeError, ImageFetchError, ModelNotReadyError
from tests.unit.application.fakes import (
    FailingPersonDetector,
    FakeImageFetcher,
    FakeImageValidator,
    FakePersonDetector,
)

_PERSON_RESULT = PersonDetectionResult(
    contains_person=True, confidence=0.91, model="fake", latency_ms=10.0
)
_NO_PERSON_RESULT = PersonDetectionResult(
    contains_person=False, confidence=0.12, model="fake", latency_ms=8.0
)


def _make_use_case(
    detector_result: PersonDetectionResult = _PERSON_RESULT,
    validator_exc: Exception | None = None,
    fetcher_exc: Exception | None = None,
) -> DetectPersonUseCase:
    return DetectPersonUseCase(
        detector=FakePersonDetector(detector_result),
        image_validator=FakeImageValidator(raise_exc=validator_exc),
        image_fetcher=FakeImageFetcher(raise_exc=fetcher_exc),
    )


class TestFromUpload:
    @pytest.mark.asyncio
    async def test_returns_detection_result(self) -> None:
        uc = _make_use_case()
        result = await uc.from_upload(b"fake-image", "image/jpeg")
        assert result.contains_person is True
        assert result.confidence == 0.91

    @pytest.mark.asyncio
    async def test_no_person_detected(self) -> None:
        uc = _make_use_case(detector_result=_NO_PERSON_RESULT)
        result = await uc.from_upload(b"fake", "image/jpeg")
        assert result.contains_person is False
        assert result.confidence == 0.12

    @pytest.mark.asyncio
    async def test_validation_error_propagates(self) -> None:
        uc = _make_use_case(validator_exc=ImageDecodeError("bad image"))
        with pytest.raises(ImageDecodeError):
            await uc.from_upload(b"bad", "image/jpeg")

    @pytest.mark.asyncio
    async def test_model_not_ready_propagates(self) -> None:
        uc = DetectPersonUseCase(
            detector=FailingPersonDetector(),
            image_validator=FakeImageValidator(),
            image_fetcher=FakeImageFetcher(),
        )
        with pytest.raises(ModelNotReadyError):
            await uc.from_upload(b"ok", "image/jpeg")

    @pytest.mark.asyncio
    async def test_validator_receives_correct_inputs(self) -> None:
        validator = FakeImageValidator()
        uc = DetectPersonUseCase(
            detector=FakePersonDetector(_PERSON_RESULT),
            image_validator=validator,
            image_fetcher=FakeImageFetcher(),
        )
        await uc.from_upload(b"content", "image/png")
        assert validator.calls == [(b"content", "image/png")]


class TestFromUrl:
    @pytest.mark.asyncio
    async def test_returns_detection_result(self) -> None:
        uc = _make_use_case()
        result = await uc.from_url("https://example.com/image.jpg")
        assert result.contains_person is True

    @pytest.mark.asyncio
    async def test_fetch_error_propagates(self) -> None:
        uc = _make_use_case(
            fetcher_exc=ImageFetchError("https://x.com", "timeout")
        )
        with pytest.raises(ImageFetchError):
            await uc.from_url("https://x.com/img.jpg")

    @pytest.mark.asyncio
    async def test_fetcher_receives_url(self) -> None:
        fetcher = FakeImageFetcher()
        uc = DetectPersonUseCase(
            detector=FakePersonDetector(_PERSON_RESULT),
            image_validator=FakeImageValidator(),
            image_fetcher=fetcher,
        )
        await uc.from_url("https://example.com/pic.jpg")
        assert fetcher.calls == ["https://example.com/pic.jpg"]
