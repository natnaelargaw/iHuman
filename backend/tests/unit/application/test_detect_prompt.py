"""Use-case tests for DetectByPromptUseCase."""
from __future__ import annotations

import pytest

from src.application.detect_prompt import DetectByPromptUseCase
from src.domain.entities import PromptDetectionResult
from src.domain.exceptions import ImageDecodeError, ImageValidationError
from tests.unit.application.fakes import (
    FakeImageValidator,
    FakePromptableDetector,
)

_MATCHED = PromptDetectionResult(
    matched=True, confidence=0.82, prompt="contains a dog", model="clip", latency_ms=30.0
)
_UNMATCHED = PromptDetectionResult(
    matched=False, confidence=0.10, prompt="contains a dog", model="clip", latency_ms=28.0
)


def _make_use_case(
    result: PromptDetectionResult = _MATCHED,
    validator_exc: Exception | None = None,
) -> DetectByPromptUseCase:
    return DetectByPromptUseCase(
        detector=FakePromptableDetector(result),
        image_validator=FakeImageValidator(raise_exc=validator_exc),
    )


class TestExecute:
    @pytest.mark.asyncio
    async def test_matched_result(self) -> None:
        uc = _make_use_case()
        result = await uc.execute(b"img", "image/jpeg", "contains a dog")
        assert result.matched is True
        assert result.confidence == 0.82

    @pytest.mark.asyncio
    async def test_unmatched_result(self) -> None:
        uc = _make_use_case(result=_UNMATCHED)
        result = await uc.execute(b"img", "image/jpeg", "contains a dog")
        assert result.matched is False

    @pytest.mark.asyncio
    async def test_empty_prompt_raises(self) -> None:
        uc = _make_use_case()
        with pytest.raises(ImageValidationError, match="empty"):
            await uc.execute(b"img", "image/jpeg", "")

    @pytest.mark.asyncio
    async def test_whitespace_only_prompt_raises(self) -> None:
        uc = _make_use_case()
        with pytest.raises(ImageValidationError, match="empty"):
            await uc.execute(b"img", "image/jpeg", "   ")

    @pytest.mark.asyncio
    async def test_prompt_too_long_raises(self) -> None:
        uc = _make_use_case()
        with pytest.raises(ImageValidationError, match="exceeds"):
            await uc.execute(b"img", "image/jpeg", "x" * 300)

    @pytest.mark.asyncio
    async def test_image_validation_error_propagates(self) -> None:
        uc = _make_use_case(validator_exc=ImageDecodeError("bad"))
        with pytest.raises(ImageDecodeError):
            await uc.execute(b"bad", "image/jpeg", "contains a person")

    @pytest.mark.asyncio
    async def test_prompt_is_stripped(self) -> None:
        detector = FakePromptableDetector(_MATCHED)
        uc = DetectByPromptUseCase(
            detector=detector,
            image_validator=FakeImageValidator(),
        )
        await uc.execute(b"img", "image/jpeg", "  contains a dog  ")
        _, received_prompt = detector.calls[0]
        assert received_prompt == "contains a dog"

    @pytest.mark.asyncio
    async def test_prompt_boundary_256_chars_is_accepted(self) -> None:
        uc = _make_use_case()
        result = await uc.execute(b"img", "image/jpeg", "a" * 256)
        assert result is not None
