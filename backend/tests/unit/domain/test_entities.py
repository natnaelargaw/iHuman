"""Unit tests for domain entities — no adapters, no I/O."""
import pytest

from src.domain.entities import ImageData, PersonDetectionResult, PromptDetectionResult


class TestImageData:
    def test_size_bytes_computed(self) -> None:
        data = ImageData(content=b"abc", media_type="image/jpeg")
        assert data.size_bytes == 3

    def test_is_empty_false_for_nonempty(self) -> None:
        data = ImageData(content=b"x", media_type="image/jpeg")
        assert not data.is_empty

    def test_is_empty_true_for_empty(self) -> None:
        data = ImageData(content=b"", media_type="image/jpeg")
        assert data.is_empty

    def test_frozen(self) -> None:
        data = ImageData(content=b"x", media_type="image/jpeg")
        with pytest.raises(AttributeError):
            data.media_type = "image/png"  # type: ignore[misc]


class TestPersonDetectionResult:
    def test_valid(self) -> None:
        r = PersonDetectionResult(
            contains_person=True, confidence=0.91, model="yolo", latency_ms=41.2
        )
        assert r.contains_person is True
        assert r.confidence == 0.91

    def test_confidence_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError, match="Confidence"):
            PersonDetectionResult(
                contains_person=False, confidence=1.5, model="yolo", latency_ms=10.0
            )

    def test_negative_confidence_raises(self) -> None:
        with pytest.raises(ValueError):
            PersonDetectionResult(
                contains_person=False, confidence=-0.1, model="yolo", latency_ms=10.0
            )

    def test_negative_latency_raises(self) -> None:
        with pytest.raises(ValueError, match="Latency"):
            PersonDetectionResult(
                contains_person=True, confidence=0.5, model="yolo", latency_ms=-1.0
            )

    def test_boundary_confidence_zero(self) -> None:
        r = PersonDetectionResult(
            contains_person=False, confidence=0.0, model="yolo", latency_ms=0.0
        )
        assert r.confidence == 0.0

    def test_boundary_confidence_one(self) -> None:
        r = PersonDetectionResult(
            contains_person=True, confidence=1.0, model="yolo", latency_ms=0.0
        )
        assert r.confidence == 1.0


class TestPromptDetectionResult:
    def test_valid(self) -> None:
        r = PromptDetectionResult(
            matched=True,
            confidence=0.82,
            prompt="contains a dog",
            model="clip",
            latency_ms=58.1,
        )
        assert r.matched is True
        assert r.prompt == "contains a dog"

    def test_empty_prompt_raises(self) -> None:
        with pytest.raises(ValueError, match="Prompt"):
            PromptDetectionResult(
                matched=False,
                confidence=0.1,
                prompt="",
                model="clip",
                latency_ms=10.0,
            )

    def test_confidence_bounds(self) -> None:
        with pytest.raises(ValueError):
            PromptDetectionResult(
                matched=True,
                confidence=2.0,
                prompt="test",
                model="clip",
                latency_ms=10.0,
            )
