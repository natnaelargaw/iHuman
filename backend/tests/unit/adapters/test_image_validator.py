"""Tests for the OpenCVImageValidator adapter."""
from __future__ import annotations

import pytest

from src.adapters.outbound.image_validator import OpenCVImageValidator
from src.domain.exceptions import ImageDecodeError, ImageTooLargeError, UnsupportedMediaTypeError
from tests.conftest import make_minimal_jpeg, make_minimal_png


@pytest.fixture()
def validator() -> OpenCVImageValidator:
    return OpenCVImageValidator(max_bytes=5 * 1024 * 1024)


class TestMediaTypeValidation:
    def test_accepts_jpeg(self, validator: OpenCVImageValidator) -> None:
        img = validator.validate(make_minimal_jpeg(), "image/jpeg")
        assert img.media_type == "image/jpeg"

    def test_accepts_png(self, validator: OpenCVImageValidator) -> None:
        img = validator.validate(make_minimal_png(), "image/png")
        assert img.media_type == "image/png"

    def test_rejects_gif(self, validator: OpenCVImageValidator) -> None:
        with pytest.raises(UnsupportedMediaTypeError) as exc_info:
            validator.validate(b"GIF89a", "image/gif")
        assert "image/gif" in str(exc_info.value)

    def test_rejects_pdf(self, validator: OpenCVImageValidator) -> None:
        with pytest.raises(UnsupportedMediaTypeError):
            validator.validate(b"%PDF", "application/pdf")

    def test_strips_charset_suffix(self, validator: OpenCVImageValidator) -> None:
        img = validator.validate(make_minimal_jpeg(), "image/jpeg; charset=utf-8")
        assert img.media_type == "image/jpeg"

    def test_case_insensitive(self, validator: OpenCVImageValidator) -> None:
        img = validator.validate(make_minimal_jpeg(), "IMAGE/JPEG")
        assert img.media_type == "image/jpeg"


class TestSizeValidation:
    def test_rejects_oversized_content(self) -> None:
        v = OpenCVImageValidator(max_bytes=100)
        with pytest.raises(ImageTooLargeError) as exc_info:
            v.validate(b"x" * 200, "image/jpeg")
        assert exc_info.value.max_bytes == 100
        assert exc_info.value.size_bytes == 200

    def test_accepts_content_at_limit(self) -> None:
        jpeg = make_minimal_jpeg()
        v = OpenCVImageValidator(max_bytes=len(jpeg))
        # Should not raise
        v.validate(jpeg, "image/jpeg")


class TestDecodeValidation:
    def test_rejects_empty_bytes(self, validator: OpenCVImageValidator) -> None:
        with pytest.raises(ImageDecodeError):
            validator.validate(b"", "image/jpeg")

    def test_rejects_random_bytes(self, validator: OpenCVImageValidator) -> None:
        with pytest.raises(ImageDecodeError):
            validator.validate(b"\x00\x01\x02\x03garbage", "image/jpeg")

    def test_valid_jpeg_passes(self, validator: OpenCVImageValidator) -> None:
        img = validator.validate(make_minimal_jpeg(), "image/jpeg")
        assert img.size_bytes > 0
        assert not img.is_empty

    def test_returns_image_data_value_object(self, validator: OpenCVImageValidator) -> None:
        content = make_minimal_jpeg()
        img = validator.validate(content, "image/jpeg")
        assert img.content == content
        assert img.size_bytes == len(content)
