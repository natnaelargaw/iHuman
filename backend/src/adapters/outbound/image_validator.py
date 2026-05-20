"""OpenCV-backed image validator.

Implements ImageValidatorPort. Performs three checks in order:
  1. MIME type whitelist
  2. Byte-size ceiling
  3. Structural decode (ensures the bytes form a readable image)
"""
from __future__ import annotations

import logging

import cv2
import numpy as np

from src.domain.entities import ImageData
from src.domain.exceptions import (
    ImageDecodeError,
    ImageTooLargeError,
    UnsupportedMediaTypeError,
)

logger = logging.getLogger(__name__)

_ACCEPTED_MEDIA_TYPES: tuple[str, ...] = (
    "image/jpeg",
    "image/png",
    "image/webp",
    "image/bmp",
)


class OpenCVImageValidator:
    """Validates image content-type, size, and structural decodability."""

    def __init__(
        self,
        max_bytes: int = 10 * 1024 * 1024,  # 10 MB
        accepted_types: tuple[str, ...] = _ACCEPTED_MEDIA_TYPES,
    ) -> None:
        self._max_bytes = max_bytes
        self._accepted_types = accepted_types

    def validate(self, content: bytes, media_type: str) -> ImageData:
        # Normalise e.g. "image/jpeg; charset=utf-8" → "image/jpeg"
        normalised = media_type.split(";")[0].strip().lower()

        if normalised not in self._accepted_types:
            raise UnsupportedMediaTypeError(normalised, self._accepted_types)

        if len(content) > self._max_bytes:
            raise ImageTooLargeError(len(content), self._max_bytes)

        if len(content) == 0:
            raise ImageDecodeError("Image content is empty")

        # Confirm OpenCV can decode it — catches truncated or corrupt files
        arr = np.frombuffer(content, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ImageDecodeError(
                f"Content-Type was '{normalised}' but bytes could not be decoded as an image"
            )

        logger.debug(
            "image validated",
            extra={
                "media_type": normalised,
                "size_bytes": len(content),
                "shape": img.shape,
            },
        )
        return ImageData(content=content, media_type=normalised)
