"""DetectPersonUseCase — orchestrates the person-presence detection flow.

This module is the heart of the application layer: it speaks only in domain
types, delegates I/O to injected ports, and knows nothing about HTTP or ONNX.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from src.domain.entities import PersonDetectionResult
from src.domain.ports import ImageFetcherPort, ImageValidatorPort, PersonDetectorPort

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DetectPersonUseCase:
    """Detect whether a person is present in an uploaded or URL-sourced image.

    All three collaborators are injected at construction time, making the
    use case trivially testable with fake/stub implementations.
    """

    detector: PersonDetectorPort
    image_validator: ImageValidatorPort
    image_fetcher: ImageFetcherPort

    async def from_upload(
        self,
        content: bytes,
        media_type: str,
    ) -> PersonDetectionResult:
        """Validate uploaded bytes and run person detection.

        The validation and inference are CPU-bound; both run in the default
        thread-pool executor so they never block the event loop.
        """
        loop = asyncio.get_running_loop()

        image = await loop.run_in_executor(
            None, self.image_validator.validate, content, media_type
        )
        logger.debug(
            "image validated for person detection",
            extra={"size_bytes": image.size_bytes, "media_type": image.media_type},
        )

        result = await loop.run_in_executor(None, self.detector.detect, image)
        logger.info(
            "person detection complete",
            extra={
                "contains_person": result.contains_person,
                "confidence": result.confidence,
                "latency_ms": result.latency_ms,
                "model": result.model,
            },
        )
        return result

    async def from_url(self, url: str) -> PersonDetectionResult:
        """Fetch image from a URL and run person detection.

        URL fetching is also executed off the event loop because it blocks on
        network I/O inside a synchronous HTTP client.
        """
        loop = asyncio.get_running_loop()

        image = await loop.run_in_executor(None, self.image_fetcher.fetch, url)
        logger.debug(
            "image fetched for person detection",
            extra={"url": url, "size_bytes": image.size_bytes},
        )

        result = await loop.run_in_executor(None, self.detector.detect, image)
        logger.info(
            "person detection complete (url)",
            extra={
                "url": url,
                "contains_person": result.contains_person,
                "confidence": result.confidence,
                "latency_ms": result.latency_ms,
            },
        )
        return result
