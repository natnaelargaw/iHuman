"""DetectByPromptUseCase — orchestrates open-vocabulary, prompt-driven detection."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field

from src.domain.entities import PromptDetectionResult
from src.domain.exceptions import ImageValidationError
from src.domain.ports import ImageFetcherPort, ImageValidatorPort, PromptableDetectorPort

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DetectByPromptUseCase:
    """Detect whether an uploaded image matches a natural-language prompt.

    Prompt validation is the responsibility of this use case; the detector
    adapters receive only pre-validated inputs.
    """

    detector: PromptableDetectorPort
    image_validator: ImageValidatorPort
    image_fetcher: ImageFetcherPort | None = field(default=None)
    max_prompt_length: int = field(default=256)

    async def execute(
        self,
        content: bytes,
        media_type: str,
        prompt: str,
    ) -> PromptDetectionResult:
        """Validate image and prompt, then run promptable detection.

        Args:
            content: Raw image bytes from the multipart upload.
            media_type: Declared MIME type (e.g. "image/jpeg").
            prompt: Natural-language detection query, e.g. "contains a dog".

        Raises:
            ImageValidationError: Image bytes are invalid or too large.
            ValueError: Prompt is blank or exceeds the maximum length.
        """
        prompt = prompt.strip()
        if not prompt:
            raise ImageValidationError("Prompt must not be empty")
        if len(prompt) > self.max_prompt_length:
            raise ImageValidationError(
                f"Prompt length {len(prompt)} exceeds maximum {self.max_prompt_length}"
            )

        loop = asyncio.get_running_loop()

        image = await loop.run_in_executor(
            None, self.image_validator.validate, content, media_type
        )
        logger.debug(
            "image validated for prompt detection",
            extra={"size_bytes": image.size_bytes, "prompt": prompt},
        )

        result = await loop.run_in_executor(
            None, self.detector.detect, image, prompt
        )
        logger.info(
            "prompt detection complete",
            extra={
                "matched": result.matched,
                "confidence": result.confidence,
                "prompt": result.prompt,
                "latency_ms": result.latency_ms,
                "model": result.model,
            },
        )
        return result

    async def from_url(self, url: str, prompt: str) -> PromptDetectionResult:
        """Fetch image from a URL and run prompt detection."""
        if self.image_fetcher is None:
            raise RuntimeError("image_fetcher not configured")

        prompt = prompt.strip()
        if not prompt:
            raise ImageValidationError("Prompt must not be empty")
        if len(prompt) > self.max_prompt_length:
            raise ImageValidationError(
                f"Prompt length {len(prompt)} exceeds maximum {self.max_prompt_length}"
            )

        loop = asyncio.get_running_loop()
        image = await loop.run_in_executor(None, self.image_fetcher.fetch, url)
        logger.debug("image fetched for prompt detection", extra={"url": url, "prompt": prompt})

        result = await loop.run_in_executor(None, self.detector.detect, image, prompt)
        logger.info(
            "prompt detection complete (url)",
            extra={"url": url, "matched": result.matched, "confidence": result.confidence, "prompt": result.prompt},
        )
        return result
