"""Domain exception hierarchy.

All exceptions travel from the domain outward. HTTP / gRPC adapters translate
them into appropriate wire-level status codes — the domain never knows.
"""
from __future__ import annotations


class DomainError(Exception):
    """Base for all domain errors. Never raise this directly."""


# ── Image input errors ────────────────────────────────────────────────────


class ImageValidationError(DomainError):
    """Raised when input bytes fail structural or policy checks."""


class UnsupportedMediaTypeError(ImageValidationError):
    """Declared or detected MIME type is not accepted."""

    def __init__(self, media_type: str, accepted: tuple[str, ...]) -> None:
        self.media_type = media_type
        self.accepted = accepted
        super().__init__(
            f"Media type '{media_type}' is not supported. "
            f"Accepted: {', '.join(accepted)}"
        )


class ImageTooLargeError(ImageValidationError):
    """Image byte size exceeds the configured maximum."""

    def __init__(self, size_bytes: int, max_bytes: int) -> None:
        self.size_bytes = size_bytes
        self.max_bytes = max_bytes
        super().__init__(
            f"Image size {size_bytes:,} bytes exceeds maximum {max_bytes:,} bytes"
        )


class ImageDecodeError(ImageValidationError):
    """Bytes are structurally invalid and cannot be decoded as an image."""

    def __init__(self, detail: str = "Failed to decode image") -> None:
        super().__init__(detail)


# ── Remote fetch errors ───────────────────────────────────────────────────


class ImageFetchError(DomainError):
    """Raised when a remote URL cannot be fetched or returns non-image content."""

    def __init__(self, url: str, reason: str) -> None:
        self.url = url
        super().__init__(f"Failed to fetch image from '{url}': {reason}")


# ── Model / inference errors ──────────────────────────────────────────────


class ModelNotReadyError(DomainError):
    """Model file is absent, corrupt, or failed to initialise."""

    def __init__(self, model_name: str, detail: str = "") -> None:
        self.model_name = model_name
        msg = f"Model '{model_name}' is not ready"
        if detail:
            msg = f"{msg}: {detail}"
        super().__init__(msg)


class InferenceError(DomainError):
    """Unexpected failure during inference execution."""
