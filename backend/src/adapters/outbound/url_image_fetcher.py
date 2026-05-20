"""HTTP image fetcher using httpx (synchronous client).

Implements ImageFetcherPort. Executed off the event loop by the use case.

Security controls:
  - Strict content-type validation — only image/* responses accepted
  - Hard byte cap (mirrors upload limit)
  - Configurable connect / read timeouts
  - Max-redirect cap to prevent SSRF amplification
"""
from __future__ import annotations

import logging
from urllib.parse import urlparse

import httpx

from src.domain.entities import ImageData
from src.domain.exceptions import ImageFetchError, ImageTooLargeError

logger = logging.getLogger(__name__)

_ALLOWED_SCHEMES = frozenset({"http", "https"})
_ACCEPTED_CONTENT_TYPES = frozenset(
    {"image/jpeg", "image/png", "image/webp", "image/bmp", "image/gif"}
)


class HTTPImageFetcher:
    """Fetches images from public URLs using a synchronous httpx client."""

    def __init__(
        self,
        max_bytes: int = 10 * 1024 * 1024,
        timeout_seconds: float = 10.0,
        max_redirects: int = 3,
    ) -> None:
        self._max_bytes = max_bytes
        self._timeout = httpx.Timeout(timeout=timeout_seconds, connect=5.0)
        self._max_redirects = max_redirects

    def fetch(self, url: str) -> ImageData:
        self._validate_url(url)

        try:
            with httpx.Client(
                timeout=self._timeout,
                max_redirects=self._max_redirects,
                follow_redirects=True,
            ) as client:
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    self._validate_content_type(url, resp)
                    content = self._read_bounded(url, resp)
        except ImageFetchError:
            raise
        except httpx.TimeoutException as exc:
            raise ImageFetchError(url, f"request timed out: {exc}") from exc
        except httpx.HTTPStatusError as exc:
            raise ImageFetchError(
                url, f"HTTP {exc.response.status_code}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ImageFetchError(url, str(exc)) from exc

        media_type = self._parse_content_type(url)
        logger.debug(
            "image fetched from URL",
            extra={"url": url, "size_bytes": len(content), "media_type": media_type},
        )
        return ImageData(content=content, media_type=media_type)

    # ── Internal helpers ──────────────────────────────────────────────────

    def _validate_url(self, url: str) -> None:
        try:
            parsed = urlparse(url)
        except Exception as exc:
            raise ImageFetchError(url, f"malformed URL: {exc}") from exc

        if parsed.scheme not in _ALLOWED_SCHEMES:
            raise ImageFetchError(
                url, f"scheme '{parsed.scheme}' not allowed; use http or https"
            )

    def _validate_content_type(self, url: str, resp: httpx.Response) -> None:
        ct = resp.headers.get("content-type", "")
        base_type = ct.split(";")[0].strip().lower()
        if base_type not in _ACCEPTED_CONTENT_TYPES:
            raise ImageFetchError(
                url,
                f"response Content-Type '{base_type}' is not an accepted image type",
            )
        self._last_content_type = base_type  # stash for after stream completes

    def _read_bounded(self, url: str, resp: httpx.Response) -> bytes:
        chunks: list[bytes] = []
        received = 0
        for chunk in resp.iter_bytes(chunk_size=65536):
            received += len(chunk)
            if received > self._max_bytes:
                raise ImageTooLargeError(received, self._max_bytes)
            chunks.append(chunk)
        return b"".join(chunks)

    def _parse_content_type(self, _url: str) -> str:
        # _last_content_type is set during _validate_content_type
        return getattr(self, "_last_content_type", "image/jpeg")
