"""Shared pytest fixtures.

Fakes are defined here so all test modules can import them without repeating
boilerplate. Real adapters are never instantiated in unit tests.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import pytest_asyncio

# ── Minimal valid JPEG (1×1 pixel) built in pure Python ──────────────────────
# Avoids a Pillow import in non-dev environments.
_1X1_JPEG = bytes.fromhex(
    "ffd8ffe000104a46494600010100000100010000"
    "ffdb004300080606070605080707070909080a0c"
    "140d0c0b0b0c1912130f141d1a1f1e1d1a1c1c20"
    "242e2720222c231c1c2837292c30313434341f27"
    "39393239333c3d693d3c3743333e373234ffdb00"
    "4301090909090c0b0c180d0d1832211c213232323"
    "2323232323232323232323232323232323232323"
    "232323232323232323232323232323232323232ff"
    "c0001108000100010301110002110103110100ff"
    "c4001f0000010501010101010100000000000000"
    "0001020304050607080910ffc40000"
)


def make_minimal_jpeg() -> bytes:
    """Return the smallest valid JPEG bytes usable for tests."""
    try:
        from PIL import Image  # noqa: PLC0415

        buf = io.BytesIO()
        Image.new("RGB", (8, 8), color=(100, 150, 200)).save(buf, format="JPEG")
        return buf.getvalue()
    except ImportError:
        # Fall back to a hard-coded minimal JPEG when Pillow isn't installed
        return _1X1_JPEG


def make_minimal_png() -> bytes:
    try:
        from PIL import Image  # noqa: PLC0415

        buf = io.BytesIO()
        Image.new("RGB", (8, 8), color=(100, 150, 200)).save(buf, format="PNG")
        return buf.getvalue()
    except ImportError:
        import struct, zlib  # noqa: E401  # minimal PNG fallback

        def _pack(data: bytes, type_: bytes) -> bytes:
            return (
                struct.pack(">I", len(data))
                + type_
                + data
                + struct.pack(">I", zlib.crc32(type_ + data) & 0xFFFFFFFF)
            )

        header = b"\x89PNG\r\n\x1a\n"
        ihdr = _pack(struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0), b"IHDR")
        idat = _pack(zlib.compress(b"\x00\xff\xff\xff"), b"IDAT")
        iend = _pack(b"", b"IEND")
        return header + ihdr + idat + iend


@pytest.fixture()
def jpeg_bytes() -> bytes:
    return make_minimal_jpeg()


@pytest.fixture()
def png_bytes() -> bytes:
    return make_minimal_png()
