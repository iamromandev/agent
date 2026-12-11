"""Image files: format by magic bytes, size limits, read once, filtering and capping."""

from __future__ import annotations

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 8
JPEG = b"\xff\xd8\xff\xe0" + b"\0" * 8
