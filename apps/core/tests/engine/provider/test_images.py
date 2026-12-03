"""Image files: format by magic bytes, size limits, read once, filtering and capping."""

from __future__ import annotations

import os
from pathlib import Path

from core.engine.provider.base import Image, Message

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 8
JPEG = b"\xff\xd8\xff\xe0" + b"\0" * 8
GIF87 = b"GIF87a" + b"\0" * 8
GIF89 = b"GIF89a" + b"\0" * 8
WEBP = b"RIFF\x01\x02\x03\x04WEBPVP8 "












def test_message_images_default_to_empty() -> None:
    assert Message("user", "x").images == ()
    assert Message("user", "x") == Message("user", "x", images=())


def _fd(path: Path) -> int:
    return os.open(path, os.O_RDONLY)
















def _images(n: int) -> tuple[Image, ...]:
    return tuple(Image("png", PNG, f"i{k}.png") for k in range(n))










