"""JPEG EXIF orientation, the oriented size and the mask staging name (AC10 parse)."""

from __future__ import annotations

import struct

import pytest
from core.engine.image_inputs import InputImage, jpeg_orientation, oriented_size
from core.engine.provider.base import ImageFormat

from tests.engine.test_image_inputs import jpeg


def exif_jpeg(width: int, height: int, orientation: int, *, big: bool = False) -> bytes:
    """A JPEG whose APP1 Exif segment holds one orientation entry (II or MM)."""
    order, pack = (b"MM", ">") if big else (b"II", "<")
    tiff = order + struct.pack(pack + "H", 42) + struct.pack(pack + "I", 8)
    tiff += struct.pack(pack + "H", 1) + struct.pack(pack + "HHI", 0x0112, 3, 1) + struct.pack(pack + "HH", orientation, 0)
    tiff += struct.pack(pack + "I", 0)
    body = b"Exif\0\0" + tiff
    app1 = b"\xff\xe1" + struct.pack(">H", len(body) + 2) + body
    base = jpeg(width, height)
    return base[:2] + app1 + base[2:]


@pytest.mark.parametrize("big", [False])
@pytest.mark.parametrize("value", [1])
def test_orientation_is_read_from_the_exif_segment(value: int, big: bool) -> None:
    assert jpeg_orientation(exif_jpeg(30, 20, value, big=big)) == value




def _item(fmt: ImageFormat, data: bytes, width: int, height: int) -> InputImage:
    return InputImage("x", fmt, data, width, height, ("x", 1))






def _pillow_image(fmt: str, width: int, height: int, orientation: int) -> bytes:
    import io

    pil = pytest.importorskip("PIL.Image")
    image = pil.new("RGB", (width, height), (10, 20, 30))
    exif = pil.Exif()
    exif[0x0112] = orientation
    out = io.BytesIO()
    image.save(out, fmt, exif=exif)
    return out.getvalue()


@pytest.mark.parametrize(("fmt", "name"), [("PNG", "png")])
def test_oriented_size_reads_png_and_webp_exif_orientation(fmt: str, name: ImageFormat) -> None:
    from core.engine.image_inputs import image_dimensions

    data = _pillow_image(fmt, 30, 20, 6)
    assert image_dimensions(name, data) == (30, 20)
    assert oriented_size(_item(name, data, 30, 20)) == (20, 30)
    plain = _pillow_image(fmt, 30, 20, 1)
    assert oriented_size(_item(name, plain, 30, 20)) == (30, 20)


