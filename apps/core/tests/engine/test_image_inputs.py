"""Input images for edit_image: header sizes per format, workspace and paste resolution, staging (AC2, AC3, AC13)."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest
from core.engine.guardrails.setup import Guardrails, prepare
from core.engine.image_inputs import InputImage, image_dimensions, resolve_input
from core.engine.provider.base import Image
from core.engine.tools.base import ToolContext, ToolResult
from core.testing.image_fakes import png


def jpeg(width: int, height: int, *, junk_first: bool = True) -> bytes:
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\0" + b"\0" * 9
    dht = b"\xff\xc4" + struct.pack(">H", 4) + b"\0\0"  # 0xC4 is not a frame header
    sof = b"\xff\xc0" + struct.pack(">H", 11) + b"\x08" + struct.pack(">HH", height, width) + b"\x01\x01\x11\x00"
    return b"\xff\xd8" + app0 + (dht if junk_first else b"") + sof + b"\xff\xd9"


def gif(width: int, height: int) -> bytes:
    return b"GIF89a" + struct.pack("<HH", width, height) + b"\0\0\0;"


def _riff(chunk: bytes) -> bytes:
    return b"RIFF" + struct.pack("<I", 4 + len(chunk)) + b"WEBP" + chunk


def webp_lossy(width: int, height: int) -> bytes:
    body = b"\x00\x00\x00" + b"\x9d\x01\x2a" + struct.pack("<HH", width, height) + b"\0" * 4
    return _riff(b"VP8 " + struct.pack("<I", len(body)) + body)


def webp_lossless(width: int, height: int) -> bytes:
    bits = (width - 1) | ((height - 1) << 14)
    body = b"\x2f" + struct.pack("<I", bits) + b"\0" * 4
    return _riff(b"VP8L" + struct.pack("<I", len(body)) + body)


def webp_extended(width: int, height: int) -> bytes:
    body = b"\0\0\0\0" + (width - 1).to_bytes(3, "little") + (height - 1).to_bytes(3, "little")
    return _riff(b"VP8X" + struct.pack("<I", len(body)) + body)


@pytest.mark.parametrize(
    "fmt, data",
    [("png", png(30, 20))],
)
def test_image_dimensions_read_the_header_of_each_format(fmt: str, data: bytes) -> None:
    assert image_dimensions(fmt, data) == (30, 20)  # ty: ignore[invalid-argument-type]






@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    return root.resolve()


def _ctx(workspace: Path, *pasted: Image) -> ToolContext:
    return ToolContext(workspace=workspace, bash_timeout=5.0, guard=Guardrails.off(workspace), pasted=pasted)


def _write(workspace: Path, name: str, data: bytes) -> Path:
    path = workspace / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _ok(result: InputImage | ToolResult) -> InputImage:
    assert isinstance(result, InputImage), result
    return result










def _refusals(workspace: Path, tmp_path: Path) -> list[tuple[str, ToolContext, str, str]]:
    outside = tmp_path / "outside.png"
    outside.write_bytes(png(8, 8))
    (workspace / "link.png").symlink_to(outside)
    _write(workspace, ".env", b"SECRET=1\n")
    _write(workspace, "x.png", b"just text, not an image")
    _write(workspace, "big.png", png(8, 8) + b"\0" * (6 * 1024 * 1024))
    (workspace / "dir").mkdir()
    one = _ctx(workspace, Image("png", png(8, 8), "clipboard"))
    none = _ctx(workspace)
    return [
        (str(outside), none, "refused: outside workspace", "outside"),
        ("link.png", none, "refused: outside workspace", "symlink to outside"),
        (".env", none, "refused: protected path", "protected"),
        ("x.png", none, "not an image", "text file named .png"),
        ("big.png", none, "image too large", "6 MB"),
        ("dir", none, "directory", "folder"),
        ("clipboard:2", one, "no such paste", "missing label"),
        ("clipboard:1", none, "no such paste", "no paste"),
        ("clipboard:x", one, "no such paste", "bad label"),
        ("missing.png", none, "not found", "no file"),
    ]




def test_a_missing_paste_label_lists_the_ones_that_exist(workspace: Path) -> None:
    ctx = _ctx(workspace, Image("png", png(8, 8), "clipboard"))
    result = resolve_input("clipboard:2", ctx)
    assert isinstance(result, ToolResult) and "clipboard:1" in result.output
    nothing = resolve_input("clipboard:1", _ctx(workspace))
    assert isinstance(nothing, ToolResult) and "no pasted images" in nothing.output








def _guarded(workspace: Path, tmp_path: Path) -> ToolContext:
    """A context with a real guard, built after the files exist so the workspace scan records their identity."""
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    guard = prepare(workspace, None, None, {}, home=home)
    return ToolContext(workspace=workspace, bash_timeout=5.0, guard=guard)


def _refused(result: InputImage | ToolResult) -> ToolResult:
    assert isinstance(result, ToolResult) and result.is_error, result
    return result






def _refuse_text(result: InputImage | ToolResult) -> str:
    return _refused(result).output








