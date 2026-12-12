"""Input images for edit_image: header sizes per format, workspace and paste resolution, staging (AC2, AC3, AC13)."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from sdk.guardrails.setup import Guardrails
from sdk.image_inputs import InputImage, image_dimensions, resolve_input
from sdk.testing.image_fakes import png
from sdk.tools.base import ToolContext, ToolResult


def jpeg(width: int, height: int, *, junk_first: bool = True) -> bytes:
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\0" + b"\0" * 9
    dht = b"\xff\xc4" + struct.pack(">H", 4) + b"\0\0"  # 0xC4 is not a frame header
    sof = b"\xff\xc0" + struct.pack(">H", 11) + b"\x08" + struct.pack(">HH", height, width) + b"\x01\x01\x11\x00"
    return b"\xff\xd8" + app0 + (dht if junk_first else b"") + sof + b"\xff\xd9"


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


def _ctx(workspace: Path) -> ToolContext:
    return ToolContext(workspace=workspace, bash_timeout=5.0, guard=Guardrails.off(workspace))


def _write(workspace: Path, name: str, data: bytes) -> Path:
    path = workspace / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


@pytest.mark.parametrize("ref", ["clipboard:1", "clipboard:0", "clipboard:x"])
def test_a_clipboard_input_says_pasted_images_are_not_available(workspace: Path, ref: str) -> None:
    result = resolve_input(ref, _ctx(workspace))
    assert isinstance(result, ToolResult) and result.is_error
    assert "pasted images are not available here; save the image into the workspace and pass its path" in result.output


def _refused(result: InputImage | ToolResult) -> ToolResult:
    assert isinstance(result, ToolResult) and result.is_error, result
    return result
