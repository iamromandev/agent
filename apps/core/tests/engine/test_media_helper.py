"""The media helper (frames and captions for assemble_video), run for real as a separate process. Needs Pillow."""

from __future__ import annotations

import struct
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

# Loaded through importorskip, not `import`: CI has no media extra, and ty must not need Pillow to check this file.
Image = pytest.importorskip("PIL.Image")

HELPER = Path(__file__).resolve().parents[2] / "core" / "engine" / "media_helper.py"


def run(*args: object) -> subprocess.CompletedProcess[str]:
    argv = [sys.executable, "-I", str(HELPER), *map(str, args)]
    return subprocess.run(argv, capture_output=True, text=True, timeout=60)


def frame(tmp: Path, source: Path, width: int, height: int) -> Image.Image:
    out = tmp / "frame-0.png"
    done = run("frame", "--in", source, "--out", out, "--width", width, "--height", height)
    assert done.returncode == 0, done.stderr
    image = Image.open(out)
    image.load()
    return image


def near(pixel: tuple[int, ...], expected: tuple[int, int, int], slack: int = 3) -> bool:
    return all(abs(a - b) <= slack for a, b in zip(pixel[:3], expected, strict=True))
















def caption(tmp: Path, text: str) -> Image.Image:
    (tmp / "cap-0.txt").write_text(text, encoding="utf-8")
    done = run("caption", "--text-file", tmp / "cap-0.txt", "--out", tmp / "cap-0.png")
    assert done.returncode == 0, done.stderr
    image = Image.open(tmp / "cap-0.png")
    image.load()
    return image








def _bomb_png(width: int, height: int) -> bytes:
    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IEND", b"")


@pytest.mark.parametrize("size", [(10000, 6000)])
def test_an_image_over_50_megapixels_exits_5(tmp_path: Path, size: tuple[int, int]) -> None:
    (tmp_path / "big.png").write_bytes(_bomb_png(*size))
    done = run("frame", "--in", tmp_path / "big.png", "--out", tmp_path / "o.png", "--width", 10, "--height", 10)
    assert done.returncode == 5
    assert "50 megapixels" in done.stderr
    assert not (tmp_path / "o.png").exists()








