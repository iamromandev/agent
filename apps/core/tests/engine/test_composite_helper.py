"""The compositing helper, run for real as a separate process (AC1-AC4, AC8, AC10, NFR2, NFR3). Needs Pillow."""

from __future__ import annotations

import io
import itertools
import json
import subprocess
import sys
from pathlib import Path

import pytest

# Loaded through importorskip, not `import`: CI has no image extra, and ty must not need Pillow to check this file.
Image = pytest.importorskip("PIL.Image")
ImageOps = pytest.importorskip("PIL.ImageOps")
np = pytest.importorskip("numpy")

HELPER = Path(__file__).resolve().parents[2] / "core" / "engine" / "composite_helper.py"


def run(*args: object) -> subprocess.CompletedProcess[str]:
    argv = [sys.executable, "-I", str(HELPER), *map(str, args)]
    return subprocess.run(argv, capture_output=True, text=True, timeout=60)


def gradient(width: int, height: int) -> Image.Image:
    x = np.arange(width, dtype=np.uint8)[None, :].repeat(height, 0)
    y = np.arange(height, dtype=np.uint8)[:, None].repeat(width, 1)
    return Image.fromarray(np.stack([x, y, (x // 2 + y // 2).astype(np.uint8)], axis=2), "RGB")


def solid(width: int, height: int, color: tuple[int, int, int]) -> Image.Image:
    return Image.new("RGB", (width, height), color)


def rect(x: int, y: int, w: int, h: int, shape: str = "rect") -> dict[str, object]:
    return {"shape": shape, "x": x, "y": y, "w": w, "h": h}


def composite(
    tmp: Path,
    source: Path,
    edit: Image.Image,
    size: tuple[int, int],
    *,
    region: list[dict[str, object]] | None = None,
    mask: Path | None = None,
    feather: int = 0,
) -> np.ndarray:
    out_mask = tmp / "mask.png"
    selector = ["--region", json.dumps(region)] if region is not None else ["--mask", mask]
    done = run("prepare", "--source", source, "--expect", *size, "--feather", feather, *selector, "--out-mask", out_mask)
    assert done.returncode == 0, done.stderr
    edit_path = tmp / "edit.png"
    edit.save(edit_path)
    done = run("blend", "--source", source, "--edit", edit_path, "--mask", out_mask, "--out", tmp / "out.png")
    assert done.returncode == 0, done.stderr
    with Image.open(tmp / "out.png") as image:
        assert image.mode == "RGB"
        return np.asarray(image).copy()


RED = (255, 0, 0)








def test_feather_blends_the_edge_and_leaves_pixels_beyond_it_exact(tmp_path: Path) -> None:
    src = solid(200, 100, (0, 0, 0))
    src.save(tmp_path / "s.png")
    out = composite(tmp_path, tmp_path / "s.png", solid(200, 100, (240, 0, 0)), (200, 100), region=[rect(0, 0, 100, 100)], feather=8)
    row = out[50, :, 0].astype(int)
    assert (row[:90] == 240).all()
    assert (row[109:] == 0).all()
    assert any(0 < v < 240 for v in row[92:109])
    assert all(a >= b for a, b in itertools.pairwise(row))




















def _mflux_load(path: Path) -> np.ndarray:
    """`ImageUtil.load_image` of mflux: oriented, alpha over white, convert("RGB")."""
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened)
        if image.has_transparency_data:
            rgba = (image.convert("LA") if image.mode == "La" else image).convert("RGBA")
            white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            return np.asarray(Image.alpha_composite(white, rgba).convert("RGB")).copy()
        return np.asarray(image.convert("RGB")).copy()


@pytest.mark.parametrize("fill", [0x8000])
def test_a_16_bit_grayscale_source_is_decoded_exactly_like_mflux(tmp_path: Path, fill: int) -> None:
    array = np.full((10, 10), fill, dtype=np.uint16)
    array[0, 0] = 0x4000
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, "PNG")
    (tmp_path / "s.png").write_bytes(buffer.getvalue())
    out = composite(tmp_path, tmp_path / "s.png", solid(10, 10, RED), (10, 10), region=[rect(0, 0, 5, 10)])
    assert (out[:, 5:] == _mflux_load(tmp_path / "s.png")[:, 5:]).all()














