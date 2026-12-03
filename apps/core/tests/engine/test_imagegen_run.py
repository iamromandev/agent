"""MfluxGenerator against a fake mflux: argv, environment, failures, timeout and cancel (AC10, AC12, AC14)."""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

import pytest
from core.engine.guardrails.setup import Guardrails
from core.engine.imagegen import ImageGenError, ImageProgress, ImageRequest, MfluxGenerator
from core.testing.image_fakes import fake_mflux

REQUEST = ImageRequest("a red --flag; $(touch x) 'q'", 512, 256, 7, 1234)


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


@pytest.fixture
def out_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "out"
    folder.mkdir()
    return folder


def _generator(tmp_path: Path, guard: Guardrails | None = None, timeout: float = 20, model: str = "x/y") -> MfluxGenerator:
    return MfluxGenerator(fake_mflux(tmp_path), model, timeout, guard or Guardrails.off(tmp_path))






async def test_inputs_and_extra_arguments_go_into_the_argv(tmp_path: Path, out_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dump = tmp_path / "dump.json"
    monkeypatch.setenv("FAKE_MFLUX_DUMP", str(dump))
    a, b = out_dir / "in-0.png", out_dir / "in-1.png"
    a.write_bytes(b"a")
    b.write_bytes(b"b")
    request = ImageRequest("p", 512, 256, 4, 9, inputs=(a, b))
    generator = MfluxGenerator(fake_mflux(tmp_path), "m", 20, Guardrails.off(tmp_path), extra=("--quantize", "4"))
    await generator.generate(request, out_dir)
    assert json.loads(dump.read_text())["argv"] == [
        "--model", "m",
        "--prompt=p",
        "--image-paths", str(a), str(b),
        "--width", "512",
        "--height", "256",
        "--steps", "4",
        "--seed", "9",
        "--quantize", "4",
        "--output", str(out_dir / "image.png"),
        "--no-exif",
    ]  # fmt: skip














async def _pids(path: Path) -> list[int]:
    deadline = time.monotonic() + 5
    while not path.exists() or len(path.read_text().split()) < 2:
        assert time.monotonic() < deadline, "the fake never started"
        await asyncio.sleep(0.02)
    return [int(p) for p in path.read_text().split()]


async def _all_gone(pids: list[int]) -> None:
    deadline = time.monotonic() + 2
    while not all(_gone(p) for p in pids):
        assert time.monotonic() < deadline, f"still alive: {pids}"
        await asyncio.sleep(0.02)












async def _progress(tmp_path: Path, out_dir: Path, mode: str, monkeypatch: pytest.MonkeyPatch, request: ImageRequest | None = None):
    monkeypatch.setenv("FAKE_MFLUX_MODE", mode)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    seen: list[ImageProgress] = []
    await _generator(tmp_path).generate(request or ImageRequest("p", 256, 256, 9, 1), out_dir, on_progress=seen.append)
    return seen










async def test_failure_text_is_unchanged_by_progress(tmp_path: Path, out_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_MFLUX_MODE", "progressfail")
    with pytest.raises(ImageGenError) as info:
        await _generator(tmp_path).generate(ImageRequest("p", 256, 256, 9, 1), out_dir, on_progress=lambda p: None)
    text = str(info.value)
    assert text.startswith("mflux failed (exit 1): ")
    assert "ValueError: real reason" in text and "it/s" not in text and "%|" not in text












