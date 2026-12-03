"""upscale_image: validation, source checks, output size rule, dialog and execution against a fake mflux (phase A)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import struct
from pathlib import Path
from typing import Any

import pytest
from core.engine.guardrails.setup import Guardrails
from core.engine.imagegen import UPSCALE_COMMAND, UPSCALE_EXTRA, MfluxGenerator, png_size
from core.engine.provider.base import Image
from core.engine.tools.base import Prepared, ToolContext, ToolResult
from core.engine.tools.image import UpscaleImageTool
from core.testing.image_fakes import fake_mflux, png


class Journal:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Path]] = []

    def before(self, path: Path) -> None:
        self.calls.append(("before", path))

    def after(self, path: Path) -> None:
        self.calls.append(("after", path))


def huge_png(width: int, height: int) -> bytes:
    """A PNG header that claims a size (the IDAT is not valid): only the dimensions are read."""
    data = bytearray(png(8, 8))
    data[16:24] = struct.pack(">II", width, height)
    return bytes(data)


@pytest.fixture
def make_tool(tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    folder = tmp_path / "bin"
    folder.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    command = fake_mflux(folder, UPSCALE_COMMAND)

    def make(model: str = "x/y", timeout: float = 20) -> UpscaleImageTool:
        generator = MfluxGenerator(
            command, model, timeout, Guardrails.off(workspace), extra=UPSCALE_EXTRA, kind="upscale"
        )
        return UpscaleImageTool(generator)

    return make


@pytest.fixture
def tool(make_tool: Any) -> UpscaleImageTool:
    return make_tool()


@pytest.fixture
def ctx(workspace: Path) -> ToolContext:
    (workspace / "a.png").write_bytes(png(512, 512))
    return ToolContext(workspace=workspace, bash_timeout=5.0, guard=Guardrails.off(workspace))


async def _prepare(tool: UpscaleImageTool, ctx: ToolContext, **args: Any) -> Prepared | ToolResult:
    args.setdefault("image", "a.png")
    args.setdefault("path", "b.png")
    return await tool.prepare(args, ctx)


async def _refused(tool: UpscaleImageTool, ctx: ToolContext, **args: Any) -> ToolResult:
    result = await _prepare(tool, ctx, **args)
    assert isinstance(result, ToolResult), "a refusal must not produce a Prepared"
    assert result.is_error
    return result


async def _prepared(tool: UpscaleImageTool, ctx: ToolContext, **args: Any) -> Prepared:
    result = await _prepare(tool, ctx, **args)
    assert isinstance(result, Prepared), result
    return result




















async def test_a_pasted_source_is_staged_with_exactly_the_pasted_bytes(
    tool: UpscaleImageTool, ctx: ToolContext, workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dump = tmp_path / "dump.json"
    monkeypatch.setenv("FAKE_MFLUX_DUMP", str(dump))
    data = png(40, 40) + b"pasted"
    pasted = dataclasses.replace(ctx, pasted=(Image("png", data, "clipboard"),))
    result = await (await _prepared(tool, pasted, image="clipboard:1")).execute()
    seen = json.loads(dump.read_text())
    assert not result.is_error, result
    assert seen["shas"][seen["inputs"][0]] == hashlib.sha256(data).hexdigest()
    assert png_size((workspace / "b.png").read_bytes()) == (80, 80)






@pytest.mark.parametrize("scale, short", [(2, 7), (3, 5), (4, 3)])
async def test_a_source_too_small_for_the_scale_is_refused_before_any_process(
    tool: UpscaleImageTool, ctx: ToolContext, workspace: Path, scale: int, short: int
) -> None:
    (workspace / "tiny.png").write_bytes(png(short, 300))
    result = await _refused(tool, ctx, image="tiny.png", scale=scale)
    assert result.summary == "invalid"
    assert "the output would be 0\u00d70" in result.output
    assert f"{scale}\u00d7" in result.output and "the shorter side must be at least" in result.output






















