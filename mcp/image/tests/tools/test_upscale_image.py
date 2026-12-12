"""upscale_image: validation, source checks, output size rule, dialog and execution against a fake mflux (phase A)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from sdk.guardrails.setup import Guardrails
from sdk.testing.image_fakes import png
from sdk.tools.base import Prepared, ToolContext, ToolResult

from image.clients.mflux import UPSCALE_COMMAND, UPSCALE_EXTRA, MfluxGenerator
from image.testing import fake_mflux
from image.tools.images import UpscaleImageTool


class Journal:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Path]] = []

    def before(self, path: Path) -> None:
        self.calls.append(("before", path))

    def after(self, path: Path) -> None:
        self.calls.append(("after", path))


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


@pytest.mark.parametrize("scale, short", [(2, 7), (3, 5), (4, 3)])
async def test_a_source_too_small_for_the_scale_is_refused_before_any_process(
    tool: UpscaleImageTool, ctx: ToolContext, workspace: Path, scale: int, short: int
) -> None:
    (workspace / "tiny.png").write_bytes(png(short, 300))
    result = await _refused(tool, ctx, image="tiny.png", scale=scale)
    assert result.summary == "invalid"
    assert "the output would be 0\u00d70" in result.output
    assert f"{scale}\u00d7" in result.output and "the shorter side must be at least" in result.output


# --- the server has no pasted images ----------------------------------------------------------------------------


async def test_a_clipboard_source_is_an_error_without_pasted_images(tool: UpscaleImageTool, ctx: ToolContext) -> None:
    result = await _prepare(tool, ctx, image="clipboard:1")
    assert isinstance(result, ToolResult) and result.is_error
    assert "pasted images are not available here; save the image into the workspace and pass its path" in result.output
