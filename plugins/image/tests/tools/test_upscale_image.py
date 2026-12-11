"""upscale_image: validation, source checks, output size rule, dialog and execution against a fake mflux (phase A)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from sdk.guardrails.setup import Guardrails
from sdk.provider import Image
from sdk.testing.image_fakes import png
from sdk.tools.base import Prepared, ToolContext, ToolResult

from image.clients.mflux import UPSCALE_COMMAND, UPSCALE_EXTRA, MfluxGenerator, png_size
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


# --- takes_pasted and the workflow estimate ----------------------------------------------------------------------


async def test_a_pasted_source_through_the_loop_flag_and_a_bad_label_lists_the_pastes(
    tool: UpscaleImageTool, ctx: ToolContext
) -> None:
    assert tool.takes_pasted is True
    pasted = dataclasses.replace(ctx, pasted=(Image("png", png(40, 40), "clipboard"),))
    result = await _prepare(tool, pasted, image="clipboard:3")
    assert isinstance(result, ToolResult) and result.is_error and "clipboard:1" in result.output


def test_work_plan_time_is_the_output_pixels_of_the_source(tool: UpscaleImageTool, ctx: ToolContext) -> None:
    assert tool.work({"image": "a.png", "scale": 2}, ctx) == (1024 * 1024, 6.1e-5)


@pytest.mark.parametrize(
    "args",
    [
        {"image": "clipboard:1", "scale": 3},
        {"image": "missing.png", "scale": 3},
        {"image": 5, "scale": 3},
    ],
)
def test_work_assumes_a_1024_source_when_the_source_is_not_known(
    tool: UpscaleImageTool, ctx: ToolContext, args: dict[str, Any]
) -> None:
    assert tool.work(args, ctx) == ((1024 * 3) ** 2, 6.1e-5)


def test_work_scale_that_is_not_2_3_or_4_counts_as_2(tool: UpscaleImageTool, ctx: ToolContext) -> None:
    assert tool.work({"image": "clipboard:1", "scale": 7}, ctx) == ((1024 * 2) ** 2, 6.1e-5)


def test_work_done_is_the_pixels_of_the_png_that_was_written(tool: UpscaleImageTool, ctx: ToolContext) -> None:
    (ctx.workspace / "out.png").write_bytes(png(300, 200))
    args = {"image": "a.png", "path": "out.png", "scale": 2}
    assert tool.work(args, ctx, True) == (300 * 200, 6.1e-5)
    assert tool.work({**args, "path": "nope.png"}, ctx, True) == (1024 * 1024, 6.1e-5)
