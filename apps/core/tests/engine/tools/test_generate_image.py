"""generate_image: validation, preview and execution against a fake mflux (AC5, AC6, AC8, AC9, AC11, AC12, AC14)."""

from __future__ import annotations

import asyncio
import dataclasses
from pathlib import Path
from typing import Any

import pytest
from core.engine.guardrails.setup import Guardrails
from core.engine.imagegen import MfluxGenerator
from core.engine.tools.base import Prepared, ToolContext, ToolResult
from core.engine.tools.image import GenerateImageTool
from core.testing.image_fakes import fake_mflux


class Journal:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Path]] = []

    def before(self, path: Path) -> None:
        self.calls.append(("before", path))

    def after(self, path: Path) -> None:
        self.calls.append(("after", path))


@pytest.fixture
def tool(tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch) -> GenerateImageTool:
    folder = tmp_path / "bin"
    folder.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    return GenerateImageTool(MfluxGenerator(fake_mflux(folder), "x/y", 20, Guardrails.off(workspace)))


async def _prepare(tool: GenerateImageTool, ctx: ToolContext, **args: Any) -> Prepared | ToolResult:
    args.setdefault("prompt", "a paper plane")
    args.setdefault("path", "icon.png")
    return await tool.prepare(args, ctx)


async def _refused(tool: GenerateImageTool, ctx: ToolContext, **args: Any) -> ToolResult:
    result = await _prepare(tool, ctx, **args)
    assert isinstance(result, ToolResult), "a refusal must not produce a Prepared"
    assert result.is_error
    return result


async def _prepared(tool: GenerateImageTool, ctx: ToolContext, **args: Any) -> Prepared:
    result = await _prepare(tool, ctx, **args)
    assert isinstance(result, Prepared), result
    return result














def _protect(guard: Guardrails, name: str) -> Any:
    class Paths:
        def is_protected(self, path: Path) -> bool:
            return path.name == name

    return Paths()


async def test_a_directory_is_refused(tool: GenerateImageTool, ctx: ToolContext, workspace: Path) -> None:
    (workspace / "d.png").mkdir()
    assert (await _refused(tool, ctx, path="d.png")).output == "d.png is a directory"






















async def test_a_cancel_propagates_and_leaves_no_file(
    tool: GenerateImageTool, ctx: ToolContext, workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pids = tmp_path / "pids"
    monkeypatch.setenv("FAKE_MFLUX_MODE", "sleep")
    monkeypatch.setenv("FAKE_MFLUX_PIDS", str(pids))
    run = await _prepared(tool, ctx)
    task = asyncio.ensure_future(run.execute())
    for _ in range(250):
        if pids.exists() and len(pids.read_text().split()) == 2:
            break
        await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert list(workspace.iterdir()) == []














def _collect(ctx: ToolContext, sink: Any) -> ToolContext:
    return dataclasses.replace(ctx, progress=sink)












