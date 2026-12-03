"""edit_image: validation, input checks, preview and execution against a fake mflux (AC2, AC3, AC5-AC7, AC9-AC11, AC13)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest
from core.engine.events import ToolProgress
from core.engine.guardrails.setup import Guardrails
from core.engine.imagegen import EDIT_COMMAND, EDIT_EXTRA, MfluxGenerator
from core.engine.tools.base import Prepared, ToolContext, ToolResult
from core.engine.tools.image import EditImageTool
from core.testing.image_fakes import fake_mflux, png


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
    command = fake_mflux(folder, EDIT_COMMAND)

    def make(model: str = "x/y", timeout: float = 20) -> EditImageTool:
        return EditImageTool(MfluxGenerator(command, model, timeout, Guardrails.off(workspace), extra=EDIT_EXTRA))

    return make


@pytest.fixture
def tool(make_tool: Any) -> EditImageTool:
    return make_tool()


@pytest.fixture
def ctx(workspace: Path) -> ToolContext:
    (workspace / "src.png").write_bytes(png(64, 48))
    return ToolContext(workspace=workspace, bash_timeout=5.0, guard=Guardrails.off(workspace))


async def _prepare(tool: EditImageTool, ctx: ToolContext, **args: Any) -> Prepared | ToolResult:
    args.setdefault("prompt", "make the sky red")
    args.setdefault("image", "src.png")
    args.setdefault("path", "out.png")
    return await tool.prepare(args, ctx)


async def _refused(tool: EditImageTool, ctx: ToolContext, **args: Any) -> ToolResult:
    result = await _prepare(tool, ctx, **args)
    assert isinstance(result, ToolResult), "a refusal must not produce a Prepared"
    assert result.is_error
    return result


async def _prepared(tool: EditImageTool, ctx: ToolContext, **args: Any) -> Prepared:
    result = await _prepare(tool, ctx, **args)
    assert isinstance(result, Prepared), result
    return result




async def test_bad_arguments_are_invalid_errors_naming_the_argument(tool: EditImageTool, ctx: ToolContext) -> None:
    cases: list[tuple[dict[str, Any], str]] = [
        ({"prompt": ""}, "prompt"),
        ({"prompt": "x" * 2001}, "prompt"),
        ({"references": ["a.png", "b.png", "c.png", "d.png"]}, "references"),
        ({"references": [1]}, "references"),
        ({"width": 100}, "width"),
        ({"width": 1000}, "width"),
        ({"height": 2064}, "height"),
        ({"steps": 0}, "steps"),
        ({"steps": 51}, "steps"),
        ({"seed": -1}, "seed"),
        ({"seed": 2**32}, "seed"),
        ({"path": "a.jpg"}, "a.jpg"),
        ({"width": "big"}, "width"),
        ({"image": None}, "image"),
    ]
    for args, name in cases:
        result = await _refused(tool, ctx, **args)
        assert result.summary == "invalid" and name in result.output, (args, result)






























async def test_progress_lines_follow_the_phases(tool: EditImageTool, ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("core.engine.imagegen.PROGRESS_TICK", 0.02)
    monkeypatch.setenv("FAKE_MFLUX_MODE", "progress")
    monkeypatch.setenv("FAKE_MFLUX_DELAY", "0.1")
    events: list[Any] = []
    run = await _prepared(tool, dataclasses.replace(ctx, progress=events.append), width=256, height=256, steps=4)
    result = await run.execute()
    assert not result.is_error, result
    texts = [e.text for e in events]
    assert all(isinstance(e, ToolProgress) for e in events)
    assert texts[0].startswith("starting") and any(t.startswith("step 2/4 ") for t in texts)











