"""edit_image with a region or mask: validation, dialog, helper wiring, failures, cancel (AC1, AC5-AC13, AC15)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from core.engine.guardrails.setup import Guardrails
from core.engine.imagegen import EDIT_COMMAND, EDIT_EXTRA, MfluxGenerator
from core.engine.tools.base import Prepared, ToolContext, ToolResult
from core.engine.tools.image import EditImageTool
from core.testing.image_fakes import fake_composite, fake_mflux, png

REGION = [{"shape": "rect", "x": 0, "y": 0, "w": 32, "h": 48}]


class Journal:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Path]] = []

    def before(self, path: Path) -> None:
        self.calls.append(("before", path))

    def after(self, path: Path) -> None:
        self.calls.append(("after", path))


@pytest.fixture
def env(tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    folder = tmp_path / "bin"
    folder.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("FAKE_MFLUX_DUMP", str(tmp_path / "mflux.json"))
    monkeypatch.setenv("FAKE_COMPOSITE_DUMP", str(tmp_path / "comp.jsonl"))
    helper = fake_composite(folder)
    monkeypatch.setattr("core.engine.tools.image.COMPOSITE_HELPER", helper)
    return {"mflux": fake_mflux(folder, EDIT_COMMAND), "helper": helper}


def _tool(env: dict[str, Path], workspace: Path, guard: Guardrails | None = None, timeout: float = 30) -> EditImageTool:
    guard = guard or Guardrails.off(workspace)
    return EditImageTool(MfluxGenerator(env["mflux"], "x/y", timeout, guard, extra=EDIT_EXTRA))


@pytest.fixture
def tool(env: dict[str, Path], workspace: Path) -> EditImageTool:
    return _tool(env, workspace)


@pytest.fixture
def ctx(workspace: Path) -> ToolContext:
    (workspace / "src.png").write_bytes(png(64, 48))
    (workspace / "mask.png").write_bytes(png(32, 24))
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


def _body(run: Prepared) -> str:
    assert run.preview is not None
    return run.preview.body


async def _go(run: Prepared) -> ToolResult:
    return await run.execute()


def _runs(tmp_path: Path) -> list[dict[str, Any]]:
    path = tmp_path / "comp.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []




async def test_a_shape_wholly_outside_the_source_is_refused_in_prepare(tool: EditImageTool, ctx: ToolContext) -> None:
    result = await _refused(tool, ctx, region=[REGION[0], {**REGION[0], "x": 64}])
    assert "region shape 2 lies outside the source (64\u00d748)" in result.output






































# the real helper, end to end (needs Pillow)






def _huge(width: int, height: int) -> bytes:
    """A tiny PNG whose header claims width x height (the checks read the header only)."""
    data = bytearray(png(8, 8))
    data[16:24] = width.to_bytes(4, "big") + height.to_bytes(4, "big")
    return bytes(data)






async def test_the_real_helper_refuses_a_tiny_selection_that_blurs_away_and_mflux_never_starts(
    env: dict[str, Path], workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pil = pytest.importorskip("PIL.Image")
    monkeypatch.setattr("core.engine.tools.image.COMPOSITE_HELPER", Path(__file__).resolve().parents[3] / "core" / "engine" / "composite_helper.py")
    pil.new("RGB", (100, 100), (1, 2, 3)).save(workspace / "s.png")
    ctx = ToolContext(workspace=workspace, bash_timeout=5.0, guard=Guardrails.off(workspace))
    region = [{"shape": "rect", "x": 50, "y": 50, "w": 1, "h": 1}]
    result = await (await _prepared(_tool(env, workspace), ctx, image="s.png", region=region, feather=64)).execute()
    assert result.is_error and "the mask selects nothing" in result.output
    assert not (tmp_path / "mflux.json").exists()








