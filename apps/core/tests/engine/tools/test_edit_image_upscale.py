"""edit_image(upscale=true): refusals, dialog and the extra SeedVR2 step between the edit and the blend (phase B)."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import pytest
from core.engine.guardrails.setup import Guardrails
from core.engine.imagegen import EDIT_COMMAND, EDIT_EXTRA, UPSCALE_COMMAND, UPSCALE_EXTRA, MfluxGenerator
from core.engine.tools.base import Prepared, ToolContext, ToolResult
from core.engine.tools.image import EditImageTool
from core.testing.image_fakes import fake_composite, fake_mflux, png

REGION = [{"shape": "rect", "x": 0, "y": 0, "w": 100, "h": 100}]


def _huge(width: int, height: int) -> bytes:
    data = bytearray(png(8, 8))
    data[16:24] = width.to_bytes(4, "big") + height.to_bytes(4, "big")
    return bytes(data)


@pytest.fixture
def env(tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    folder = tmp_path / "bin"
    folder.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("FAKE_MFLUX_DUMP", str(tmp_path / "edit.json"))
    monkeypatch.setenv("FAKE_UPSCALE_DUMP", str(tmp_path / "up.json"))
    helper = fake_composite(folder)
    monkeypatch.setattr("core.engine.tools.image.COMPOSITE_HELPER", helper)
    return {
        "edit": fake_mflux(folder, EDIT_COMMAND),
        "up": fake_mflux(folder, UPSCALE_COMMAND, "FAKE_UPSCALE"),
        "helper": helper,
    }


def _tool(
    env: dict[str, Path], workspace: Path, timeout: float = 30, upscaler: bool = True, up_model: str = "seedvr2-3b"
) -> EditImageTool:
    guard = Guardrails.off(workspace)
    edit = MfluxGenerator(env["edit"], "x/y", timeout, guard, extra=EDIT_EXTRA)
    up = MfluxGenerator(env["up"], up_model, timeout, guard, extra=UPSCALE_EXTRA, kind="upscale") if upscaler else None
    return EditImageTool(edit, None, up)


@pytest.fixture
def tool(env: dict[str, Path], workspace: Path) -> EditImageTool:
    return _tool(env, workspace)


@pytest.fixture
def ctx(workspace: Path) -> ToolContext:
    (workspace / "big.png").write_bytes(_huge(3000, 2000))
    (workspace / "small.png").write_bytes(png(64, 48))
    return ToolContext(workspace=workspace, bash_timeout=5.0, guard=Guardrails.off(workspace))


async def _prepare(tool: EditImageTool, ctx: ToolContext, **args: Any) -> Prepared | ToolResult:
    args.setdefault("prompt", "sharpen")
    args.setdefault("image", "big.png")
    args.setdefault("path", "out.png")
    return await tool.prepare(args, ctx)


async def _refused(tool: EditImageTool, ctx: ToolContext, **args: Any) -> ToolResult:
    result = await _prepare(tool, ctx, **args)
    assert isinstance(result, ToolResult)
    assert result.is_error and result.summary == "invalid"
    return result


async def _prepared(tool: EditImageTool, ctx: ToolContext, **args: Any) -> Prepared:
    result = await _prepare(tool, ctx, **args)
    assert isinstance(result, Prepared), result
    return result


async def _go(run: Prepared) -> ToolResult:
    return await run.execute()


def _dump(tmp_path: Path, name: str) -> dict[str, Any]:
    return json.loads((tmp_path / name).read_text())


def _opt(argv: list[str], name: str) -> str:
    return argv[argv.index(name) + 1]




















async def test_esc_during_the_upscale_step_kills_it_and_removes_the_folder(
    tool: EditImageTool, ctx: ToolContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    temp = tmp_path / "tmp"
    temp.mkdir()
    monkeypatch.setenv("TMPDIR", str(temp))
    monkeypatch.setattr("tempfile.tempdir", None)
    pids = tmp_path / "pids"
    monkeypatch.setenv("FAKE_UPSCALE_MODE", "sleep")
    monkeypatch.setenv("FAKE_UPSCALE_PIDS", str(pids))
    task = asyncio.create_task(_go(await _prepared(tool, ctx, region=REGION, upscale=True)))
    for _ in range(200):
        if pids.exists() and pids.read_text():
            break
        await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    pid = int(pids.read_text().split()[0])
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        await asyncio.sleep(0.1)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert list(temp.iterdir()) == []






















