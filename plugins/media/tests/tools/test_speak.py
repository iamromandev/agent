"""speak: validation, dialog, execution against a fake speech helper, placement, failures."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from sdk.guardrails.setup import Guardrails
from sdk.testing.helpers import assert_all_gone, wait_until
from sdk.tools.base import Prepared, ToolContext, ToolResult

from media.testing import fake_speech
from media.tools import media as tools_media
from media.tools.media import SpeakTool

TEXT = "Every morning, Mia climbed the hill."


class Journal:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Path]] = []

    def before(self, path: Path) -> None:
        self.calls.append(("before", path))

    def after(self, path: Path) -> None:
        self.calls.append(("after", path))


@pytest.fixture(autouse=True)
def _helper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "bin"
    folder.mkdir()
    monkeypatch.setattr(tools_media, "SPEECH_HELPER", fake_speech(folder))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))


@pytest.fixture
def tool(workspace: Path) -> SpeakTool:
    return SpeakTool("x/y", 20, Guardrails.off(workspace))


@pytest.fixture
def ctx(workspace: Path) -> ToolContext:
    return ToolContext(workspace=workspace, bash_timeout=5.0, guard=Guardrails.off(workspace))


async def _pids(file: Path) -> list[int]:
    await wait_until(lambda: file.exists() and len(file.read_text().split()) == 2)
    return [int(value) for value in file.read_text().split()]


async def _prepare(tool: SpeakTool, ctx: ToolContext, **args: Any) -> Prepared | ToolResult:
    args.setdefault("text", TEXT)
    args.setdefault("path", "a.wav")
    return await tool.prepare(args, ctx)


async def _refused(tool: SpeakTool, ctx: ToolContext, **args: Any) -> ToolResult:
    result = await _prepare(tool, ctx, **args)
    assert isinstance(result, ToolResult), "a refusal must not produce a Prepared"
    assert result.is_error
    return result


async def _prepared(tool: SpeakTool, ctx: ToolContext, **args: Any) -> Prepared:
    result = await _prepare(tool, ctx, **args)
    assert isinstance(result, Prepared), result
    return result


async def test_a_cached_model_has_no_download_line(tool: SpeakTool, ctx: ToolContext, tmp_path: Path) -> None:
    snap = tmp_path / "hub" / "models--x--y" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    (snap / "w").write_text("x")
    run = await _prepared(tool, ctx)
    assert run.preview is not None
    assert "not downloaded" not in run.preview.body and "overwrites" not in run.preview.body


async def test_a_cancel_kills_the_process_group(
    tool: SpeakTool, ctx: ToolContext, workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pids = tmp_path / "pids"
    monkeypatch.setenv("FAKE_SPEECH_MODE", "sleep")
    monkeypatch.setenv("FAKE_SPEECH_PIDS", str(pids))
    task = asyncio.ensure_future((await _prepared(tool, ctx)).execute())
    started = await _pids(pids)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await assert_all_gone(*started)
    assert list(workspace.iterdir()) == []


def test_speak_work_is_one_call_at_four_seconds(tool: SpeakTool, workspace: Path) -> None:
    assert tool.work({}, ToolContext(workspace, 5.0)) == (1.0, 4.0)
    assert tool.takes_pasted is False
