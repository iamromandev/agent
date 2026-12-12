"""assemble_video: validation, dialog, execution against a fake ffmpeg and a fake media helper, placement, failures."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from sdk.guardrails.setup import Guardrails
from sdk.testing.helpers import assert_all_gone, wait_until
from sdk.testing.image_fakes import png
from sdk.testing.tools import make_context
from sdk.tools.base import Prepared, ToolContext, ToolResult

from media.testing import fake_ffmpeg, fake_media, wav_bytes
from media.tools import media as tools_media
from media.tools.media import AssembleVideoTool

MP3 = b"ID3\x04\x00\x00\x00\x00\x00\x00" + b"\0" * 64


class Journal:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Path]] = []

    def before(self, path: Path) -> None:
        self.calls.append(("before", path))

    def after(self, path: Path) -> None:
        self.calls.append(("after", path))


@pytest.fixture(autouse=True)
def _fakes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "bin"
    folder.mkdir()
    monkeypatch.setattr(tools_media, "MEDIA_HELPER", fake_media(folder))
    monkeypatch.setenv("FAKE_FFMPEG_DUMP", str(tmp_path / "ffmpeg.jsonl"))
    monkeypatch.setenv("FAKE_MEDIA_DUMP", str(tmp_path / "media.jsonl"))
    (folder / "temp").mkdir()
    monkeypatch.setenv("TMPDIR", str(folder / "temp"))
    monkeypatch.setattr("tempfile.tempdir", None)


@pytest.fixture
def tool(tmp_path: Path, workspace: Path) -> AssembleVideoTool:
    return AssembleVideoTool(fake_ffmpeg(tmp_path / "bin"), 20, Guardrails.off(workspace))


@pytest.fixture
def ctx(workspace: Path) -> ToolContext:
    return make_context(workspace, guard=Guardrails.off(workspace))


@pytest.fixture(autouse=True)
def files(workspace: Path) -> None:
    (workspace / "a.png").write_bytes(png(40, 30))
    (workspace / "b.png").write_bytes(png(30, 40))
    (workspace / "n1.wav").write_bytes(wav_bytes(2.8))
    (workspace / "n2.wav").write_bytes(wav_bytes(4.3))
    (workspace / "m.mp3").write_bytes(MP3)


def scenes(*items: dict[str, Any]) -> list[dict[str, Any]]:
    return list(items)


TWO = scenes({"image": "a.png", "audio": "n1.wav"}, {"image": "b.png", "audio": "n2.wav"})


async def _prepare(tool: AssembleVideoTool, ctx: ToolContext, **args: Any) -> Prepared | ToolResult:
    args.setdefault("scenes", TWO)
    args.setdefault("path", "out.mp4")
    return await tool.prepare(args, ctx)


async def _refused(tool: AssembleVideoTool, ctx: ToolContext, **args: Any) -> ToolResult:
    result = await _prepare(tool, ctx, **args)
    assert isinstance(result, ToolResult), "a refusal must not produce a Prepared"
    assert result.is_error
    return result


async def _prepared(tool: AssembleVideoTool, ctx: ToolContext, **args: Any) -> Prepared:
    result = await _prepare(tool, ctx, **args)
    assert isinstance(result, Prepared), result
    return result


def _runs(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


async def test_a_cancel_kills_the_process_group(
    tool: AssembleVideoTool, ctx: ToolContext, workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pids = tmp_path / "pids"
    monkeypatch.setenv("FAKE_FFMPEG_MODE", "sleep")
    monkeypatch.setenv("FAKE_FFMPEG_PIDS", str(pids))
    task = asyncio.ensure_future((await _prepared(tool, ctx)).execute())
    await wait_until(lambda: pids.exists() and len(pids.read_text().split()) == 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await assert_all_gone(*(int(v) for v in pids.read_text().split()))
    assert not (workspace / "out.mp4").exists()
    assert list((tmp_path / "bin" / "temp").iterdir()) == []


async def test_a_clipboard_image_is_an_error_without_pasted_images(tool: AssembleVideoTool, workspace: Path) -> None:
    ctx = make_context(workspace, guard=Guardrails.off(workspace))
    (workspace / "a.png").write_bytes(png(40, 30))
    scenes = [{"image": "clipboard:1", "duration": 2}, {"image": "a.png", "audio": "clipboard:1"}]
    for scene in scenes:
        result = await tool.prepare({"scenes": [scene], "path": "v.mp4"}, ctx)
        assert isinstance(result, ToolResult) and result.is_error
        assert "pasted images are not available here; save the image into the workspace and pass its path" in result.output
