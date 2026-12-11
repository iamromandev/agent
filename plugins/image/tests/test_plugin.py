"""The plugin object: tools per found command, busy, close, kill and the cost of loading it (R17, NFR1, NFR2)."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from sdk.plugins import Plugin, PluginContext
from sdk.testing.image_fakes import png
from sdk.testing.tools import make_context, make_guard
from sdk.tools.base import ToolResult

from image.clients import mflux as gen
from image.commands.pull import REFUSED
from image.main import ImagePlugin
from image.testing import fake_mflux
from image.tools.images import EditImageTool, GenerateImageTool, UpscaleImageTool


def _finder(generate: Path | None, edit: Path | None, upscale: Path | None) -> Callable[..., Path | None]:
    answers = {gen.COMMAND: generate, gen.EDIT_COMMAND: edit, gen.UPSCALE_COMMAND: upscale}
    return lambda command=gen.COMMAND: answers.get(command)


def _ctx(workspace: Path, warnings: list[str] | None = None) -> PluginContext:
    return PluginContext(None, make_guard(workspace), workspace, (warnings if warnings is not None else []).append)


def test_the_plugin_satisfies_the_contract() -> None:
    plugin = ImagePlugin()
    assert isinstance(plugin, Plugin)
    assert [t.__name__ for t in plugin.tool_types()] == ["GenerateImageTool", "EditImageTool", "UpscaleImageTool"]
    assert [c.name for c in plugin.commands()] == ["images"]
    assert plugin.commands()[0].help == "image models: status, pull, cancel"


def test_each_tool_is_offered_when_its_command_is_found(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mflux = fake_mflux(tmp_path)
    monkeypatch.setattr(gen, "find_mflux", _finder(mflux, None, mflux))
    tools = ImagePlugin().tools(_ctx(workspace))
    assert [type(t) for t in tools] == [GenerateImageTool, UpscaleImageTool]
    monkeypatch.setattr(gen, "find_mflux", _finder(mflux, mflux, mflux))
    assert [type(t) for t in ImagePlugin().tools(_ctx(workspace))] == [GenerateImageTool, EditImageTool, UpscaleImageTool]


def test_nothing_found_offers_no_tool_and_no_warning(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gen, "find_mflux", _finder(None, None, None))
    warnings: list[str] = []
    plugin = ImagePlugin()
    assert plugin.tools(_ctx(workspace, warnings)) == []
    assert warnings == []
    assert plugin.puller is not None
    assert not plugin.puller.installed


def test_settings_reach_the_generators(workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gen, "find_mflux", _finder(fake_mflux(tmp_path), None, None))
    (workspace / ".env").write_text("AGENT_IMAGE_TIMEOUT=42\nAGENT_IMAGE_MODEL=a/b\n")
    monkeypatch.delenv("AGENT_IMAGE_TIMEOUT", raising=False)
    monkeypatch.delenv("AGENT_IMAGE_MODEL", raising=False)
    (tool,) = ImagePlugin().tools(_ctx(workspace))
    assert isinstance(tool, GenerateImageTool)
    assert tool.generator.timeout == 42.0
    assert tool.generator.model == "a/b"


def test_busy_close_and_kill_with_a_running_pull(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gen, "find_mflux", _finder(fake_mflux(tmp_path), None, None))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("FAKE_MFLUX_MODE", "sleep")
    monkeypatch.setenv("FAKE_MFLUX_PIDS", str(tmp_path / "pids"))
    plugin = ImagePlugin()
    plugin.tools(_ctx(workspace))
    puller = plugin.puller
    assert puller is not None
    assert plugin.busy() is None
    notes: list[tuple[str, str]] = []

    async def emit(level: str, text: str) -> None:
        notes.append((level, text))

    async def scenario() -> None:
        task = asyncio.create_task(puller.pull(("generate",), emit, lambda text: None))
        for _ in range(100):
            if (tmp_path / "pids").exists() and (tmp_path / "pids").read_text().count(" "):
                break
            await asyncio.sleep(0.05)
        assert plugin.busy() == "an image pull is running (/images cancel stops it)"
        pids = [int(p) for p in (tmp_path / "pids").read_text().split()]
        await plugin.close()
        assert plugin.busy() is None
        assert task.done()
        for _ in range(100):
            if not any(_alive(p) for p in pids):
                return
            await asyncio.sleep(0.05)
        raise AssertionError("the pull's process is still alive")

    asyncio.run(scenario())
    assert notes[-1] == ("warn", "image pull cancelled")


def _alive(pid: int) -> bool:
    try:
        import os

        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_kill_alone_kills_a_running_pull(workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """NFR2: the synchronous kill hook (no `close()` before it) leaves no mflux process alive."""
    monkeypatch.setattr(gen, "find_mflux", _finder(fake_mflux(tmp_path), None, None))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("FAKE_MFLUX_MODE", "sleep")
    monkeypatch.setenv("FAKE_MFLUX_PIDS", str(tmp_path / "pids"))
    plugin = ImagePlugin()
    plugin.tools(_ctx(workspace))
    puller = plugin.puller
    assert puller is not None

    async def emit(level: str, text: str) -> None:
        return None

    async def scenario() -> None:
        task = asyncio.create_task(puller.pull(("generate",), emit, lambda text: None))
        for _ in range(100):
            if (tmp_path / "pids").exists() and (tmp_path / "pids").read_text().count(" "):
                break
            await asyncio.sleep(0.05)
        pids = [int(p) for p in (tmp_path / "pids").read_text().split()]
        assert pids and all(_alive(p) for p in pids)
        plugin.kill()
        await asyncio.wait_for(task, 10)  # the pull ends once its process is gone (and reaps it)
        for _ in range(100):
            if not any(_alive(p) for p in pids):
                return
            await asyncio.sleep(0.05)
        raise AssertionError("the pull's process is still alive")

    asyncio.run(scenario())


def test_the_tools_share_the_command_s_puller_and_refuse_during_a_warm_up(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R17: `/images pull` and the tools see one puller, so a running warm-up refuses every image tool."""
    mflux = fake_mflux(tmp_path)
    monkeypatch.setattr(gen, "find_mflux", _finder(mflux, mflux, mflux))
    plugin = ImagePlugin()
    tools = plugin.tools(_ctx(workspace))
    assert plugin.puller is not None
    assert [t.pull for t in tools] == [plugin.puller] * 3  # ty: ignore[unresolved-attribute]
    (workspace / "a.png").write_bytes(png(64, 64))
    calls = {
        "generate_image": {"prompt": "p", "path": "out.png"},
        "edit_image": {"prompt": "p", "image": "a.png", "path": "out.png"},
        "upscale_image": {"image": "a.png", "path": "out.png"},
    }
    ctx = make_context(workspace)
    plugin.puller.reserve()
    try:
        for tool in tools:
            result = asyncio.run(tool.prepare(calls[tool.name], ctx))
            assert isinstance(result, ToolResult) and result.is_error and result.output == REFUSED, tool.name
    finally:
        plugin.puller.release()
    assert not isinstance(asyncio.run(tools[0].prepare(calls["generate_image"], ctx)), ToolResult)  # free again


def test_kill_before_tools_and_twice_is_safe(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plugin = ImagePlugin()
    plugin.kill()
    asyncio.run(plugin.close())
    monkeypatch.setattr(gen, "find_mflux", _finder(None, None, None))
    plugin.tools(_ctx(workspace))
    plugin.kill()
    plugin.kill()


def test_loading_is_fast_and_imports_no_mflux_pillow_or_numpy(workspace: Path) -> None:
    code = """
import json, sys, time
from pathlib import Path
start = time.process_time()  # CPU time: a wall clock counts the other suites of `make test`
from sdk.plugins import PluginContext
from sdk.testing.tools import make_guard
from image.main import plugin
root = Path(sys.argv[1])
plugin.tool_types()
plugin.tools(PluginContext(None, make_guard(root), root))
print(json.dumps({"seconds": time.process_time() - start, "loaded": [m for m in ("mflux", "PIL", "numpy") if m in sys.modules]}))
"""
    done = subprocess.run([sys.executable, "-I", "-c", code, str(workspace)], capture_output=True, text=True, check=True)
    result = json.loads(done.stdout.strip().splitlines()[-1])
    assert result["loaded"] == []
    assert result["seconds"] < 0.5
