"""The MCP adapter: tool listing, results and errors, progress, cancellation and the path rules, against a fake mflux."""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

import mcp_types as types
import pytest
from mcp import Client
from sdk.guardrails.setup import Guardrails
from sdk.testing.image_fakes import png

from image.clients.mflux import UPSCALE_EXTRA, MfluxGenerator
from image.server import ToolServer, workspace_guard
from image.testing import fake_mflux
from image.tools.images import GenerateImageTool, UpscaleImageTool


@pytest.fixture
def server(tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch) -> ToolServer:
    folder = tmp_path / "bin"
    folder.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    guard = workspace_guard(workspace, os.environ)
    tool = GenerateImageTool(MfluxGenerator(fake_mflux(folder), "x/y", 20, guard))
    return ToolServer("image", [tool], workspace, guard)


def _text(result: types.CallToolResult) -> str:
    return "".join(part.text for part in result.content if isinstance(part, types.TextContent))


async def _call(server: ToolServer, **args: Any) -> types.CallToolResult:
    async with Client(server) as client:
        return await client.call_tool("generate_image", {"prompt": "a paper plane", **args})


async def test_lists_the_tool_with_its_own_schema(server: ToolServer) -> None:
    tool = server.tools["generate_image"]
    async with Client(server) as client:
        listed = (await client.list_tools()).tools
    assert [t.name for t in listed] == ["generate_image"]
    assert listed[0].description == tool.description
    assert listed[0].input_schema == tool.parameters


async def test_a_call_writes_the_png_and_returns_the_result_text(server: ToolServer, workspace: Path) -> None:
    result = await _call(server, path="icon.png", width=256, height=256, seed=1)
    assert not result.is_error
    assert _text(result).startswith("generated icon.png (PNG, 256")
    assert (workspace / "icon.png").read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize(
    "args",
    [
        {"path": "icon.png", "width": 100},  # not a multiple of 16
        {"path": "icon.png", "steps": "many"},  # wrong type
        {"path": "icon.txt"},  # not a .png
    ],
)
async def test_an_invalid_call_is_an_error_result_and_writes_nothing(
    server: ToolServer, workspace: Path, args: dict[str, Any]
) -> None:
    result = await _call(server, **args)
    assert result.is_error and _text(result)
    assert list(workspace.iterdir()) == []


async def test_a_missing_argument_is_an_error_result(server: ToolServer) -> None:
    async with Client(server) as client:
        result = await client.call_tool("generate_image", {"path": "icon.png"})
    assert result.is_error and "prompt" in _text(result)


async def test_an_unknown_tool_is_an_error_result(server: ToolServer) -> None:
    async with Client(server) as client:
        result = await client.call_tool("nope", {})
    assert result.is_error


async def test_a_failing_tool_is_an_error_result_with_its_reason(
    server: ToolServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_MFLUX_MODE", "fail")
    result = await _call(server, path="icon.png")
    assert result.is_error and "mflux failed (exit 1)" in _text(result)


async def test_a_secret_in_the_error_is_redacted(server: ToolServer, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_MFLUX_MODE", "token")
    result = await _call(server, path="icon.png")
    assert result.is_error and "ghp_" not in _text(result) and "[redacted:github-token]" in _text(result)


async def test_progress_reaches_the_client(server: ToolServer, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_MFLUX_MODE", "progress")
    monkeypatch.setenv("FAKE_MFLUX_DELAY", "0.3")
    seen: list[tuple[float, str | None]] = []

    async def on_progress(progress: float, total: float | None, message: str | None) -> None:
        seen.append((progress, message))

    async with Client(server) as client:
        result = await client.call_tool(
            "generate_image",
            {"prompt": "x", "path": "icon.png", "width": 256, "height": 256, "steps": 3},
            progress_callback=on_progress,
        )
    assert not result.is_error
    assert seen and all(message for _, message in seen)
    assert [p for p, _ in seen] == sorted({p for p, _ in seen})  # strictly increasing
    assert any("step" in (message or "") for _, message in seen)


async def test_cancelling_the_call_kills_the_process_group(
    server: ToolServer, workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pids = tmp_path / "pids"
    monkeypatch.setenv("FAKE_MFLUX_MODE", "sleep")
    monkeypatch.setenv("FAKE_MFLUX_PIDS", str(pids))
    async with Client(server) as client:
        call = asyncio.ensure_future(client.call_tool("generate_image", {"prompt": "x", "path": "icon.png"}))
        deadline = time.monotonic() + 10
        while not pids.exists() and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        assert pids.exists()
        mflux, child = (int(p) for p in pids.read_text().split())
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not (_gone(mflux) and _gone(child)):
            await asyncio.sleep(0.05)
    assert _gone(mflux) and _gone(child)
    assert not (workspace / "icon.png").exists()


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


# --- the server is the path guard ---------------------------------------------------------------------------------


@pytest.fixture
def outside(tmp_path: Path) -> Path:
    folder = tmp_path / "outside"
    folder.mkdir()
    return folder


def _pngs(*roots: Path) -> list[Path]:
    return [p for root in roots for p in root.rglob("*.png")]


async def test_an_absolute_path_outside_the_workspace_is_refused(
    server: ToolServer, workspace: Path, outside: Path
) -> None:
    result = await _call(server, path=str(outside / "x.png"))
    assert result.is_error and "outside workspace" in _text(result)
    assert _pngs(workspace, outside) == []


async def test_a_dot_dot_path_is_refused(server: ToolServer, workspace: Path, outside: Path) -> None:
    result = await _call(server, path="../outside/x.png")
    assert result.is_error and "outside workspace" in _text(result)
    assert _pngs(workspace, outside) == []


async def test_a_symlinked_parent_is_refused(server: ToolServer, workspace: Path, outside: Path) -> None:
    (workspace / "link").symlink_to(outside)
    result = await _call(server, path="link/x.png")
    assert result.is_error and "outside workspace" in _text(result)
    assert _pngs(workspace, outside) == []


async def test_a_symlinked_output_file_is_refused(server: ToolServer, workspace: Path, outside: Path) -> None:
    (workspace / "x.png").symlink_to(outside / "target.png")
    result = await _call(server, path="x.png")
    assert result.is_error
    assert not (outside / "target.png").exists()


@pytest.mark.parametrize("path", ["x.pem", ".env.png", "sub/id_rsa.png"])
async def test_protected_names_are_refused(server: ToolServer, workspace: Path, path: str) -> None:
    result = await _call(server, path=path)
    assert result.is_error and "protected" in _text(result)
    assert not (workspace / path).exists()


@pytest.mark.parametrize("path", [".agent/x.png", ".git/x.png", ".AGENT/x.png", "a/.git/x.png", ".Git/hooks/x.png"])
async def test_agent_and_git_folders_are_refused(server: ToolServer, workspace: Path, path: str) -> None:
    result = await _call(server, path=path)
    assert result.is_error and "protected" in _text(result)
    assert list(workspace.iterdir()) == []


def test_the_guard_keeps_the_builtin_patterns() -> None:
    guard: Guardrails = workspace_guard(Path.cwd(), {})
    assert guard.paths.is_protected(Path.cwd() / ".env")


# --- inputs are held to the same rules -----------------------------------------------------------------------------


async def test_an_input_outside_the_workspace_or_in_a_protected_folder_is_refused(
    server: ToolServer, workspace: Path, outside: Path, tmp_path: Path
) -> None:
    never_run = tmp_path / "bin" / "never-run"
    upscaler = MfluxGenerator(never_run, "seedvr2-3b", 20, server.guard, extra=UPSCALE_EXTRA, kind="upscale")
    server.tools = {"upscale_image": UpscaleImageTool(upscaler)}
    (outside / "in.png").write_bytes(png(32, 32))
    (workspace / ".agent").mkdir()
    (workspace / ".agent" / "in.png").write_bytes(png(32, 32))
    (workspace / "link.png").symlink_to(outside / "in.png")
    async with Client(server) as client:
        for source in (str(outside / "in.png"), "../outside/in.png", "link.png", ".agent/in.png"):
            result = await client.call_tool("upscale_image", {"image": source, "path": "out.png"})
            assert result.is_error, source
    assert not (workspace / "out.png").exists()


# --- the environment is the one the agent passed ------------------------------------------------------------------


async def test_the_children_get_the_environment_the_agent_passed_and_output_is_still_redacted(
    tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The agent already filtered the server's environment (its filter, the global keepEnv, the entry's env)."""
    secret = "hf_" + "a1B2c3D4" * 4
    monkeypatch.setenv("HF_TOKEN", secret)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "k" * 20)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    dump = tmp_path / "dump.json"
    monkeypatch.setenv("FAKE_MFLUX_DUMP", str(dump))
    folder = tmp_path / "bin"
    folder.mkdir()
    guard = workspace_guard(workspace, os.environ)
    tool = GenerateImageTool(MfluxGenerator(fake_mflux(folder), "x/y", 20, guard))
    result = await _call(ToolServer("image", [tool], workspace, guard), path="icon.png", width=256, height=256)
    assert not result.is_error
    seen = json.loads(dump.read_text())["env"]
    assert seen["HF_TOKEN"] == secret and seen["AWS_SECRET_ACCESS_KEY"] == "k" * 20
    assert guard.redactor.redact(f"leaked {secret}")[0] == "leaked [redacted:env:HF_TOKEN]"
