"""The MCP adapter for the media tools: listing, results and errors, progress, cancellation and the path rules."""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Any

import mcp_types as types
import pytest
from mcp import Client
from sdk.testing.image_fakes import png

from media.server import ToolServer, workspace_guard
from media.testing import fake_ffmpeg, fake_media, fake_speech, wav_bytes
from media.tools import media as tools_media
from media.tools.media import AssembleVideoTool, SpeakTool


@pytest.fixture
def server(tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch) -> ToolServer:
    folder = tmp_path / "bin"
    folder.mkdir()
    monkeypatch.setattr(tools_media, "SPEECH_HELPER", fake_speech(folder))
    monkeypatch.setattr(tools_media, "MEDIA_HELPER", fake_media(folder))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    guard = workspace_guard(workspace, os.environ)
    tools = [SpeakTool("x/y", 20, guard), AssembleVideoTool(fake_ffmpeg(folder), 20, guard)]
    return ToolServer("media", tools, workspace, guard)


def _text(result: types.CallToolResult) -> str:
    return "".join(part.text for part in result.content if isinstance(part, types.TextContent))


async def _call(server: ToolServer, name: str, **args: Any) -> types.CallToolResult:
    async with Client(server) as client:
        return await client.call_tool(name, args)


def _speak(server: ToolServer, **args: Any) -> Any:
    return _call(server, "speak", **{"text": "Every morning, Mia climbed the hill.", **args})


async def test_lists_both_tools_with_their_own_schemas(server: ToolServer) -> None:
    async with Client(server) as client:
        listed = {t.name: t for t in (await client.list_tools()).tools}
    assert sorted(listed) == ["assemble_video", "speak"]
    for name, tool in server.tools.items():
        assert listed[name].description == tool.description
        assert listed[name].input_schema == tool.parameters


async def test_speak_writes_the_wav_and_returns_the_result_text(server: ToolServer, workspace: Path) -> None:
    result = await _speak(server, path="a.wav")
    assert not result.is_error
    assert _text(result).startswith("spoke a.wav (WAV")
    assert (workspace / "a.wav").read_bytes().startswith(b"RIFF")


@pytest.mark.parametrize("args", [{"path": "a.wav", "speed": 9}, {"path": "a.mp3"}, {"path": "a.wav", "voice": "zz"}])
async def test_an_invalid_speak_call_is_an_error_result_and_writes_nothing(
    server: ToolServer, workspace: Path, args: dict[str, Any]
) -> None:
    result = await _speak(server, **args)
    assert result.is_error and _text(result)
    assert list(workspace.iterdir()) == []


async def test_a_missing_argument_is_an_error_result(server: ToolServer) -> None:
    result = await _call(server, "speak", path="a.wav")
    assert result.is_error and "text" in _text(result)


async def test_a_failing_helper_is_an_error_result(server: ToolServer, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_SPEECH_MODE", "token")
    result = await _speak(server, path="a.wav")
    assert result.is_error and "kokoro failed" in _text(result) and "ghp_" not in _text(result)


async def test_assemble_video_progress_reaches_the_client(
    server: ToolServer, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (workspace / "a.png").write_bytes(png(40, 30))
    (workspace / "n.wav").write_bytes(wav_bytes(1.0))
    monkeypatch.setenv("FAKE_MEDIA_DELAY", "0.4")
    seen: list[str | None] = []

    async def on_progress(progress: float, total: float | None, message: str | None) -> None:
        seen.append(message)

    async with Client(server) as client:
        result = await client.call_tool(
            "assemble_video",
            {"scenes": [{"image": "a.png", "audio": "n.wav"}], "path": "out.mp4"},
            progress_callback=on_progress,
        )
    assert not result.is_error, _text(result)
    assert _text(result).startswith("assembled out.mp4")
    assert any(m and "framing" in m for m in seen)


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


async def test_cancelling_the_call_kills_the_process_group(
    server: ToolServer, workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pids = tmp_path / "pids"
    monkeypatch.setenv("FAKE_SPEECH_MODE", "sleep")
    monkeypatch.setenv("FAKE_SPEECH_PIDS", str(pids))
    async with Client(server) as client:
        call = asyncio.ensure_future(client.call_tool("speak", {"text": "hello there", "path": "a.wav"}))
        deadline = time.monotonic() + 10
        while (not pids.exists() or len(pids.read_text().split()) < 2) and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        started = [int(p) for p in pids.read_text().split()]
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not all(_gone(p) for p in started):
            await asyncio.sleep(0.05)
    assert len(started) == 2 and all(_gone(p) for p in started)
    assert list(workspace.iterdir()) == []


# --- the server is the path guard ---------------------------------------------------------------------------------


@pytest.fixture
def outside(tmp_path: Path) -> Path:
    folder = tmp_path / "outside"
    folder.mkdir()
    return folder


def _files(*roots: Path) -> list[Path]:
    return [p for root in roots for p in root.rglob("*") if p.is_file()]


@pytest.mark.parametrize("kind", ["absolute", "dotdot", "symlink"])
async def test_an_output_outside_the_workspace_is_refused(
    server: ToolServer, workspace: Path, outside: Path, kind: str
) -> None:
    (workspace / "link").symlink_to(outside)
    path = {"absolute": str(outside / "a.wav"), "dotdot": "../outside/a.wav", "symlink": "link/a.wav"}[kind]
    result = await _speak(server, path=path)
    assert result.is_error and "outside workspace" in _text(result)
    assert _files(outside) == []


@pytest.mark.parametrize("path", ["x.pem", "sub/id_rsa.wav"])
async def test_protected_names_are_refused(server: ToolServer, workspace: Path, path: str) -> None:
    result = await _speak(server, path=path)
    assert result.is_error and "protected" in _text(result)
    assert _files(workspace) == []


@pytest.mark.parametrize("path", [".agent/a.wav", ".git/a.wav", ".AGENT/a.wav", "x/.git/a.wav"])
async def test_agent_and_git_folders_are_refused_for_speak(server: ToolServer, workspace: Path, path: str) -> None:
    result = await _speak(server, path=path)
    assert result.is_error and "protected" in _text(result)
    assert _files(workspace) == []


async def test_assemble_video_refuses_outputs_and_inputs_outside_or_protected(
    server: ToolServer, workspace: Path, outside: Path
) -> None:
    (outside / "in.png").write_bytes(png(40, 30))
    (workspace / ".agent").mkdir()
    (workspace / ".agent" / "in.png").write_bytes(png(40, 30))
    (workspace / "ok.png").write_bytes(png(40, 30))
    (workspace / "link.png").symlink_to(outside / "in.png")
    for path in (".agent/v.mp4", ".git/v.mp4", "../outside/v.mp4", str(outside / "v.mp4")):
        result = await _call(server, "assemble_video", scenes=[{"image": "ok.png", "duration": 2}], path=path)
        assert result.is_error, path
    for image in (str(outside / "in.png"), "../outside/in.png", "link.png", ".agent/in.png"):
        result = await _call(server, "assemble_video", scenes=[{"image": image, "duration": 2}], path="v.mp4")
        assert result.is_error, image
    assert not (workspace / "v.mp4").exists() and _files(outside) == [outside / "in.png"]


# --- the environment is the one the agent passed ------------------------------------------------------------------


def test_the_children_get_the_environment_the_agent_passed_and_output_is_still_redacted(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The agent already filtered the server's environment (its filter, the global keepEnv, the entry's env)."""
    secret = "hf_" + "a1B2c3D4" * 4
    monkeypatch.setenv("HF_TOKEN", secret)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "k" * 20)
    guard = workspace_guard(workspace, os.environ)
    seen = guard.env.filter(os.environ)
    assert seen["HF_TOKEN"] == secret and seen["AWS_SECRET_ACCESS_KEY"] == "k" * 20
    assert guard.redactor.redact(f"leaked {secret}")[0] == "leaked [redacted:env:HF_TOKEN]"
