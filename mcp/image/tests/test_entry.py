"""The real console entry on stdio, as the agent starts it: protocol only on stdout, refusals, and clean shutdown."""

from __future__ import annotations

import asyncio
import json
import signal
from pathlib import Path
from typing import Any

from entry import command, fakes, params
from mcp import Client
from sdk.testing.helpers import assert_all_gone, wait_until


def _text(result: Any) -> str:
    return "".join(part.text for part in result.content)


async def test_the_entry_lists_every_tool_and_refuses_a_path_outside(tmp_path: Path, workspace: Path) -> None:
    async with Client(params(tmp_path, workspace, fakes(tmp_path))) as client:
        listed = {tool.name: tool for tool in (await client.list_tools()).tools}
        assert sorted(listed) == ["edit_image", "generate_image", "upscale_image"]
        assert "up to 3 more images" in (listed["edit_image"].description or "")
        assert "image" in listed["upscale_image"].input_schema["properties"]
        assert "references" in listed["edit_image"].input_schema["properties"]
        refused = await client.call_tool("generate_image", {"prompt": "x", "path": str(tmp_path / "out.png")})
    assert refused.is_error and "outside workspace" in _text(refused)
    assert not (tmp_path / "out.png").exists()


async def test_without_an_engine_the_server_serves_no_tools_and_says_why(tmp_path: Path, workspace: Path) -> None:
    async with Client(params(tmp_path, workspace, "none")) as client:
        assert (await client.list_tools()).tools == []
        assert "no tools" in (client.instructions or "") and "mflux-generate-z-image-turbo" in (client.instructions or "")


class _Raw:
    """A bare JSON-RPC conversation with the entry, to hold its pid and its stdin."""

    def __init__(self, process: asyncio.subprocess.Process) -> None:
        self.process = process
        self.next_id = 0

    async def send(self, method: str, params: dict[str, Any] | None = None, *, request: bool = True) -> int:
        message: dict[str, Any] = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        if request:
            self.next_id += 1
            message["id"] = self.next_id
        assert self.process.stdin is not None
        self.process.stdin.write(json.dumps(message).encode() + b"\n")
        await self.process.stdin.drain()
        return self.next_id

    async def reply(self, ident: int) -> dict[str, Any]:
        assert self.process.stdout is not None
        while True:
            line = await asyncio.wait_for(self.process.stdout.readline(), 10)
            assert line, "the server ended"
            message = json.loads(line)  # a line that is not JSON would be output on the protocol channel
            if message.get("id") == ident:
                return message


async def _start_sleeping_call(tmp_path: Path, workspace: Path) -> tuple[_Raw, Path]:
    pids = tmp_path / "pids"
    program, args = command(tmp_path, fakes(tmp_path))
    environ = {
        "PATH": "/usr/bin:/bin",
        "HF_HUB_CACHE": str(tmp_path / "hub"),
        "XDG_DATA_HOME": str(tmp_path / "xdg"),
        "FAKE_MFLUX_MODE": "sleep",
        "FAKE_MFLUX_PIDS": str(pids),
    }
    process = await asyncio.create_subprocess_exec(
        program,
        *args,
        cwd=workspace,
        env=environ,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    raw = _Raw(process)
    await raw.reply(await raw.send("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}))
    await raw.send("notifications/initialized", request=False)
    await raw.send("tools/call", {"name": "generate_image", "arguments": {"prompt": "x", "path": "icon.png"}})
    await wait_until(lambda: pids.exists() and len(pids.read_text().split()) == 2, timeout=10.0)
    return raw, pids


async def test_sigterm_ends_the_server_and_kills_the_running_tools_group(
    tmp_path: Path, workspace: Path
) -> None:
    raw, pids = await _start_sleeping_call(tmp_path, workspace)
    ids = [int(p) for p in pids.read_text().split()]
    raw.process.send_signal(signal.SIGTERM)
    await asyncio.wait_for(raw.process.wait(), 5)
    await assert_all_gone(*ids)


async def test_a_closed_stdin_ends_the_server_and_kills_the_running_tools_group(
    tmp_path: Path, workspace: Path
) -> None:
    """The agent killed with SIGKILL: its end of the pipe closes, and the server must not leave mflux behind."""
    raw, pids = await _start_sleeping_call(tmp_path, workspace)
    ids = [int(p) for p in pids.read_text().split()]
    assert raw.process.stdin is not None
    raw.process.stdin.close()
    await asyncio.wait_for(raw.process.wait(), 5)
    await assert_all_gone(*ids)
