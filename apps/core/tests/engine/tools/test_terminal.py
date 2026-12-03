from __future__ import annotations

from typing import Any

import pytest
from core.engine.terminal import manager as manager_module
from core.engine.terminal.manager import Terminal, TerminalManager
from core.engine.tools.base import Prepared, Tool, ToolContext, ToolResult
from core.engine.tools.terminal import TermRead, TermStart, TermStop


async def _prepare(tool: Tool, args: dict[str, Any], ctx: ToolContext) -> Prepared | ToolResult:
    return await tool.prepare(args, ctx)


async def _start(manager: TerminalManager, ctx: ToolContext, name: str, command: str) -> ToolResult:
    prepared = await _prepare(TermStart(manager), {"name": name, "command": command}, ctx)
    assert isinstance(prepared, Prepared)
    return await prepared.execute()


async def _read(manager: TerminalManager, ctx: ToolContext, name: str, **args: Any) -> ToolResult:
    result = await _prepare(TermRead(manager), {"name": name, **args}, ctx)
    assert isinstance(result, ToolResult)
    return result


async def _stop(manager: TerminalManager, ctx: ToolContext, name: str) -> ToolResult:
    prepared = await _prepare(TermStop(manager), {"name": name}, ctx)
    assert isinstance(prepared, Prepared)
    return await prepared.execute()


def _text(terminal: Terminal) -> str:
    return "\n".join(terminal.buffer.tail(100))


# registry


# term_start






# term_read








# term_stop




async def test_stop_says_so_when_a_process_of_the_terminal_could_not_be_killed(
    manager: TerminalManager, ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(manager_module, "_KILL_WAIT", 0.2)
    await _start(manager, ctx, "api", "sleep 30")
    terminal = manager.get("api")
    assert terminal is not None
    real_alive = terminal.process.group_alive
    survivor = True
    monkeypatch.setattr(terminal.process, "group_alive", lambda: survivor or real_alive())

    result = await _stop(manager, ctx, "api")

    assert result.is_error
    assert result.output == "stopped api (exited: SIGTERM), but some of its processes are still running"
    survivor = False






