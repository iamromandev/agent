"""AC1/AC5: no child process is started behind `sandbox-exec`: every spawn site starts its own argv."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from core.engine.tools.base import Prepared, ToolContext, ToolResult
from core.engine.tools.shell import BashTool


@pytest.fixture(autouse=True)
def sh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHELL", "/bin/sh")


@pytest.fixture
def spawned(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, ...]]:
    seen: list[tuple[str, ...]] = []
    real = asyncio.create_subprocess_exec

    async def spy(*argv: str, **kwargs: Any):
        seen.append(tuple(argv))
        return await real(*argv, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spy)
    return seen


async def _bash(command: str, workspace: Path) -> ToolResult:
    prepared = await BashTool().prepare({"command": command}, ToolContext(workspace=workspace, bash_timeout=5))
    assert isinstance(prepared, Prepared)
    return await prepared.execute()












async def _terminal_argv(monkeypatch: pytest.MonkeyPatch, workspace: Path, command: str | None) -> list[str]:
    from core.engine.terminal import manager as terminal_manager
    from core.engine.terminal.manager import TerminalError, TerminalManager

    seen: list[list[str]] = []

    def spy(argv: list[str], *args: Any, **kwargs: Any) -> Any:
        seen.append(list(argv))
        raise OSError("spy")

    monkeypatch.setattr(terminal_manager.PtyProcess, "spawn", spy)
    with pytest.raises(TerminalError):
        TerminalManager(workspace).start("t", command)
    return seen[0]


async def test_term_start_spawns_the_shell_directly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert await _terminal_argv(monkeypatch, tmp_path, "true") == ["/bin/sh", "-c", "true"]






