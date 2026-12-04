"""Shared builders: a plugin context over a private data folder, a fake `CommandHost`."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from sdk.plugins import Level, PluginContext
from sdk.testing.tools import make_guard


def make_ctx(workspace: Path, warnings: list[str] | None = None, own_write: Callable | None = None) -> PluginContext:
    sink = warnings if warnings is not None else []
    if own_write is None:
        return PluginContext(None, make_guard(workspace), workspace, sink.append)
    return PluginContext(None, make_guard(workspace), workspace, sink.append, own_write)


class FakeHost:
    def __init__(self, turn: bool = False, workflow: bool = False) -> None:
        self.turn, self.workflow = turn, workflow
        self.notices: list[tuple[Level, str]] = []

    async def notice(self, level: Level, text: str) -> None:
        self.notices.append((level, text))

    def start(self, job: Callable) -> bool:
        return False

    def status(self, text: str | None) -> None:
        return None

    def turn_active(self) -> bool:
        return self.turn

    def workflow_active(self) -> bool:
        return self.workflow
