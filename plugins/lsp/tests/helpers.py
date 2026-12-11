"""Shared builders: a plugin context, a fake `CommandHost`, settings that name the fake language server."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from sdk.plugins import Level, PluginContext
from sdk.testing.tools import make_guard

from lsp_plugin.plugin import LspPlugin
from lsp_plugin.testing import fake_lsp


class Switch:
    """A trust flag a test can flip."""

    def __init__(self, on: bool = True) -> None:
        self.on = on

    def __call__(self) -> bool:
        return self.on


def make_ctx(
    workspace: Path,
    warnings: list[str] | None = None,
    *,
    project: Callable[[], bool] = lambda: True,
    global_active: Callable[[], bool] = lambda: True,
) -> PluginContext:
    sink = warnings if warnings is not None else []
    return PluginContext(None, make_guard(workspace), workspace, sink.append, project_trusted=project, global_active=global_active)


class FakeHost:
    def __init__(self) -> None:
        self.notices: list[tuple[Level, str]] = []

    async def notice(self, level: Level, text: str) -> None:
        self.notices.append((level, text))

    def start(self, job: Callable) -> bool:
        return False

    def status(self, text: str | None) -> None:
        return None

    def turn_active(self) -> bool:
        return False

    def workflow_active(self) -> bool:
        return False


def servers(program: Path, extensions: tuple[str, ...] = (".py",), **top: object) -> dict[str, object]:
    """An `lsp` settings object with one custom server, `fake`, that is `program`."""
    return {"lsp": {**top, "servers": {"fake": {"command": str(program), "extensions": list(extensions)}}}}


def loaded(
    tmp_path: Path,
    workspace: Path,
    *,
    where: str = "global",
    project: Callable[[], bool] = lambda: True,
    global_active: Callable[[], bool] = lambda: True,
    warnings: list[str] | None = None,
) -> LspPlugin:
    """A plugin whose settings name the fake server, asked for trust and then for its tools, as the host does."""
    folder = tmp_path / "bin"
    folder.mkdir(exist_ok=True)
    data = servers(fake_lsp(folder, "fake"))
    plugin = LspPlugin()
    plugin.trust_needs(data if where == "global" else None, data if where == "project" else None, workspace)
    plugin.tools(make_ctx(workspace, warnings, project=project, global_active=global_active))
    return plugin


def started(dump: Path) -> list[dict[str, object]]:
    """The `start` lines the fake server wrote: one per process it ran."""
    if not dump.exists():
        return []
    return [row for row in map(json.loads, dump.read_text().splitlines()) if row.get("method") == "start"]


def pgids(dump: Path) -> set[int]:
    return {int(str(row["pgid"])) for row in started(dump)}


def put(workspace: Path, name: str = "a.py", text: str = "x = 1\n") -> Path:
    path = workspace / name
    path.write_text(text)
    return path


