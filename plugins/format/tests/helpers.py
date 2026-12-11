"""Shared builders: a plugin context, a fake `CommandHost`, settings that name the fake formatter."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from sdk.plugins import Level, PluginContext
from sdk.testing.tools import make_guard

from format_plugin.plugin import FormatPlugin
from format_plugin.testing import fake_formatter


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


def servers(program: Path, extensions: tuple[str, ...] = (".txt",)) -> dict[str, object]:
    """A `format` settings object with one custom formatter, `fmt`, that runs `program` on the file."""
    return {"format": {"servers": {"fmt": {"command": str(program), "args": ["{file}"], "extensions": list(extensions)}}}}


def loaded(
    tmp_path: Path,
    workspace: Path,
    mode: str = "upper",
    *,
    where: str = "global",
    project: Callable[[], bool] = lambda: True,
    global_active: Callable[[], bool] = lambda: True,
) -> FormatPlugin:
    """A plugin whose settings name the fake formatter in `mode`, asked for trust and then for its tools, as the host does."""
    folder = tmp_path / "bin"
    folder.mkdir(exist_ok=True)
    data = servers(fake_formatter(folder, "fmt", mode))
    plugin = FormatPlugin()
    plugin.trust_needs(data if where == "global" else None, data if where == "project" else None, workspace)
    plugin.tools(make_ctx(workspace, project=project, global_active=global_active))
    return plugin
