"""/format is a plugin command now: its list, its place in /help and not among the built-ins, and --shared."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from engine.plugins import Plugins
from engine.testing.daemon import data_home, serve
from format_plugin.testing import fake_formatter

from cli.tui.app import AgentApp
from cli.tui.remote import NOT_SHARED, RemotePort
from cli.tui.widgets.transcript import NoticeEntry
from tests.tui.conftest import AppFactory, type_and_send, until
from tests.tui.test_shared_mode import _open

__all__ = ["data_home", "serve"]


def _notices(app: AgentApp) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


async def test_format_lists_the_formatters_and_says_when_formatting_is_off(
    make_app: AppFactory, format_plugins: Callable[..., Plugins], tmp_path: Path
) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-bin"  # a program inside the workspace would be the project's
    outside.mkdir()
    program = fake_formatter(outside, "fmt")
    on = format_plugins({"format": {"servers": {"fmt": {"command": str(program), "extensions": [".txt"]}}}})
    app = make_app(plugins=on)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/format")
        await until(pilot, lambda: any("fmt (global) found  .txt" in n for n in _notices(app)))
    app = make_app(plugins=format_plugins())
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/format")
        await until(pilot, lambda: any('formatting is off (set "format": true in settings)' in n for n in _notices(app)))


async def test_shared_client_refuses_format(serve) -> None:
    served = await serve()
    app = AgentApp(RemotePort(served.socket, served.workspace, client_id="A"), plugin_command_names=frozenset({"format"}))
    async with app.run_test() as pilot:
        await _open(app, pilot)
        await type_and_send(pilot, "/format")
        await until(pilot, lambda: any(NOT_SHARED in t for t in _notices(app)))
