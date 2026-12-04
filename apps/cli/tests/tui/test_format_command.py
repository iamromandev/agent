"""/format is a plugin command now: its list, its place in /help and not among the built-ins, and --shared."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from cli.tui import installed_command_names
from cli.tui.app import AgentApp
from cli.tui.remote import NOT_SHARED, RemotePort
from cli.tui.widgets.transcript import NoticeEntry
from format_plugin.plugin import FormatPlugin
from format_plugin.testing import fake_formatter
from src.plugins import Plugins
from src.testing.daemon import data_home, serve

from tests.tui.conftest import AppFactory, type_and_send, until
from tests.tui.test_shared_mode import _open

__all__ = ["data_home", "serve"]


def _notices(app: AgentApp) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


async def test_format_is_a_plugin_command_in_help_and_not_a_builtin(make_app: AppFactory, format_plugins: Callable[..., Plugins]) -> None:
    from cli.tui.app import HELP
    from evals.tasks import RESERVED
    from src.commands.builtins import BUILTINS

    assert "format" not in RESERVED and "format" not in BUILTINS and "/format" not in HELP
    app = make_app(plugins=format_plugins())
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/help")
        await until(pilot, lambda: any("Plugin commands:" in n and "/format (format):" in n for n in _notices(app)))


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


def test_the_installed_plugin_is_named_for_shared_mode() -> None:
    assert installed_command_names([(None, FormatPlugin())]) == frozenset({"format"})


async def test_shared_client_refuses_format(serve) -> None:
    served = await serve()
    app = AgentApp(RemotePort(served.socket, served.workspace, client_id="A"), plugin_command_names=frozenset({"format"}))
    async with app.run_test() as pilot:
        await _open(app, pilot)
        await type_and_send(pilot, "/format")
        await until(pilot, lambda: any(NOT_SHARED in t for t in _notices(app)))
