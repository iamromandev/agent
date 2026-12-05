"""/lsp is a plugin command now: its list, its place in /help and not among the built-ins, the settings switch and --shared."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
from cli.tui import installed_command_names
from cli.tui.app import AgentApp
from cli.tui.remote import NOT_SHARED, RemotePort
from cli.tui.widgets.transcript import NoticeEntry
from lsp_plugin.plugin import LspPlugin
from lsp_plugin.testing import fake_lsp
from sdk.guardrails.setup import Guardrails
from sdk.plugins import PluginContext
from src.commands.builtins import BUILTINS
from src.plugins import Plugins, discover, load_plugins
from src.testing.daemon import data_home, serve

from tests.tui.conftest import AppFactory, type_and_send, until
from tests.tui.test_shared_mode import _open

__all__ = ["data_home", "serve"]


def _notices(app: AgentApp) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


@pytest.fixture
def lsp_plugins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., tuple[Plugins, LspPlugin]]:
    """`Plugins` holding only the real lsp plugin (never the venv-discovered ones), for these `lsp` settings (no real
    language server on PATH takes part)."""
    empty = tmp_path.parent / f"{tmp_path.name}-emptybin"
    empty.mkdir(exist_ok=True)
    monkeypatch.setenv("PATH", str(empty))

    def build(settings: dict | None = None, *, off: bool = False) -> tuple[Plugins, LspPlugin]:
        root = tmp_path.resolve()
        plugin = LspPlugin()
        plugin.trust_needs(settings, None, root)  # as the host asks before it loads
        found = discover([SimpleNamespace(name="lsp", load=lambda: plugin, dist=SimpleNamespace(name="agent-plugin-lsp"))])
        plugins = load_plugins(
            found,
            PluginContext(None, Guardrails.off(root), root, global_active=lambda: True, project_trusted=lambda: True),
            off=frozenset({"lsp"}) if off else frozenset(),
            reserved=set(),
            reserved_commands=BUILTINS,
        )
        return plugins, plugin

    return build


async def test_lsp_is_a_plugin_command_in_help_and_not_a_builtin(make_app: AppFactory, lsp_plugins) -> None:
    from cli.tui.app import HELP
    from evals.tasks import RESERVED

    assert "lsp" not in RESERVED and "lsp" not in BUILTINS and "/lsp" not in HELP
    plugins, _ = lsp_plugins()
    app = make_app(plugins=plugins)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/help")
        await until(pilot, lambda: any("Plugin commands:" in n and "/lsp (lsp): language servers" in n for n in _notices(app)))


async def test_lsp_says_off_none_found_and_lists_a_running_server(make_app: AppFactory, lsp_plugins, tmp_path: Path) -> None:
    plugins, _ = lsp_plugins()
    app = make_app(plugins=plugins)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/lsp")
        await until(pilot, lambda: any('LSP is off (set "lsp": true in settings)' in n for n in _notices(app)))

    plugins, _ = lsp_plugins({"lsp": True})
    app = make_app(plugins=plugins)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/lsp")
        await until(pilot, lambda: any("No language servers found." in n for n in _notices(app)))

    outside = tmp_path.parent / f"{tmp_path.name}-bin"
    outside.mkdir()
    program = fake_lsp(outside, "fake")
    plugins, plugin = lsp_plugins({"lsp": {"servers": {"fake": {"command": str(program), "extensions": [".py"]}}}})
    (tmp_path / "a.py").write_text("x = 1\n")
    await plugin.after_write(tmp_path / "a.py", 10_000)  # starts the server, as a main-agent write would
    app = make_app(plugins=plugins)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/lsp")
        await until(pilot, lambda: any("fake (global) running (def, refs, symbols)" in n for n in _notices(app)))
    await plugin.close()


async def test_a_switched_off_lsp_plugin_is_an_unknown_command_and_off_in_plugins(make_app: AppFactory, lsp_plugins) -> None:
    plugins, _ = lsp_plugins({"lsp": True}, off=True)
    app = make_app(plugins=plugins)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/lsp")
        await until(pilot, lambda: any("Unknown command: /lsp" in n for n in _notices(app)))
        await type_and_send(pilot, "/plugins")
        await until(pilot, lambda: any("lsp (installed) off: settings" in n for n in _notices(app)))


def test_the_installed_plugin_is_named_for_shared_mode() -> None:
    assert installed_command_names([(None, LspPlugin())]) == frozenset({"lsp"})


async def test_shared_client_refuses_lsp(serve) -> None:
    served = await serve()
    app = AgentApp(RemotePort(served.socket, served.workspace, client_id="A"), plugin_command_names=frozenset({"lsp"}))
    async with app.run_test() as pilot:
        await _open(app, pilot)
        await type_and_send(pilot, "/lsp")
        await until(pilot, lambda: any(NOT_SHARED in t for t in _notices(app)))
