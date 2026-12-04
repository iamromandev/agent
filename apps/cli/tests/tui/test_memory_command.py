"""/memory is a plugin command now: the list, delete without a dialog, and its place in /help (R8)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from cli.tui.widgets.transcript import NoticeEntry
from src.plugins import Plugins

from tests.tui.conftest import AppFactory, type_and_send, until


def _notices(app) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


async def test_memory_is_a_plugin_command_in_help_and_not_a_builtin(make_app: AppFactory, memory_plugins: Callable[..., Plugins], tmp_path: Path) -> None:
    from evals.tasks import RESERVED
    from src.commands.builtins import BUILTINS

    assert "memory" not in RESERVED and "memory" not in BUILTINS
    app = make_app(plugins=memory_plugins())
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/help")
        await until(pilot, lambda: any("Plugin commands:" in n and "/memory (memory):" in n for n in _notices(app)))


async def test_memory_lists_and_deletes_without_a_dialog(make_app: AppFactory, memory_plugins: Callable[..., Plugins], tmp_path: Path) -> None:
    plugins = memory_plugins()
    plugin = next(p for _, p in plugins.active)
    plugin.store.save("project", "use-uv", "Use uv", "Run tests with uv.")
    plugin.reload()
    app = make_app(plugins=plugins)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/memory")
        await until(pilot, lambda: any("project use-uv: Use uv\nproject folder: " in n for n in _notices(app)))
        await type_and_send(pilot, "/memory delete use-uv")
        await until(pilot, lambda: any("deleted project use-uv" in n for n in _notices(app)))
        await type_and_send(pilot, "/memory delete")
        await until(pilot, lambda: any("usage: /memory [delete [global:]<name>]" in n for n in _notices(app)))
    assert plugin.store.load().entries == ()


async def test_memory_delete_is_refused_during_a_session_switch(make_app: AppFactory, memory_plugins: Callable[..., Plugins], tmp_path: Path) -> None:
    plugins = memory_plugins()
    plugin = next(p for _, p in plugins.active)
    plugin.store.save("project", "use-uv", "Use uv", "Run tests with uv.")
    plugin.reload()
    app = make_app(plugins=plugins)
    async with app.run_test() as pilot:
        await until(pilot, app.port.begin_switch)
        await type_and_send(pilot, "/memory delete use-uv")
        await until(pilot, lambda: any("busy — a session is loading" in n for n in _notices(app)))
        app.port.end_switch()
    assert len(plugin.store.load().entries) == 1
