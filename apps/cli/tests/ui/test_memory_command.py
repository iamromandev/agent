"""/memory is a built-in: the listing, delete without a dialog, its place in /help and the `/` list, and no `/memory`
at all while memory is off."""

from __future__ import annotations

from pathlib import Path

from engine.commands.builtins import BUILTINS
from engine.memory.feature import MemoryFeature

from evals.tasks import RESERVED
from src.ui.widgets.transcript import NoticeEntry
from tests.ui.conftest import AppFactory, type_and_send, until


def _notices(app) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


def _memory(tmp_path: Path, share: str | None = None) -> MemoryFeature:
    env = {"XDG_DATA_HOME": str(tmp_path.parent / f"{tmp_path.name}-memdata")}
    return MemoryFeature(tmp_path, environ={**env, **({} if share is None else {"AGENT_MEMORY_SHARE": share})})


async def test_memory_lists_deletes_and_is_in_help_and_unknown_while_off(make_app: AppFactory, tmp_path: Path) -> None:
    # Bug caught: /memory missing from the built-ins, /help or `/`, a listing or delete that does not reach the store,
    # or a `/memory` that still answers while memory is off.
    assert "memory" in RESERVED and "memory" in BUILTINS
    memory = _memory(tmp_path)
    assert memory.store is not None
    memory.store.save("project", "use-uv", "Use uv", "Run tests with uv.")
    memory.reload()
    app = make_app(memory=memory)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/help")
        await until(pilot, lambda: any("/memory saved memories" in n for n in _notices(app)))
        assert "memory" in {name for name, _, _ in app._suggestion_entries()}
        await type_and_send(pilot, "/memory")
        await until(pilot, lambda: any("project use-uv: Use uv" in n for n in _notices(app)))
        await type_and_send(pilot, "/memory delete use-uv")
        await until(pilot, lambda: any("deleted project use-uv" in n for n in _notices(app)))
    assert memory.store.load().entries == ()
    off = make_app(memory=None)
    async with off.run_test() as pilot:
        await type_and_send(pilot, "/memory")
        await until(pilot, lambda: any("Unknown command: /memory" in n for n in _notices(off)))
        assert "memory" not in {name for name, _, _ in off._suggestion_entries()}
        await type_and_send(pilot, "/help")
        await until(pilot, lambda: any("/quit exit" in n for n in _notices(off)))
        assert not any("/memory saved memories" in n for n in _notices(off))


async def test_memory_delete_is_refused_during_a_session_switch(make_app: AppFactory, tmp_path: Path) -> None:
    memory = _memory(tmp_path)
    assert memory.store is not None
    memory.store.save("project", "use-uv", "Use uv", "Run tests with uv.")
    memory.reload()
    app = make_app(memory=memory)
    async with app.run_test() as pilot:
        await until(pilot, app.port.begin_switch)
        await type_and_send(pilot, "/memory delete use-uv")
        await until(pilot, lambda: any("busy — a session is loading" in n for n in _notices(app)))
        app.port.end_switch()
    assert len(memory.store.load().entries) == 1


async def test_the_removed_plugin_commands_are_unknown_and_help_has_no_plugin_block(make_app: AppFactory) -> None:
    # Bug caught: `/plugins` or `/workflow` still answering (or a `Plugin commands:` block in /help) after the plugin
    # system was removed.
    assert not {"plugins", "workflow"} & (set(BUILTINS) | set(RESERVED))
    app = make_app()
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/plugins")
        await until(pilot, lambda: any("Unknown command: /plugins" in n for n in _notices(app)))
        await type_and_send(pilot, "/workflow list")
        await until(pilot, lambda: any("Unknown command: /workflow" in n for n in _notices(app)))
        await type_and_send(pilot, "/help")
        await until(pilot, lambda: any("/quit exit" in n for n in _notices(app)))
        assert not any("Plugin commands" in n or "/plugins installed" in n for n in _notices(app))
