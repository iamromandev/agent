"""/memory: the list, the folders, delete without a dialog, and its place among the built-ins (R8)."""

from __future__ import annotations

from pathlib import Path

from core.engine.memory.store import MemoryStore
from src.tui.widgets.transcript import NoticeEntry

from tests.tui.conftest import AppFactory, type_and_send, until


def _notices(app) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


def _store(tmp_path: Path) -> MemoryStore:
    workspace = tmp_path.resolve()
    return MemoryStore(workspace, {"XDG_DATA_HOME": str(tmp_path.parent / f"{tmp_path.name}-memdata")}, tmp_path.parent / "home")


async def test_memory_lists_entries_and_folders_and_says_none_when_empty(make_app: AppFactory, tmp_path: Path) -> None:
    store = _store(tmp_path)
    app = make_app(memory=store)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/memory")
        await until(pilot, lambda: any("No memories." in n for n in _notices(app)))
        store.save("project", "use-uv", "Use uv", "b")
        store.save("global", "tone", "Be brief", "b")
        app.agent.refresh_memory()
        await type_and_send(pilot, "/memory")
        await until(pilot, lambda: any("project use-uv: Use uv" in n and "global tone: Be brief" in n and str(store.project_dir) in n for n in _notices(app)))


async def test_memory_delete_removes_without_a_dialog_and_unknown_is_an_error(make_app: AppFactory, tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.save("project", "a", "d", "b")
    store.save("global", "b", "d", "b")
    app = make_app(memory=store)
    async with app.run_test() as pilot:
        app.agent.refresh_memory()
        await type_and_send(pilot, "/memory delete a")
        await until(pilot, lambda: any("deleted project a" in n for n in _notices(app)))
        await type_and_send(pilot, "/memory delete global:b")
        await until(pilot, lambda: any("deleted global b" in n for n in _notices(app)))
        await type_and_send(pilot, "/memory delete nope")
        await until(pilot, lambda: any("unknown memory project nope" in n for n in _notices(app)))
    assert store.load().entries == ()


async def test_memory_is_in_help_and_reserved(make_app: AppFactory, tmp_path: Path) -> None:
    from evals.tasks import RESERVED

    assert "memory" in RESERVED
    app = make_app(memory=_store(tmp_path))
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/help")
        await until(pilot, lambda: any("/memory" in n for n in _notices(app)))


async def test_memory_delete_with_an_invalid_name_is_a_usage_notice_and_builds_no_path(make_app: AppFactory, tmp_path: Path) -> None:
    # Bug caught: a name like ../x reached own_write (and a path) before the store refused it.
    store = _store(tmp_path)
    app = make_app(memory=store)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/memory delete ../x")
        await until(pilot, lambda: any("usage: /memory" in n for n in _notices(app)))
