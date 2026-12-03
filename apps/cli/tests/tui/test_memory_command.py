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






async def test_memory_is_in_help_and_reserved(make_app: AppFactory, tmp_path: Path) -> None:
    from evals.tasks import RESERVED

    assert "memory" in RESERVED
    app = make_app(memory=_store(tmp_path))
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/help")
        await until(pilot, lambda: any("/memory" in n for n in _notices(app)))


