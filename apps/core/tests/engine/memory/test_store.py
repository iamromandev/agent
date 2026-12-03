"""The memory store: folders, entry files, loading, atomic writes, the prompt section (R1, R2, R6, NFR1-4)."""

from __future__ import annotations

from pathlib import Path

import pytest
from core.engine.memory.store import MemoryStore


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "work"
    root.mkdir()
    return root


def store_for(ws: Path, tmp_path: Path) -> MemoryStore:
    return MemoryStore(ws, {"XDG_DATA_HOME": str(tmp_path / "data")}, tmp_path / "home")














def test_a_store_inside_the_workspace_turns_memory_off(ws: Path, tmp_path: Path) -> None:
    store = MemoryStore(ws, {"XDG_DATA_HOME": str(ws / "data")}, tmp_path / "home")
    assert store.problem is not None and "workspace" in store.problem




















