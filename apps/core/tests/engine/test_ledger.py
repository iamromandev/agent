"""TurnLedger: which other sessions' turns overlap one in time, and the paths those changed."""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path

import pytest
from core.engine.checkpoints.store import CheckpointStore
from core.engine.guardrails.setup import Guardrails
from core.engine.ledger import TurnLedger
from core.engine.undo import CHANGED_BY_OTHER, FileChange, UndoTurn

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        self.now += 1.0
        return self.now


def turn() -> UndoTurn:
    return UndoTurn(0, "p")


def digest(text: str) -> bytes:
    return hashlib.sha256(text.encode()).digest()


















def log_only(workspace: Path, *names: str, written: dict[str, str] | None = None) -> UndoTurn:
    t = turn()
    for name in names:
        path = workspace / name
        t.changes[path] = FileChange(path, None, False, (), after=digest(written[name]) if written and name in written else None)
    return t


def make_store(tmp_path: Path) -> tuple[CheckpointStore, Path]:
    workspace = (tmp_path / "ws").resolve()
    workspace.mkdir()
    return CheckpointStore(workspace, tmp_path / "data", Guardrails.off(workspace), dict(os.environ)), workspace


async def snap(store: CheckpointStore) -> str:
    snapshot = await store.snapshot()
    assert snapshot is not None, store.off_reason
    return snapshot.commit










@needs_git
async def test_a_path_the_undone_turn_wrote_is_exempt_only_while_the_other_turn_left_it_as_written(tmp_path: Path) -> None:
    # Bug caught: dropping from the other turn's diff every path the undone turn logged, so the other session's
    # own (bash) edit of a file the undone turn wrote was reverted.
    store, workspace = make_store(tmp_path)
    ledger = TurnLedger(clock=Clock())
    mine_turn = log_only(workspace, "same.py", "edited.py", written={"same.py": "T", "edited.py": "T"})
    mine = ledger.begin("T", mine_turn)
    other = turn()
    other.before = await snap(store)
    (workspace / "same.py").write_text("T")  # T's write, seen in U's diff as it was left
    (workspace / "edited.py").write_text("U")  # U's bash edit on top of T's write
    other.after = await snap(store)
    ledger.finish(ledger.begin("U", other))

    found = await ledger.foreign_paths(mine, store, workspace)

    assert found == {"edited.py": CHANGED_BY_OTHER}




