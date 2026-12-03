"""Restoring a turn: bytes, deletions, conflicts, confinement, and the notice text."""

from __future__ import annotations

from pathlib import Path

import pytest
from core.engine.undo import CHANGED, UndoLog, UndoTurn, restore_turn


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    return root.resolve()


def write(log: UndoLog, path: Path, data: bytes) -> None:
    log.before(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    log.after(path)


def finished(log: UndoLog) -> UndoTurn:
    log.finish()
    turn = log.pop()
    assert turn is not None
    return turn


def run(workspace: Path, *steps: tuple[str, bytes], seed: dict[str, bytes] | None = None) -> UndoTurn:
    for name, data in (seed or {}).items():
        (workspace / name).parent.mkdir(parents=True, exist_ok=True)
        (workspace / name).write_bytes(data)
    log = UndoLog(workspace)
    log.begin(0, "prompt")
    for name, data in steps:
        write(log, workspace / name, data)
    return finished(log)




def test_a_file_deleted_afterwards_is_skipped_when_the_turn_edited_it(workspace: Path) -> None:
    turn = run(workspace, ("a.py", b"new"), seed={"a.py": b"old"})
    (workspace / "a.py").unlink()

    result = restore_turn(turn, workspace)

    assert not (workspace / "a.py").exists()
    assert result.entries == [("skipped", "a.py", CHANGED)]








# --- notices -----------------------------------------------------------------------------------








