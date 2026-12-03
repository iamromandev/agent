"""restore_checkpoint: put back what a turn changed, using two real snapshots, never through a symlink."""

from __future__ import annotations

import os
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from core.engine.checkpoints.restore import git_blob_sha, restore_checkpoint, restore_unsnapshotted
from core.engine.checkpoints.store import CheckpointStore, DiffEntry
from core.engine.guardrails.setup import Guardrails
from core.engine.undo import CHANGED, UndoLog, UndoResult, UndoTurn

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    return root.resolve()


@pytest.fixture
def store(ws: Path, tmp_path: Path) -> CheckpointStore:
    return CheckpointStore(ws, tmp_path / "data", Guardrails.off(ws), dict(os.environ))


async def undo_turn(
    store: CheckpointStore,
    ws: Path,
    turn: Callable[[], object],
    user: Callable[[], object] | None = None,
    **options: Any,
) -> UndoResult:
    """Snapshot, run `turn`, snapshot, run `user` (an edit after the turn), then restore. `options` override what the
    agent would pass (`before_time`, `large_before`, `exclude_changed`)."""
    before = await store.snapshot()
    before_time = time.time()
    time.sleep(0.02)  # a real turn starts after a model call: what it creates is born after the snapshot
    turn()
    after = await store.snapshot()
    assert before is not None and after is not None
    if user is not None:
        user()
    entries = await store.diff(before.commit, after.commit)
    blobs = await store.read_blobs([e.old_sha for e in entries if e.old_sha])
    arguments: dict[str, Any] = {
        "before_time": before_time,
        "large_before": frozenset(before.skipped_large),
        **options,
    }
    return restore_checkpoint(entries, blobs, ws, **arguments)


def kinds(result: UndoResult) -> dict[str, tuple[str, str | None]]:
    return {name: (kind, reason) for kind, name, reason in result.entries}


async def test_an_added_file_the_user_changed_is_kept(store: CheckpointStore, ws: Path) -> None:
    result = await undo_turn(store, ws, lambda: (ws / "n.py").write_text("n"), lambda: (ws / "n.py").write_text("mine"))

    assert (ws / "n.py").read_text() == "mine"
    assert kinds(result) == {"n.py": ("skipped", CHANGED)}


# --- an added file is not always one the turn created ------------------------------------------------------


# --- hard links, permissions -------------------------------------------------------------------------------


# --- the folder is checked and used through one descriptor -------------------------------------------------


# --- folders and what the user made ------------------------------------------------------------------------


# --- files the checkpoints leave out, changed through write/edit ------------------------------------------


def write_turn(ws: Path, *changes: tuple[str, bytes]) -> UndoTurn:
    """An undo record of write/edit calls: what the tools do (before, change, after)."""
    log = UndoLog(ws)
    log.begin(0, "go")
    for name, data in changes:
        path = ws / name
        log.before(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        log.after(path)
    log.finish()
    turn = log.pop()
    assert turn is not None
    return turn


def test_a_file_the_checkpoint_diff_already_covers_is_left_to_it(ws: Path) -> None:
    (ws / "a.py").write_text("old")
    turn = write_turn(ws, ("a.py", b"new"))
    entry = DiffEntry("a.py", 0o100644, git_blob_sha(b"old"), 0o100644, git_blob_sha(b"new"))

    result = restore_unsnapshotted(turn, [entry], ws, lambda path: False)

    assert result.entries == []
    assert (ws / "a.py").read_text() == "new"


FILE = 0o100644
