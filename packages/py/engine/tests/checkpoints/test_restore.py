"""restore_checkpoint: put back what a turn changed, using two real snapshots, never through a symlink."""

from __future__ import annotations

import os
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from sdk.guardrails.setup import Guardrails

from engine.checkpoints.restore import restore_checkpoint
from engine.checkpoints.store import CheckpointStore
from engine.undo import CHANGED, UndoResult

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


