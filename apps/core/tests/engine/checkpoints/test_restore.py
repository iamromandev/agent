"""restore_checkpoint: put back what a turn changed, using two real snapshots, never through a symlink."""

from __future__ import annotations

import os
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from core.engine.checkpoints import restore as restore_module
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


@pytest.fixture
def umask_077() -> object:
    old = os.umask(0o077)
    yield None
    os.umask(old)




# --- the folder is checked and used through one descriptor -------------------------------------------------


@pytest.fixture
def swap_parent(monkeypatch: pytest.MonkeyPatch, ws: Path, tmp_path: Path) -> Callable[[str, str], Path]:
    """Right after the restore has checked a file inside `sub` (`_state`), or just before it writes one (`_write`),
    replace `sub` by a link to an outside folder that holds the same file: what a path-based restore would touch."""
    outside = tmp_path / "outside"

    def arm(name: str, hook: str) -> Path:
        outside.mkdir()
        (outside / name).write_text("same")
        real = getattr(restore_module, hook)
        done: list[bool] = []

        def swap() -> None:
            if not done:
                done.append(True)
                os.rename(ws / "sub", ws / "sub-moved")
                os.symlink(outside, ws / "sub")

        def spying(*args: object, **kwargs: object) -> object:
            if hook == "_write":
                swap()
            result = real(*args, **kwargs)
            if hook == "_state":
                swap()
            return result

        monkeypatch.setattr(restore_module, hook, spying)
        return outside

    return arm


# --- folders and what the user made ------------------------------------------------------------------------


@pytest.fixture
def no_birth_times(monkeypatch: pytest.MonkeyPatch) -> None:
    """A file system without birth times (tmpfs on older kernels, NFS, FUSE): only `ctime` is left."""
    monkeypatch.setattr(restore_module, "birth_time", lambda *_: None)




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


def _entry(path: str, write: bytes | None, now: bytes | None) -> DiffEntry:
    """A forward entry: `write` is what goes in (None: delete), `now` what the workspace must hold (None: absent)."""
    return DiffEntry(
        path,
        FILE if write is not None else 0,
        None if write is None else git_blob_sha(write),
        FILE if now is not None else 0,
        None if now is None else git_blob_sha(now),
    )


def _forward(ws: Path, entries: list[DiffEntry], *contents: bytes) -> UndoResult:
    blobs = {git_blob_sha(c): c for c in contents}
    return restore_checkpoint(entries, blobs, ws, forward=True)










