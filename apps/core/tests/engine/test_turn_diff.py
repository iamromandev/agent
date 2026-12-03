"""The change set of a turn: from two real checkpoint snapshots, or from the undo log; and one file's diff."""

from __future__ import annotations

import os
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import pytest
from core.engine.checkpoints.store import CheckpointStore, DiffEntry
from core.engine.guardrails.setup import Guardrails
from core.engine.turn_diff import (
    DiffItem,
    TurnDiff,
    build_diff,
    load_file,
    render_lines,
)
from core.engine.undo import UndoLog, UndoTurn

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    return root.resolve()


@pytest.fixture
def store(workspace: Path, tmp_path: Path) -> CheckpointStore:
    return CheckpointStore(workspace, tmp_path / "data", Guardrails.off(workspace), dict(os.environ))


async def turn_around(store: CheckpointStore, change, *, large: bool = False) -> UndoTurn:
    """An UndoTurn whose snapshots surround `change()`."""
    first = await store.snapshot()
    change()
    second = await store.snapshot()
    assert first is not None and second is not None
    return UndoTurn(0, "p", before=first.commit, after=second.commit, skipped_large=second.skipped_large)


async def diff_of(store: CheckpointStore, workspace: Path, turn: UndoTurn) -> TurnDiff:
    return await build_diff(turn, store, workspace)


def item(diff: TurnDiff, path: str) -> DiffItem:
    return next(i for i in diff.items if i.path == path)


async def text_of(diff: TurnDiff, path: str) -> list[str]:
    return [line.text for line in render_lines(await load_file(diff, item(diff, path)))]












class FakeStore:
    """diff/numstat of synthetic entries."""

    def __init__(self, count: int) -> None:
        self.entries = [DiffEntry(f"f{n:05}.txt", 0, None, 0o100644, "a" * 40) for n in range(count)]

    async def diff(self, before: str, after: str) -> list[DiffEntry]:
        return self.entries

    async def numstat(
        self, before: str, after: str, skip: Sequence[str] = ()
    ) -> dict[str, tuple[int, int] | None]:
        return {e.path: (1, 0) for e in self.entries}

    async def blob_sizes(self, shas: Sequence[str]) -> dict[str, int]:
        return {sha: 10 for sha in shas}

    async def binary_blobs(self, shas: Sequence[str]) -> set[str]:
        return set()


# --- the file-log fallback ---------------------------------------------------------------------------------------


def logged_write(log: UndoLog, path: Path, data: bytes) -> None:
    log.before(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    log.after(path)


def finished(log: UndoLog) -> UndoTurn:
    log.finish()
    turn = log.peek()
    assert turn is not None
    return turn












# --- bounded work, list-time facts, the other details ------------------------------------------------------------








@needs_git
async def test_a_file_that_was_over_the_snapshot_cap_before_the_turn_is_modified_and_too_large(
    workspace: Path,
) -> None:
    turn = UndoTurn(0, "p", before="a" * 40, after="b" * 40, skipped_large=("huge.bin",), large_before=("huge.bin",))

    diff = await build_diff(turn, cast(CheckpointStore, FakeStore(0)), workspace)

    assert [(i.status, i.path, i.note) for i in diff.items] == [("M", "huge.bin", "too large")]
    assert [line.text for line in render_lines(await load_file(diff, diff.items[0]))] == ["too large: no diff"]


def blank_lines(count: int) -> bytes:
    return b"\n" * count


def padded(first: bytes, count: int, last: bytes) -> bytes:
    """`count` blank lines between two different lines: nothing for the prefix/suffix trim to take off."""
    return first + b"\n" * count + last














