"""The change set of a turn: from two real checkpoint snapshots, or from the undo log; and one file's diff."""

from __future__ import annotations

import os
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import pytest
from sdk.guardrails.setup import Guardrails

from engine.checkpoints.store import CheckpointStore, DiffEntry
from engine.turn_diff import (
    DiffItem,
    FileDiff,
    TurnDiff,
    build_diff,
    load_file,
    numbered_lines,
)
from engine.undo import UndoLog, UndoTurn

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    return root.resolve()


@pytest.fixture
def store(workspace: Path, tmp_path: Path) -> CheckpointStore:
    return CheckpointStore(workspace, tmp_path / "data", Guardrails.off(workspace), dict(os.environ))


def item(diff: TurnDiff, path: str) -> DiffItem:
    return next(i for i in diff.items if i.path == path)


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
    assert [line.text for line in numbered_lines(await load_file(diff, diff.items[0]))] == ["too large: no diff"]


HEADER = ("--- a/f", "+++ b/f")
NO_NL = "\\ No newline at end of file"


@pytest.mark.parametrize(
    ("lines", "cut", "expected"),
    [
        pytest.param(
            ("@@ -119,3 +119,5 @@", " a", " b", "+c\td", "+d", " e", "@@ -200 +202 @@", "-x", "+y"),
            0,
            [("a", "ctx", 119, 119), ("b", "ctx", 120, 120), ("c\td", "add", None, 121), ("d", "add", None, 122),
             ("e", "ctx", 121, 123), ("@@ -200 +202 @@", "hunk", None, None), ("x", "del", 200, None),
             ("y", "add", None, 202)],
            id="two hunks",
        ),
        pytest.param(
            ("@@ -1,2 +1,2 @@", "---- a", "+++++ b", " c\x1b"),
            0,
            [("--- a", "del", 1, None), ("++++ b", "add", None, 1), ("c\\x1b", "ctx", 2, 2)],
            id="content like a header",
        ),
        pytest.param(
            ("@@ -1 +1 @@", "-a", NO_NL, "+b", NO_NL),
            0,
            [("a", "del", 1, None), (NO_NL, "meta", None, None), ("b", "add", None, 1), (NO_NL, "meta", None, None)],
            id="no newline at the end",
        ),
        pytest.param(
            ("@@ -0,0 +1,9 @@", "+a"),
            8,
            [("a", "add", None, 1), ("[8 more lines not shown]", "meta", None, None)],
            id="a cut diff",
        ),
    ],
)
def test_each_line_of_a_diff_has_its_numbers_in_both_files(lines: tuple, cut: int, expected: list) -> None:
    # Bug caught: numbers that drift after a change or a second hunk, or a content line taken for the file header.
    file_diff = FileDiff(DiffItem("f", "M", 1, 1), ("mode 100644 → 100755",), (*HEADER, *lines), cut)

    found = [(line.text, line.kind, line.old, line.new) for line in numbered_lines(file_diff)]

    assert found[:3] == [("mode 100644 → 100755", "meta", None, None), ("--- a/f", "meta", None, None),
                         ("+++ b/f", "meta", None, None)]  # fmt: skip
    assert found[3] == (lines[0], "hunk", None, None) and found[4:] == expected


def padded(first: bytes, count: int, last: bytes) -> bytes:
    """`count` blank lines between two different lines: nothing for the prefix/suffix trim to take off."""
    return first + b"\n" * count + last
