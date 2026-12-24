"""Redo for `/undo`: what an undo captured so the step can be put back, and the safe write of it.

UI-free. An undo reads the bytes of the paths it is about to change (the state to redo to) and, once it is done, a
digest of what it left (to see later edits). Everything lives in memory for the current run only. Writes go through the
checkpoint restore's folder-descriptor helpers: nothing is written through a symlink or outside the workspace, and a
file is replaced atomically.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import stat
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from sdk.programs import read_nofollow
from sdk.provider import Message

from engine.checkpoints.restore import (
    DIR_FLAGS,
    EXEC_BIT,
    _Changed,
    _open_parent,
    _reason,
    _safe_name,
    _state,
    _write,
    remove_empty_folders,
)
from engine.checkpoints.store import DiffEntry
from engine.notes import Note
from engine.session import ToolMeta
from engine.undo import (
    CHANGED,
    SNAPSHOT_FILE_LIMIT,
    SNAPSHOT_TOTAL_LIMIT,
    UndoResult,
    UndoTurn,
    _hash_nofollow,
    _inside,
)

NOTHING_TO_REDO = "Nothing to redo"
UNREADABLE = "?"  # a digest no real one equals: the path could not be read
MAX_NAMES = 5


@dataclass
class RedoStep:
    turn: UndoTurn  # pushed back on the undo log by a redo
    messages: list[Message]  # history[turn.start:] as it was before the undo
    tool_meta: dict[str, ToolMeta]  # the entries the undo popped
    files: dict[str, bytes | None] = field(default_factory=dict)  # path -> bytes before the restore (None: absent then)
    left: dict[str, str | None] = field(default_factory=dict)  # path -> sha256 hex the restore left (None: absent)
    size: int = 0
    redoable: bool = True  # False: over the size cap; `/redo` says so and drops it
    notes: list[Note] = field(default_factory=list)  # the request notes the undo removed


class RedoStack:
    """The steps undone in this run, newest last, holding at most `max_bytes` of file bytes (the oldest go first)."""

    def __init__(self, max_bytes: int = SNAPSHOT_TOTAL_LIMIT) -> None:
        self._max = max_bytes
        self._stack: list[RedoStep] = []

    def push(self, step: RedoStep) -> None:
        self._stack.append(step)
        while len(self._stack) > 1 and sum(s.size for s in self._stack) > self._max:
            self._stack.pop(0)

    def pop(self) -> RedoStep | None:
        return self._stack.pop() if self._stack else None

    def restack(self, step: RedoStep) -> None:
        """Put back the step `pop` took, when it was not redone."""
        self._stack.append(step)

    def forget_notes(self) -> None:
        """A redo from here on brings back no request notes."""
        for step in self._stack:
            step.notes = []

    def clear(self) -> None:
        self._stack.clear()

    def __bool__(self) -> bool:
        return bool(self._stack)

    def __len__(self) -> int:
        return len(self._stack)


def capture_before(
    workspace: Path,
    paths: Iterable[str],
    file_limit: int = SNAPSHOT_FILE_LIMIT,
    total_limit: int = SNAPSHOT_TOTAL_LIMIT,
) -> tuple[dict[str, bytes | None], set[str]]:
    """`(files, too_big)`: the bytes now at each workspace-relative path (None: absent), and the paths left out because
    they are over the per-file limit, together over the total, or could not be read. Blocking; never raises."""
    root = workspace.resolve()
    files: dict[str, bytes | None] = {}
    left_out: set[str] = set()
    total = 0
    for rel in dict.fromkeys(paths):
        path = root / rel
        if not _safe_name(rel) or not _inside(path, root):
            left_out.add(rel)
            continue
        try:
            info = os.lstat(path)
        except FileNotFoundError:
            files[rel] = None
            continue
        except OSError:
            left_out.add(rel)
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_size > file_limit or total + info.st_size > total_limit:
            left_out.add(rel)
            continue
        try:
            data = read_nofollow(path)
        except OSError:
            left_out.add(rel)
            continue
        total += len(data)
        files[rel] = data
    return files, left_out


def _digest(root: Path, rel: str) -> str | None:
    path = root / rel
    if not _safe_name(rel) or not _inside(path, root):
        return UNREADABLE
    try:
        return _hash_nofollow(path).hex()
    except FileNotFoundError:
        return None
    except OSError:
        return UNREADABLE


def digests_after(workspace: Path, paths: Iterable[str]) -> dict[str, str | None]:
    """The sha256 hex of each path's file now (None: absent; `UNREADABLE`: not a plain readable file). Blocking."""
    root = workspace.resolve()
    return {rel: _digest(root, rel) for rel in dict.fromkeys(paths)}


def changed_since(workspace: Path, left: Mapping[str, str | None]) -> list[str]:
    """The paths of `left` whose file is no longer what the undo left there. Blocking; never raises."""
    root = workspace.resolve()
    return [rel for rel, digest in left.items() if digest == UNREADABLE or _digest(root, rel) != digest]


@dataclass(frozen=True)
class Captured:
    files: dict[str, bytes | None]
    left: dict[str, str | None]
    size: int
    redoable: bool


def capture_around(
    workspace: Path,
    names: Iterable[str],
    run: Callable[[], UndoResult],
    file_limit: int = SNAPSHOT_FILE_LIMIT,
    total_limit: int = SNAPSHOT_TOTAL_LIMIT,
) -> tuple[UndoResult, Captured]:
    """Run the restore `run` (blocking) around the capture: read what `names` hold, restore, then keep the bytes and the
    digests of the paths it restored or deleted. A step whose paths were left out (too big) is not redoable."""
    before, left_out = capture_before(workspace, names, file_limit, total_limit)
    result = run()
    touched = [name for kind, name, _ in result.entries if kind in ("restored", "deleted")]
    redoable = not any(name in left_out or name not in before for name in touched)
    files = {name: before[name] for name in touched if name in before} if redoable else {}
    size = sum(len(data) for data in files.values() if data is not None)
    left = digests_after(workspace, files) if redoable else {}
    return result, Captured(files, left, size, redoable)


def apply_redo(
    workspace: Path, files: Mapping[str, bytes | None], left: Mapping[str, str | None] | None = None
) -> UndoResult:
    """Put each path back as the undo found it: write the bytes (None: delete the file). Blocking; never raises. A file
    is replaced atomically and nothing goes through a symlink or outside the workspace; one failing path never stops the
    rest. With `left` (the digests the undo left), a path that no longer matches it, checked right before its write, is
    skipped as changed."""
    entries: list[tuple[Literal["restored", "deleted", "skipped"], str, str | None]] = []
    try:
        root_fd = os.open(workspace.resolve(), DIR_FLAGS)
    except OSError as exc:
        return UndoResult([("skipped", rel, _reason(exc)) for rel in files])
    deleted: list[str] = []
    try:
        for rel, data in files.items():
            try:
                outcome = _apply_one(root_fd, rel, data, left, rel in left if left is not None else False)
            except _Changed:
                entries.append(("skipped", rel, CHANGED))
                continue
            except Exception as exc:
                entries.append(("skipped", rel, _reason(exc)))
                continue
            if outcome == "restored" or outcome == "deleted":
                entries.append((outcome, rel, None))
                if outcome == "deleted":
                    deleted.append(rel)
            elif outcome is not None:
                entries.append(("skipped", rel, outcome))
    finally:
        os.close(root_fd)
    with contextlib.suppress(Exception):
        remove_empty_folders(workspace, deleted)
    return UndoResult(entries)


def _digest_at(parent: int, name: str, state: tuple[str, ...] | None) -> str | None:
    """The sha256 hex of the file `name` in the folder `parent` (None: absent; `UNREADABLE`: not a plain readable file)."""
    if state is None:
        return None
    if state[0] != "file":
        return UNREADABLE
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=parent)
    except FileNotFoundError:
        return None
    except OSError:
        return UNREADABLE
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return UNREADABLE
        digest = hashlib.sha256()
        while chunk := os.read(fd, 1 << 20):
            digest.update(chunk)
        return digest.hexdigest()
    finally:
        os.close(fd)


def _apply_one(
    root_fd: int, rel: str, data: bytes | None, left: Mapping[str, str | None] | None, check: bool
) -> Literal["restored", "deleted"] | str | None:
    if not _safe_name(rel):
        return CHANGED
    name = rel.rpartition("/")[2]
    parent = _open_parent(root_fd, rel, create=data is not None)
    try:
        if parent is None:  # a folder above is missing: a delete has nothing to do
            return None
        state = _state(parent, name)
        if check and left is not None and _digest_at(parent, name, state) != left[rel]:
            return CHANGED  # edited since the pre-check
        if data is None:
            if state is None:
                return None
            if state[0] != "file":
                return CHANGED
            os.unlink(name, dir_fd=parent)
            return "deleted"
        executable = False
        if state is not None:
            if state[0] != "file":
                return CHANGED
            executable = bool(int(state[1]) & EXEC_BIT)
        mode = 0o100755 if executable else 0o100644
        _write(parent, name, DiffEntry(rel, mode, None, mode, None), data)
        return "restored"
    finally:
        if parent is not None:
            os.close(parent)
