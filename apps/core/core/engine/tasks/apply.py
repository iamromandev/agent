"""Bring the changes of chosen `tasks` copies into the workspace.

Each chosen copy's changes are the files that differ between the workspace snapshot it was made from (`base`) and its
end snapshot. They are written by the checkpoint restore run the other way round (the base side is the state the
workspace must still hold, the end side is what gets written), so every path is checked against the base content right
before it is touched and goes through folder descriptors opened with `O_NOFOLLOW`, a temporary file and a rename:
a file the user (or an earlier call) changed since the copy was made is a conflict, never overwritten, and nothing is
written through a symlink. Skipped paths are named with the reason. The write is blocking and short: the caller
finishes it even when the turn is cancelled."""

from __future__ import annotations

import asyncio
import contextlib
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from core.engine.checkpoints.restore import LINK_MODE, current_matches, remove_empty_folders, restore_checkpoint
from core.engine.checkpoints.store import DiffEntry
from core.engine.tasks.worktree import Worktree, WorktreeError, WorktreeStore
from core.engine.text import escape
from core.engine.tools.base import FileJournal
from core.engine.undo import CHANGED

AGENT_CONFIG = "agent config: copy by hand"
GUARDED_FOLDER = "inside a .git or .venv folder: copy by hand"
PROTECTED = "protected path"
EDITED = "conflict: changed in the workspace since the copy was made"
STILL_IN_COPY = "still in the copy but left out of its snapshot (ignored or over 10 MB): copy by hand"
SYMLINK = "symlink: copy by hand"
MODE_CHANGE = "mode change: copy by hand"
CASE_RENAME = "case-only rename: copy by hand"
EXEC_BIT = 0o100


def also_changed_by(numbers: Sequence[int]) -> str:
    return "conflict: also changed by " + " and ".join(f"job {n}" for n in numbers)


@dataclass(frozen=True)
class ChosenJob:
    number: int
    wt: Worktree
    end: str  # the copy's end snapshot


@dataclass
class ApplyReport:
    applied: dict[int, list[str]] = field(default_factory=dict)  # job number -> paths written or deleted
    skipped: list[tuple[int, str, str]] = field(default_factory=list)  # (job number, path, reason)
    removed: list[int] = field(default_factory=list)  # jobs whose copy was removed


def _guard_reason(path: str, root: Path, is_protected: Callable[[Path], bool]) -> str | None:
    parts = [p.lower() for p in path.split("/")]
    if parts[0] == ".agent":
        return AGENT_CONFIG
    if any(p in (".git", ".venv") for p in parts):
        return GUARDED_FOLDER
    return PROTECTED if is_protected(root / path) else None


def _own_reason(job: ChosenJob, entry: DiffEntry) -> str | None:
    """What makes one entry of a copy unfit to write on its own, from the entry and the copy alone."""
    if entry.old_mode == LINK_MODE or entry.new_mode == LINK_MODE:
        return SYMLINK  # a link cannot be put back by the file-level undo
    if entry.new_sha is None:
        # deleted between the snapshots, but the end snapshot also leaves out ignored files and files over 10 MB
        return STILL_IN_COPY if os.path.lexists(job.wt.folder / entry.path) else None
    if entry.old_sha is not None and (entry.old_mode & EXEC_BIT) != (entry.new_mode & EXEC_BIT):
        return MODE_CHANGE  # the file-level undo knows contents only
    return None


def _related(a: str, b: str) -> bool:
    a, b = a.casefold(), b.casefold()
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


def _drop_dependents(entries: dict[int, list[DiffEntry]], dropped: dict[int, dict[str, str]]) -> None:
    """Skip every entry of a job that is the same name (any case), above or below a skipped entry of that job, to a
    fixed point: a delete whose paired add was skipped (a file made a folder, a folder made a file) would lose data."""
    changed = True
    while changed:
        changed = False
        for number, found in entries.items():
            gone = dropped.setdefault(number, {})
            for entry in found:
                if entry.path in gone:
                    continue
                for other in list(gone):
                    if _related(entry.path, other):
                        gone[entry.path] = f"depends on a skipped path: {other}"
                        changed = True
                        break


def _forward(entry: DiffEntry) -> DiffEntry:
    """The entry the restore takes: its `after` side is the base state, its `before` side what is written."""
    return DiffEntry(entry.path, entry.new_mode, entry.new_sha, entry.old_mode, entry.old_sha)


async def apply_jobs(
    store: WorktreeStore,
    jobs: Sequence[ChosenJob],
    workspace: Path,
    is_protected: Callable[[Path], bool],
    journal: FileJournal | None,
) -> ApplyReport:
    """Apply `jobs`. Raises WorktreeError when a copy's changes cannot be read (nothing is written then)."""
    report = ApplyReport()
    if not jobs:
        return report
    root = workspace.resolve()
    entries: dict[int, list[DiffEntry]] = {}
    blobs: dict[str, bytes] = {}
    try:
        for job in jobs:
            copy = store.store(job.wt)
            entries[job.number] = await copy.diff(job.wt.base, job.end)
            wanted = [e.new_sha for e in entries[job.number] if e.new_sha is not None]
            blobs.update(await copy.read_blobs(wanted))
    except WorktreeError:
        raise
    except Exception as exc:  # GitError, OSError: the copy cannot be read
        raise WorktreeError(f"cannot read the copy: {escape(str(exc))}") from exc

    owners: dict[str, set[int]] = {}  # the file system may be case-insensitive: one name per spelling
    for number, found in entries.items():
        for entry in found:
            owners.setdefault(entry.path.casefold(), set()).add(number)
    dropped: dict[int, dict[str, str]] = {number: {} for number in entries}  # job -> path -> why not written
    for job in jobs:
        found = entries[job.number]
        added = {e.path.casefold(): e.path for e in found if e.new_sha is not None and e.old_sha is None}
        deleted = {e.path.casefold(): e.path for e in found if e.new_sha is None}
        for entry in found:
            twin = (added if entry.new_sha is None else deleted).get(entry.path.casefold())
            reason = _guard_reason(entry.path, root, is_protected)
            if reason is None and twin is not None and twin != entry.path:
                reason = CASE_RENAME  # both spellings are one file on a case-insensitive file system
            if reason is None and len(owners[entry.path.casefold()]) > 1:
                reason = also_changed_by(sorted(owners[entry.path.casefold()] - {job.number}))
            if reason is None:
                reason = await asyncio.to_thread(_own_reason, job, entry)
            if reason is not None:
                dropped[job.number][entry.path] = reason
    candidates: list[DiffEntry] = []
    owner_of: dict[str, int] = {}
    for number, found in entries.items():
        for entry in found:
            if entry.path not in dropped[number]:
                owner_of[entry.path] = number
                candidates.append(_forward(entry))
    holding = await asyncio.to_thread(current_matches, root, candidates)
    for entry in candidates:
        if entry.path not in holding:
            dropped[owner_of[entry.path]][entry.path] = EDITED
    _drop_dependents(entries, dropped)
    writable = [e for e in candidates if dropped[owner_of[e.path]].get(e.path) is None]
    for number, found in entries.items():
        report.skipped.extend((number, e.path, dropped[number][e.path]) for e in found if e.path in dropped[number])

    def commit() -> None:
        for kind, path, reason in _write(root, writable, blobs, journal):
            number = owner_of[path]
            if kind == "skipped":
                report.skipped.append((number, path, EDITED if reason == CHANGED else reason or "skipped"))
            else:
                report.applied.setdefault(number, []).append(path)
        for job in jobs:  # a copy is removed only when all of its files went in and its snapshot left nothing out
            whole = not any(n == job.number for n, _, _ in report.skipped) and store.skipped_large(job.wt) == 0  # None: not recorded, so not known to be whole
            if report.applied.get(job.number) and whole:
                store.remove(job.wt)
                report.removed.append(job.number)

    await _uncancellable(commit)
    return report


def _write(
    root: Path, entries: list[DiffEntry], blobs: dict[str, bytes], journal: FileJournal | None
) -> list[tuple[str, str, str | None]]:
    """The restore, with the file log told about every path first (so the file-level `/undo` works with checkpoints
    off) and after."""
    paths = [root / e.path for e in entries]
    if journal is not None:
        for path in paths:
            journal.before(path)
    try:
        done = restore_checkpoint(entries, blobs, root, forward=True).entries
        remove_empty_folders(root, [path for kind, path, _ in done if kind == "deleted"])
    finally:
        if journal is not None:
            for path in paths:
                journal.after(path)
    return list(done)


async def _uncancellable(work: Callable[[], None]) -> None:
    """Run `work` in a thread and see it through: a cancel while it runs is held until it is done, then raised, so the
    workspace never holds half an apply."""
    task = asyncio.ensure_future(asyncio.to_thread(work))
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    with contextlib.suppress(asyncio.CancelledError):
        task.result()
    if cancelled:
        raise asyncio.CancelledError
