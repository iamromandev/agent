"""Private copies of the workspace for `tasks` children.

A copy is a snapshot of the workspace (what a checkpoint holds: no ignored files, protected paths, `.agent` config or
files over 10 MB) written into its own folder. Nothing touches the user's repository: the snapshot and the export go
through the shadow git runner (own `GIT_DIR`, own index files, no user config or hooks), never `git worktree`."""

from __future__ import annotations

import builtins
import contextlib
import json
import math
import os
import re
import shutil
import stat
import subprocess
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from core.engine.checkpoints.git import GitError, git_env
from core.engine.checkpoints.setup import FOLDER_NAME
from core.engine.checkpoints.setup import _alive as _alive_pid
from core.engine.checkpoints.store import CheckpointStore, folder_name, make_private_dirs
from core.engine.guardrails.setup import Guardrails
from core.engine.text import escape
from core.engine.turn_diff import DiffItem, diff_items

GIT_TIMEOUT = 60.0  # a snapshot, an export or a diff of a big tree: longer than the checkpoints' 5 s
META = "meta.json"
KEEP_FOR = 7 * 24 * 3600  # a dead run's copies are kept this long after its newest copy was made, for review


class WorktreeError(Exception):
    """A copy could not be made; the message is safe to show."""


@dataclass(frozen=True)
class Worktree:
    id: str
    folder: Path  # the copy: <root>/<run>/<id>/tree
    base: str  # the snapshot of the workspace it was made from
    description: str
    created: float
    pid: int
    job: int | None = None  # its number in the `tasks` call that made it (absent in older copies)
    large: int | None = None  # files over the size cap its end snapshot left out; None: not recorded (older copies)


@dataclass(frozen=True)
class KeptCopy:
    """A copy on disk (any run of this workspace), as `/tasks` shows it."""

    wt: Worktree
    status: str  # done | failed | cancelled | running | interrupted (a run that ended without writing its status)
    end: str | None  # the copy's end snapshot, when it was taken
    problem: str | None  # why it cannot be applied (its repository or the workspace snapshot is gone), else None


@dataclass(frozen=True)
class Unreadable:
    """A copy folder whose `meta.json` exists but cannot be trusted; `folder` and `reason` come from disk (escape them)."""

    folder: str
    reason: str


def _alive(pid: int) -> bool:
    """Whether a process with this pid exists; an out-of-range number is no process."""
    if pid < 1:
        return False
    try:
        return _alive_pid(pid)
    except (OverflowError, ValueError):
        return False


MAX_PID = 2**22  # Linux's pid_max ceiling
SNAPSHOT_ID = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", re.ASCII)
COPY_ID = re.compile(r"[0-9a-f]{8}", re.ASCII)


def _inside(path: Path, other: Path) -> bool:
    return path == other or other in path.parents


def _check_meta(entry: Path) -> tuple[dict[str, object] | None, str | None]:
    """`(meta, None)` for a copy folder with a usable `meta.json`; `(None, None)` when there is none (not a copy);
    `(None, reason)` when it is there but cannot be trusted: every value that reaches git, `os.kill` or a clock is
    checked (a snapshot id is hex, so no revision can look like an option)."""
    try:
        data = json.loads((entry / META).read_text())
    except FileNotFoundError:
        return None, None
    except (OSError, ValueError) as exc:
        return None, f"meta.json cannot be read ({type(exc).__name__})"
    if not isinstance(data, dict):
        return None, "meta.json is not an object"
    ident = data.get("id")
    if not (isinstance(ident, str) and COPY_ID.fullmatch(ident) and ident == entry.name):
        return None, "id is not the folder's name"
    if not (isinstance(data.get("base"), str) and SNAPSHOT_ID.fullmatch(data["base"])):
        return None, "base is not a snapshot id"
    end = data.get("end")
    if end is not None and not (isinstance(end, str) and SNAPSHOT_ID.fullmatch(end)):
        return None, "end is not a snapshot id"
    if not isinstance(data.get("description"), str):
        return None, "description is not text"
    created = data.get("created")
    if isinstance(created, bool) or not isinstance(created, int | float) or not math.isfinite(created):
        return None, "created is not a finite time"
    pid = data.get("pid")
    if isinstance(pid, bool) or not isinstance(pid, int) or not 1 <= pid <= MAX_PID:
        return None, "pid is not a process id"
    job = data.get("job")
    if job is not None and (isinstance(job, bool) or not isinstance(job, int) or job < 1):
        return None, "job is not a positive number"
    return data, None


def _worktree(entry: Path, data: dict[str, object]) -> Worktree:
    """The copy a checked `meta.json` (see `_check_meta`) describes."""
    job, large = data.get("job"), data.get("large")
    return Worktree(
        str(data["id"]), entry / "tree", str(data["base"]), str(data["description"]), float(str(data["created"])),
        int(str(data["pid"])), job if isinstance(job, int) else None,
        large if isinstance(large, int) and not isinstance(large, bool) and large >= 0 else None,
    )  # fmt: skip


def _read_meta(entry: Path) -> dict[str, object] | None:
    return _check_meta(entry)[0]


def _problem(
    entry: Path, end: str | None, base: str | None = None, git: str | None = None, env: Mapping[str, str] | None = None
) -> str | None:
    """Why the copy at `entry` cannot be applied: no end snapshot, or the workspace snapshot its repository reads
    through `objects/info/alternates` is gone."""
    shadow = entry / "shadow"
    if end is None or not (shadow / "HEAD").is_file():
        return "it has no end snapshot"
    try:
        lines = (shadow / "objects" / "info" / "alternates").read_text().splitlines()
    except FileNotFoundError:
        return None
    except OSError as exc:
        return f"its repository cannot be read ({escape(exc.strerror or str(exc))})"
    if any(line.strip() and not Path(line.strip()).is_dir() for line in lines):
        return "the workspace snapshot it was made from is gone"
    if base is not None and git is not None:
        return _unreachable(shadow, base, end, git, env or {})
    return None


def _unreachable(shadow: Path, base: str, end: str, git: str, env: Mapping[str, str]) -> str | None:
    """Whether `base` and `end` are objects the copy's repository can read (also through its alternates): a folder is
    not proof, because a new process with a dead run's pid starts a fresh repository in the same place."""
    git_dir = shadow.resolve()
    try:
        done = subprocess.run(
            [git, "cat-file", "--batch-check"], input=f"{base}\n{end}\n".encode(), capture_output=True, timeout=10,
            env=git_env(env, git_dir, git_dir / "index", git_dir / "home"), cwd=git_dir, check=False,
        )  # fmt: skip
    except (OSError, subprocess.SubprocessError) as exc:
        return f"its repository cannot be read ({type(exc).__name__})"
    lines = done.stdout.decode("utf-8", "replace").splitlines()
    if done.returncode != 0 or len(lines) != 2:
        return "its repository cannot be read"
    if lines[0].endswith(" missing"):
        return "base snapshot is gone"
    if lines[1].endswith(" missing"):
        return "end snapshot is gone"
    return None


def prune_runs(root: Path, *, now: float | None = None, max_age: float = KEEP_FOR) -> None:
    """Delete `<root>/<16 hex>-<pid>` folders (real folders, never symlinks) of dead processes whose newest copy is
    over `max_age` old (a folder with no readable copy: its own age). Anything else is left alone. Never raises."""
    try:
        now = time.time() if now is None else now
        entries = list(root.iterdir())
    except (OSError, ValueError):
        return
    for entry in entries:
        try:
            if not FOLDER_NAME.fullmatch(entry.name):
                continue
            info = entry.lstat()
            if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():  # a real folder of ours
                continue
            if _alive(int(entry.name.rpartition("-")[2])):
                continue
            made = [float(str(m["created"])) for sub in entry.iterdir() if (m := _read_meta(sub)) is not None]
            if now - (max(made) if made else info.st_mtime) <= max_age:
                continue
        except (OSError, ValueError, OverflowError):
            continue
        shutil.rmtree(entry, ignore_errors=True)


class WorktreeStore:
    def __init__(self, workspace: Path, root: Path, guard: Guardrails, env: Mapping[str, str], git: str) -> None:
        self._workspace = workspace.resolve()
        self._root = root
        self._run = root / folder_name(self._workspace)  # private to this run
        self._guard = guard
        self._env = dict(env)
        self._git = git
        self._base = CheckpointStore(
            self._workspace, self._run / "shadow", guard, env, timeout=GIT_TIMEOUT, git=git
        )
        self._stores: dict[str, CheckpointStore] = {}  # id -> the copy's own store, made by its first `end`
        self._large: dict[str, int] = {}  # id -> files over the size cap the end snapshot left out
        self._calls = 0  # `tasks` calls of this process that are running

    @property
    def root(self) -> Path:
        """The folder that holds every run's copies (`<data>/agent/tasks`)."""
        return self._root

    def _check_location(self) -> None:
        root = self._root.resolve()
        if _inside(self._workspace, root) or _inside(root, self._workspace):
            raise WorktreeError("the workspace holds or lies inside the agent's data folder")

    async def base(self) -> str:
        """One snapshot of the workspace, for every copy of one `tasks` call."""
        self._check_location()
        try:
            snap = await self._base.snapshot()
        except OSError as exc:
            raise WorktreeError(f"cannot snapshot the workspace: {escape(exc.strerror or str(exc))}") from exc
        if snap is None:
            raise WorktreeError(f"cannot snapshot the workspace: {escape(self._base.off_reason or 'git failed')}")
        return snap.commit

    async def create(self, base: str, description: str, job: int | None = None) -> Worktree:
        self._check_location()
        ident = uuid.uuid4().hex[:8]
        top = self._run / ident
        folder = top / "tree"
        try:
            make_private_dirs(folder)
            await self._base.export(base, folder, top / "index", timeout=GIT_TIMEOUT)
        except (GitError, OSError) as exc:
            shutil.rmtree(top, ignore_errors=True)
            reason = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
            raise WorktreeError(f"cannot copy the workspace: {escape(reason)}") from exc
        except BaseException:  # a cancel mid-export: no half copy without a meta.json that nothing could list or remove
            shutil.rmtree(top, ignore_errors=True)
            raise
        wt = Worktree(ident, folder, base, description, time.time(), os.getpid(), job)
        self.write_meta(wt, "running")
        return wt

    def write_meta(self, wt: Worktree, status: str, end: str | None = None) -> None:
        """`meta.json` beside the copy, atomically. Never raises: the copy is usable without it."""
        data = {
            "v": 1, "id": wt.id, "base": wt.base, "description": wt.description,
            "created": wt.created, "pid": wt.pid, "status": status,
        }  # fmt: skip
        if end is not None:
            data["end"] = end
        if wt.job is not None:
            data["job"] = wt.job
        large = self._large.get(wt.id, wt.large)
        if end is not None and large is not None:
            data["large"] = large  # a later process cannot know it: it must not remove a copy that left files out
        target = wt.folder.parent / META
        tmp = wt.folder.parent / f"{META}.tmp"
        with contextlib.suppress(OSError):
            tmp.write_text(json.dumps(data))
            tmp.chmod(0o600)
            os.replace(tmp, target)

    async def end(self, wt: Worktree) -> str:
        """A snapshot of the copy as it is now (the first one makes the copy's own shadow repository, which reads the
        workspace snapshot's objects through `objects/info/alternates`, written before that snapshot so the objects
        the copy shares with the workspace are not stored twice)."""
        store = self._stores.get(wt.id)
        if store is None:
            store = self._open(wt, reuse=False)
        snap = await store.snapshot()
        if snap is None:
            raise WorktreeError(f"cannot snapshot the copy: {escape(store.off_reason or 'git failed')}")
        self._large[wt.id] = len(snap.skipped_large)
        return snap.commit

    def skipped_large(self, wt: Worktree) -> int | None:
        """How many files over the size cap the copy's end snapshot left out; None when not recorded (a copy whose
        `meta.json` has no count): such a copy is never removed by an apply."""
        return self._large.get(wt.id, wt.large)

    def _open(self, wt: Worktree, *, reuse: bool) -> CheckpointStore:
        """The copy's own shadow repository, in `<id>/shadow` (a fixed folder, so a later run finds it)."""
        shadow = wt.folder.parent / "shadow"
        store = CheckpointStore(
            wt.folder, wt.folder.parent, self._guard, self._env, timeout=GIT_TIMEOUT, git=self._git,
            folder=shadow, reuse=reuse, alternates=None if reuse else self._base.folder / "objects",
        )  # fmt: skip
        self._stores[wt.id] = store
        return store

    def store(self, wt: Worktree) -> CheckpointStore:
        """The copy's repository, which holds its end snapshot (kept until the copy is removed, also across a
        restart). Raises WorktreeError when the copy never had one."""
        store = self._stores.get(wt.id)
        if store is None:
            if not (wt.folder.parent / "shadow" / "HEAD").is_file():
                raise WorktreeError(f"copy {escape(wt.id)} has no end snapshot")
            store = self._open(wt, reuse=True)
        if store.attach() is None:
            raise WorktreeError(f"copy {escape(wt.id)} has no end snapshot")
        return store

    async def diff(self, wt: Worktree, end: str) -> builtins.list[DiffItem]:
        """What the child changed: the files that differ between the workspace snapshot and `end`."""
        store = self.store(wt)
        try:
            return await diff_items(store, wt.base, end)
        except (GitError, OSError) as exc:
            raise WorktreeError(f"cannot diff the copy: {escape(str(exc))}") from exc

    def list(self) -> builtins.list[Worktree]:
        """The copies of this run that are on disk, oldest first."""
        found: builtins.list[Worktree] = []
        try:
            entries = list(self._run.iterdir())
        except OSError:
            return found
        for entry in entries:
            data = _read_meta(entry)
            if data is not None:
                found.append(_worktree(entry, data))
        return sorted(found, key=lambda w: (w.created, w.id))

    def begin_call(self) -> None:
        """A `tasks` call starts: no copy is discarded until `end_call`."""
        self._calls += 1

    def end_call(self) -> None:
        self._calls = max(0, self._calls - 1)

    def in_use(self, wt: Worktree) -> str | None:
        """Why the copy must not be touched now: a `tasks` call of this process runs, or another live process made it."""
        if self._calls:
            return "a tasks call is running"
        if wt.pid != os.getpid() and _alive(wt.pid):
            return f"in use by another agent process (pid {wt.pid})"
        return None

    def kept(self) -> builtins.list[KeptCopy]:
        """The readable copies of every run of this workspace (`<hash>-<pid>` folders, also of ended processes),
        newest first."""
        return self.scan()[0]

    def scan(self) -> tuple[builtins.list[KeptCopy], builtins.list[Unreadable]]:
        """`kept()` plus the copy folders whose `meta.json` cannot be trusted (see `_check_meta`). Never raises on a
        bad entry."""
        prefix = self._run.name.rpartition("-")[0] + "-"
        found: builtins.list[KeptCopy] = []
        bad: builtins.list[Unreadable] = []
        try:
            runs = [r for r in self._root.iterdir() if r.name.startswith(prefix) and FOLDER_NAME.fullmatch(r.name)]
            runs = [r for r in runs if stat.S_ISDIR(r.lstat().st_mode)]
        except OSError:
            return found, bad
        for run in runs:
            try:
                subs = list(run.iterdir())
            except OSError:
                continue
            for entry in subs:
                try:
                    data, why = _check_meta(entry)
                    if data is None:
                        if why is not None:
                            bad.append(Unreadable(entry.name, why))
                        continue
                    wt = _worktree(entry, data)
                    status = str(data.get("status", "failed"))
                    if status == "running" and not _alive(wt.pid):
                        status = "interrupted"
                    end = data.get("end")
                    end = end if isinstance(end, str) else None
                    found.append(KeptCopy(wt, status, end, _problem(entry, end, wt.base, self._git, self._env)))
                except Exception as exc:  # one odd entry must not hide the others
                    bad.append(Unreadable(entry.name, type(exc).__name__))
        return sorted(found, key=lambda k: (k.wt.created, k.wt.id), reverse=True), bad

    def discard(self, wt: Worktree) -> None:
        """Delete a kept copy and its repository. A dead run's folder goes with its last copy (the workspace snapshot
        too); this run's folder stays, because its snapshot serves the next call (it goes when the app quits).
        Raises WorktreeError for a copy of another live process and while a `tasks` call of this process runs."""
        if (reason := self.in_use(wt)) is not None:
            raise WorktreeError(reason)
        self.remove(wt)

    def remove(self, wt: Worktree) -> None:
        self._stores.pop(wt.id, None)
        self._large.pop(wt.id, None)
        shutil.rmtree(wt.folder.parent, ignore_errors=True)
        run = wt.folder.parent.parent
        if run == self._run:
            return  # its base snapshot serves the next call; `close` deletes the folder when no copy is left
        try:
            left = any(_read_meta(sub) is not None for sub in run.iterdir())
        except OSError:
            return
        if not left:
            shutil.rmtree(run, ignore_errors=True)

    def close(self) -> None:
        """Synchronous: kill any git still running. The copies stay on disk, and so do the repositories that hold what
        they changed (their end snapshots, and the workspace snapshot those read through `alternates`), so a later
        apply can read them; with no copy left the workspace snapshot goes too."""
        keep = bool(self.list())
        self._base.close(keep=keep)
        for store in self._stores.values():
            store.close(keep=True)  # inside the copy's folder: `remove` takes it with the copy
        if not keep:
            shutil.rmtree(self._run, ignore_errors=True)

