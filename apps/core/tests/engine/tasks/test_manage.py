"""Managing kept `tasks` copies: listing across runs, discard, the 7-day prune and applying a dead run's copy."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from core.engine.checkpoints.git import GitError, find_git
from core.engine.checkpoints.store import folder_name
from core.engine.guardrails.setup import Guardrails
from core.engine.tasks.apply import ChosenJob, apply_jobs
from core.engine.tasks.manage import age_text, match_copies
from core.engine.tasks.worktree import (
    KEEP_FOR,
    KeptCopy,
    Worktree,
    WorktreeError,
    WorktreeStore,
    _alive,
    prune_runs,
)

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True, env={"PATH": os.environ["PATH"]})


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    root = root.resolve()
    _git(root, "init", "-q")
    (root / "a.txt").write_text("a\n")
    return root


def _store(repo: Path, tmp_path: Path) -> WorktreeStore:
    env = dict(os.environ)
    git = find_git(env, repo)
    assert git is not None
    return WorktreeStore(repo, tmp_path / "data" / "agent" / "tasks", Guardrails.off(repo), env, git)


def _dead_pid() -> int:
    pid = 4_000_000
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return pid
        except PermissionError:
            pass
        pid += 1


@pytest.fixture
def as_pid(monkeypatch: pytest.MonkeyPatch):
    """A store and its copies made while `os.getpid` answers another pid: a run folder of another process."""

    def make(pid: int, repo: Path, tmp_path: Path) -> WorktreeStore:
        with monkeypatch.context() as patch:
            patch.setattr(os, "getpid", lambda: pid)
            return _store(repo, tmp_path)

    return make


async def _copy(store: WorktreeStore, pid: int, monkeypatch: pytest.MonkeyPatch, text: str, name: str) -> Worktree:
    with monkeypatch.context() as patch:
        patch.setattr(os, "getpid", lambda: pid)
        wt = await store.create(await store.base(), name)
        (wt.folder / "a.txt").write_text(text)
        end = await store.end(wt)
        store.write_meta(wt, "done", end)
    return wt


async def test_kept_lists_the_copies_of_every_run_of_this_workspace_newest_first(
    repo: Path, tmp_path: Path, as_pid, monkeypatch: pytest.MonkeyPatch
) -> None:
    dead = _dead_pid()
    old_run = as_pid(dead, repo, tmp_path)
    old = await _copy(old_run, dead, monkeypatch, "old\n", "earlier run")
    mine = _store(repo, tmp_path)
    new = await _copy(mine, os.getpid(), monkeypatch, "new\n", "this run")
    other = tmp_path / "data" / "agent" / "tasks" / f"ffffffffffffffff-{dead}" / "abcd1234"  # another workspace
    other.mkdir(parents=True)
    (other / "meta.json").write_text(json.dumps({"v": 1, "id": "abcd1234", "base": "0" * 40, "description": "x", "created": 1.0, "pid": dead, "status": "done"}))

    found = mine.kept()

    assert [k.wt.id for k in found] == [new.id, old.id]
    assert [k.wt.pid for k in found] == [os.getpid(), dead]
    assert [k.status for k in found] == ["done", "done"]
    assert all(k.end and k.problem is None for k in found)
    assert [w.id for w in mine.list()] == [new.id]  # list() stays this run's, which close() relies on


async def test_a_copy_whose_workspace_snapshot_is_gone_is_listed_with_the_reason_it_cannot_be_applied(
    repo: Path, tmp_path: Path, as_pid, monkeypatch: pytest.MonkeyPatch
) -> None:
    dead = _dead_pid()
    old_run = as_pid(dead, repo, tmp_path)
    await _copy(old_run, dead, monkeypatch, "old\n", "earlier run")
    shutil.rmtree(tmp_path / "data" / "agent" / "tasks" / folder_name_for(repo, dead) / "shadow")

    (kept,) = _store(repo, tmp_path).kept()

    assert kept.problem is not None and "snapshot" in kept.problem


def folder_name_for(repo: Path, pid: int) -> str:
    return f"{folder_name(repo).rpartition('-')[0]}-{pid}"


async def test_a_dead_runs_copy_can_be_applied_to_the_workspace(
    repo: Path, tmp_path: Path, as_pid, monkeypatch: pytest.MonkeyPatch
) -> None:
    dead = _dead_pid()
    old_run = as_pid(dead, repo, tmp_path)
    await _copy(old_run, dead, monkeypatch, "from the old run\n", "earlier run")
    store = _store(repo, tmp_path)
    (kept,) = store.kept()
    assert kept.end is not None

    report = await apply_jobs(store, [ChosenJob(1, kept.wt, kept.end)], repo, lambda p: False, None)

    assert (repo / "a.txt").read_text() == "from the old run\n"
    assert report.applied == {1: ["a.txt"]} and report.removed == [1]
    assert store.kept() == [] and not (tmp_path / "data" / "agent" / "tasks" / folder_name_for(repo, dead)).exists()


async def test_discard_removes_the_copy_and_its_shadow_and_a_dead_runs_folder_with_its_last_copy(
    repo: Path, tmp_path: Path, as_pid, monkeypatch: pytest.MonkeyPatch
) -> None:
    dead = _dead_pid()
    old_run = as_pid(dead, repo, tmp_path)
    first = await _copy(old_run, dead, monkeypatch, "1\n", "one")
    # a second copy of the same run (same base shadow)
    with monkeypatch.context() as patch:
        patch.setattr(os, "getpid", lambda: dead)
        second = await old_run.create(await old_run.base(), "two")
        old_run.write_meta(second, "done", await old_run.end(second))
    run = tmp_path / "data" / "agent" / "tasks" / folder_name_for(repo, dead)
    store = _store(repo, tmp_path)

    store.discard(first)

    assert not (run / first.id).exists() and (run / second.id / "shadow").is_dir() and (run / "shadow").is_dir()
    store.discard(second)
    assert not run.exists()


async def test_discarding_a_copy_of_this_run_keeps_the_runs_base_snapshot_for_the_next_call(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store(repo, tmp_path)
    wt = await _copy(store, os.getpid(), monkeypatch, "x\n", "mine")

    store.discard(wt)

    assert store.kept() == []
    again = await store.create(await store.base(), "next")  # the base repository still works
    assert (again.folder / "a.txt").read_text() == "a\n"


async def test_a_copy_of_another_live_process_is_not_discarded_and_nothing_is_discarded_while_a_tasks_call_runs(
    repo: Path, tmp_path: Path, as_pid, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = os.getppid()  # alive, and not this process
    theirs = as_pid(other, repo, tmp_path)
    wt = await _copy(theirs, other, monkeypatch, "x\n", "theirs")
    store = _store(repo, tmp_path)

    with pytest.raises(WorktreeError, match=rf"in use by another agent process \(pid {other}\)"):
        store.discard(wt)
    assert wt.folder.exists()

    mine = await _copy(store, os.getpid(), monkeypatch, "y\n", "mine")
    store.begin_call()
    with pytest.raises(WorktreeError, match="tasks call is running"):
        store.discard(mine)
    store.end_call()
    store.discard(mine)
    assert not mine.folder.exists()


@pytest.fixture
def runs(tmp_path: Path) -> Iterator[tuple[Path, int, float]]:
    root = tmp_path / "tasks"
    root.mkdir()
    yield root, _dead_pid(), time.time()


def _run(root: Path, name: str, age_days: float, now: float) -> Path:
    folder = root / name
    (folder / "abcd1234" / "tree").mkdir(parents=True)
    created = now - age_days * 86400
    (folder / "abcd1234" / "meta.json").write_text(json.dumps({"v": 1, "id": "abcd1234", "base": "0" * 40, "description": "d", "created": created, "pid": 1, "status": "done"}))
    return folder


def test_the_launch_prune_keeps_copies_for_seven_days(runs: tuple[Path, int, float], tmp_path: Path) -> None:
    root, pid, now = runs
    six = _run(root, f"0123456789abcdef-{pid}", 6, now)
    eight = _run(root, f"1123456789abcdef-{pid}", 8, now)
    live = _run(root, f"2123456789abcdef-{os.getpid()}", 30, now)
    mixed = _run(root, f"3123456789abcdef-{pid}", 30, now)  # an old copy beside a newer one: the newest counts
    newer = mixed / "ffff0000"
    newer.mkdir()
    (newer / "meta.json").write_text(json.dumps({"v": 1, "id": "ffff0000", "base": "0" * 40, "description": "d", "created": now - 86400, "pid": 1, "status": "done"}))
    link = root / f"4123456789abcdef-{pid}"
    link.symlink_to(tmp_path)
    stray = root / "notes"
    stray.mkdir()

    prune_runs(root, now=now)

    assert KEEP_FOR == 7 * 86400
    assert six.exists() and mixed.exists() and live.exists() and stray.exists()
    assert not eight.exists()
    assert link.is_symlink() and tmp_path.exists()


async def test_applying_no_jobs_writes_nothing_and_reports_nothing(repo: Path, tmp_path: Path) -> None:
    before = (repo / "a.txt").read_text()

    report = await apply_jobs(_store(repo, tmp_path), [], repo, lambda p: False, None)

    assert (report.applied, report.skipped, report.removed) == ({}, [], [])
    assert (repo / "a.txt").read_text() == before


def _meta(wt: Worktree) -> Path:
    return wt.folder.parent / "meta.json"


def _edit_meta(wt: Worktree, **fields: object) -> None:
    data = json.loads(_meta(wt).read_text())
    for key, value in fields.items():
        if value is _DROP:
            data.pop(key, None)
        else:
            data[key] = value
    _meta(wt).write_text(json.dumps(data))  # json writes NaN and Infinity as bare words, as Python reads them back


_DROP = object()


async def test_a_dead_runs_copy_with_a_file_over_the_size_cap_is_kept_after_apply_so_that_file_is_not_lost(
    repo: Path, tmp_path: Path, as_pid, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug: the large count lived in memory only, so after a restart it read 0 and the copy was removed with the file.
    dead = _dead_pid()
    old_run = as_pid(dead, repo, tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(os, "getpid", lambda: dead)
        wt = await old_run.create(await old_run.base(), "big")
        (wt.folder / "a.txt").write_text("changed\n")
        (wt.folder / "big.bin").write_bytes(b"x" * (11 * 1024 * 1024))
        old_run.write_meta(wt, "done", await old_run.end(wt))
    store = _store(repo, tmp_path)  # a fresh instance: nothing in memory
    (kept,) = store.kept()
    assert kept.end is not None

    report = await apply_jobs(store, [ChosenJob(1, kept.wt, kept.end)], repo, lambda p: False, None)

    assert report.applied == {1: ["a.txt"]} and report.removed == []
    assert (wt.folder / "big.bin").stat().st_size == 11 * 1024 * 1024
    assert len(store.kept()) == 1


async def test_a_copy_whose_meta_has_no_large_count_is_never_removed_by_apply(
    repo: Path, tmp_path: Path, as_pid, monkeypatch: pytest.MonkeyPatch
) -> None:
    dead = _dead_pid()
    wt = await _copy(as_pid(dead, repo, tmp_path), dead, monkeypatch, "new\n", "old meta")
    _edit_meta(wt, large=_DROP)  # written before the count was kept: unknown
    store = _store(repo, tmp_path)
    (kept,) = store.kept()
    assert kept.end is not None

    report = await apply_jobs(store, [ChosenJob(1, kept.wt, kept.end)], repo, lambda p: False, None)

    assert report.applied == {1: ["a.txt"]} and report.removed == [] and len(store.kept()) == 1


async def test_a_meta_base_that_looks_like_a_git_option_is_unreadable_and_listing_runs_no_git(
    repo: Path, tmp_path: Path, as_pid, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug: `base: --output=<path>` went into `git diff-tree <base> <end>` and made git write a file.
    dead = _dead_pid()
    wt = await _copy(as_pid(dead, repo, tmp_path), dead, monkeypatch, "x\n", "crafted")
    target = tmp_path / "pwned"
    _edit_meta(wt, base=f"--output={target}")
    store = _store(repo, tmp_path)

    copies, bad = store.scan()

    assert copies == [] and [b.folder for b in bad] == [wt.id] and "base" in bad[0].reason
    assert not target.exists()


async def test_the_snapshot_store_never_hands_a_revision_that_starts_with_a_dash_to_git(
    repo: Path, tmp_path: Path
) -> None:
    store = _store(repo, tmp_path)
    base = await store.base()
    target = tmp_path / "pwned"

    for call in (store._base.diff(f"--output={target}", base), store._base.numstat(base, f"--output={target}")):
        with pytest.raises(GitError):
            await call
    assert not target.exists()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("pid", 2**70),
        ("pid", 0),
        ("pid", True),
        ("created", float("inf")),
        ("created", float("-inf")),
        ("created", float("nan")),
        ("id", "abcd0001"),  # not the folder's name
        ("id", "XYZ"),
        ("job", True),
        ("job", 0),
        ("description", 5),
        ("end", "--output=x"),
    ],
)
async def test_odd_meta_values_make_one_copy_unreadable_and_leave_the_others_listed(
    repo: Path, tmp_path: Path, as_pid, monkeypatch: pytest.MonkeyPatch, field: str, value: object
) -> None:
    dead = _dead_pid()
    run = as_pid(dead, repo, tmp_path)
    good = await _copy(run, dead, monkeypatch, "good\n", "good")
    odd = await _copy(run, dead, monkeypatch, "odd\n", "odd")
    _edit_meta(odd, **{field: value})
    store = _store(repo, tmp_path)

    copies, bad = store.scan()

    assert [c.wt.id for c in copies] == [good.id]
    assert [b.folder for b in bad] == [odd.id] and field in bad[0].reason
    assert [c.wt.id for c in store.kept()] == [good.id]


def test_a_huge_pid_is_not_alive_and_odd_ages_do_not_raise() -> None:
    assert _alive(2**70) is False
    assert age_text(float("nan")) == "0m" and age_text(float("inf")) == "0m" and age_text(float("-inf")) == "0m"


async def test_a_copy_whose_base_snapshot_is_missing_from_a_reused_pids_repository_cannot_be_applied(
    repo: Path, tmp_path: Path, as_pid, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug: a new process with the dead run's pid starts a fresh shadow repository: the folder is there, the base is not.
    dead = _dead_pid()
    await _copy(as_pid(dead, repo, tmp_path), dead, monkeypatch, "x\n", "old")
    run = tmp_path / "data" / "agent" / "tasks" / folder_name_for(repo, dead)
    base_repo = run / "shadow" / folder_name_for(repo, dead)  # what the copy's alternates file names
    shutil.rmtree(base_repo)
    subprocess.run(["git", "init", "--bare", "-q", str(base_repo)], check=True, capture_output=True)

    (kept,) = _store(repo, tmp_path).kept()

    assert kept.problem == "base snapshot is gone"


def test_the_launch_prune_leaves_a_run_folder_the_current_user_does_not_own(
    runs: tuple[Path, int, float], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, pid, now = runs
    old = _run(root, f"0123456789abcdef-{pid}", 30, now)

    me = os.getuid()
    with monkeypatch.context() as patch:
        patch.setattr(os, "getuid", lambda: me + 1)
        prune_runs(root, now=now)
    assert old.exists()

    prune_runs(root, now=now)
    assert not old.exists()


def _kept(ident: str) -> KeptCopy:
    return KeptCopy(Worktree(ident, Path("/x"), "0" * 40, "d", 1.0, 1), "done", None, None)


def test_an_id_that_is_a_prefix_of_another_matches_only_itself() -> None:
    copies = [_kept("abcd0001"), _kept("abcd"), _kept("abcd0002")]

    assert [c.wt.id for c in match_copies(copies, "abcd")] == ["abcd"]
    assert [c.wt.id for c in match_copies(copies, "abcd000")] == ["abcd0001", "abcd0002"]
