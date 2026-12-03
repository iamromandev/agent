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
from core.engine.checkpoints.git import find_git
from core.engine.checkpoints.store import folder_name
from core.engine.guardrails.setup import Guardrails
from core.engine.tasks.apply import ChosenJob, apply_jobs
from core.engine.tasks.worktree import (
    KeptCopy,
    Worktree,
    WorktreeStore,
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










@pytest.mark.parametrize(
    ("field", "value"),
    [("pid", 2**70)],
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








def _kept(ident: str) -> KeptCopy:
    return KeptCopy(Worktree(ident, Path("/x"), "0" * 40, "d", 1.0, 1), "done", None, None)


