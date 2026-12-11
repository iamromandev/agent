"""Managing kept `tasks` copies: listing across runs, discard, the 7-day prune and applying a dead run's copy."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from sdk.guardrails.setup import Guardrails

from engine.checkpoints.git import find_git
from engine.checkpoints.store import folder_name
from engine.tasks.apply import ChosenJob, apply_jobs
from engine.tasks.worktree import (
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
