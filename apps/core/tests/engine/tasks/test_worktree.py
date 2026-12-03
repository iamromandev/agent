"""WorktreeStore with the real git: private copies of the workspace, the user's repository untouched."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest
from core.engine.checkpoints.git import find_git
from core.engine.checkpoints.setup import STALE_AFTER, prune_stale
from core.engine.guardrails.setup import Guardrails
from core.engine.tasks.worktree import WorktreeStore

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def _git(repo: Path, *args: str) -> str:
    env = {"PATH": os.environ["PATH"], "HOME": str(repo.parent), "GIT_CONFIG_NOSYSTEM": "1"}
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True, env=env)
    return done.stdout


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    root = root.resolve()
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "a@b.c")
    _git(root, "config", "user.name", "a")
    (root / ".gitignore").write_text("node_modules/\n")
    (root / "a.py").write_text("one\ntwo\n")
    (root / "old.py").write_text("x\ny\n")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "init")
    (root / "a.py").write_text("one\ntwo\nthree\n")  # modified tracked
    (root / "new.txt").write_text("fresh\n")  # untracked
    (root / ".env").write_text("SECRET=1")
    (root / "node_modules").mkdir()
    (root / "node_modules" / "m.js").write_text("m")
    return root


def _store(repo: Path, tmp_path: Path) -> WorktreeStore:
    env = dict(os.environ)
    git = find_git(env, repo)
    assert git is not None
    return WorktreeStore(repo, tmp_path / "data" / "agent" / "tasks", Guardrails.off(repo), env, git)


def _fingerprint(repo: Path) -> tuple[object, ...]:
    return (
        _git(repo, "for-each-ref"),
        hashlib.sha256((repo / ".git" / "index").read_bytes()).hexdigest(),
        (repo / ".git" / "config").read_bytes(),
        _git(repo, "stash", "list"),
        _git(repo, "worktree", "list"),
        sorted(p.name for p in (repo / ".git").iterdir()),
    )






def _located(workspace: Path, root: Path) -> WorktreeStore:
    env = dict(os.environ)
    git = find_git(env, workspace)
    assert git is not None
    return WorktreeStore(workspace, root, Guardrails.off(workspace), env, git)








def test_the_launch_prune_removes_old_run_folders_of_dead_processes_only(tmp_path: Path) -> None:
    root = tmp_path / "tasks"
    pid = 4_000_000
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        except PermissionError:
            pass
        pid += 1
    old = time.time() - STALE_AFTER - 60

    def make(name: str, mtime: float) -> Path:
        folder = root / name
        (folder / "abcd1234" / "tree").mkdir(parents=True)
        os.utime(folder, (mtime, mtime))
        return folder

    dead = make(f"0123456789abcdef-{pid}", old)
    young = make(f"1123456789abcdef-{pid}", time.time() - 60)
    live = make(f"2123456789abcdef-{os.getpid()}", old)
    link = root / f"3123456789abcdef-{pid}"
    link.symlink_to(tmp_path)

    prune_stale(root)

    assert not dead.exists()
    assert young.exists() and live.exists()
    assert link.is_symlink() and tmp_path.exists()






