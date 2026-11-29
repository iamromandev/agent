"""WorktreeStore with the real git: private copies of the workspace, the user's repository untouched."""

from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path

import pytest
from core.engine.checkpoints.git import GitRunner, find_git
from core.engine.checkpoints.setup import STALE_AFTER, prune_stale
from core.engine.checkpoints.store import folder_name
from core.engine.guardrails.setup import Guardrails
from core.engine.tasks.worktree import WorktreeError, WorktreeStore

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


async def test_a_copy_holds_the_workspace_edits_without_secrets_or_ignored_files_and_the_repo_is_untouched(
    repo: Path, tmp_path: Path
) -> None:
    before = _fingerprint(repo)
    store = _store(repo, tmp_path)

    wt = await store.create(await store.base(), "job")

    assert (wt.folder / "a.py").read_text() == "one\ntwo\nthree\n"
    assert (wt.folder / "new.txt").read_text() == "fresh\n"
    assert not (wt.folder / ".env").exists()
    assert not (wt.folder / "node_modules").exists()
    assert not (wt.folder / ".git").exists()
    assert (wt.folder.stat().st_mode & 0o777) == 0o700
    assert _fingerprint(repo) == before


async def test_the_diff_lists_what_the_child_changed_and_the_repo_stays_untouched(
    repo: Path, tmp_path: Path
) -> None:
    before = _fingerprint(repo)
    store = _store(repo, tmp_path)
    wt = await store.create(await store.base(), "job")
    (wt.folder / "a.py").write_text("one\nTWO\nthree\n")
    (wt.folder / "old.py").unlink()
    (wt.folder / "added.txt").write_text("1\n2\n")
    (wt.folder / "i.png").write_bytes(b"\x89PNG\0\0\0")

    items = await store.diff(wt, await store.end(wt))

    got = {(i.path, i.status, i.added, i.removed, i.note) for i in items}
    assert got == {
        ("a.py", "M", 1, 1, None),
        ("old.py", "D", 0, 2, None),
        ("added.txt", "A", 2, 0, None),
        ("i.png", "A", None, None, "binary"),
    }
    assert _fingerprint(repo) == before


def _located(workspace: Path, root: Path) -> WorktreeStore:
    env = dict(os.environ)
    git = find_git(env, workspace)
    assert git is not None
    return WorktreeStore(workspace, root, Guardrails.off(workspace), env, git)


async def test_a_data_folder_inside_the_workspace_is_refused_for_base_and_create(repo: Path) -> None:
    store = _located(repo, repo / "tasks")

    with pytest.raises(WorktreeError):
        await store.base()
    with pytest.raises(WorktreeError):
        await store.create("0" * 40, "job")


async def test_a_workspace_inside_the_data_folder_is_refused_for_base_and_create(repo: Path) -> None:
    store = _located(repo, repo.parent)

    with pytest.raises(WorktreeError):
        await store.base()
    with pytest.raises(WorktreeError):
        await store.create("0" * 40, "job")


async def test_a_cancel_during_the_export_leaves_no_folder_behind(repo: Path, tmp_path: Path) -> None:
    store = _store(repo, tmp_path)
    base = await store.base()
    started = asyncio.Event()

    async def hang(*args: object, **kwargs: object) -> None:
        started.set()
        await asyncio.sleep(60)

    store._base.export = hang  # ty: ignore[invalid-assignment]
    task = asyncio.create_task(store.create(base, "job"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    run = tmp_path / "data" / "agent" / "tasks" / folder_name(repo)
    assert [p.name for p in run.iterdir()] == ["shadow"]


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


async def test_list_and_remove(repo: Path, tmp_path: Path) -> None:
    store = _store(repo, tmp_path)
    wt = await store.create(await store.base(), "job")
    assert [w.id for w in store.list()] == [wt.id]

    store.remove(wt)

    assert store.list() == []
    assert not wt.folder.exists()


async def test_a_copy_of_five_thousand_files_takes_a_bounded_number_of_git_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    root = root.resolve()
    _git(root, "init", "-q")
    for d in range(50):
        (root / f"d{d}").mkdir()
        for f in range(100):
            (root / f"d{d}" / f"f{f}.txt").write_text(f"{d} {f}\n")
    store = _store(root, tmp_path)
    base = await store.base()
    calls: Counter[str] = Counter()
    real = GitRunner.run

    async def counting(self: GitRunner, *args: str, **kwargs: object) -> bytes:
        calls[args[0]] += 1
        return await real(self, *args, **kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(GitRunner, "run", counting)

    wt = await store.create(base, "big")

    assert calls["read-tree"] == 1
    assert calls["ls-files"] == 1
    assert 1 <= calls["checkout-index"] <= 4
    assert sum(calls.values()) == 2 + calls["checkout-index"]  # nothing per file
    assert (wt.folder / "d49" / "f99.txt").read_text() == "49 99\n"


async def test_a_copys_end_snapshot_can_still_be_diffed_after_close_and_by_a_new_store_until_the_copy_is_removed(
    repo: Path, tmp_path: Path
) -> None:
    store = _store(repo, tmp_path)
    wt = await store.create(await store.base(), "job")
    (wt.folder / "a.py").write_text("one\nTWO\nthree\n")
    end = await store.end(wt)

    store.close()  # the app quits: the copies stay, and so must what apply needs to read them
    again = _store(repo, tmp_path)
    (listed,) = again.list()
    items = await again.diff(listed, end)

    assert [(i.path, i.status) for i in items] == [("a.py", "M")]
    again.remove(listed)
    assert again.list() == []
    again.close()
    assert not (tmp_path / "data" / "agent" / "tasks" / folder_name(repo)).exists()  # nothing left of the run
