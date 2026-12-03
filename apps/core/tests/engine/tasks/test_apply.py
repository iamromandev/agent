"""Applying chosen `tasks` copies to the workspace: conflicts, guarded paths, undo, durability."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest
from core.engine.checkpoints.git import find_git
from core.engine.guardrails.setup import Guardrails
from core.engine.tasks.apply import ApplyReport, ChosenJob, apply_jobs
from core.engine.tasks.worktree import WorktreeStore
from core.engine.undo import UndoLog, restore_turn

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
    (root / "b.txt").write_text("b\n")
    (root / "gone.txt").write_text("gone\n")
    (root / "sub").mkdir()
    (root / "sub" / "c.txt").write_text("c\n")
    return root


def _store(repo: Path, tmp_path: Path) -> WorktreeStore:
    env = dict(os.environ)
    git = find_git(env, repo)
    assert git is not None
    return WorktreeStore(repo, tmp_path / "data" / "agent" / "tasks", Guardrails.off(repo), env, git)


def _tree(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file() and ".git" not in p.parts
    }


async def _jobs(
    store: WorktreeStore, edits: list[dict[str, str | None]]
) -> list[ChosenJob]:
    """One copy per entry of `edits` (path -> new content, None deletes), all from one base."""
    base = await store.base()
    chosen = []
    for number, files in enumerate(edits, 1):
        wt = await store.create(base, f"job {number}")
        for rel, content in files.items():
            target = wt.folder / rel
            if content is None:
                target.unlink()
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content)
        chosen.append(ChosenJob(number, wt, await store.end(wt)))
    return chosen


def _never(path: Path) -> bool:
    return False


async def _apply(
    store: WorktreeStore, jobs: list[ChosenJob], repo: Path, log: UndoLog | None = None, protected=_never
) -> ApplyReport:
    return await apply_jobs(store, jobs, repo, protected, log)












async def _jobs_with(store: WorktreeStore, *mutations: Callable[[Path], object]) -> list[ChosenJob]:
    base = await store.base()
    chosen = []
    for number, mutate in enumerate(mutations, 1):
        wt = await store.create(base, f"job {number}")
        mutate(wt.folder)
        chosen.append(ChosenJob(number, wt, await store.end(wt)))
    return chosen


def _names(root: Path) -> dict[str, str]:
    """Every entry below `root` (not `.git`) with what it is, links by target: also the folders and links `_tree` skips."""
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if ".git" in rel.parts:
            continue
        if p.is_symlink():
            out[str(rel)] = "link:" + os.readlink(p)
        elif p.is_dir():
            out[str(rel)] = "dir"
        else:
            out[str(rel)] = hashlib.sha256(p.read_bytes()).hexdigest() + (" x" if os.access(p, os.X_OK) else "")
    return out


async def _applied_and_undone(
    store: WorktreeStore, jobs: list[ChosenJob], repo: Path
) -> tuple[ApplyReport, dict[str, str], dict[str, str]]:
    """(report, tree before, tree after the apply); then the file-level undo ran (checkpoints off)."""
    before = _names(repo)
    log = UndoLog(repo)
    log.begin(0, "go")
    report = await _apply(store, jobs, repo, log)
    log.finish()
    after = _names(repo)
    turn = log.pop()
    assert turn is not None
    restore_turn(turn, repo)
    assert _names(repo) == before
    return report, before, after


async def test_a_file_the_end_snapshot_leaves_out_because_it_grew_past_the_cap_is_not_deleted_and_the_copy_stays(
    repo: Path, tmp_path: Path
) -> None:
    store = _store(repo, tmp_path)
    jobs = await _jobs_with(
        store, lambda w: (w / "a.txt").write_bytes(b"0" * (11 * 1024 * 1024)), lambda w: (w / "b.txt").write_text("b2\n")
    )

    report = await _apply(store, jobs, repo)

    assert (repo / "a.txt").read_text() == "a\n"
    assert [(n, p) for n, p, _ in report.skipped] == [(1, "a.txt")]
    assert "left out of its snapshot" in report.skipped[0][2] and "copy by hand" in report.skipped[0][2]
    assert (repo / "b.txt").read_text() == "b2\n" and report.removed == [2]
    assert [w.id for w in store.list()] == [jobs[0].wt.id]










def _link_new(w: Path) -> None:
    (w / "link").symlink_to("a.txt")


def _file_to_link(w: Path) -> None:
    (w / "a.txt").unlink()
    (w / "a.txt").symlink_to("b.txt")


def _link_to_file(w: Path) -> None:
    (w / "ln").unlink()
    (w / "ln").write_text("plain\n")












