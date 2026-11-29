"""Applying chosen `tasks` copies to the workspace: conflicts, guarded paths, undo, durability."""

from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from core.engine.checkpoints.git import find_git
from core.engine.checkpoints.store import CheckpointStore
from core.engine.guardrails.setup import Guardrails
from core.engine.tasks import apply as apply_module
from core.engine.tasks.apply import ApplyReport, ChosenJob, apply_jobs
from core.engine.tasks.worktree import WorktreeError, WorktreeStore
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


async def test_jobs_one_and_three_are_applied_their_copies_removed_job_two_kept_and_one_undo_restores_everything(
    repo: Path, tmp_path: Path
) -> None:
    store = _store(repo, tmp_path)
    jobs = await _jobs(
        store,
        [{"a.txt": "a1\n", "new/n.txt": "n\n"}, {"b.txt": "b2\n"}, {"sub/c.txt": "c3\n", "gone.txt": None}],
    )
    before = _tree(repo)
    log = UndoLog(repo)
    log.begin(0, "go")

    report = await _apply(store, [jobs[0], jobs[2]], repo, log)
    log.finish()

    assert (repo / "a.txt").read_text() == "a1\n" and (repo / "new" / "n.txt").read_text() == "n\n"
    assert (repo / "sub" / "c.txt").read_text() == "c3\n" and not (repo / "gone.txt").exists()
    assert (repo / "b.txt").read_text() == "b\n"
    assert sorted(report.applied) == [1, 3] and report.skipped == [] and sorted(report.removed) == [1, 3]
    assert [w.id for w in store.list()] == [jobs[1].wt.id]
    turn = log.pop()
    assert turn is not None
    restore_turn(turn, repo)  # the file-level log: what /undo does with checkpoints off
    assert _tree(repo) == before
    assert not (repo / "new").exists()


async def test_a_file_edited_since_the_copy_and_a_file_two_chosen_jobs_changed_are_conflicts_the_rest_is_applied(
    repo: Path, tmp_path: Path
) -> None:
    store = _store(repo, tmp_path)
    jobs = await _jobs(
        store,
        [
            {"a.txt": "a1\n", "x.txt": "one\n", "gone.txt": None, "Same.txt": "1\n"},
            {"x.txt": "two\n", "same.txt": "2\n", "ok.txt": "ok\n"},
        ],
    )
    (repo / "a.txt").write_text("edited by the user\n")  # after the base
    (repo / "gone.txt").write_text("edited too\n")  # a delete of a file that changed

    report = await _apply(store, jobs, repo)

    skipped = {path: reason for _, path, reason in report.skipped}
    assert set(skipped) == {"a.txt", "x.txt", "gone.txt", "Same.txt", "same.txt"}
    assert all(reason.startswith("conflict") for reason in skipped.values())
    assert (repo / "a.txt").read_text() == "edited by the user\n"
    assert (repo / "gone.txt").read_text() == "edited too\n"
    assert not (repo / "x.txt").exists()
    assert (repo / "ok.txt").read_text() == "ok\n"
    assert report.removed == []  # a job with a skipped file keeps its copy
    assert len(store.list()) == 2


async def test_agent_config_venv_folders_and_protected_paths_are_skipped_with_a_reason(
    repo: Path, tmp_path: Path
) -> None:
    store = _store(repo, tmp_path)
    (repo / ".agent").mkdir()
    (repo / "keep.txt").write_text("k\n")
    jobs = await _jobs(
        store,
        [{".agent/workflows/w.json": "{}", "pkg/.Venv/y.py": "y\n",
          "secrets/token.txt": "t\n", "fine.txt": "f\n"}],
    )

    report = await _apply(store, jobs, repo, protected=lambda p: p.name == "token.txt")

    reasons = {path: reason for _, path, reason in report.skipped}
    assert reasons[".agent/workflows/w.json"] == "agent config: copy by hand"
    assert reasons["secrets/token.txt"] == "protected path"
    assert "pkg/.Venv/y.py" in reasons
    assert (repo / "fine.txt").read_text() == "f\n"
    assert not (repo / ".agent" / "workflows").exists() and not (repo / "pkg").exists()


async def test_a_symlinked_folder_in_the_workspace_is_never_written_through(repo: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    store = _store(repo, tmp_path)
    jobs = await _jobs(store, [{"link/new.txt": "x\n", "fine.txt": "f\n"}])
    (repo / "link").symlink_to(outside)  # made after the copy

    report = await _apply(store, jobs, repo)

    assert list(outside.iterdir()) == []
    assert [p for _, p, _ in report.skipped] == ["link/new.txt"]
    assert (repo / "fine.txt").read_text() == "f\n"


async def test_a_cancel_while_the_files_are_being_written_is_held_until_the_apply_is_whole(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store(repo, tmp_path)
    jobs = await _jobs(store, [{"a.txt": "a1\n", "b.txt": "b1\n"}])
    started = threading.Event()
    real = apply_module.restore_checkpoint

    def slow(*args: object, **kwargs: object) -> object:
        started.set()
        time.sleep(0.3)
        return real(*args, **kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(apply_module, "restore_checkpoint", slow)
    task = asyncio.ensure_future(_apply(store, jobs, repo))
    while not started.is_set():
        await asyncio.sleep(0.01)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert (repo / "a.txt").read_text() == "a1\n" and (repo / "b.txt").read_text() == "b1\n"
    assert store.list() == []  # and the copy that went in whole is gone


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


async def test_a_tracked_file_the_child_made_ignored_is_not_deleted_from_the_workspace(
    repo: Path, tmp_path: Path
) -> None:
    store = _store(repo, tmp_path)
    jobs = await _jobs_with(store, lambda w: (w / ".gitignore").write_text("a.txt\n"))

    report = await _apply(store, jobs, repo)

    assert (repo / "a.txt").read_text() == "a\n"
    assert {p: r for _, p, r in report.skipped}["a.txt"].startswith("still in the copy")
    assert report.removed == [] and len(store.list()) == 1


async def test_a_file_replaced_by_a_folder_is_skipped_whole_so_the_file_is_not_deleted_alone(
    repo: Path, tmp_path: Path
) -> None:
    store = _store(repo, tmp_path)

    def mutate(w: Path) -> None:
        (w / "a.txt").unlink()
        (w / "a.txt").mkdir()
        (w / "a.txt" / "x").write_text("x\n")

    jobs = await _jobs_with(store, mutate)
    before = _names(repo)

    report = await _apply(store, jobs, repo)

    assert _names(repo) == before
    assert {p for _, p, _ in report.skipped} == {"a.txt", "a.txt/x"} and report.removed == []


async def test_a_folder_replaced_by_a_file_is_skipped_whole_so_its_files_are_not_deleted_alone(
    repo: Path, tmp_path: Path
) -> None:
    store = _store(repo, tmp_path)

    def mutate(w: Path) -> None:
        shutil.rmtree(w / "sub")
        (w / "sub").write_text("now a file\n")

    jobs = await _jobs_with(store, mutate)
    before = _names(repo)

    report = await _apply(store, jobs, repo)

    assert _names(repo) == before
    reasons = {p: r for _, p, r in report.skipped}
    assert set(reasons) == {"sub", "sub/c.txt"} and report.removed == []
    assert reasons["sub/c.txt"] == "depends on a skipped path: sub"


async def test_a_case_only_rename_is_skipped_on_both_sides(repo: Path, tmp_path: Path) -> None:
    (repo / "README.md").write_text("r\n")
    store = _store(repo, tmp_path)

    def mutate(w: Path) -> None:
        (w / "README.md").rename(w / "tmp.md")
        (w / "tmp.md").rename(w / "readme.md")

    jobs = await _jobs_with(store, mutate)
    before = _names(repo)

    report = await _apply(store, jobs, repo)

    assert _names(repo) == before
    assert {p for _, p, _ in report.skipped} == {"README.md", "readme.md"}
    assert {r for _, _, r in report.skipped} == {"case-only rename: copy by hand"} and report.removed == []


def _link_new(w: Path) -> None:
    (w / "link").symlink_to("a.txt")


def _file_to_link(w: Path) -> None:
    (w / "a.txt").unlink()
    (w / "a.txt").symlink_to("b.txt")


def _link_to_file(w: Path) -> None:
    (w / "ln").unlink()
    (w / "ln").write_text("plain\n")


@pytest.mark.parametrize("mutate", [_link_new, _file_to_link, _link_to_file])
async def test_a_symlink_on_either_side_is_skipped_and_the_workspace_is_untouched(
    repo: Path, tmp_path: Path, mutate: Callable[[Path], None]
) -> None:
    (repo / "ln").symlink_to("b.txt")
    store = _store(repo, tmp_path)
    jobs = await _jobs_with(store, mutate)
    before = _names(repo)

    report = await _apply(store, jobs, repo)

    assert _names(repo) == before
    assert report.skipped and all(r == "symlink: copy by hand" for _, _, r in report.skipped) and report.removed == []


async def test_a_mode_only_change_is_skipped_and_a_content_and_mode_change_too(repo: Path, tmp_path: Path) -> None:
    store = _store(repo, tmp_path)

    def mutate(w: Path) -> None:
        os.chmod(w / "a.txt", 0o755)
        (w / "b.txt").write_text("b2\n")
        os.chmod(w / "b.txt", 0o755)

    jobs = await _jobs_with(store, mutate)
    before = _names(repo)

    report = await _apply(store, jobs, repo)

    assert _names(repo) == before
    assert {p: r for _, p, r in report.skipped} == {"a.txt": "mode change: copy by hand", "b.txt": "mode change: copy by hand"}


async def test_a_copy_shadow_reads_the_workspace_objects_instead_of_holding_its_own_copy(
    repo: Path, tmp_path: Path
) -> None:
    (repo / "big.bin").write_bytes(os.urandom(5 * 1024 * 1024))
    store = _store(repo, tmp_path)
    jobs = await _jobs_with(store, lambda w: (w / "a.txt").write_text("a2\n"))

    objects = jobs[0].wt.folder.parent / "shadow" / "objects"
    size = sum(f.stat().st_size for f in objects.rglob("*") if f.is_file() and f.name != "alternates")

    assert size < 1024 * 1024


async def test_a_file_edited_between_the_check_and_the_write_is_kept_and_reported_as_a_conflict(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store(repo, tmp_path)
    jobs = await _jobs(store, [{"a.txt": "a1\n", "b.txt": "b1\n"}])
    real = apply_module.restore_checkpoint

    def edit_then_restore(*args: object, **kwargs: object) -> object:
        (repo / "a.txt").write_text("raced\n")  # after current_matches said it was fine
        return real(*args, **kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(apply_module, "restore_checkpoint", edit_then_restore)

    report = await _apply(store, jobs, repo)

    assert (repo / "a.txt").read_text() == "raced\n" and (repo / "b.txt").read_text() == "b1\n"
    assert report.skipped == [(1, "a.txt", apply_module.EDITED)] and report.removed == []


async def test_an_unreadable_copy_raises_before_anything_is_written(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store(repo, tmp_path)
    jobs = await _jobs(store, [{"a.txt": "a1\n"}])
    before = _tree(repo)

    async def broken(*args: object, **kwargs: object) -> object:
        raise OSError("disk gone")

    monkeypatch.setattr(CheckpointStore, "diff", broken)

    with pytest.raises(WorktreeError, match="cannot read the copy: disk gone"):
        await _apply(store, jobs, repo)

    assert _tree(repo) == before and len(store.list()) == 1


async def test_a_folder_the_job_emptied_by_deleting_its_files_is_removed_but_not_one_that_still_holds_something(
    repo: Path, tmp_path: Path
) -> None:
    (repo / "keep").mkdir()
    (repo / "keep" / "x.txt").write_text("x\n")
    (repo / "keep" / "y.txt").write_text("y\n")
    store = _store(repo, tmp_path)
    jobs = await _jobs(store, [{"sub/c.txt": None, "keep/x.txt": None}])
    (repo / "keep" / "mine.txt").write_text("mine\n")  # not in the copy's snapshot: the folder is not empty

    report = await _apply(store, jobs, repo)

    assert report.skipped == [] and not (repo / "sub").exists()
    assert (repo / "keep" / "mine.txt").exists() and not (repo / "keep" / "x.txt").exists()
