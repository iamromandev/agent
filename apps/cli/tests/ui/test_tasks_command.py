"""/tasks in the app: the kept copies of this workspace, apply as one undo unit, discard, the status line."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest
from engine.checkpoints.git import find_git
from engine.host.session import TASKS_APPLY_RUNNING
from engine.tasks.apply import ApplyReport
from engine.tasks.worktree import Worktree, WorktreeError, WorktreeStore
from sdk.guardrails.setup import Guardrails
from sdk.provider import Done, TextDelta
from textual.widgets import Button, Static

from src.ui import app as app_module
from src.ui.screens.apply_tasks import ApplyTasksScreen
from src.ui.screens.discard_tasks import DiscardTasksScreen
from src.ui.widgets.chat_input import ChatInput
from src.ui.widgets.transcript import NoticeEntry, UserEntry
from tests.ui.conftest import AppFactory, settled, type_and_send, until

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True, env={"PATH": os.environ["PATH"]})


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path.resolve()
    _git(root, "init", "-q")
    (root / "a.txt").write_text("a\n")
    return root


@pytest.fixture
def store(ws: Path, tmp_path: Path) -> WorktreeStore:
    env = dict(os.environ)
    git = find_git(env, ws)
    assert git is not None
    return WorktreeStore(ws, tmp_path.parent / f"{tmp_path.name}-tasks", Guardrails.off(ws), env, git)


async def _copy(store: WorktreeStore, description: str = "fix a", text: str = "a\nb\n", job: int | None = 1) -> Worktree:
    wt = await store.create(await store.base(), description, job)
    (wt.folder / "a.txt").write_text(text)
    store.write_meta(wt, "done", await store.end(wt))
    return wt


def _notices(app) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


def _has(app, text: str) -> bool:
    return any(text in n for n in _notices(app))


async def test_without_kept_copies_the_list_says_so(make_app: AppFactory, store: WorktreeStore) -> None:
    app = make_app([], tasks=store)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/tasks")
        await until(pilot, lambda: _has(app, "No kept task copies."))


async def _open_apply(app, pilot, key: str) -> None:
    await type_and_send(pilot, f"/tasks apply {key}")
    await until(pilot, lambda: isinstance(app.screen, ApplyTasksScreen))
    app._keys_ignored_until = 0.0
    await pilot.pause()


async def test_apply_by_prefix_writes_the_files_removes_the_copy_and_one_undo_reverts_it(
    make_app: AppFactory, store: WorktreeStore, ws: Path
) -> None:
    wt = await _copy(store)
    app = make_app([], tasks=store)
    async with app.run_test() as pilot:
        await _open_apply(app, pilot, wt.id[:4])
        assert "M a.txt" in str(app.screen.query_one("#files-1", Static).content)
        await pilot.click("#job-1")
        await pilot.click("#apply")
        await until(pilot, lambda: _has(app, f"applied 1 files from {wt.id}"))
        await settled(app)
        assert (ws / "a.txt").read_text() == "a\nb\n"
        assert store.kept() == [] and not app.host.turn_active

        await type_and_send(pilot, "/undo")
        await until(pilot, lambda: _has(app, "Undid the last turn"))
        assert (ws / "a.txt").read_text() == "a\n"
        assert app.query_one(ChatInput).text == f"/tasks apply {wt.id}"


async def test_a_message_during_a_tasks_apply_is_refused_with_its_text_and_skip_releases_the_claim(
    make_app: AppFactory, store: WorktreeStore, ws: Path
) -> None:
    wt = await _copy(store)
    app = make_app([[TextDelta("ok"), Done(1, 1)]], tasks=store)
    async with app.run_test() as pilot:
        await _open_apply(app, pilot, wt.id)
        assert app.host.turn_active and app.host.workflow_active
        assert app.host.send("hello").status == "refused"
        assert app.host.message_refusal() == TASKS_APPLY_RUNNING == "a /tasks apply is running"
        await pilot.click("#skip")
        await until(pilot, lambda: not app.host.turn_active)
        await settled(app)
        assert not app.host.workflow_active
        assert (ws / "a.txt").read_text() == "a\n"
        assert app.host.send("hello").status == "started"
        await settled(app)


async def test_a_message_held_during_an_apply_is_sent_unless_the_apply_failed(
    make_app: AppFactory, store: WorktreeStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: a failed apply counts as a normal end, one declined or done counts as a failure, or a failure is
    # remembered for the next job.
    wt = await _copy(store)
    app = make_app([[TextDelta("ok"), Done(1, 1)]] * 2, tasks=store)
    real = app_module.apply_jobs

    async def crash(*args: object) -> ApplyReport:
        raise RuntimeError("disk full")

    async def refuse(*args: object) -> ApplyReport:
        raise WorktreeError("the copy is gone")

    async def nothing(*args: object) -> ApplyReport:
        return ApplyReport(skipped=[(1, "a.txt", "changed since")])

    async with app.run_test() as pilot:
        for apply in (crash, refuse, nothing, None, real):  # None: declined in the dialog
            await _open_apply(app, pilot, wt.id)
            app.later.add("held")  # the dialog has the keys
            if apply is None:
                await pilot.click("#skip")
            else:
                monkeypatch.setattr(app_module, "apply_jobs", apply)
                await pilot.click("#job-1")
                await pilot.click("#apply")
            await until(pilot, lambda: app.later.entries == ())
            await settled(app)
            chat = app.query_one(ChatInput)
            sent = [e.text for e in app.query(UserEntry)]
            if apply in (None, real):
                assert chat.text == "" and sent[-1:] == ["held"], apply
            else:
                assert chat.text == "held" and sent == [], apply
            chat.clear()
        assert len([e for e in app.query(UserEntry) if e.text == "held"]) == 2


async def test_discard_all_asks_first_cancel_keeps_discard_removes_and_the_first_keys_are_ignored(
    make_app: AppFactory, store: WorktreeStore
) -> None:
    await _copy(store, "one")
    await _copy(store, "two")
    app = make_app([], tasks=store)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/tasks discard all")
        await until(pilot, lambda: isinstance(app.screen, DiscardTasksScreen))
        assert app._keys_ignored_until > time.monotonic()
        assert "Discard 2 task copies? This cannot be undone." in str(app.screen.query_one("#question", Static).content)
        await until(pilot, lambda: app.screen.focused is app.screen.query_one("#cancel", Button))  # focus follows the push
        await pilot.press("enter")  # inside the guard: ignored
        await pilot.pause()
        assert isinstance(app.screen, DiscardTasksScreen)
        app._keys_ignored_until = 0.0
        await pilot.press("enter")  # Cancel is highlighted first
        await until(pilot, lambda: not isinstance(app.screen, DiscardTasksScreen))
        assert len(store.kept()) == 2

        await type_and_send(pilot, "/tasks discard all")
        await until(pilot, lambda: isinstance(app.screen, DiscardTasksScreen))
        await until(pilot, lambda: app.screen.focused is not None)  # laid out: a click lands on the button
        app._keys_ignored_until = 0.0
        await pilot.click("#discard")
        await until(pilot, lambda: _has(app, "discarded 2 task copies"))
        assert store.kept() == []
