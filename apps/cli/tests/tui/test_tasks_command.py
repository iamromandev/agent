"""/tasks in the app: the kept copies of this workspace, apply as one undo unit, discard, the status line."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, ClassVar

import pytest
from core.engine.checkpoints.git import find_git
from core.engine.events import ToolProgress, ToolStarted
from core.engine.guardrails.setup import Guardrails
from core.engine.tasks.worktree import Worktree, WorktreeStore
from core.engine.tools.base import Prepared, Tool, ToolContext, ToolResult
from core.testing.fakes import Gate
from src.tui.screens.apply_tasks import ApplyTasksScreen
from src.tui.screens.discard_tasks import DiscardTasksScreen
from src.tui.widgets.chat_input import ChatInput
from src.tui.widgets.transcript import NoticeEntry
from textual.widgets import Button, Static

from tests.tui.conftest import AppFactory, settled, type_and_send, until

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






async def test_an_unknown_or_ambiguous_id_is_one_notice_that_lists_the_matches(
    make_app: AppFactory, store: WorktreeStore
) -> None:
    one, two = await _copy(store, "one"), await _copy(store, "two")
    for wt, ident in ((one, "abcd0001"), (two, "abcd0002")):
        meta = wt.folder.parent / "meta.json"
        meta.write_text(json.dumps({**json.loads(meta.read_text()), "id": ident}))
        wt.folder.parent.rename(wt.folder.parent.parent / ident)  # the id must be the folder's name
    app = make_app([], tasks=store)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/tasks apply zz")
        await until(pilot, lambda: _has(app, "no task copy matches 'zz'"))
        await type_and_send(pilot, "/tasks apply abcd")
        await until(pilot, lambda: _has(app, "matches more than one"))
        text = next(n for n in _notices(app) if "matches more than one" in n)
        assert "abcd0001" in text and "abcd0002" in text
        assert not isinstance(app.screen, ApplyTasksScreen)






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






@pytest.mark.parametrize("copies", [0, 1])
async def test_apply_all_is_a_usage_notice_with_or_without_copies(
    make_app: AppFactory, store: WorktreeStore, copies: int
) -> None:
    if copies:
        await _copy(store)
    app = make_app([], tasks=store)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/tasks apply all")
        await until(pilot, lambda: _has(app, "usage: /tasks apply <id>"))
        assert not isinstance(app.screen, ApplyTasksScreen) and not _has(app, "matches more than one")




async def test_listing_asks_git_about_at_most_four_copies_at_once(
    make_app: AppFactory, store: WorktreeStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    from core.engine.tasks.worktree import KeptCopy

    fakes = [
        KeptCopy(Worktree(f"{i:08x}", store.root / "x", "0" * 40, "d", float(i), 1), "done", "1" * 40, None)
        for i in range(1, 11)
    ]
    monkeypatch.setattr(store, "scan", lambda: (fakes, []))
    running = peak = 0

    async def diff(wt: Worktree, end: str) -> list:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.05)
        running -= 1
        return []

    monkeypatch.setattr(store, "diff", diff)
    app = make_app([], tasks=store)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/tasks")
        await until(pilot, lambda: _has(app, "00000001"))
    assert peak == 4


class FakeTasks(Tool):
    """Stands in for `tasks`: sends two children's labelled calls and the status line, then waits at a gate."""

    name: ClassVar[str] = "tasks"
    description: ClassVar[str] = "fake"
    parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}, "required": []}
    needs_approval: ClassVar[bool] = False
    uncancellable: ClassVar[bool | None] = False

    def __init__(self, gate: Gate) -> None:
        self.gate = gate

    async def prepare(self, args: dict[str, Any], ctx: ToolContext) -> Prepared | ToolResult:
        progress = ctx.progress
        assert progress is not None

        async def execute() -> ToolResult:
            progress(ToolStarted("job1:b1", "job 1: bash echo"))
            progress(ToolStarted("job2:b1", "job 2: bash echo"))
            progress(ToolProgress("tasks 2/3 running · 1 done"))
            self.gate.reached.set()
            await asyncio.wait_for(self.gate.release.wait(), 5)
            return ToolResult("ok")

        return Prepared(None, execute)


