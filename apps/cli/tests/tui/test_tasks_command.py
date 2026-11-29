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
from core.engine.commands.builtins import BUILTINS
from core.engine.events import ToolProgress, ToolStarted
from core.engine.guardrails.setup import Guardrails
from core.engine.provider.base import Done, ToolCall, ToolCallEvent
from core.engine.tasks.worktree import Worktree, WorktreeStore
from core.engine.tools.base import Prepared, Tool, ToolContext, ToolResult
from core.testing.fakes import Gate
from src.tui.app import HELP
from src.tui.screens.apply_tasks import ApplyTasksScreen
from src.tui.screens.discard_tasks import DiscardTasksScreen
from src.tui.widgets.chat_input import ChatInput
from src.tui.widgets.status import StatusBar
from src.tui.widgets.transcript import NoticeEntry, ToolEntry
from textual.widgets import Button, Collapsible, Static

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


def test_tasks_is_a_builtin_with_a_help_entry_and_is_reserved() -> None:
    from evals.tasks import RESERVED

    assert "tasks" in BUILTINS and "tasks" in RESERVED
    assert "/tasks" in HELP


async def test_without_kept_copies_the_list_says_so(make_app: AppFactory, store: WorktreeStore) -> None:
    app = make_app([], tasks=store)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/tasks")
        await until(pilot, lambda: _has(app, "No kept task copies."))


async def test_the_list_shows_one_row_per_copy_newest_first_with_a_hostile_description_as_plain_text(
    make_app: AppFactory, store: WorktreeStore
) -> None:
    first = await _copy(store, "older work")
    second = await _copy(store, "[bold red]evil[/]\n\x1b[31mline two", "a\nb\nc\n", job=2)
    app = make_app([], tasks=store)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/tasks")
        await until(pilot, lambda: _has(app, first.id))
        text = next(n for n in _notices(app) if first.id in n)
        rows = text.splitlines()
        assert len(rows) == 2 and second.id in rows[0] and first.id in rows[1]
        assert "job 2" in rows[0] and "done" in rows[0] and "1 file, +2 \u22120" in rows[0]
        assert "0m" in rows[1] and "1 file, +1 \u22120" in rows[1]
        assert "\x1b" not in text and "\\x1b" in text
        assert "[bold red]evil[/]" in rows[0]  # shown as text, escaped by the transcript


async def test_a_copy_whose_workspace_snapshot_is_gone_is_listed_as_not_applicable(
    make_app: AppFactory, store: WorktreeStore, ws: Path
) -> None:
    wt = await _copy(store)
    shutil.rmtree(wt.folder.parent.parent / "shadow")
    app = make_app([], tasks=store)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/tasks")
        await until(pilot, lambda: _has(app, "(cannot apply: "))
        await type_and_send(pilot, f"/tasks apply {wt.id}")
        await until(pilot, lambda: _has(app, f"cannot apply {wt.id}"))
        assert not isinstance(app.screen, ApplyTasksScreen)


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


async def test_skip_and_escape_write_nothing_and_leave_no_undo_unit(
    make_app: AppFactory, store: WorktreeStore, ws: Path
) -> None:
    wt = await _copy(store)
    app = make_app([], tasks=store)
    async with app.run_test() as pilot:
        await _open_apply(app, pilot, wt.id)
        await pilot.click("#job-1")
        await pilot.click("#skip")
        await until(pilot, lambda: not isinstance(app.screen, ApplyTasksScreen))
        await settled(app)
        await _open_apply(app, pilot, wt.id)
        await pilot.press("escape")
        await until(pilot, lambda: not isinstance(app.screen, ApplyTasksScreen))
        await settled(app)
        assert (ws / "a.txt").read_text() == "a\n" and len(store.kept()) == 1
        await type_and_send(pilot, "/undo")
        await until(pilot, lambda: _has(app, "Nothing to undo") or _has(app, "nothing to undo"))


async def test_a_file_edited_since_the_copy_is_skipped_by_name_and_the_copy_stays(
    make_app: AppFactory, store: WorktreeStore, ws: Path
) -> None:
    wt = await _copy(store)
    (ws / "a.txt").write_text("edited by the user\n")
    app = make_app([], tasks=store)
    async with app.run_test() as pilot:
        await _open_apply(app, pilot, wt.id)
        await pilot.click("#job-1")
        await pilot.click("#apply")
        await until(pilot, lambda: _has(app, "applied 0 files"))
        text = next(n for n in _notices(app) if "applied 0 files" in n)
        assert "skipped: a.txt (conflict: changed in the workspace since the copy was made)" in text
        await settled(app)
        assert (ws / "a.txt").read_text() == "edited by the user\n" and len(store.kept()) == 1
        await type_and_send(pilot, "/undo")  # nothing was written, so the apply left no undo unit
        await until(pilot, lambda: _has(app, "Nothing to undo"))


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


async def test_apply_is_refused_during_a_turn_and_in_plan_mode(
    make_app: AppFactory, store: WorktreeStore
) -> None:
    wt = await _copy(store)
    gate = Gate()
    app = make_app([[gate, Done(1, 1)]], tasks=store)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "hello")
        await asyncio.wait_for(gate.reached.wait(), 5)
        await type_and_send(pilot, f"/tasks apply {wt.id}")
        await until(pilot, lambda: _has(app, "busy"))
        assert not isinstance(app.screen, ApplyTasksScreen)
        gate.release.set()
        await settled(app)
        await pilot.press("tab")
        await pilot.press("tab")
        assert app.agent.mode.value == "plan"
        await type_and_send(pilot, f"/tasks apply {wt.id}")
        await until(pilot, lambda: _has(app, "/tasks apply needs build or edits mode"))
        assert not isinstance(app.screen, ApplyTasksScreen)


async def test_discard_by_id_needs_no_dialog(make_app: AppFactory, store: WorktreeStore) -> None:
    keep, drop = await _copy(store, "keep"), await _copy(store, "drop")
    app = make_app([], tasks=store)
    async with app.run_test() as pilot:
        await type_and_send(pilot, f"/tasks discard {drop.id}")
        await until(pilot, lambda: _has(app, f"discarded {drop.id}"))
        assert [k.wt.id for k in store.kept()] == [keep.id]
        assert not isinstance(app.screen, DiscardTasksScreen)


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


async def test_apply_of_a_copy_made_by_another_live_process_is_refused(
    make_app: AppFactory, store: WorktreeStore
) -> None:
    wt = await _copy(store)
    meta = wt.folder.parent / "meta.json"
    meta.write_text(json.dumps({**json.loads(meta.read_text()), "pid": os.getppid()}))  # alive, and not this process
    app = make_app([], tasks=store)
    async with app.run_test() as pilot:
        await type_and_send(pilot, f"/tasks apply {wt.id}")
        await until(pilot, lambda: _has(app, f"cannot apply {wt.id}: in use by another agent process"))
        assert not isinstance(app.screen, ApplyTasksScreen)


async def test_a_running_apply_blocks_discard_messages_and_workflows_with_their_own_text(
    make_app: AppFactory, store: WorktreeStore
) -> None:
    wt = await _copy(store)
    app = make_app([], tasks=store)
    async with app.run_test() as pilot:
        await _open_apply(app, pilot, wt.id)  # the apply holds the claim and the copy while its dialog is open

        await app._tasks_discard_command(store, wt.id)
        assert _has(app, f"could not discard {wt.id}: a tasks call is running")
        assert store.kept()  # still there

        assert app.host.send("hello").reason == "a /tasks apply is running"
        await app._workflow_command("run reel something")
        assert _has(app, "a /tasks apply is running")
        await pilot.press("escape")
        await until(pilot, lambda: not isinstance(app.screen, ApplyTasksScreen))
        await settled(app)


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


async def test_one_unreadable_copy_is_one_row_and_the_others_still_list_apply_and_discard(
    make_app: AppFactory, store: WorktreeStore
) -> None:
    good, odd = await _copy(store, "good"), await _copy(store, "odd")
    meta = odd.folder.parent / "meta.json"
    meta.write_text(json.dumps({**json.loads(meta.read_text()), "pid": 2**70, "created": float("-inf")}))
    app = make_app([], tasks=store)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/tasks")
        await until(pilot, lambda: _has(app, good.id))
        text = next(n for n in _notices(app) if good.id in n)
        assert f"{odd.id} unreadable: " in text and "good" in text
        await type_and_send(pilot, "/tasks discard all")
        await until(pilot, lambda: isinstance(app.screen, DiscardTasksScreen))
        await until(pilot, lambda: app.screen.focused is not None)
        app._keys_ignored_until = 0.0
        await pilot.click("#discard")
        await until(pilot, lambda: _has(app, f"discarded {good.id}"))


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


async def test_the_status_bar_shows_the_tasks_line_and_each_job_has_its_own_labelled_line(
    make_app: AppFactory,
) -> None:
    gate = Gate()
    call = [ToolCallEvent(ToolCall("t1", "tasks", {})), Done(1, 1)]
    app = make_app([call], tools=False, extra_tools=[FakeTasks(gate)])
    async with app.run_test() as pilot:
        await type_and_send(pilot, "go")
        await asyncio.wait_for(gate.reached.wait(), 5)
        await until(pilot, lambda: "◐ tasks 2/3 running · 1 done" in app.query_one(StatusBar).line)
        (block,) = app.query(ToolEntry)
        await until(pilot, lambda: len(list(block.query_one(Collapsible.Contents).query(Static))) == 2)
        lines = [str(s.render()) for s in block.query_one(Collapsible.Contents).query(Static)]
        assert any("job 1: bash echo" in line for line in lines) and any("job 2: bash echo" in line for line in lines)
        gate.release.set()
        await settled(app)
        assert "tasks 2/3" not in app.query_one(StatusBar).line
