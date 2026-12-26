"""/diff in the app: what it says when there is nothing to show, with arguments, while busy, and when git fails."""

from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path

import pytest
from engine.checkpoints.store import CheckpointStore
from engine.loop import AgentBusy
from engine.testing.fakes import Gate
from engine.uncommitted import NotAvailable, RepoGit, Uncommitted
from sdk.guardrails.setup import Guardrails
from sdk.provider import Done, TextDelta
from textual.widgets import Label

from src.ui.screens.diff import DiffScreen
from src.ui.widgets.chat_input import ChatInput
from src.ui.widgets.key_hints import KeyHints
from src.ui.widgets.transcript import NoticeEntry
from tests.ui.conftest import AppFactory, reached, settled, type_and_send, until

REPLY = [TextDelta("ok"), Done(1, 1)]


def _notices(app) -> list[str]:
    """The notice texts without their icon (a word and a space)."""
    return [e.text.split(" ", 1)[1] if " " in e.text else e.text for e in app.query(NoticeEntry)]


def _store(tmp_path: Path) -> CheckpointStore:
    ws = (tmp_path).resolve()
    return CheckpointStore(ws, tmp_path.parent / f"{tmp_path.name}-data", Guardrails.off(ws), dict(os.environ))


async def test_before_any_turn_there_is_nothing_to_diff(make_app: AppFactory) -> None:
    app = make_app([])
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/diff")
        await until(pilot, lambda: "Nothing to diff" in _notices(app))
        assert not isinstance(app.screen, DiffScreen)


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
async def test_a_text_turn_with_checkpoints_says_no_files_changed_without_a_banner(
    make_app: AppFactory, tmp_path: Path
) -> None:
    app = make_app([REPLY], checkpoints=_store(tmp_path))
    async with app.run_test() as pilot:
        await type_and_send(pilot, "hi")
        await settled(app)
        await type_and_send(pilot, "/diff")
        await until(pilot, lambda: "The last turn changed no files" in _notices(app))
        assert not any(n.startswith("checkpoints off") for n in _notices(app))


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
@pytest.mark.parametrize(
    ("turn", "edits", "opens"),
    [
        ("!echo z > z.txt", 2, "Last turn \u00b7 1 file"),
        ("hi", 2, "Uncommitted \u00b7 2 files"),
        (None, 1, "Uncommitted \u00b7 1 file"),
        (None, 0, None),
    ],
)
async def test_diff_opens_on_the_last_turn_when_it_changed_files_else_on_uncommitted(
    turn: str | None, edits: int, opens: str | None, make_app: AppFactory, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: nothing to show after a restart, or the last turn hidden behind the uncommitted files.
    monkeypatch.setenv("SHELL", "/bin/sh")
    app = make_app([REPLY], checkpoints=_store(repo))
    async with app.run_test() as pilot:
        await settled(app)
        if turn is not None:
            app.query_one(ChatInput).load_text(turn)
            await pilot.press("enter")
            await settled(app)
        for name in ("a.py", "b.py")[:edits]:
            (repo / name).write_text("changed\n")
        shown = len(_notices(app))

        await type_and_send(pilot, "/diff")

        if opens is None:
            await until(pilot, lambda: len(_notices(app)) > shown)
            assert _notices(app)[shown:] == ["Nothing to diff: no uncommitted changes"]
            assert not isinstance(app.screen, DiffScreen)
        else:
            await until(pilot, lambda: isinstance(app.screen, DiffScreen))
            assert str(app.screen.query_one("#source", Label).content) == opens


async def test_the_line_under_the_box_says_that_uncommitted_changes_are_read_until_they_are(
    make_app: AppFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: a read of several seconds that looks like nothing happened, or its line left behind; a read that ran
    # out of time reported as "no uncommitted changes".
    def found(unchecked: int) -> Uncommitted:
        git = RepoGit("git", tmp_path, tmp_path / ".git/index")
        return Uncommitted((), 0, False, git, tmp_path, {}, unchecked)

    app = make_app([])
    async with app.run_test(size=(80, 15)) as pilot:  # a low window, where the keys are hidden
        await settled(app)
        hints = app.query_one(KeyHints)
        keys = hints.plain
        assert not hints.display
        for outcome in ("cancelled", NotAvailable("no"), AgentBusy("busy"), RuntimeError("boom"), found(0), found(3)):
            started, gate = asyncio.Event(), asyncio.Event()

            async def slow(outcome=outcome, started=started, gate=gate) -> Uncommitted:
                started.set()
                await gate.wait()
                if isinstance(outcome, Exception):
                    raise outcome
                assert isinstance(outcome, Uncommitted)
                return outcome

            monkeypatch.setattr(app.port, "uncommitted", slow)
            await type_and_send(pilot, "/diff")
            await started.wait()
            assert (hints.plain, hints.display) == ("reading uncommitted changes\u2026", True), outcome

            if outcome == "cancelled":
                app._cancel_diff()  # as when a turn starts
            else:
                gate.set()

            await until(pilot, lambda: hints.plain == keys)
            await settled(app)
            assert isinstance(app.screen, DiffScreen) == (outcome == found(3)), outcome
            assert isinstance(app.screen, DiffScreen) or not hints.display


async def test_diff_is_refused_while_a_turn_runs(make_app: AppFactory, repo: Path) -> None:
    # Bug caught: the uncommitted files read, and the viewer opened, while the turn changes them.
    (repo / "a.py").write_text("changed\n")
    gate = Gate()
    app = make_app([[gate, *REPLY]])
    async with app.run_test() as pilot:
        await type_and_send(pilot, "go")
        await reached(gate)
        await type_and_send(pilot, "/diff")
        await until(pilot, lambda: any("/diff" in n for n in _notices(app)))
        assert not isinstance(app.screen, DiffScreen)
        gate.release.set()
        await settled(app)
