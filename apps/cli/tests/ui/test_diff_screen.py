"""The /diff viewer: rows, the lazy diff pane, keys, escaping, and that the input stays usable while it is built."""

from __future__ import annotations

import os
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
from engine.checkpoints.store import CheckpointStore
from engine.turn_diff import DiffItem
from rich.text import Text
from sdk.guardrails.setup import Guardrails
from sdk.provider import Done, TextDelta, ToolCall, ToolCallEvent
from textual.widgets import OptionList, Static

from src.ui.screens.diff import DiffScreen, describe
from src.ui.widgets.chat_input import ChatInput
from src.ui.widgets.transcript import Transcript
from tests.ui.conftest import AppFactory, choose, dialog, settled, type_and_send, until

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def _store(tmp_path: Path) -> CheckpointStore:
    ws = tmp_path.resolve()
    return CheckpointStore(ws, tmp_path.parent / f"{tmp_path.name}-data", Guardrails.off(ws), dict(os.environ))


def _bash(command: str) -> list:
    return [ToolCallEvent(ToolCall("b1", "bash", {"command": command})), Done(1, 1)]


REPLY = [TextDelta("ok"), Done(1, 1)]


async def _turn(pilot, app) -> None:
    await type_and_send(pilot, "go")
    await dialog(pilot)
    await choose(pilot, "once")
    await settled(app)


def _rows(app) -> list[str]:
    picker = app.screen.query_one(OptionList)
    return [str(picker.get_option_at_index(i).prompt) for i in range(picker.option_count)]


def _pane(app) -> str:
    content = app.screen.query_one("#diff", Static).content
    return content.plain if isinstance(content, Text) else str(content)


async def _open(pilot, app) -> None:
    await type_and_send(pilot, "/diff")
    await until(pilot, lambda: isinstance(app.screen, DiffScreen))


async def test_diff_after_a_bang_command_shows_the_file_it_changed(make_app: AppFactory, tmp_path: Path, monkeypatch) -> None:
    # Bug caught: a `!cmd` that changes a file not being an undo step, so /diff reports nothing.
    monkeypatch.setenv("SHELL", "/bin/sh")
    app = make_app([REPLY], checkpoints=_store(tmp_path))
    async with app.run_test() as pilot:
        await settled(app)
        app.query_one(ChatInput).load_text("!echo made > made.txt")
        await pilot.press("enter")
        await settled(app)

        await _open(pilot, app)

        assert _rows(app) == ["A made.txt +1"]


async def test_the_viewer_lists_the_turns_files_and_shows_the_first_diff_then_esc_closes_it(
    make_app: AppFactory, tmp_path: Path
) -> None:
    (tmp_path / "a.py").write_text("one\ntwo\nthree\n")
    (tmp_path / "b.py").write_text("x\ny\n")
    command = "sed -i.bak 's/two/TWO/' a.py && rm a.py.bak && rm b.py && printf 'n1\\nn2\\n' > c.py"
    app = make_app([_bash(command), REPLY], checkpoints=_store(tmp_path))
    async with app.run_test() as pilot:
        await _turn(pilot, app)
        entries_before = len(app.query_one(Transcript).children)

        await _open(pilot, app)

        assert _rows(app) == ["M a.py +1 \u22121", "D b.py \u22122", "A c.py +2"]
        await until(pilot, lambda: "+TWO" in _pane(app))
        assert "-two" in _pane(app)
        assert not app.screen.query("#banner")

        await pilot.press("down")
        await until(pilot, lambda: "-x" in _pane(app))

        await pilot.press("escape")
        await until(pilot, lambda: not isinstance(app.screen, DiffScreen))
        assert len(app.query_one(Transcript).children) == entries_before
        assert app.focused is app.query_one(ChatInput)


def _item(status="M", added=None, removed=None, note=None) -> DiffItem:
    return DiffItem("p.py", status, added, removed, note)


def test_a_row_for_a_path_another_session_also_changed_says_so() -> None:
    # Bug caught: the list hiding the marker, so the user is surprised when /undo skips the file.
    row = describe(replace(_item("M", 1, 0), foreign=True))

    assert row.plain == "M p.py +1 (also changed by another session)"
