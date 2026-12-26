"""The /diff viewer: rows, the lazy diff pane, keys, escaping, and that the input stays usable while it is built."""

from __future__ import annotations

import asyncio
import os
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
from engine.checkpoints.store import CheckpointStore
from engine.session import sessions_root
from engine.testing.daemon import data_home, serve
from engine.turn_diff import ChangeSet, DiffItem, FileDiff, TurnDiff
from engine.uncommitted import RepoGit, Uncommitted
from engine.undo import UndoTurn
from rich.text import Text
from sdk.guardrails.setup import Guardrails
from sdk.provider import Done, TextDelta, ToolCall, ToolCallEvent
from textual.widgets import Label, OptionList, Static

from src.ui.app import AgentApp
from src.ui.remote import RemotePort
from src.ui.screens.diff import DiffScreen, describe
from src.ui.widgets.chat_input import ChatInput
from src.ui.widgets.transcript import Transcript
from tests.ui.conftest import AppFactory, choose, dialog, settled, type_and_send, until

__all__ = ["data_home", "serve"]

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


# --- the second source: uncommitted changes ----------------------------------------------------------------------


def _label(app, name: str) -> str:
    label = app.screen.query_one(f"#{name}", Label)
    return str(label.content) if label.display else ""


async def _bang(pilot, app, command: str) -> None:
    app.query_one(ChatInput).load_text(command)
    await pilot.press("enter")
    await settled(app)


async def test_d_switches_between_the_last_turn_and_uncommitted_and_leaves_no_trace(
    make_app: AppFactory, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: a list kept from the first visit, a file of the other source in the pane, a record in the session.
    monkeypatch.setenv("SHELL", "/bin/sh")
    app = make_app([REPLY], checkpoints=_store(repo))
    async with app.run_test(size=(80, 24)) as pilot:
        await settled(app)
        await _bang(pilot, app, "!echo turn > '[b]c.txt'")
        (repo / "a.py").write_text("one\nTWO\n")

        def record() -> tuple[int, list[bytes]]:
            return len(app.agent.history), [f.read_bytes() for f in sorted(sessions_root(None).rglob("*.jsonl"))]

        before = record()
        await _open(pilot, app)
        assert (_label(app, "source"), _rows(app)) == ("Last turn \u00b7 1 file", ["A [b]c.txt +1"])
        assert "d source" in _label(app, "hint") and len(_label(app, "hint")) <= 78  # the line's padding is 2

        await pilot.press("d")
        await until(pilot, lambda: _label(app, "source") == "Uncommitted \u00b7 2 files")
        assert _rows(app) == ["A [b]c.txt +1", "M a.py +1 \u22121"]
        await pilot.press("down")
        await until(pilot, lambda: "+TWO" in _pane(app))

        await pilot.press("d")
        assert (_label(app, "source"), _rows(app)) == ("Last turn \u00b7 1 file", ["A [b]c.txt +1"])
        await until(pilot, lambda: "+turn" in _pane(app))

        (repo / "a.py").write_text("one\ntwo\nthree\n")
        (repo / "[b]c.txt").unlink()
        await pilot.press("d")
        await until(pilot, lambda: _rows(app) == ["M a.py +1"])
        await until(pilot, lambda: "+three" in _pane(app))

        (repo / "a.py").write_text("one\ntwo\n")
        await pilot.press("d", "d")
        await until(pilot, lambda: _label(app, "source") == "Uncommitted \u00b7 0 files")
        await until(pilot, lambda: "No uncommitted changes" in _pane(app))
        await pilot.press("escape")
        await until(pilot, lambda: not isinstance(app.screen, DiffScreen))
        assert record() == before


def _change_set(path: str) -> TurnDiff:
    return TurnDiff((DiffItem(path, "M", 1, 1),), 0, True, None, Path("/w"), UndoTurn(0, ""))


async def _load(diff: ChangeSet, item: DiffItem) -> FileDiff:
    return FileDiff(item, (f"content of {item.path}",), (), 0)


@pytest.mark.parametrize("key", ["d", "escape"])
async def test_a_slow_load_answers_keys_and_its_late_result_changes_nothing(key: str, make_app: AppFactory) -> None:
    # Bug caught: the viewer stuck while git runs, or a load that was given up replacing what is on screen.
    gate, started = asyncio.Event(), asyncio.Event()
    cancelled = []

    async def slow() -> Uncommitted:
        started.set()
        try:
            await gate.wait()
        except asyncio.CancelledError:
            cancelled.append(True)  # git was told to stop, and answers all the same
        return _change_set("late.py")  # ty: ignore[invalid-return-type]

    app = make_app([])
    async with app.run_test() as pilot:
        screen = DiffScreen(_change_set("turn.py"), _load, read_uncommitted=slow)
        await app.push_screen(screen)
        await until(pilot, lambda: "content of turn.py" in _pane(app))
        await pilot.press("d")
        await started.wait()
        assert _label(app, "source") == "Uncommitted \u00b7 loading\u2026" and _rows(app) == ["M turn.py +1 \u22121"]

        await pilot.press(key)
        await until(pilot, lambda: bool(cancelled))
        gate.set()
        await pilot.pause(0.1)

        if key == "escape":
            assert app.screen is not screen
        else:
            assert (_label(app, "source"), _rows(app)) == ("Last turn \u00b7 1 file", ["M turn.py +1 \u22121"])
            assert "content of turn.py" in _pane(app) and _label(app, "banner")


async def test_files_that_were_not_compared_are_counted_apart_from_the_changed_ones(make_app: AppFactory) -> None:
    # Bug caught: a read cut short by its time limit that looks complete, or says that nothing changed.
    git = RepoGit("git", Path("/w"), Path("/w/.git/index"))
    app = make_app([])
    async with app.run_test() as pilot:
        for items, more, unchecked, rows, count in (
            ((_item("M", 1, 0),), 2, 3, ["M p.py +1", "and 2 more files", "3 files not checked"], "3 files"),
            ((), 0, 1, ["1 file not checked"], "0 files"),
        ):
            found = Uncommitted(items, more, False, git, Path("/w"), {}, unchecked)
            await app.push_screen(DiffScreen(None, _load, uncommitted=found))
            await pilot.pause()
            assert (_rows(app), _label(app, "source")) == (rows, f"Uncommitted \u00b7 {count}")
            assert app.screen.query_one(OptionList).get_option_at_index(len(rows) - 1).disabled
            pane = "content of p.py" if items else "No changes in the files that were checked"
            await until(pilot, lambda text=pane: text in _pane(app))
            await pilot.press("escape")


async def test_without_a_repository_d_says_why_and_the_last_turn_stays(
    make_app: AppFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: an empty list, or an error in the app, where there is nothing to compare with.
    monkeypatch.setenv("SHELL", "/bin/sh")
    app = make_app([REPLY], checkpoints=_store(tmp_path))
    async with app.run_test() as pilot:
        await settled(app)
        await _bang(pilot, app, "!echo x > c.txt")
        await _open(pilot, app)

        await pilot.press("d")

        await until(pilot, lambda: _label(app, "note") == "Uncommitted changes need a git repository")
        assert (_label(app, "source"), _rows(app)) == ("Last turn \u00b7 1 file", ["A c.txt +1"])


async def test_a_shared_session_shows_the_last_turn_only(serve, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: `d` asking a daemon that has no such request, or a hint for a key that does nothing.
    served = await serve()
    port = RemotePort(served.socket, served.workspace, client_id="A")

    async def last_turn() -> TurnDiff:
        return _change_set("turn.py")

    asked: list[str] = []
    monkeypatch.setattr(port, "diff_list", last_turn)
    monkeypatch.setattr(port, "diff_file", _load)
    app = AgentApp(port)
    async with app.run_test() as pilot:
        await until(pilot, lambda: bool(port.session_id) and not port.switching)
        await _open(pilot, app)
        await until(pilot, lambda: "content of turn.py" in _pane(app))
        real = port._http()._call

        async def recording(method: str, path: str, **kwargs):
            asked.append(path)
            return await real(method, path, **kwargs)

        monkeypatch.setattr(port._http(), "_call", recording)
        await pilot.press("d")
        await pilot.pause(0.1)

        assert (_label(app, "source"), _rows(app)) == ("Last turn \u00b7 1 file", ["M turn.py +1 \u22121"])
        assert "source" not in _label(app, "hint") and _label(app, "note") == "" and asked == []
