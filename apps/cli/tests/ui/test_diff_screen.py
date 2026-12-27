"""The /diff viewer: rows, the lazy diff pane, keys, escaping, and that the input stays usable while it is built."""

from __future__ import annotations

import asyncio
import os
import re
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
from sdk.guardrails.setup import Guardrails
from sdk.provider import Done, TextDelta, ToolCall, ToolCallEvent
from textual.widgets import Label, OptionList

from src.ui.app import AgentApp
from src.ui.remote import RemotePort
from src.ui.screens.diff import DiffScreen, describe
from src.ui.widgets.chat_input import ChatInput
from src.ui.widgets.diff_pane import DiffPane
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
    signs = {"add": "+", "del": "-", "ctx": " "}
    return "\n".join(signs.get(line.kind, "") + line.text for line in app.screen.query_one(DiffPane).lines)


def _drawn(app) -> list[str]:
    """The rows of the diff pane that are on screen."""
    pane = app.screen.query_one(DiffPane)
    height = pane.scrollable_content_region.height
    return [pane.render_line(y).text[1:].rstrip() for y in range(height)]  # without the blank column on the left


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
        hint = "Up/Down file \u00b7 d source \u00b7 b list \u00b7 v view \u00b7 ]/[ change \u00b7 Esc or q close"
        assert _label(app, "hint") == hint and len(hint) <= 78  # the line's padding is 2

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
        await pilot.resize_terminal(200, 30)  # wide enough for side by side: that only ends the note about the width
        await pilot.pause()
        assert _label(app, "note") == "Uncommitted changes need a git repository"
        assert (_label(app, "source"), _rows(app)) == ("Last turn \u00b7 1 file", ["A c.txt +1"])


async def test_a_shared_session_shows_the_last_turn_only(serve, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: `d` asking a daemon that has no such request, a hint for a key that does nothing, or a `--shared`
    # answer (which arrives over the wire) drawn without the new layout.
    served = await serve()
    port = RemotePort(served.socket, served.workspace, client_id="A")

    async def last_turn() -> TurnDiff:
        return _change_set("turn.py")

    asked: list[str] = []
    monkeypatch.setattr(port, "diff_list", last_turn)

    async def load(diff: ChangeSet, item: DiffItem) -> FileDiff:
        return FileDiff(item, (f"content of {item.path}",), ("--- a/turn.py", "+++ b/turn.py", "@@ -7 +7 @@", "-a", "+b"), 0)

    monkeypatch.setattr(port, "diff_file", load)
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
        assert _label(app, "hint") == "Up/Down file \u00b7 b list \u00b7 v view \u00b7 ]/[ change \u00b7 Esc or q close"
        assert _drawn(app)[4:6] == ["  7     - a", "      7 + b"]
        await pilot.press("b")
        await until(pilot, lambda: _label(app, "source") == "Last turn \u00b7 1 file \u00b7 turn.py")


# --- the layout --------------------------------------------------------------------------------------------------


def _viewer(*lines: str, path: str = "p.py", turn: TurnDiff | None = None) -> DiffScreen:
    """The viewer of one file whose diff is `lines`, after the two header lines."""

    async def load(diff: ChangeSet, item: DiffItem) -> FileDiff:
        return FileDiff(item, (), (f"--- a/{item.path}", f"+++ b/{item.path}", *lines), 0)

    return DiffScreen(turn or _change_set(path), load)


async def _shows(pilot, app, screen: DiffScreen, text: str) -> DiffPane:
    await app.push_screen(screen)
    await until(pilot, lambda: bool(screen.query(DiffPane)) and any(text in row for row in _drawn(app)))
    return screen.query_one(DiffPane)


@pytest.mark.parametrize(
    ("width", "side", "expected"),
    [
        pytest.param(100, 0, "keep\tone\nold {long}\nnew two", id="unified"),
        pytest.param(200, 0, "keep\tone\nold {long}\nkeep three", id="side by side, old"),
        pytest.param(200, 1, "keep\tone\nnew two\nkeep three", id="side by side, new"),
    ],
)
async def test_copied_text_has_no_numbers_and_only_the_side_it_started_on(
    width: int, side: int, expected: str, make_app: AppFactory, clipboard: list[str]
) -> None:
    # Bug caught: numbers, signs or the other side in the copy, a wrapped line split in two, a tab copied as spaces.
    long = "o" * 150
    screen = _viewer("@@ -10,3 +10,3 @@", " keep\tone", f"-old {long}", "+new two", " keep three")
    app = make_app([])
    async with app.run_test(size=(width, 30)) as pilot:
        app._platform = "darwin"
        pane = await _shows(pilot, app, screen, "keep three")
        drawn = _drawn(app)
        rows = [n for n, row in enumerate(drawn) if "keep" in row or "new two" in row]
        first, last = rows[0], rows[1] if width == 100 else rows[-1]
        second_side = drawn[first].index("\u2502") + 2 if "\u2502" in drawn[first] else 0
        start = (drawn[first].index("keep", second_side if side else 0) + 1, first)  # +1: the blank column
        # past the content is the scrollbar, another widget
        right = pane.scrollable_content_region.width - 1 if side or width == 100 else drawn[first].index("\u2502")

        await pilot.mouse_down(pane, offset=start)
        await pilot.hover(pane, offset=(right, last))
        await pilot.mouse_up(pane, offset=(right, last))
        await pilot.press("ctrl+c")

        await until(pilot, lambda: bool(clipboard))
        assert clipboard == [expected.format(long=long)]

        await pilot.mouse_down(pane, offset=start)
        await pilot.hover(pane, offset=(right, last))
        await pilot.mouse_up(pane, offset=(right, last))
        await pilot.pause()
        chosen = screen.get_component_rich_style("screen--selection").bgcolor
        marked = [
            segment.text
            for y in range(pane.scrollable_content_region.height)
            for segment in pane.render_line(y)
            if segment.style is not None and segment.style.bgcolor == chosen
        ]
        assert "".join(marked) == expected.format(long=long).replace("\n", "").replace("\t", "    ")


async def test_the_top_line_stays_on_screen_through_v_b_and_a_resize(make_app: AppFactory) -> None:
    # Bug caught: a new layout keeping the row number, which shows another part of the diff.
    screen = _viewer("@@ -1,300 +1,300 @@", *(f" L{n} " + "w" * (n * 37 % 190) for n in range(300)))
    app = make_app([])
    async with app.run_test(size=(200, 40)) as pilot:
        pane = await _shows(pilot, app, screen, "L1 ")
        y = 120
        pane.scroll_to(y=y, animate=False)
        while not (found := re.search(r"L\d+ ", _drawn(app)[0])):
            y += 1
            pane.scroll_to(y=y, animate=False)
        top = found[0]

        for change in ("v", "b", "narrow", "wide"):
            width = pane.size.width
            if change in ("v", "b"):
                await pilot.press(change)
            else:
                await pilot.resize_terminal(*((80, 24) if change == "narrow" else (200, 40)))
            await until(pilot, lambda change=change, width=width: change == "v" or pane.size.width != width)
            await pilot.pause()
            assert any(top in row for row in _drawn(app)), change


async def test_side_by_side_from_120_columns_and_v_holds_until_the_app_closes(make_app: AppFactory) -> None:
    # Bug caught: the rule off by one, numbers that don't match the files, a choice forgotten with the viewer.
    lines = ("@@ -119,2 +119,4 @@", " a", "+b1", "+b2", " c")
    app = make_app([])
    async with app.run_test(size=(163, 30)) as pilot:
        pane = await _shows(pilot, app, _viewer(*lines), "b1")
        assert pane.scrollable_content_region.width - 2 == 119  # a blank column on each side
        assert _drawn(app)[3:7] == ["119 119   a", "    120 + b1", "    121 + b2", "120 122   c"]

        await pilot.resize_terminal(164, 30)
        await until(pilot, lambda: "\u2502" in _drawn(app)[3])
        assert pane.scrollable_content_region.width - 2 == 120
        assert [row.split("\u2502") for row in _drawn(app)[3:5]] == [
            ["119   a".ljust(58) + " ", " 119   a"],
            [" " * 59, " 120 + b1"],
        ]
        await pilot.press("v")
        await until(pilot, lambda: _drawn(app)[3] == "119 119   a")
        await pilot.press("escape")
        await _shows(pilot, app, _viewer(*lines), "b1")
        assert _drawn(app)[3] == "119 119   a"
        await pilot.press("v")
        await until(pilot, lambda: "\u2502" in _drawn(app)[3])

        await pilot.resize_terminal(100, 30)
        await until(pilot, lambda: "\u2502" not in _drawn(app)[3])
        assert _label(app, "note") == ""
        await pilot.press("v")
        await until(pilot, lambda: _label(app, "note") == "Side by side needs a 120-column diff pane")
        assert "\u2502" not in _drawn(app)[3]
        await pilot.press("b")
        await until(pilot, lambda: _label(app, "note") == "")
        await pilot.press("v")
        await until(pilot, lambda: _label(app, "note") != "")
        await pilot.resize_terminal(200, 30)
        await until(pilot, lambda: _label(app, "note") == "")


def _two_files() -> TurnDiff:
    items = (DiffItem("first.py", "M", 1, 1), DiffItem("src/[b]second.py", "M", 1, 1))
    return TurnDiff(items, 2, False, None, Path("/w"), UndoTurn(0, ""))


async def test_brackets_visit_each_change_and_stop_at_the_ends(make_app: AppFactory) -> None:
    # Bug caught: a jump that skips a change, wraps around, or forgets that the user scrolled in between.
    between = [f" same {n}" for n in range(40)]
    screen = _viewer("@@ -1 +1 @@", *between, "+one", *between, "-two", "+TWO", *between, "+three", *between)
    app = make_app([])
    async with app.run_test(size=(100, 30)) as pilot:
        pane = await _shows(pilot, app, screen, "same 0")
        for key, word in (("]", "one"), ("]", "two"), ("]", "three"), ("]", "three"), ("[", "two"), ("[", "one"), ("[", "one")):
            await pilot.press(key)
            await pilot.pause()
            assert _drawn(app)[0].endswith(word), (key, word)
        await pilot.press("end")
        await pilot.press("[")
        await until(pilot, lambda: _drawn(app)[0].endswith("three"))
        await pilot.press("k", "]")
        await until(pilot, lambda: _drawn(app)[0].endswith("three"))
        assert pane.scroll_offset.y > 0

        await pilot.press("escape")
        before = [f" same {n}" for n in range(60)]
        screen = _viewer("@@ -1 +1 @@", *before[:30], "+first", *before[30:], "+A", " x", " y", "+B", " z")
        pane = await _shows(pilot, app, screen, "same 0")
        for keys in (("end", "["), ("end", "]", "]", "[")):  # both changes near the end are on the last screen
            await pilot.press("home", *keys)
            await pilot.pause()
            assert _drawn(app)[0].endswith("first"), keys
        await pilot.press("end", "]")
        await pilot.pause()
        assert pane.scroll_offset.y == pane.max_scroll_y


@pytest.mark.parametrize("focus", ["list", "pane"])
async def test_j_k_home_and_end_move_the_diff_and_not_the_list(focus: str, make_app: AppFactory) -> None:
    # Bug caught: the list taking Home and End for itself when it has the focus.
    screen = _viewer("@@ -1 +1 @@", *(f" same {n}" for n in range(100)), turn=_two_files())
    app = make_app([])
    async with app.run_test(size=(100, 30)) as pilot:
        pane = await _shows(pilot, app, screen, "same 0")
        files = screen.query_one(OptionList)
        if focus == "pane":
            await pilot.press("tab")
        assert app.focused is (files if focus == "list" else pane)

        for key, at in (("j", 1), ("j", 2), ("k", 1), ("end", pane.max_scroll_y), ("home", 0)):
            await pilot.press(key)
            await until(pilot, lambda at=at: pane.scroll_offset.y == at)
        assert pane.max_scroll_y > 2 and files.highlighted == 0


async def test_with_the_list_hidden_up_and_down_change_files_and_the_header_names_the_file(make_app: AppFactory) -> None:
    # Bug caught: no way to tell or change the file without the list, or a highlight on a disabled last row.
    git = RepoGit("git", Path("/w"), Path("/w/.git/index"))
    path = "deep/" * 30 + "name.py"

    async def read() -> Uncommitted:
        return Uncommitted((DiffItem(path, "M", 1, 0),), 0, False, git, Path("/w"), {})

    async def load(diff: ChangeSet, item: DiffItem) -> FileDiff:
        return FileDiff(item, (f"content of {item.path}",), (), 0)

    app = make_app([])
    async with app.run_test(size=(80, 24)) as pilot:
        screen = DiffScreen(_two_files(), load, read_uncommitted=read)
        await _shows(pilot, app, screen, "content of first.py")
        files = screen.query_one(OptionList)
        await pilot.press("b")
        await until(pilot, lambda: not files.display and app.focused is screen.query_one(DiffPane))
        assert _label(app, "source") == "Last turn \u00b7 4 files \u00b7 first.py"

        for key, name in (("down", "src/[b]second.py"), ("down", "first.py"), ("up", "src/[b]second.py")):
            await pilot.press(key)
            await until(pilot, lambda name=name: f"content of {name}" in _pane(app))
            assert _label(app, "source") == f"Last turn \u00b7 4 files \u00b7 {name}"

        await pilot.press("d")
        await until(pilot, lambda: _label(app, "source").endswith("name.py"))
        header = _label(app, "source")
        assert header.startswith("Uncommitted \u00b7 1 file \u00b7 \u2026/deep/") and len(header) <= 78
        await pilot.press("b")
        await until(pilot, lambda: files.display and app.focused is files)
        assert _label(app, "source") == "Uncommitted \u00b7 1 file"


@pytest.mark.parametrize("size", [(80, 24), (200, 50)])
async def test_the_list_is_narrow_and_a_long_path_keeps_its_file_name(size: tuple[int, int], make_app: AppFactory) -> None:
    # Bug caught: a list that eats the diff's room, or a row whose end (the file name) is cut off.
    path = "apps/cli/src/ui/screens/a/rather/deeply/nested/folder/of/the/viewer/diff.py"
    app = make_app([])
    async with app.run_test(size=size) as pilot:
        screen = _viewer("@@ -1 +1 @@", " x", path=path)
        await _shows(pilot, app, screen, "x")
        files = screen.query_one(OptionList)

        assert files.outer_size.width == min(40, size[0] * 3 // 10)
        row = files.render_line(0).text.strip()
        assert row.startswith("M \u2026/") and row.endswith("diff.py +1 \u22121")
        assert _rows(app) == [f"M {path} +1 \u22121"]


def _replaced(count: int) -> tuple[str, ...]:
    """`count` removed lines and as many added ones."""
    return (f"@@ -1,{count} +1,{count} @@", *(f"-o{n:03}" for n in range(count)), *(f"+n{n:03}" for n in range(count)))


async def _drag(pilot, pane: DiffPane, start: tuple[int, int], end: tuple[int, int]) -> str | None:
    pilot.app.screen.clear_selection()
    await pilot.mouse_down(pane, offset=start)
    await pilot.hover(pane, offset=end)
    await pilot.mouse_up(pane, offset=end)
    await pilot.pause()
    return pilot.app.screen.get_selected_text()


@pytest.mark.parametrize("width", [100, 200], ids=["unified", "side by side"])
async def test_a_drag_from_or_to_the_first_column_of_a_scrolled_pane_takes_only_what_it_covers(
    width: int, make_app: AppFactory
) -> None:
    # Bug caught: a position left of the text read as a row of the screen, not of the diff, so the copy starts far above.
    app = make_app([])
    async with app.run_test(size=(width, 30)) as pilot:
        pane = await _shows(pilot, app, _viewer(*_replaced(100)), "o000")
        pane.scroll_to(y=50, animate=False)
        await pilot.pause()
        first, middle, last = (re.findall(r"o\d{3}", row)[0] for row in _drawn(app)[3:6])

        assert await _drag(pilot, pane, (0, 3), (40, 5)) == f"{first}\n{middle}\n{last}"
        assert await _drag(pilot, pane, (40, 5), (0, 3)) == f"{first}\n{middle}\n{last}"
        assert await _drag(pilot, pane, (40, 3), (0, 5)) == f"\n{middle}"
        if pane.split:
            right = _drawn(app)[3].index("\u2502") + 3
            assert "n" in (await _drag(pilot, pane, (right, 3), (right + 20, 5)) or "")
            assert await _drag(pilot, pane, (0, 3), (40, 5)) == f"{first}\n{middle}\n{last}"


async def test_a_changed_block_taller_than_the_screen_keeps_the_line_at_the_top(make_app: AppFactory) -> None:
    # Bug caught: side by side pairs the line with an old one, and the way back then starts at that one.
    lines = (
        "@@ -1,120 +1,120 @@",
        *(f" c{n}" for n in range(20)),
        *(f"-old{n:02}" for n in range(40)),
        *(f"+new{n:02}" for n in range(40)),
        *(f" d{n}" for n in range(60)),
    )
    app = make_app([])
    async with app.run_test(size=(200, 30)) as pilot:
        pane = await _shows(pilot, app, _viewer(*lines), "c0")
        await pilot.press("v")
        await until(pilot, lambda: not pane.split)
        for y in range(pane.max_scroll_y + 1):
            pane.scroll_to(y=y, animate=False)
            if "new10" in _drawn(app)[0]:
                break

        for change in ("v", "v", "v", 100, 200, 100):
            if change == "v":
                await pilot.press("v")
            else:
                await pilot.resize_terminal(change, 30)
            await pilot.pause()
            await pilot.pause()
            assert "new10" in _drawn(app)[0], change


async def test_a_selection_does_not_outlive_the_rows_it_was_made_on(make_app: AppFactory) -> None:
    # Bug caught: ctrl+c after `v` or on the next file copying whatever now sits at the old rows and columns.
    screen = _viewer(*_replaced(10), turn=_two_files())
    app = make_app([])
    async with app.run_test(size=(200, 30)) as pilot:
        pane = await _shows(pilot, app, screen, "o000")
        for key in ("v", "down"):
            assert await _drag(pilot, pane, (0, 3), (40, 5))
            screen.query_one(OptionList).focus()  # the drag gave the pane the focus
            split, lines = pane.split, pane.lines
            await pilot.press(key)
            await until(pilot, lambda s=split, old=lines: pane.split != s or (pane.lines is not old and len(pane.lines) > 1))
            assert app.screen.get_selected_text() is None, key
