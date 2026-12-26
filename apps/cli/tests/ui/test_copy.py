"""Copying: how the clipboard is reached, what `/copy` and `ctrl+y` take, and `ctrl+c` with text selected."""

from __future__ import annotations

import base64
import os
import re
import stat
from pathlib import Path

import pytest
from engine.testing.fakes import Gate
from sdk.provider import Done, TextDelta, ToolCall, ToolCallEvent
from sdk.tools.base import Preview, ToolResult
from textual.widget import Widget
from textual.widgets import Static
from textual.widgets.text_area import Selection

from src.ui import copy
from src.ui.app import AgentApp
from src.ui.widgets.chat_input import ChatInput
from src.ui.widgets.find_bar import FindInput
from src.ui.widgets.key_hints import KeyHints
from src.ui.widgets.transcript import NoticeEntry, Transcript
from tests.ui.conftest import AppFactory, dialog, dialog_ready, reached, settled, type_and_send, until

real_pbcopy = copy.pbcopy  # taken before the guard replaces it; the guard's `PBCOPY` still keeps it off the clipboard
NASTY = "$(touch pwned) `x` ; \"quoted\" '\x1b]52;c;evil\x07 \x1b[2J\ttab\r\nünïcode\n"


def notices(app: AgentApp) -> list[str]:
    return [n.message for n in app.query(NoticeEntry)]


async def test_the_text_reaches_the_copy_command_on_standard_input_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Bug caught: the text is an argument or goes through a shell, or a failed command counts as a copy.
    script = tmp_path / "fake-pbcopy"
    script.write_text(f'#!/bin/sh\ncat > "{tmp_path}/stdin"\necho "$# $LC_CTYPE" > "{tmp_path}/args"\n')
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(copy, "PBCOPY", str(script))
    await real_pbcopy(NASTY)
    assert (tmp_path / "stdin").read_bytes() == NASTY.encode()
    assert (tmp_path / "args").read_text() == "0 UTF-8\n"
    assert not (tmp_path / "pwned").exists()
    script.write_text("#!/bin/sh\nexit 3\n")
    with pytest.raises(copy.CopyError):
        await real_pbcopy("x")


async def test_over_ssh_and_elsewhere_the_encoded_sequence_is_written_instead(
    make_app: AppFactory, monkeypatch: pytest.MonkeyPatch, clipboard: list[str]
) -> None:
    # Bug caught: pbcopy fills the remote machine's clipboard, or the text can end the sequence.
    assert copy.uses_pbcopy({}, "darwin")
    assert not copy.uses_pbcopy({}, "linux")
    assert not copy.uses_pbcopy({"SSH_TTY": "/dev/ttys0"}, "darwin")
    monkeypatch.setenv("SSH_CONNECTION", "1.2.3.4 5 6.7.8.9 22")
    app = make_app()
    async with app.run_test() as pilot:
        await settled(app)
        written: list[str] = []
        app._terminal_write = written.append
        app._platform = "darwin"
        await app.query_one(Transcript).write_assistant(NASTY)
        await app.query_one(Transcript).end_assistant()
        await type_and_send(pilot, "/copy")
        await until(pilot, lambda: bool(written))
        match = re.fullmatch(r"\x1b\]52;c;([A-Za-z0-9+/=]+)\x07", written[0])
        assert match and base64.b64decode(match[1]).decode() == NASTY
        await until(pilot, lambda: app.query_one(KeyHints).plain.startswith(f"sent {len(NASTY):,} characters"))
        assert not clipboard


async def test_copy_takes_the_last_finished_reply_and_ctrl_y_the_current_entry(
    make_app: AppFactory, clipboard: list[str]
) -> None:
    # Bug caught: the reply still streaming is copied, the rendered text instead of the Markdown, or the label.
    gate = Gate()
    app = make_app([[TextDelta("# Title\n\n**bold** words"), Done(1, 1)], [TextDelta("half"), gate, Done(1, 1)]])
    async with app.run_test(size=(80, 24)) as pilot:
        await settled(app)
        app._platform = "darwin"
        transcript, hints = app.query_one(Transcript), app.query_one(KeyHints)
        await type_and_send(pilot, "first")
        await settled(app)
        await type_and_send(pilot, "second")
        await reached(gate)
        entries = len(transcript.entries())
        await type_and_send(pilot, "/copy")
        await until(pilot, lambda: hints.plain == "copied 23 characters")
        assert clipboard == ["# Title\n\n**bold** words"]
        assert len(transcript.entries()) == entries  # no entry in the conversation
        gate.release.set()
        await settled(app)

        tool = await transcript.add_tool("one", "bash ls")
        await tool.finish(ToolResult("ignored", display="\x1b[31mred\x1b[0m"), None, False)
        await transcript.add_user("fix it", label="/fix (global)")
        await transcript.add_notice("warn", "watch out")
        await pilot.press("ctrl+f")
        for needle, expected in (("red", "bash ls\nred"), ("fix it", "fix it"), ("watch", "watch out")):
            app.query_one("#find-input").value = needle  # ty: ignore[unresolved-attribute]
            await pilot.pause(0.1)
            count = len(clipboard)
            await pilot.press("ctrl+y")
            await until(pilot, lambda count=count: len(clipboard) > count)
            assert clipboard[-1] == expected


async def test_a_copy_that_cannot_be_made_gives_one_notice_and_copies_nothing(
    make_app: AppFactory, monkeypatch: pytest.MonkeyPatch, clipboard: list[str], tmp_path: Path
) -> None:
    # Bug caught: a failure is silent, ends the app, or a huge text is pushed anyway.
    app = make_app()
    async with app.run_test() as pilot:
        await settled(app)
        app._platform = "darwin"
        transcript = app.query_one(Transcript)

        async def one_more(expected: str) -> None:
            before = len(notices(app))
            await type_and_send(pilot, "/copy")
            await until(pilot, lambda: len(notices(app)) > before)
            await pilot.pause(0.1)
            assert notices(app)[before:] == [expected]

        await one_more("nothing to copy: there is no finished reply yet")
        await transcript.write_assistant("é" * (copy.MAX_BYTES // 2 + 1))
        await transcript.end_assistant()
        await one_more("not copied: the text is over 1 MB")
        assert not clipboard

        async def fail(text: str) -> None:
            raise copy.CopyError("the copy command failed")

        monkeypatch.setattr(copy, "pbcopy", fail)
        await transcript.write_assistant("small")
        await transcript.end_assistant()
        await one_more("could not copy: the copy command failed")

        script = tmp_path / "slow-pbcopy"
        script.write_text(f'#!/bin/sh\necho $$ > "{tmp_path}/pid"\nexec sleep 20\n')
        script.chmod(script.stat().st_mode | stat.S_IXUSR)
        monkeypatch.setattr(copy, "pbcopy", real_pbcopy)
        monkeypatch.setattr(copy, "PBCOPY", str(script))
        monkeypatch.setattr(copy, "TIMEOUT", 0.5)
        await one_more("could not copy: the copy command did not finish")
        with pytest.raises(ProcessLookupError):
            os.kill(int((tmp_path / "pid").read_text()), 0)


@pytest.mark.parametrize("where", ["reply", "diff", "box", "dialog"])
async def test_ctrl_c_copies_a_selection_and_only_the_next_one_interrupts_or_quits(
    make_app: AppFactory, clipboard: list[str], tmp_path: Path, where: str
) -> None:
    # Bug caught: ctrl+c with text selected interrupts the turn or quits (a diff gave Textual no selection).
    (tmp_path / "a.txt").write_text("old words\n")
    edit = ToolCallEvent(ToolCall("e1", "edit", {"path": "a.txt", "old_string": "old", "new_string": "needle"}))
    gate = Gate()
    script = [[edit, Done(1, 1)]] if where == "dialog" else [[TextDelta("```\nneedle code\n```"), gate, Done(1, 1)]]
    app = make_app([] if where == "box" else script)
    async with app.run_test(size=(80, 30)) as pilot:
        await settled(app)
        app._platform = "darwin"
        transcript = app.query_one(Transcript)

        async def drag(widget: Widget, row: int) -> None:
            await pilot.mouse_down(widget, offset=(0, row))
            await pilot.hover(widget, offset=(widget.size.width - 1, row))
            await pilot.mouse_up(widget, offset=(widget.size.width - 1, row))
            await pilot.pause()

        if where == "box":
            chat = app.query_one(ChatInput)
            chat.load_text("needle in the box")
            chat.select_all()
        else:
            await type_and_send(pilot, "go")
            if where == "dialog":
                await dialog(pilot)
                preview = app.screen.query_one("#preview", Static)
                await drag(preview, next(n for n, r in enumerate(preview.render_lines(preview.region.reset_offset)) if "needle" in r.text))
            else:
                await reached(gate)
                await pilot.pause(0.2)
                if where == "diff":
                    tool = await transcript.add_tool("x", "edit a.txt")
                    await tool.finish(ToolResult("done"), Preview("diff", "a.txt", "+needle line"), True)
                    await pilot.pause(0.2)
                    await drag(next(w for w in tool.query("Contents > Static").results(Static)), 0)
                else:
                    await drag(app.query_one("MarkdownFence"), 1)

        await pilot.press("ctrl+c")
        await until(pilot, lambda: bool(clipboard))
        assert "needle" in clipboard[0]
        assert app.is_running and (where == "box" or app.port.turn_active)
        if where == "dialog":
            assert dialog_ready(app)
            chat = app.screen_stack[0].query_one(ChatInput)  # a selection behind the dialog does not count
            chat.load_text("keep this")
            chat.select_all()
        await pilot.press("ctrl+c")
        await until(pilot, lambda: not (app.is_running if where == "box" else app.port.turn_active))
        assert len(clipboard) == 1


async def test_crlf_output_is_searched_and_copied_as_shown(make_app: AppFactory) -> None:
    # Bug caught: Rich blanks a CRLF line, so find misses it and a copy has empty lines.
    app = make_app()
    async with app.run_test(size=(80, 24)) as pilot:
        await settled(app)
        transcript = app.query_one(Transcript)
        for preview, output, expected in (
            (None, "alpha\r\nbravo\rCHARLIE\r\n", "alpha\nbravoCHARLIE"),  # a lone \r is not drawn here
            (Preview("diff", "a", "+alpha\r\n+bravo\rCHARLIE\r\n"), "", "+alpha\n+bravo\nCHARLIE"),
            (Preview("content", "a", "alpha\r\nbravo\rCHARLIE\r\n"), "", "alpha\nbravoCHARLIE"),
        ):
            tool = await transcript.add_tool(expected, "bash")
            await tool.finish(ToolResult(output), preview, True)
            await pilot.pause()
            assert tool.copy_text().rstrip("\n") == f"bash\n{expected}"
            assert expected.casefold() in tool.folded()


async def test_ctrl_c_takes_the_boxs_selection_from_anywhere_and_find_selects_nothing_by_itself(
    make_app: AppFactory, clipboard: list[str]
) -> None:
    # Bug caught: with the focus elsewhere ctrl+c quits over a selection, or copies the needle instead.
    app = make_app()
    async with app.run_test(size=(80, 24)) as pilot:
        await settled(app)
        app._platform = "darwin"
        transcript, chat = app.query_one(Transcript), app.query_one(ChatInput)
        await transcript.add_notice("info", "a line")
        chat.load_text("keep this")

        async def copies(expected: str) -> None:
            count = len(clipboard)
            await pilot.press("ctrl+c")
            await until(pilot, lambda: len(clipboard) > count or not app.is_running)
            assert app.is_running and clipboard[count:] == [expected]

        for focus in ("find bar", "conversation"):
            chat.selection = Selection((0, 0), (0, 4))
            if focus == "find bar":
                await pilot.press("ctrl+f")
            else:
                transcript.focus()
            await pilot.pause(0.1)
            await copies("keep")
            assert chat.selection.is_empty, focus
        await pilot.press("ctrl+f", *"line")
        transcript.focus()
        await pilot.pause(0.1)
        await pilot.press("ctrl+f")
        await pilot.pause(0.1)
        needle = app.query_one(FindInput)
        assert app.focused is needle and not needle.selected_text
        needle.select_all()  # on purpose: it copies
        await copies("line")
