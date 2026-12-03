"""The terminal pane and view: a real terminal on a pty, drawn by pyte, typed into through Textual."""

from __future__ import annotations

from core.engine.terminal.manager import TerminalManager
from src.tui.widgets.terminal import MAX_PENDING, TerminalPane, TerminalView, _Tab
from textual import events
from textual.app import App, ComposeResult
from textual.pilot import Pilot

from tests.tui.conftest import until


class Host(App[None]):
    def __init__(self, manager: TerminalManager) -> None:
        super().__init__()
        self.manager = manager

    def compose(self) -> ComposeResult:
        yield TerminalPane(self.manager)


async def open_pane(app: Host, pilot: Pilot, name: str) -> TerminalView:
    """Show the pane and wait until the tab for `name` has its view."""
    pane = app.query_one(TerminalPane)
    pane.display = True

    def mounted() -> bool:
        view = pane.view(name)
        return view is not None and view.is_attached

    await until(pilot, mounted)
    view = pane.view(name)
    assert view is not None
    return view


def screen_text(view: TerminalView) -> str:
    return "\n".join(line.rstrip() for line in view.emulator.display)






async def test_pasted_text_is_sent_with_newlines_as_enter(terminal_manager: TerminalManager) -> None:
    app = Host(terminal_manager)
    async with app.run_test() as pilot:
        terminal = terminal_manager.start("cat", "cat")
        view = await open_pane(app, pilot, "cat")
        view.focus()
        await pilot.pause()

        view.post_message(events.Paste("one\ntwo"))

        # the tty echoes both lines and `cat` repeats the first: the newline was taken as Enter
        await until(pilot, lambda: "".join(terminal.buffer.tail(5)).count("one") == 2)
        assert "two" in "".join(terminal.buffer.tail(5))






async def test_escape_and_control_characters_are_removed_from_pasted_text(terminal_manager: TerminalManager) -> None:
    app = Host(terminal_manager)
    async with app.run_test() as pilot:
        terminal = terminal_manager.start("p", r"printf '\033[?2004h'; stty raw -echo; cat -v")
        view = await open_pane(app, pilot, "p")
        view.focus()
        await until(pilot, lambda: view.emulator.bracketed_paste)

        # an Escape would end the bracketed paste early ("\x1b[201~") and run what follows as typed
        view.post_message(events.Paste("a\x1b[201~b\x07c\x7fd\x00e\te\nf\r\ng\x9bh"))

        await until(pilot, lambda: any("^[[201~" in line for line in terminal.buffer.tail(5)))
        shown = "\n".join(terminal.buffer.tail(10))
        assert "^[[200~a[201~bcde\te\nf\ngh^[[201~" in shown  # the markers are the only escapes






async def test_views_not_yet_mounted_stop_listening_when_the_pane_goes_away(terminal_manager: TerminalManager) -> None:
    app = Host(terminal_manager)
    terminal = terminal_manager.start("p", "sleep 30")
    async with app.run_test() as pilot:
        pane = app.query_one(TerminalPane)
        await open_pane(app, pilot, "p")
        pane._tabs["q"] = _Tab(TerminalView(terminal), "terminal-x")  # created, never mounted
        assert len(terminal._subscribers) == 2

        await pane.remove()

    assert terminal._subscribers == []




def _drain_all(view: TerminalView) -> None:
    while view.pending:
        view._drain(budget=60)


async def _skipping_view(pilot: Pilot, app: Host, terminal_manager: TerminalManager) -> TerminalView:
    terminal_manager.start("p", "sleep 30")
    view = await open_pane(app, pilot, "p")
    await pilot.pause()
    view._pending.clear()
    view._waiting = 0
    return view




async def test_after_skipping_output_the_colour_and_charset_start_afresh(terminal_manager: TerminalManager) -> None:
    app = Host(terminal_manager)
    async with app.run_test() as pilot:
        view = await _skipping_view(pilot, app, terminal_manager)
        view._stream.feed(b"\x1b[1;31m\x1b%@\x1b)0\x0e")  # bold red; ISO 8859-1 mode, the line-drawing charset shifted in
        assert view.emulator.cursor.attrs.fg == "red" and view.emulator.charset == 1

        view._feed(b"x" * (MAX_PENDING - 10))
        view._feed(b"\r\nplain" + b"y" * 20)

        _drain_all(view)

        attrs = view.emulator.cursor.attrs
        assert attrs.fg == "default" and not attrs.bold
        assert view.emulator.charset == 0
        assert "plain" in screen_text(view)  # not drawn with line-drawing glyphs
