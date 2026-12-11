"""The emulator screen: what pyte lacks (the alternate screen) and the modes the pane needs to read."""

from __future__ import annotations

import pyte

from src.terminal.terminal_screen import TerminalScreen


def feed(screen: pyte.Screen, text: str) -> None:
    pyte.ByteStream(screen).feed(text.encode())


def rows(screen: pyte.Screen) -> list[str]:
    return [line.rstrip() for line in screen.display]


def test_a_full_reset_leaves_the_alternate_screen() -> None:
    screen = TerminalScreen(20, 3)
    feed(screen, "keep\x1b[?1049hother")

    feed(screen, "\x1bc")

    assert rows(screen) == ["", "", ""]
    feed(screen, "new\x1b[?1049l")
    assert rows(screen)[0] == "new"


def test_a_hidden_cursor_stays_hidden_across_the_alternate_screen_in_both_directions() -> None:
    screen = TerminalScreen(20, 3)

    feed(screen, "\x1b[?25l\x1b[?1049h")
    assert screen.cursor.hidden
    feed(screen, "\x1b[?25h\x1b[?1049l")  # shown while in the alternate screen
    assert not screen.cursor.hidden

    feed(screen, "\x1b[?1049h\x1b[?25l\x1b[?1049l")  # hidden in the alternate screen
    assert screen.cursor.hidden
