"""Drawing a terminal screen as Textual strips: colors, attributes, the cursor, wide characters."""

from __future__ import annotations

import pyte
from textual.strip import Strip

from src.terminal.terminal_render import line_strip, screen_strips
from src.terminal.terminal_screen import TerminalScreen


def make(text: str, cols: int = 20, rows: int = 3) -> TerminalScreen:
    screen = TerminalScreen(cols, rows)
    pyte.ByteStream(screen).feed(text.encode())
    return screen


def strips(text: str, *, cursor: bool = False, cols: int = 20, rows: int = 3) -> list[Strip]:
    return screen_strips(make(text, cols, rows), cursor=cursor)


def plain(strip: Strip) -> str:
    return "".join(segment.text for segment in strip)


def test_a_row_outside_the_screen_is_blank() -> None:
    screen = make("x", cols=5, rows=2)

    assert plain(line_strip(screen, 7, cursor=False)) == " " * 5
