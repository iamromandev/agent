"""The diff pane of `/diff`: draws only the rows on screen, unified or side by side, with line numbers that a selection
never copies. It keeps the same line on screen when its width or view changes.

Everything it draws or copies is the escaped text of `numbered_lines` (or of a message), never markup."""

from __future__ import annotations

from collections.abc import Sequence

from engine.turn_diff import FileDiff, LineKind, NumberedLine, numbered_lines
from rich.segment import Segment
from rich.style import Style
from textual import events
from textual.geometry import Size
from textual.message import Message
from textual.scroll_view import ScrollView
from textual.selection import Selection
from textual.strip import Strip

from src.ui.diff_rows import (
    SEPARATOR,
    Cell,
    Row,
    change_starts,
    number_width,
    source_index,
    spans,
    split_rows,
    unified_rows,
)
from src.ui.styles import DIM, PLAIN, palette

SPLIT_WIDTH = 120  # a narrower pane is always unified


def line_styles() -> dict[LineKind, Style]:
    p = palette()
    return {"add": p.ok, "del": p.error, "hunk": DIM, "meta": DIM, "ctx": PLAIN}


class DiffPane(ScrollView, can_focus=True):
    # No padding: Textual takes a position left of the content for a row of the screen, not of the content, so a drag
    # there would select from the wrong line. The blank column on each side is drawn with the rows instead.
    DEFAULT_CSS = """
    DiffPane { width: 1fr; padding: 0; overflow-x: hidden; overflow-y: scroll; }
    """

    class Widened(Message):
        """The pane was laid out wide enough for side by side."""

    def __init__(self, *, id: str | None = None) -> None:
        super().__init__(id=id)
        self.lines: Sequence[NumberedLine] = ()
        self.split = False  # the view on screen
        self._choice: bool | None = None  # what the user asked for; None: by width
        self._message: Style | None = None  # `lines` are one message, not a diff
        self._rows: list[Row] = []
        self._row_of: dict[int, int] = {}  # line -> its first row
        self._digits = 0
        self._width = 0  # the rows are wrapped for it
        self._changes: list[int] = []
        self._anchor: tuple[int, int] | None = None  # the line kept at the top, and the row that put it on
        self._side = 0  # where the selection started, side by side

    # what it shows

    def show(self, file_diff: FileDiff) -> None:
        lines = numbered_lines(file_diff)
        if lines:
            self._replace(lines, None)
        else:
            self.show_message("(no content changes)", DIM)

    def show_message(self, text: str, style: Style) -> None:
        """One line about the diff instead of one; `text` is already safe to show."""
        self._replace([NumberedLine(text, "meta", None, None)], style)

    def _replace(self, lines: Sequence[NumberedLine], message: Style | None) -> None:
        self.lines, self._message = lines, message
        self._digits = number_width(lines)
        self._changes = change_starts(lines)
        self._rows, self._width, self._anchor = [], 0, None
        self.scroll_to(y=0, animate=False, force=True)
        self._lay_out()

    def set_split(self, choice: bool | None) -> None:
        """Side by side or unified as asked, where the pane is wide enough for two sides; None decides by width."""
        self._choice = choice
        self._lay_out()

    def on_resize(self) -> None:
        self._lay_out()

    @property
    def text_width(self) -> int:
        """The cells the rows are wrapped for: all but a blank column on each side."""
        return self.scrollable_content_region.width - 2

    def _lay_out(self) -> None:
        """Wrap the lines again if the width or the view changed, with the line at the top kept there."""
        width = self.text_width
        if width <= 0:
            return
        if width >= SPLIT_WIDTH:
            self.post_message(self.Widened())
        split = self._message is None and width >= SPLIT_WIDTH and self._choice is not False
        if (width, split) == (self._width, self.split) and self._rows:
            return
        top = int(self.scroll_offset.y)
        if self._anchor is not None and self._anchor[1] == top:  # not scrolled since: the same line, not the one a
            anchor = self._anchor[0]  # pair of this layout starts with
        else:
            anchor = self._rows[top].line if top < len(self._rows) else 0
        self._width, self.split = width, split
        self._rows = (split_rows if split else unified_rows)(self.lines, width)
        self._row_of = {}
        for y, row in enumerate(self._rows):
            for cell in row.cells:
                if cell is not None:
                    self._row_of.setdefault(cell.line, y)
        if self.is_attached and self in self.screen.selections:  # its rows and columns are those of the old layout
            self.screen.selections = {widget: kept for widget, kept in self.screen.selections.items() if widget is not self}
        self.virtual_size = Size(width + 2, len(self._rows))
        self.scroll_to(y=self._row_of.get(anchor, 0), animate=False, force=True)
        self._anchor = (anchor, int(self.scroll_offset.y))
        self.refresh()

    # movement

    def jump(self, direction: int) -> None:
        """To the nearest change below (1) or above (-1) that scrolling can put somewhere else: a change on the last
        screen can be no higher than the end. It stays when there is none."""
        current = int(self.scroll_offset.y)
        positions = [min(self._row_of.get(line, 0), int(self.max_scroll_y)) for line in self._changes]
        found = [position for position in positions if (position - current) * direction > 0]
        if found:
            self.scroll_to(y=min(found) if direction > 0 else max(found), animate=False, force=True)

    # drawing

    def _parts(self, row: Row) -> list[tuple[str, Cell | None, str]]:
        return spans(row, self.lines, self._width, self.split, self._digits)

    def render_line(self, y: int) -> Strip:
        width, base = self.scrollable_content_region.width, self.rich_style
        y += int(self.scroll_offset.y)
        if y >= len(self._rows):
            return Strip.blank(width, base)
        row = self._rows[y]
        selection = self.text_selection
        span = selection.get_span(y) if selection is not None else None
        styles = line_styles()
        segments = [Segment(" ", base)]
        at = 1  # characters drawn so far: a selection counts those, not cells
        for side, (gutter, cell, after) in enumerate(self._parts(row)):
            segments.append(Segment(gutter, base + DIM))
            at += len(gutter)
            if cell is not None:
                text = cell.piece.shown
                style = base + (self._message or styles[self.lines[cell.line].kind])
                if span is not None and self._selects(row, side):
                    start = min(max(span[0] - at, 0), len(text))
                    end = len(text) if span[1] == -1 else min(max(span[1] - at, start), len(text))
                    marked = style + self.screen.get_component_rich_style("screen--selection")
                    segments += [
                        Segment(text[:start], style),
                        Segment(text[start:end], marked),
                        Segment(text[end:], style),
                    ]
                else:
                    segments.append(Segment(text, style))
                at += len(text)
            segments.append(Segment(after, base + DIM))
            at += len(after)
        return Strip(segments).adjust_cell_length(width, base).apply_offsets(0, y)

    # selecting

    def _selects(self, row: Row, side: int) -> bool:
        return row.full or not self.split or side == self._side

    def on_mouse_down(self, event: events.MouseDown) -> None:
        half = (self._width - len(SEPARATOR)) // 2
        self._side = int(self.split and event.x - 1 > half)  # the blank column belongs to the left side

    def get_selection(self, selection: Selection) -> tuple[str, str] | None:
        """The selected text of the lines themselves: no numbers or signs, side by side only the side the selection
        started on, a wrapped line in one piece, tabs as tabs."""
        first = selection.start.y if selection.start is not None else 0
        last = selection.end.y if selection.end is not None else len(self._rows) - 1
        found: list[str] = []
        previous = None
        for y in range(max(first, 0), min(last + 1, len(self._rows))):
            span = selection.get_span(y)
            if span is None:
                continue
            row, at = self._rows[y], 1  # after the blank column
            for side, (gutter, cell, after) in enumerate(self._parts(row)):
                x = at + len(gutter)
                at = x + (len(cell.piece.shown) if cell is not None else 0) + len(after)
                if cell is None or not self._selects(row, side):
                    continue
                start = source_index(cell.piece, max(span[0] - x, 0))
                end = cell.piece.end if span[1] == -1 else source_index(cell.piece, max(span[1] - x, 0))
                text = self.lines[cell.line].text[start:end]
                if cell.line == previous:
                    found[-1] += text
                else:
                    found.append(text)
                    previous = cell.line
        return "\n".join(found), "\n"
