"""The rows of the `/diff` pane for one width: unified or side by side, each line wrapped. Pure: no Textual, no IO."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import zip_longest

from engine.turn_diff import NO_NEWLINE, NumberedLine
from rich.cells import cell_len


@dataclass(frozen=True)
class Piece:
    shown: str  # as drawn: a tab is spaces
    start: int  # the part of the source line it shows
    end: int
    columns: Sequence[int]  # where in `shown` each of its source characters begins


@dataclass(frozen=True)
class Cell:
    line: int  # index into the diff's lines
    piece: Piece


@dataclass(frozen=True)
class Row:
    line: int  # the first of its lines
    cells: tuple[Cell | None, ...]  # one, or old and new side by side; None pads the shorter side
    full: bool = False  # it spans the pane, without numbers


TAB = 4
SEPARATOR = " │ "
SIGNS = {"add": "+", "del": "-"}


def wrap(text: str, width: int) -> list[Piece]:
    """`text` cut into rows of at most `width` cells; a tab runs to the next multiple of 4 of its row. A row takes at
    least one character, so an empty line is one empty row."""
    if text.isascii() and "\t" not in text:  # the usual line, without looking at each character
        return [
            Piece(part := text[at : at + width], at, at + len(part), range(len(part)))
            for at in range(0, max(1, len(text)), width)
        ]
    if text.isascii():  # tabs: every other character is one cell, so whole runs are taken at once
        return _wrap_tabbed(text, width)
    pieces: list[Piece] = []
    shown, columns, used, start = "", [], 0, 0
    for index, char in enumerate(text):
        drawn = " " * (TAB - used % TAB) if char == "\t" else char
        if used + cell_len(drawn) > width and index > start:
            pieces.append(Piece(shown, start, index, columns))
            shown, columns, used, start = "", [], 0, index
            drawn = " " * TAB if char == "\t" else char
        if char == "\t":
            drawn = drawn[:width]
        columns.append(len(shown))
        shown += drawn
        used += cell_len(drawn)
    pieces.append(Piece(shown, start, len(text), columns))
    return pieces


def _wrap_tabbed(text: str, width: int) -> list[Piece]:
    """`wrap` for ASCII text with tabs: the same rows, without looking at each character."""
    pieces: list[Piece] = []
    shown: list[str] = []
    columns: list[int] = []
    used = start = at = 0  # cells of this row, its first source character, the next one
    width = max(width, 1)

    def flush() -> None:
        nonlocal shown, columns, used, start
        pieces.append(Piece("".join(shown), start, at, columns))
        shown, columns, used, start = [], [], 0, at

    for number, run in enumerate(text.split("\t")):
        if number:  # the tab before this run
            spaces = TAB - used % TAB
            if used + spaces > width and at > start:
                flush()
                spaces = TAB
            spaces = min(spaces, width)
            columns.append(used)
            shown.append(" " * spaces)
            used += spaces
            at += 1
        done = 0
        while done < len(run):
            if used >= width:
                flush()
            part = run[done : done + width - used]
            columns.extend(range(used, used + len(part)))
            shown.append(part)
            used += len(part)
            at += len(part)
            done += len(part)
    flush()
    return pieces


def source_index(piece: Piece, column: int) -> int:
    """The index in the source line of what is drawn at `column` (a character of `piece.shown`); its end past them."""
    if column >= len(piece.shown):
        return piece.end
    return piece.start + bisect_right(piece.columns, column) - 1


def number_width(lines: Sequence[NumberedLine]) -> int:
    return max(3, len(str(max((max(line.old or 0, line.new or 0) for line in lines), default=0))))


def _marker(line: NumberedLine) -> bool:
    return line.kind == "meta" and line.text == NO_NEWLINE


def change_starts(lines: Sequence[NumberedLine]) -> list[int]:
    """The first line of every run of removed and added lines."""
    starts: list[int] = []
    inside = False
    for index, line in enumerate(lines):
        if not _marker(line):  # it is part of the run around it
            changed = line.kind in SIGNS
            if changed and not inside:
                starts.append(index)
            inside = changed
    return starts


def _cells(lines: Sequence[NumberedLine], index: int, width: int) -> list[Cell]:
    return [Cell(index, piece) for piece in wrap(lines[index].text, max(2, width))]


def unified_rows(lines: Sequence[NumberedLine], width: int) -> list[Row]:
    gutter = 2 * number_width(lines) + 4
    rows: list[Row] = []
    for index, line in enumerate(lines):
        full = line.kind in ("meta", "hunk")
        rows += [Row(index, (cell,), full) for cell in _cells(lines, index, width if full else width - gutter)]
    return rows


def split_rows(lines: Sequence[NumberedLine], width: int) -> list[Row]:
    text = (width - len(SEPARATOR)) // 2 - (number_width(lines) + 3)
    rows: list[Row] = []

    def pair(old: int | None, new: int | None) -> None:
        sides = [[] if index is None else _cells(lines, index, text) for index in (old, new)]
        first = min(index for index in (old, new) if index is not None)
        rows.extend(Row(first, cells) for cells in zip_longest(*sides))

    index = 0
    while index < len(lines):
        line = lines[index]
        if line.kind == "ctx":
            pair(index, index)
            index += 1
            if index < len(lines) and _marker(lines[index]):
                pair(index, index)
                index += 1
        elif line.kind in SIGNS:
            old: list[int] = []
            new: list[int] = []
            side = old
            while index < len(lines) and (lines[index].kind in SIGNS or _marker(lines[index])):
                if not _marker(lines[index]):
                    side = old if lines[index].kind == "del" else new
                side.append(index)
                index += 1
            for left, right in zip_longest(old, new):
                pair(left, right)
        else:  # the headers, a note: across both sides
            rows += [Row(index, (cell,), True) for cell in _cells(lines, index, width)]
            index += 1
    return rows


def spans(row: Row, lines: Sequence[NumberedLine], width: int, split: bool, digits: int) -> list[tuple[str, Cell | None, str]]:
    """What a row draws, left to right: for each cell the text before it (number and sign, on a line's first row), the
    cell, and the text after it. `digits`: `number_width(lines)`, asked once for the whole diff."""
    if row.full:
        return [("", row.cells[0], "")]
    half = (width - len(SEPARATOR)) // 2
    out: list[tuple[str, Cell | None, str]] = []
    for side, cell in enumerate(row.cells):
        gutter, taken = "", 0
        if cell is not None:
            line = lines[cell.line]
            gutter = " " * (digits + 3 if split else 2 * digits + 4)
            if cell.piece.start == 0 and not _marker(line):
                numbers = (line.old, line.new) if not split else (line.old if side == 0 else line.new,)
                shown = " ".join(f"{'' if n is None else n:>{digits}}" for n in numbers)
                gutter = f"{shown} {SIGNS.get(line.kind, ' ')} "
            taken = len(gutter) + cell_len(cell.piece.shown)
        after = " " * max(0, half - taken) + SEPARATOR if split and side == 0 else ""
        out.append((gutter, cell, after))
    return out
