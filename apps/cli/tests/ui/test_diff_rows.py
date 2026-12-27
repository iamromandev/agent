"""The rows of the /diff pane: wrapping, numbers and the two sides."""

from __future__ import annotations

import pytest
from engine.turn_diff import NumberedLine
from rich.cells import cell_len

from src.ui.diff_rows import number_width, source_index, spans, split_rows, unified_rows, wrap


@pytest.mark.parametrize(
    ("text", "width", "shown"),
    [
        pytest.param("", 10, [""], id="empty"),
        pytest.param("abcdefgh", 3, ["abc", "def", "gh"], id="plain"),
        pytest.param("\tab\tc", 8, ["    ab  ", "c"], id="tabs to multiples of four"),
        pytest.param("ab日本語c", 4, ["ab日", "本語", "c"], id="wide characters"),
    ],
)
def test_a_wrapped_line_keeps_every_character_and_knows_where_it_came_from(text: str, width: int, shown: list) -> None:
    # Bug caught: a row wider than the pane, a character lost at a break, or a copy that turns a tab into spaces.
    pieces = wrap(text, width)

    assert [p.shown for p in pieces] == shown and all(cell_len(p.shown) <= width for p in pieces)
    assert "".join(text[p.start : p.end] for p in pieces) == text
    for piece in pieces:
        assert [source_index(piece, column) for column in piece.columns] == list(range(piece.start, piece.end))
        assert source_index(piece, len(piece.shown)) == piece.end


def _lines(removed: list[str], added: list[str]) -> list[NumberedLine]:
    return [
        NumberedLine("@@ -119 +119 @@", "hunk", None, None),
        *(NumberedLine(text, "del", 120 + n, None) for n, text in enumerate(removed)),
        *(NumberedLine(text, "add", None, 120 + n) for n, text in enumerate(added)),
        NumberedLine("after", "ctx", 123, 125),
    ]


def _drawn(rows, lines, width: int, split: bool) -> list[str]:
    digits = number_width(lines)
    drawn = (spans(r, lines, width, split, digits) for r in rows)
    return ["".join(g + (c.piece.shown if c else "") + after for g, c, after in parts).rstrip() for parts in drawn]


@pytest.mark.parametrize("long", [False, True], ids=["short", "a wrapped line"])
def test_a_block_side_by_side_is_paired_in_order_with_level_rows(long: bool) -> None:
    # Bug caught: the sides drifting apart when one line wraps, or new lines drawn under the old ones.
    removed = ["r0", "r" * 30 if long else "r1", "r2"]
    lines = _lines(removed, ["a0", "a1", "a2", "a3", "a4"])

    drawn = _drawn(split_rows(lines, 41), lines, 41, split=True)

    assert drawn[0] == "@@ -119 +119 @@"
    left = [row[:19].rstrip() for row in drawn[1:]]
    right = [row[22:] for row in drawn[1:]]
    wrapped = [f"121 - {'r' * 13}", f"      {'r' * 13}", "      rrrr"] if long else ["121 - r1"]
    assert left == ["120 - r0", *wrapped, "122 - r2", "", "", "123   after"]
    assert right == ["120 + a0", "121 + a1", *([""] * (len(wrapped) - 1)), "122 + a2", "123 + a3", "124 + a4", "125   after"]
    assert all(row[19:21] == " │" for row in drawn[1:])


def test_unified_rows_show_both_numbers_once_per_line() -> None:
    # Bug caught: a number repeated on a wrapped row, or a new line numbered in the old file's column.
    lines = [*_lines(["old"], ["n" * 20]), NumberedLine("\\ No newline at end of file", "meta", None, None)]

    drawn = _drawn(unified_rows(lines, 25), lines, 25, split=False)

    assert drawn == [
        "@@ -119 +119 @@",
        "120     - old",
        f"    120 + {'n' * 15}",
        f"          {'n' * 5}",
        "123 125   after",
        "\\ No newline at end of fi",
        "le",
    ]


def test_the_no_newline_marker_sits_on_the_side_of_its_line() -> None:
    # Bug caught: a marker drawn across both sides, so it is unclear which file lacks the newline.
    marker = NumberedLine("\\ No newline at end of file", "meta", None, None)
    lines = [NumberedLine("a", "del", 1, None), marker, NumberedLine("b", "add", None, 1), marker]

    drawn = _drawn(split_rows(lines, 71), lines, 71, split=True)

    assert [(row[:34].strip(), row[37:].strip()) for row in drawn] == [
        ("1 - a", "1 + b"),
        ("\\ No newline at end of file", "\\ No newline at end of file"),
    ]
