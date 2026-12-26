"""The pure side of find: which entries match, which row holds a match, and stepping older and newer."""

from __future__ import annotations

import time

from src.ui.find import Cursor, matches, row_of
from src.ui.widgets.transcript import Searchable


def test_matching_ignores_case_and_a_row_may_be_split_by_a_wrap() -> None:
    # Bug caught: the needle is not folded, or a wrapped match points at no row.
    texts = ["a timeout here", "nothing", "strasse", ""]
    assert matches(texts, "TimeOut") == [0]
    assert matches(texts, "Stra\u00dfe") == [2]
    assert matches(texts, "") == [] == matches(texts, "absent")
    rows = ["  the read time", "  out was long   ", "a Timeout", "read", "timeout"]
    assert row_of(rows, "timeout") == 2  # a row that has all of it wins over one split over two
    assert row_of(rows[:2], "time out") == 0
    assert row_of(rows[:2], "timeout") == 0
    assert row_of(rows, "absent") is None


def test_the_cursor_starts_at_the_newest_stops_at_the_ends_and_survives_a_removal() -> None:
    # Bug caught: stepping wraps around, or a removed current entry jumps to the newest.
    cursor: Cursor[str] = Cursor()
    cursor.reset(["a", "b", "c"])
    assert (cursor.current, cursor.position) == ("c", (3, 3))
    assert cursor.newer() is None and cursor.current == "c"
    assert (cursor.older(), cursor.older(), cursor.older()) == ("b", "a", None)
    assert cursor.newer() == "b"
    cursor.update(["a", "b", "c", "d"], ["a", "b", "c", "d"])
    assert (cursor.current, cursor.position) == ("b", (2, 4))  # new matches move nothing
    cursor.update(["a", "c", "d"], ["a", "c", "d"])  # the current one is gone
    assert cursor.current == "a"
    cursor.update(["x"], ["x"])
    assert cursor.current == "x"
    cursor.unset()  # jumping between messages starts with none chosen
    cursor.update(["x", "y"], ["x", "y"])
    assert (cursor.current, cursor.position, cursor.newer()) == (None, (0, 2), None)
    assert cursor.older() == "y"
    cursor.reset(["a"])
    cursor.update([], [])  # all gone
    cursor.update(["b", "c"], ["b", "c"])
    assert cursor.current == "c"  # the first after none


def test_five_megabytes_in_five_thousand_entries_are_searched_quickly() -> None:
    # Bug caught: the search itself gets slow, or an entry's text is folded again for every key press.
    texts = ["word " * 200] * 4999 + ["word " * 199 + "needle"]
    started = time.perf_counter()
    assert matches(texts, "needle") == [4999]
    assert time.perf_counter() - started < 0.2

    class Text_(Searchable):
        def search_text(self) -> str:
            return "Word " * 200

    entry = Text_()
    assert entry.folded() is entry.folded()  # folded once: casefold gives a new string each time
