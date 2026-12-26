"""The queue panel's lines (the queue itself is `engine.host.queue`)."""

from __future__ import annotations

from collections.abc import Sequence

from engine.host.queue import Queued
from sdk.text import escape_display

SHOWN_LINES = 5
SHOWN_CHARS = 80


HELD = "after this turn: "


def panel_lines(entries: Sequence[Queued], held: Sequence[str] = ()) -> list[str]:
    """One `<first line>` per entry, then per message held until the turn ends (marked), at most 5, then `and N more`.
    Only the shown entries are read."""
    lines = []
    shown = [("", entry.typed) for entry in entries[:SHOWN_LINES]]
    shown += [(HELD, text) for text in held[: SHOWN_LINES - len(shown)]]
    for mark, text in shown:
        first, newline, _ = text.partition("\n")
        cut = len(first) > SHOWN_CHARS or bool(newline)
        lines.append(mark + escape_display(first[:SHOWN_CHARS]) + ("…" if cut else ""))
    if (more := len(entries) + len(held) - len(shown)) > 0:
        lines.append(f"and {more} more")
    return lines
