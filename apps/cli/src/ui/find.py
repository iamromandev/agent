"""Matching for the find bar, and the older/newer cursor. Pure: no Textual, no IO."""

from __future__ import annotations

import itertools
from collections.abc import Sequence


def matches(texts: Sequence[str], needle: str) -> list[int]:
    """The indices of the `texts` (casefolded already) that contain `needle`, ignoring case."""
    needle = needle.casefold()
    return [i for i, text in enumerate(texts) if needle in text] if needle else []


def row_of(rows: Sequence[str], needle: str) -> int | None:
    """The first rendered row with `needle`; failing that, the first of two rows it is split over by a wrap."""
    needle = needle.casefold()
    folded = [row.strip().casefold() for row in rows]
    for i, row in enumerate(folded):
        if needle in row:
            return i
    for i, (first, second) in enumerate(itertools.pairwise(folded)):
        if needle in first + second or needle in f"{first} {second}":
            return i
    return None


class Cursor[T]:
    """Steps through `items`, oldest first. It starts at the newest and stops at the ends."""

    def __init__(self) -> None:
        self._items: list[T] = []
        self.current: T | None = None
        self._unset = False  # none is current by choice, not for want of items

    def reset(self, items: Sequence[T]) -> None:
        self._items = list(items)
        self._unset = False
        self.current = self._items[-1] if self._items else None

    def unset(self) -> None:
        """Choose none: `older` gives the newest."""
        self._unset = True
        self.current = None

    def update(self, items: Sequence[T], all_items: Sequence[T]) -> None:
        """New `items`: the current one stays; when it is not among them, the nearest older one (else the oldest).
        The first items after none give the newest."""
        current, earlier = self.current, self._items
        self._items = list(items)
        if current is None and not self._unset:
            self.current = next(reversed(self._items), None)
        if current is None or current in self._items:
            return
        order = list(all_items) if current in all_items else earlier
        before = order[: order.index(current)] if current in order else []
        older = [item for item in self._items if item in before]
        self.current = older[-1] if older else next(iter(self._items), None)

    def older(self) -> T | None:
        return self._step(-1)

    def newer(self) -> T | None:
        return self._step(1)

    def _step(self, by: int) -> T | None:
        """Move and return the new current item; None (and no move) past an end."""
        if not self._items:
            return None
        if self.current is None:
            if by > 0:
                return None
            index = len(self._items) - 1
        else:
            index = self._items.index(self.current) + by
        if not 0 <= index < len(self._items):
            return None
        self.current = self._items[index]
        return self.current

    @property
    def position(self) -> tuple[int, int]:
        """(the current one counted from the oldest, how many); 0 when none is current."""
        index = 0 if self.current is None else self._items.index(self.current) + 1
        return index, len(self._items)
