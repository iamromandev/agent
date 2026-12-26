"""The messages held until the running turn ends (`/queue`, ctrl+n). Pure: no Textual, no IO.

A message is here until the session accepted it or it went back in the box. One being sent is still here, but nobody
else can take it: whether it was accepted is known only once the answer is there."""

from __future__ import annotations


class Later:
    def __init__(self) -> None:
        self._entries: list[str] = []
        self.sending = False  # the first one is on its way

    @property
    def entries(self) -> tuple[str, ...]:
        return tuple(self._entries)

    @property
    def first(self) -> str | None:
        return self._entries[0] if self._entries else None

    def add(self, text: str) -> None:
        self._entries.append(text)

    def sent(self) -> None:
        """The first one was accepted: it is the session's now."""
        self.sending = False
        del self._entries[0]

    def take(self) -> str | None:
        """All of them for the box, one below the other; one on its way stays. None: there is nothing to take."""
        kept = 1 if self.sending else 0
        taken = self._entries[kept:]
        del self._entries[kept:]
        return "\n".join(taken) if taken else None
