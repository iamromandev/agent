"""The notes a request carries after the conversation (the todo list, hook context), kept where they were sent.
Only for a provider with `notes_stay`; for the others nothing is added here.

In memory only: never in the history, the session file, an export or an event. A later request holds each one at the
same place, so it extends the earlier one and a provider's prompt cache still covers it. A compaction drops them, except a lone note that is
the current todo list and nothing more, which stays unless a summary replaces the messages before it."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from sdk.provider import Message

from engine.compaction import message_tokens


@dataclass(frozen=True)
class Note:
    position: int  # len(history) when it was sent: it goes before the message recorded at that index
    text: str
    todo: str | None  # the todo list it holds, if any


class RequestNotes:
    def __init__(self) -> None:
        self._notes: list[Note] = []
        self._todo_sent = False  # in this turn

    def new_turn(self) -> None:
        self._todo_sent = False

    def todo_due(self, todo: str) -> bool:
        """A turn's first request holds the open list; a later one only when the list differs from the last note."""
        last = next((n.todo for n in reversed(self._notes) if n.todo is not None), None)
        return not self._todo_sent or todo != last

    def add(self, position: int, text: str, todo: str | None = None) -> None:
        self._notes.append(Note(position, text, todo))
        if todo is not None:
            self._todo_sent = True

    def placed(self, history: Sequence[Message]) -> list[Message]:
        """`history` with each note as a system message at its position."""
        out: list[Message] = []
        done = 0
        for note in self._notes:
            out.extend(history[done : note.position])
            out.append(Message("system", note.text))
            done = note.position
        out.extend(history[done:])
        return out

    def cut(self, length: int) -> list[Note]:
        """The history was cut to `length` messages: the notes sent after that go with them, and are returned."""
        removed = [n for n in self._notes if n.position > length]
        self._notes = [n for n in self._notes if n.position <= length]
        return removed

    def restore(self, notes: Sequence[Note]) -> None:
        """The history `cut` removed is back, and so are its notes."""
        self._notes.extend(notes)

    def frees(self, todo: str | None) -> bool:
        """Would dropping the notes make a request smaller? Not when the only one is the open list, which is sent again."""
        return bool(self._notes) and not (len(self._notes) == 1 and self._notes[0].text == todo)

    def __bool__(self) -> bool:
        return bool(self._notes)

    def tokens(self, since: int = 0) -> int:
        """Of the notes sent when the history held `since` messages or more: a count of the history up to there does
        not cover them."""
        return sum(message_tokens(Message("system", n.text)) for n in self._notes if n.position >= since)

    def clear(self) -> None:
        self._notes.clear()
        self._todo_sent = False
