"""The one-line find bar above the input: what to look for, and which match of how many is shown."""

from __future__ import annotations

from typing import ClassVar

from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal
from textual.message import Message
from textual.widgets import Input, Static


class FindInput(Input):
    """Up, Down, Enter and Esc are fixed: they step through the matches and close the bar."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("up", "step(-1)", "Older", show=False),
        Binding("down", "step(1)", "Newer", show=False),
        Binding("enter", "accept", "Stay", show=False),
        Binding("escape", "cancel", "Back", show=False),
        Binding("tab,shift+tab", "ignore", show=False),  # the focus would leave the bar, which closes it
    ]

    class Step(Message):
        def __init__(self, by: int) -> None:
            super().__init__()
            self.by = by  # -1: older, 1: newer

    class Accepted(Message):
        """Close the bar and stay at the current entry."""

    class Cancelled(Message):
        """Close the bar and go back to the view from before it opened."""

    def action_ignore(self) -> None:
        pass

    def action_step(self, by: int) -> None:
        self.post_message(self.Step(by))

    def action_accept(self) -> None:
        self.post_message(self.Accepted())

    def action_cancel(self) -> None:
        self.post_message(self.Cancelled())


class FindBar(Horizontal):
    DEFAULT_CSS = """
    FindBar { height: 1; padding: 0 2; display: none; }
    FindBar > #find-label { width: auto; margin: 0 1 0 0; color: $accent; }
    FindBar > FindInput { width: 1fr; height: 1; border: none; padding: 0; background: transparent; }
    FindBar > FindInput:focus { border: none; }
    FindBar > #find-count { width: auto; margin: 0 0 0 1; color: $text-muted; }
    """

    def __init__(self, *, id: str = "find-bar") -> None:
        super().__init__(id=id)
        self.input = FindInput(id="find-input", select_on_focus=False)  # ctrl+c must not take the needle
        self.count = ""
        self._count = Static("", id="find-count", markup=False)

    def compose(self) -> ComposeResult:
        yield Static("find", id="find-label", markup=False)
        yield self.input
        yield self._count

    def show_count(self, text: str) -> None:
        if text != self.count:
            self.count = text
            self._count.update(text)
