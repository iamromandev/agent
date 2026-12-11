"""Confirmation before `/tasks discard all`. Fail-safe: Cancel comes first and is highlighted, and Escape cancels."""

from __future__ import annotations

from typing import ClassVar

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Label


def question(count: int) -> str:
    return f"Discard {count} task cop{'y' if count == 1 else 'ies'}? This cannot be undone."


class DiscardTasksScreen(ModalScreen[bool]):
    DEFAULT_CSS = """
    DiscardTasksScreen { align: center middle; }
    DiscardTasksScreen > Vertical {
        width: 70%;
        height: auto;
        border: thick $error;
        background: $surface;
        padding: 0 1;
    }
    DiscardTasksScreen Horizontal { height: auto; }
    DiscardTasksScreen Button { margin-right: 2; }
    """
    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "cancel", "Cancel", show=False, id="dialog.close")]
    AUTO_FOCUS = "#cancel"

    def __init__(self, count: int) -> None:
        super().__init__()
        self.count = count

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label(Text(question(self.count)), id="question")
            with Horizontal():
                yield Button("Cancel", id="cancel", variant="primary")
                yield Button("Discard", id="discard", variant="error")

    @on(Button.Pressed, "#discard")
    def _discard(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss(True)

    @on(Button.Pressed, "#cancel")
    def _cancel(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss(False)

    def action_cancel(self) -> None:
        self.dismiss(False)
