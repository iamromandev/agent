"""The `/repomap` viewer: the exact text the model gets, with the numbers. Read-only: Escape or `q` closes it.

The text comes from workspace files, so it is a `rich.text.Text`, never markup."""

from __future__ import annotations

from typing import ClassVar

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Label, Static

from src.tui.styles import ACCENT, DIM


class RepoMapScreen(ModalScreen[None]):
    DEFAULT_CSS = """
    RepoMapScreen { align: center middle; }
    RepoMapScreen > Vertical {
        width: 95%;
        height: 90%;
        border: thick $accent;
        background: $surface;
        padding: 0 1;
    }
    RepoMapScreen VerticalScroll { height: 1fr; }
    """
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "dismiss", "Close", show=False),
        Binding("q", "dismiss", "Close", show=False),
    ]

    def __init__(self, status: str, text: str) -> None:
        super().__init__()
        self.status = status
        self.text = text

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label(Text("Repo map", style=ACCENT))
            yield Label(Text(self.status, style=DIM))
            with VerticalScroll():
                yield Static(Text(self.text, no_wrap=False, overflow="fold"), id="repomap")
            yield Label(Text("Esc or q close", style=DIM))
