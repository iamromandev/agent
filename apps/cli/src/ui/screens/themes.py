"""The theme picker: every available theme, previewed live as the highlight moves. Escape changes nothing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import ClassVar

from rich.text import Text
from sdk.text import escape_display
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Label, OptionList
from textual.widgets.option_list import Option

from src.config.keymap import DEFAULT, close_label

NAME_SHOWN = 64


class ThemePicker(ModalScreen[str | None]):
    DEFAULT_CSS = """
    ThemePicker { align: center middle; }
    ThemePicker > Vertical {
        width: 60%;
        max-height: 90%;
        height: auto;
        border: thick $accent;
        background: $surface;
        padding: 0 1;
    }
    ThemePicker OptionList { height: auto; max-height: 20; }
    """
    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "dismiss_none", "Cancel", show=False, id="dialog.close")]
    AUTO_FOCUS = "OptionList"

    def __init__(self, names: Sequence[str], current: str, sources: Mapping[str, str] | None = None) -> None:
        super().__init__()
        self.names = list(names)
        self.current = current
        self.sources = sources or {}  # custom theme name -> "global" or "project"
        self.failed: str | None = None  # why a preview could not be applied (the picker then closes)

    def _cancel(self) -> str:
        close = close_label(getattr(self.app, "keymap", DEFAULT), with_q=False)
        return f", {close} to cancel" if close else ""

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label(f"Theme (Enter to apply and save{self._cancel()}; * is the current one)")
            yield OptionList(*(Option(self._row(name), id=str(n)) for n, name in enumerate(self.names)))

    def _row(self, name: str) -> Text:
        row = Text(f"{'* ' if name == self.current else '  '}{escape_display(name[:NAME_SHOWN])}")
        if name in self.sources:
            row.append(f" ({escape_display(self.sources[name])})")
        return row

    def on_mount(self) -> None:
        picker = self.query_one(OptionList)
        picker.highlighted = self.names.index(self.current) if self.current in self.names else 0

    @on(OptionList.OptionHighlighted)
    def _highlighted(self, event: OptionList.OptionHighlighted) -> None:
        event.stop()
        name = self.names[int(str(event.option.id))]
        if name == self.app.theme:
            return
        try:
            self.app.theme = name
        except Exception as error:  # a theme that cannot be applied: back to the one in effect, and say so
            self.failed = str(error)
            self.app.theme = self.current
            self.dismiss(None)

    @on(OptionList.OptionSelected)
    def _selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self.dismiss(self.names[int(str(event.option.id))])

    def action_dismiss_none(self) -> None:
        self.dismiss(None)
