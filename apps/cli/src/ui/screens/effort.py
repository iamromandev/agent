"""The `/effort` list: `default` and the levels to choose from. Fail-safe: Escape changes nothing."""

from __future__ import annotations

from typing import ClassVar

from engine.provider.effort import DEFAULT, EffortMenu
from rich.text import Text
from sdk.text import escape_display
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.widgets import Label, OptionList
from textual.widgets.option_list import Option

from src.config import keymap
from src.ui.screens.dialog import Dialog


class EffortPicker(Dialog[str | None]):
    """Answers with a level, `DEFAULT`, or None when it was closed."""

    DEFAULT_CSS = """
    EffortPicker { align: center middle; }
    EffortPicker > Vertical {
        width: 90%;
        max-height: 90%;
        height: auto;
        border: thick $accent;
        background: $surface;
        padding: 0 1;
    }
    EffortPicker OptionList { height: auto; }
    EffortPicker Label { width: 100%; }
    """
    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "dismiss_none", "Cancel", show=False, id="dialog.close")]
    AUTO_FOCUS = "OptionList"

    def __init__(self, menu: EffortMenu) -> None:
        super().__init__()
        self.menu = menu
        self.answers = [DEFAULT, *menu.levels]
        in_use = menu.current if menu.current in menu.levels else DEFAULT
        self._marked = self.answers.index(in_use)
        # one chosen before the provider said what the model accepts: no row stands for it
        self._outside = menu.current if menu.chosen and menu.current not in menu.levels else None

    def _title(self) -> Text:
        """A `Text`, never markup: the model's name comes from the provider."""
        close = keymap.close_label(getattr(self.app, "keymap", keymap.DEFAULT), with_q=False)
        cancel = f", {close} to cancel" if close else ""
        return Text(f"Effort of {escape_display(self.menu.model)} (Enter to choose{cancel}; * is in use)")

    def _row(self, n: int) -> Text:
        name = self.menu.default_name if n == 0 else self.answers[n]
        return Text(f"{'* ' if n == self._marked and self._outside is None else '  '}{name}")

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label(self._title())
            if not self.menu.listed:
                yield Label("The provider didn't say which levels this model accepts.")
            if self._outside is not None:
                yield Label(f"In use: {self._outside}, which this model doesn't list.")
            yield OptionList(*(Option(self._row(n), id=str(n)) for n in range(len(self.answers))))

    def on_mount(self) -> None:
        self.query_one(OptionList).highlighted = self._marked

    @on(OptionList.OptionSelected)
    def _selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self.dismiss(self.answers[int(str(event.option.id))])

    def action_dismiss_none(self) -> None:
        self.dismiss(None)
