"""The model picker: the models with size, parameters and context length, filtered by what is typed. Fail-safe: Escape
changes nothing."""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

from rich.text import Text
from sdk.models import NAME_SHOWN, ModelInfo
from sdk.text import escape_display
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.widgets import Input, Label, OptionList
from textual.widgets.option_list import Option

from src.config.keymap import DEFAULT, close_label
from src.ui.screens.dialog import Dialog

GIB = 1024**3
NAME_WIDTH = 40
PARAMS_SHOWN = 12
LIST_SHARE = 60  # percent of the window's height the list may take


def _cut(text: str, limit: int) -> str:
    """`text` cut to `limit` characters, then written out with `escape_display`, so a cut never splits an escape."""
    return escape_display(text[:limit]) + ("…" if len(text) > limit else "")


def describe(info: ModelInfo, current: bool) -> Text:
    """One row. A `Text`, never markup: names come from Ollama."""
    name = _cut(info.name, NAME_SHOWN)
    size = f"{info.size / GIB:.1f} GiB" if info.size is not None else "?"
    params = _cut(info.parameters, PARAMS_SHOWN) if info.parameters else "?"
    ctx = f"ctx {info.context_length:,}" if info.context_length else "ctx ?"
    mark = "* " if current else "  "
    if info.size is None and info.parameters is None:  # a hosted one: two `?` would only wrap the row
        return Text(f"{mark}{name:<{NAME_WIDTH}}  {ctx}")
    return Text(f"{mark}{name:<{NAME_WIDTH}}  {size:>8}  {params:>7}  {ctx}")


class FilterInput(Input):
    """The filter keeps the focus: the keys that move in the list and pick from it work from here."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("up", "list('cursor_up')", show=False),
        Binding("down", "list('cursor_down')", show=False),
        Binding("pageup", "list('page_up')", show=False),
        Binding("pagedown", "list('page_down')", show=False),
        Binding("enter", "list('select')", show=False),
    ]

    async def action_list(self, action: str) -> None:
        if isinstance(picker := self.screen, ModelPicker):
            picker.narrow(self.value)  # what was typed just before may not have reached it yet
        await self.screen.query_one(OptionList).run_action(action)


class ModelPicker(Dialog[str | None]):
    DEFAULT_CSS = """
    ModelPicker { align: center middle; }
    ModelPicker > Vertical {
        width: 90%;
        max-height: 90%;
        height: auto;
        border: thick $accent;
        background: $surface;
        padding: 0 1;
    }
    ModelPicker FilterInput { height: 1; border: none; padding: 0; background: transparent; }
    ModelPicker FilterInput:focus { border: none; }
    ModelPicker OptionList { height: auto; }
    ModelPicker Label { width: 100%; }
    ModelPicker #none { display: none; }
    """
    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "dismiss_none", "Cancel", show=False, id="dialog.close")]
    AUTO_FOCUS = "FilterInput"

    def __init__(self, infos: Sequence[ModelInfo], current: str | None, title: str = "Switch model") -> None:
        super().__init__()
        self.infos = list(infos)
        self.current = current
        self.heading = title  # plain text of the app, never a server's
        self._needle = ""
        self._names = [info.name.casefold() for info in self.infos]
        self._rows = [Option(describe(info, info.name == current), id=str(n)) for n, info in enumerate(self.infos)]

    def _cancel(self) -> str:
        close = close_label(getattr(self.app, "keymap", DEFAULT), with_q=False)
        return f", {close} to cancel" if close else ""

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label(f"{self.heading} (Enter to switch{self._cancel()}; * is the current one)")
            yield FilterInput(placeholder="Type to filter", select_on_focus=False)  # ctrl+c must not take the filter
            yield Label("no match", id="none")
            yield OptionList(*self._rows)

    def _fit_list(self) -> None:
        """In rows, not `vh`: the dialog is as high as its content, and ignores a relative limit when it measures a list
        longer than that, so it would end in empty rows."""
        self.query_one(OptionList).styles.max_height = max(1, self.app.size.height * LIST_SHARE // 100)

    def on_mount(self) -> None:
        self._fit_list()
        self._highlight_current()

    def on_resize(self) -> None:
        self._fit_list()

    def _highlight_current(self) -> None:
        self.query_one(OptionList).highlighted = next((n for n, i in enumerate(self.infos) if i.name == self.current), 0)

    @on(Input.Changed)
    def _typed(self, event: Input.Changed) -> None:
        event.stop()
        self.narrow(self.query_one(FilterInput).value)  # as it is now: an older change must not undo a newer one

    def narrow(self, text: str) -> None:
        """Show the models with `text` in their name, whatever its case."""
        needle = text.casefold()
        if needle == self._needle:
            return
        self._needle = needle
        found = [row for row, name in zip(self._rows, self._names, strict=True) if needle in name]
        rows = self.query_one(OptionList)
        rows.clear_options()
        rows.add_options(found)
        rows.display = bool(found)
        self.query_one("#none").display = not found
        if not needle:
            self._highlight_current()
        elif found:
            rows.highlighted = 0

    @on(OptionList.OptionSelected)
    def _selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self.dismiss(self.infos[int(str(event.option.id))].name)

    def action_dismiss_none(self) -> None:
        self.dismiss(None)
