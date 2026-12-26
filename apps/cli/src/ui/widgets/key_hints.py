"""The dim line under the input that lists the keys for the current state."""

from __future__ import annotations

from collections.abc import Callable

from rich.text import Text
from textual.timer import Timer
from textual.widgets import Static


class KeyHints(Static, can_focus=False):
    """Display only: it never takes focus, and the app decides the text (`src.ui.hints.hint_text`)."""

    DEFAULT_CSS = """KeyHints { height: 1; padding: 0 2; color: $text-muted; background: transparent;
        text-wrap: nowrap; text-overflow: ellipsis; }"""

    def __init__(self, *, id: str | None = None) -> None:
        super().__init__(id=id, markup=False)
        self.plain = ""  # what is shown
        self.message: str | None = None  # a short message that stands in for the keys
        self._keys = ""
        self._timer: Timer | None = None

    def show(self, text: str) -> None:
        self._keys = text
        self._draw()

    def flash(self, message: str, done: Callable[[], None], seconds: float = 3.0) -> None:
        """Show `message` instead of the keys for a moment; `done` is called when the keys are back."""
        if self._timer is not None:
            self._timer.stop()

        def back() -> None:
            self.message = None
            self._draw()
            done()

        self.message = message
        self._timer = self.set_timer(seconds, back)
        self._draw()

    def _draw(self) -> None:
        self.plain = self._keys if self.message is None else self.message
        self.update(Text(self.plain, no_wrap=True, overflow="ellipsis"))
