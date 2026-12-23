"""The base of the modal dialogs: one answers once, however fast the keys come."""

from __future__ import annotations

from textual.await_complete import AwaitComplete
from textual.screen import ModalScreen


class Dialog[T](ModalScreen[T]):
    def dismiss(self, result: T | None = None) -> AwaitComplete:
        """Close with `result`, unless this dialog is closed already.

        Two Enters queued together (a slow connection, key repeat) both reach the list or the input before the first
        one closes the dialog. Textual's own `dismiss` would then pop the screen below, or end the app when there is none.
        """
        return super().dismiss(result) if self.is_active else AwaitComplete()
