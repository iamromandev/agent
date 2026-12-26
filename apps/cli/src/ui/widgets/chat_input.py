"""The message box: Enter sends, ctrl+j or shift+enter adds a line."""

from __future__ import annotations

from typing import Any, ClassVar

from engine.mentions_index import Suggestion, current_token
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal
from textual.message import Message
from textual.widgets import Static, TextArea

from src.config.keymap import DEFAULT, Keymap
from src.ui.history import PromptHistory
from src.ui.widgets.command_suggestions import CommandSuggestions
from src.ui.widgets.path_suggestions import PathSuggestions

PLACEHOLDER = "ask anything, @ for files, / for commands (/undo, /redo), ! for shell"
PROMPT = chr(0x203A) + " "  # the marker: a single right-pointing angle quotation mark


class InputRow(Horizontal):
    """The prompt marker beside the chat input, between a line above and a line below (accent while focus is inside)."""

    DEFAULT_CSS = """
    InputRow {
        height: auto;
        border-top: solid $panel;
        border-bottom: solid $panel;
    }
    InputRow:focus-within {
        border-top: solid $accent;
        border-bottom: solid $accent;
    }
    InputRow > #prompt { width: 2; height: 1; color: $accent; }
    """

    def __init__(self, chat: ChatInput, *, id: str = "input-row") -> None:
        super().__init__(id=id)
        self._chat = chat

    def compose(self) -> ComposeResult:
        yield Static(PROMPT, id="prompt", markup=False)
        yield self._chat


class ChatInput(TextArea):
    DEFAULT_CSS = """
    ChatInput {
        width: 1fr;
        height: auto;
        min-height: 1;
        max-height: 8;
        border: none;
        padding: 0;
        background: transparent;
    }
    ChatInput:focus { border: none; }
    ChatInput .text-area--cursor-line { background: transparent; }
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+j,shift+enter", "newline", "New line", show=False, id="input.newline"),
        Binding("ctrl+v", "paste_image", "Paste", show=False, id="input.paste_image"),
        Binding("ctrl+g", "open_editor", "Editor", show=False, id="input.editor"),
        Binding("ctrl+n", "queue_later", "Queue", show=False, id="input.queue"),
    ]

    class Submitted(Message):
        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    class QueueLater(Message):
        """The queue key: the box's text (which left the box, unless it is blank) waits until the turn has ended."""

        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    class PasteImage(Message):
        """ctrl+v: the app looks for an image on the clipboard and falls back to `action_paste`."""

    class OpenEditor(Message):
        """The editor key: the app edits the box's text in `$EDITOR`."""

    def __init__(self, text: str = "", **kwargs: Any) -> None:
        super().__init__(text, **kwargs)
        self.suggestions: CommandSuggestions | None = None  # set by the app; its keys are ours while it is open
        self.paths: PathSuggestions | None = None  # same for the `@path` list
        self.keymap: Keymap = DEFAULT  # set by the app: an open list takes the mode keys (complete) and interrupt keys (close)
        self.prompts: PromptHistory | None = None  # set by the app; `history` is the TextArea's own undo stack
        self.recalled: str | None = None  # the text Up or Down put here, until it is edited: it opens no list

    @property
    def popup_open(self) -> bool:
        return (self.suggestions is not None and self.suggestions.is_open) or (
            self.paths is not None and self.paths.is_open
        )

    def _complete_keys(self) -> frozenset[str]:
        return frozenset({"enter", *self.keymap.keys_for("app.mode")})

    def _popup_keys(self) -> frozenset[str]:
        return frozenset({"up", "down", *self._complete_keys(), *self.keymap.keys_for("app.interrupt")})

    def token_before_cursor(self) -> str | None:
        row, col = self.cursor_location
        return current_token(self.document.get_line(row)[:col])

    def complete_path(self, choice: Suggestion) -> None:
        """Replace the `@token` at the cursor by the chosen path. A file ends with a space; a folder ends with `/` and
        the list stays open for the next segment. A path with whitespace is quoted (a folder leaves the quote open)."""
        token = self.token_before_cursor()
        if token is None:
            return
        row, col = self.cursor_location
        quoted = any(c.isspace() for c in choice.path)
        if choice.folder:
            text = f'@"{choice.path}' if quoted else f"@{choice.path}"
        else:
            text = f'@"{choice.path}" ' if quoted else f"@{choice.path} "
        self.replace(text, (row, col - len(token) - 1), (row, col))
        if not choice.folder and self.paths is not None:
            self.paths.hide()

    def _typed_file(self, key: str) -> bool:
        """Enter on a file whose whole path is typed: nothing is left to complete, so it sends (the list closes)."""
        paths = self.paths
        if key != "enter" or paths is None or (choice := paths.chosen()) is None or choice.folder:
            return False
        token = self.token_before_cursor()
        if token is None or token.removeprefix('"') != choice.path:
            return False
        paths.hide()
        return True

    def complete(self, name: str) -> None:
        """Put `/name ` in the box, ready for arguments."""
        self.load_text(f"/{name} ")
        self.move_cursor(self.document.end)
        if self.suggestions is not None:
            self.suggestions.hide()

    def action_paste_image(self) -> None:
        self.post_message(self.PasteImage())

    def action_open_editor(self) -> None:
        self.post_message(self.OpenEditor())

    def action_queue_later(self) -> None:
        text = self.text
        if text.strip():
            self.clear()  # at once, as Enter does: a repeated key must not hold it twice
        self.post_message(self.QueueLater(text))

    def action_newline(self) -> None:
        self.insert("\n")

    def forget_recall(self) -> None:
        """The text changed since it was recalled: the browsing ends."""
        if self.recalled is not None and self.text != self.recalled:
            self.recalled = None
            if self.prompts is not None:
                self.prompts.stop()

    def _recall(self, key: str) -> bool:
        """Up on the first row, or Down on the last one while browsing, puts another prompt in the box. False: the key
        only moves the cursor, as always."""
        prompts = self.prompts
        if prompts is None:
            return False
        self.forget_recall()  # an edit whose change event has not reached the app yet
        if key == "up":
            if not self.navigator.is_first_wrapped_line(self.cursor_location):
                return False
            text = prompts.older(self.text)
        else:
            if not (prompts.browsing and self.navigator.is_last_wrapped_line(self.cursor_location)):
                return False
            text = prompts.newer()
        if text is not None:  # None: nothing older, and the text stays
            self.recalled = text
            self.load_text(text)
            self.move_cursor(self.document.end)
        return True

    async def _on_key(self, event: events.Key) -> None:
        paths = self.paths
        if paths is not None and paths.is_open and event.key in self._popup_keys() and not self._typed_file(event.key):
            event.stop()
            event.prevent_default()
            if event.key in ("up", "down"):
                paths.move(-1 if event.key == "up" else 1)
            elif event.key in self._complete_keys():
                if (choice := paths.chosen()) is not None:
                    self.complete_path(choice)
                else:
                    paths.hide()
            else:  # an interrupt key
                paths.hide()
            return
        popup = self.suggestions
        if popup is not None and popup.is_open and event.key == "enter" and self.text == f"/{popup.chosen()}":
            popup.hide()  # the whole name is typed: Enter sends it, as it always did
        elif popup is not None and popup.is_open and event.key in self._popup_keys():
            event.stop()
            event.prevent_default()
            if event.key in ("up", "down"):
                popup.move(-1 if event.key == "up" else 1)
            elif event.key in self._complete_keys():
                if (name := popup.chosen()) is not None:
                    self.complete(name)
                popup.hide()
            else:  # an interrupt key
                popup.hide()
            return
        if event.key in ("up", "down") and self._recall(event.key):
            event.stop()
            event.prevent_default()
            return
        if event.key == "enter":  # TextArea would insert a newline
            event.stop()
            event.prevent_default()
            text = self.text
            if text.strip():
                self.clear()
                self.post_message(self.Submitted(text))
            return
        await super()._on_key(event)
