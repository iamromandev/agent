"""The dialogs of `/connect` and `/disconnect`. Fail-safe: Escape closes each with None, and nothing was changed.

They only collect: `KeyScreen` has the provider checked, and the app saves what it returns. The key is plain text in
`KeyInput` alone; everything else holds a `Secret`."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from typing import ClassVar

from engine.client.openai import OpenAIError
from engine.provider.connect import Draft
from engine.provider.connected import checked
from engine.provider.keys import MAX_KEY_LENGTH, Secret, clean_key
from engine.provider.presets import CUSTOM, PRESETS, Preset
from rich.text import Text
from textual import events, on
from textual.app import ComposeResult, RenderResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical
from textual.widget import Widget
from textual.widgets import Button, Input, Label, OptionList, Static
from textual.widgets.option_list import Option
from textual.worker import Worker

from src.config.keymap import DEFAULT, close_label
from src.ui.screens.dialog import Dialog

BOX = """
    width: 90%;
    max-height: 90%;
    height: auto;
    border: thick $accent;
    background: $surface;
    padding: 0 1;
"""
SAVED_NOTHING = "Nothing was saved."
CHOOSE = "Choose with the arrows, then Enter"


class KeyInput(Widget, can_focus=True):
    """A field for a key. Not an `Input`: that one has a selection to copy and cut, and sends its text to every widget
    above it. This one only takes text in and hands it out once, as a `Secret`. It draws the same whatever it holds."""

    ALLOW_SELECT = False
    MASK = "•" * 12
    DEFAULT_CSS = """
    KeyInput { height: 3; padding: 0 2; border: tall $border-blurred; background: $surface; }
    KeyInput:focus { border: tall $border; }
    KeyInput:disabled { opacity: 60%; }
    """
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("backspace", "rub_out", "Delete the last character", show=False),
        Binding("ctrl+u", "empty", "Empty the field", show=False),
    ]

    def __init__(self) -> None:
        super().__init__()
        self._text = ""

    @property
    def filled(self) -> bool:
        return bool(self._text)

    def take(self) -> Secret:
        """The key, and the field is empty from now on. Raises `ValueError` with a reason that never quotes it."""
        text = self._text
        self.action_empty()
        return clean_key(text)

    def render(self) -> RenderResult:
        return Text(self.MASK) if self._text else Text("Paste or type the key", "dim")

    def check_consume_key(self, key: str, character: str | None) -> bool:
        return character is not None and character.isprintable()

    def _put(self, text: str) -> None:
        self._text = text[: MAX_KEY_LENGTH + 1]  # one too many: refused as too long, not cut
        self.refresh()

    async def _on_key(self, event: events.Key) -> None:
        if event.is_printable and event.character is not None:
            event.stop()
            event.prevent_default()
            self._put(self._text + event.character)
            return
        await super()._on_key(event)

    def _on_paste(self, event: events.Paste) -> None:
        event.stop()
        if line := next((line.strip() for line in event.text.splitlines() if line.strip()), ""):
            self._put(line)  # instead of what is there: a second paste is another try, never the rest of a key

    def action_rub_out(self) -> None:
        self._text = self._text[:-1]
        self.refresh()

    def action_empty(self) -> None:
        self._text = ""
        self.refresh()


class _ConnectDialog[T](Dialog[T]):
    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "dismiss_none", "Cancel", show=False, id="dialog.close")]

    def _hint_text(self, enter: str) -> str:
        close = close_label(getattr(self.app, "keymap", DEFAULT), with_q=False)
        return f"{enter}{f', {close} to cancel' if close else ''}"

    def _hint(self, enter: str) -> Label:
        return Label(self._hint_text(enter), id="hint")

    def action_dismiss_none(self) -> None:
        self.dismiss(None)


class ConnectPicker(_ConnectDialog[str | None]):
    """Which provider to connect: a listed one's name, or `CUSTOM`."""

    DEFAULT_CSS = f"""
    ConnectPicker {{ align: center middle; }}
    ConnectPicker > Vertical {{ {BOX} }}
    ConnectPicker OptionList {{ height: auto; max-height: 60vh; }}
    """
    AUTO_FOCUS = "OptionList"

    def __init__(self, connected: Sequence[str]) -> None:
        super().__init__()
        self.connected = list(connected)

    def _rows(self) -> list[Option]:
        listed = [
            Option(Text(f"{p.title:<11} {p.base_url}{'  (connected)' if p.name in self.connected else ''}"), id=p.name)
            for p in PRESETS.values()
        ]
        others = ", ".join(name for name in self.connected if name not in PRESETS)
        custom = Text(f"{'Custom URL':<11} any OpenAI-compatible server{f'  (connected: {others})' if others else ''}")
        return [*listed, Option(custom, id=CUSTOM)]

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label("Connect a model provider")
            yield OptionList(*self._rows())
            yield self._hint("Enter to choose")

    def on_mount(self) -> None:
        self.query_one(OptionList).highlighted = 0

    @on(OptionList.OptionSelected)
    def _selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self.dismiss(event.option.id)


class CustomScreen(_ConnectDialog[Draft | None]):
    """The name and the address of a server the list doesn't have."""

    DEFAULT_CSS = f"""
    CustomScreen {{ align: center middle; }}
    CustomScreen > Vertical {{ {BOX} }}
    CustomScreen #problem {{ color: $text-error; }}
    """
    AUTO_FOCUS = "#name"

    def __init__(self, name_problem: Callable[[str], str | None]) -> None:
        super().__init__()
        self._name_problem = name_problem

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label("Connect an OpenAI-compatible server")
            yield Input(placeholder="Name, for example my-server", id="name")
            yield Input(placeholder="Address, for example https://api.example.com/v1", id="url")
            yield Static("", id="problem", markup=False)
            yield self._hint("Enter to go on")

    @on(Input.Submitted)
    def _entered(self, event: Input.Submitted) -> None:
        event.stop()
        name, url = self.query_one("#name", Input), self.query_one("#url", Input)
        problem, wrong = self._name_problem(name.value.strip()), name
        draft = None
        if problem is None and event.input is url:
            found = checked(Draft(name.value.strip(), url.value.strip()))
            if isinstance(found, str):
                problem, wrong = found, url
            else:
                draft = found
        self.query_one("#problem", Static).update(problem or "")
        if draft is not None:
            self.dismiss(draft)
        else:
            (wrong if problem is not None else url).focus()


class KeyScreen(_ConnectDialog[Draft | None]):
    """The key of `target`, checked with its server: the draft it accepted, or None. Nothing is saved here.

    A listed provider's variable is offered first when it is set (`variable`). LM Studio is asked without a key, and the
    field appears only when it wants one."""

    DEFAULT_CSS = f"""
    KeyScreen {{ align: center middle; }}
    KeyScreen > Vertical {{ {BOX} }}
    KeyScreen OptionList {{ height: auto; }}
    """
    BINDINGS: ClassVar[list[BindingType]] = [Binding("enter", "go", "Check", show=False)]
    AUTO_FOCUS = "OptionList, KeyInput"  # one that isn't displayed takes no focus

    def __init__(
        self, target: Draft, preset: Preset | None, check: Callable[[Draft], Awaitable[None]], variable: str | None = None
    ) -> None:
        super().__init__()
        self._target = target
        self._preset = preset
        self._check = check
        self._variable = variable
        self._needs = preset.key if preset is not None else "optional"
        self._advice = ""  # said with each refusal once a server that may need no key was given one
        self._again: Draft | None = None  # what Enter on the empty field tries once more
        self._checking: Worker[None] | None = None

    def compose(self) -> ComposeResult:
        title = self._preset.title if self._preset is not None else self._target.name
        with Vertical():
            yield Label(Text(f"Connect {title}"))
            if self._preset is not None and self._preset.keys_page is not None:
                yield Label(Text(f"Make a key at {self._preset.keys_page}"))
            if self._variable is not None:
                choices = OptionList(Option(Text(f"Use {self._variable}"), id="variable"), Option("Paste a key", id="paste"))
                choices.highlighted = None  # an Enter too many must not use it
                yield choices
            field = KeyInput()
            field.display = self._variable is None and self._needs != "if_asked"
            yield field
            yield Static("This server may work without a key: leave the field empty." if self._needs == "optional" else "", id="status", markup=False)
            yield self._hint("Enter to go on" if self._variable is None else CHOOSE)

    def on_mount(self) -> None:
        if self._needs == "if_asked":
            self._begin(self._target)

    def _say(self, text: str) -> None:
        self.query_one("#status", Static).update(text)

    def _ask(self) -> None:
        """Show the field, empty, and put the focus in it."""
        for choices in self.query(OptionList):
            choices.display = False
        field = self.query_one(KeyInput)
        field.action_empty()
        field.display, field.disabled = True, False
        field.focus()

    @on(OptionList.OptionSelected)
    def _chosen(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self.query_one("#hint", Label).update(self._hint_text("Enter to go on"))
        if event.option.id == "variable":
            event.option_list.display = False
            self._begin(replace(self._target, key_env=self._variable))
        else:
            self._ask()

    def action_go(self) -> None:
        field = self.query_one(KeyInput)
        if self._checking is not None:
            return
        if not field.filled and self._again is not None:
            self._begin(self._again)
        elif not field.filled and self._needs == "optional":
            self._begin(self._target)
        elif field.display:
            self._again = None
            try:
                key = field.take()
            except ValueError as error:
                self._want_key()
                reason = str(error)
                self._say(f"{reason[0].upper()}{reason[1:]}.{self._advice}")
                return
            self._begin(replace(self._target, key=key))

    def _want_key(self) -> None:
        """A key was turned down: from now on an Enter on the empty field must not connect without one, which would also
        replace a saved key."""
        if self._needs == "optional":
            self._needs = "needed"
            self._advice = " To connect without a key, press Esc and run /connect again."

    def _begin(self, draft: Draft) -> None:
        self.query_one(KeyInput).disabled = True  # what is typed meanwhile is for nobody
        self._again = None
        self._say("Checking… Esc cancels")
        # the screen's own worker: closing the dialog cancels it
        self._checking = self.run_worker(self._run_check(draft), group="connect-check", exit_on_error=False)

    async def _run_check(self, draft: Draft) -> None:
        name = draft.name
        try:
            await self._check(draft)
        except OpenAIError as error:
            if error.refused:  # the server's own words are left out: they are about the key
                if draft.key_env is not None:
                    self._refused(f"{name} refused the key in {draft.key_env}. {SAVED_NOTHING} Paste another one.")
                elif draft.key is None:
                    self._refused(f"{name} asks for a key.")
                else:
                    self._want_key()
                    self._refused(f"{name} refused this key. {SAVED_NOTHING} Paste another one.{self._advice}")
            else:
                self._failed(draft, str(error))
        except Exception as error:  # a bug must not end the app with a key at hand
            self._failed(draft, f"{name} could not be checked ({type(error).__name__})")
        else:
            self.dismiss(draft)

    def _refused(self, text: str) -> None:
        self._checking = None
        self._needs = "needed"
        self._say(text)
        self._ask()

    def _failed(self, draft: Draft, reason: str) -> None:
        self._checking = None
        self._again = draft
        self._say(f"{reason}. {SAVED_NOTHING} Enter tries again.")
        if self._needs != "if_asked":
            self._ask()


class DisconnectPicker(_ConnectDialog[str | None]):
    """Which provider to disconnect: `(name, row)` for each."""

    DEFAULT_CSS = f"""
    DisconnectPicker {{ align: center middle; }}
    DisconnectPicker > Vertical {{ {BOX} }}
    DisconnectPicker OptionList {{ height: auto; max-height: 60vh; }}
    """
    AUTO_FOCUS = "OptionList"

    def __init__(self, rows: Sequence[tuple[str, str]]) -> None:
        super().__init__()
        self.rows = list(rows)

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label("Disconnect a model provider")
            yield OptionList(*(Option(Text(row), id=name) for name, row in self.rows))
            yield self._hint("Enter to choose")

    def on_mount(self) -> None:
        self.query_one(OptionList).highlighted = 0

    @on(OptionList.OptionSelected)
    def _selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self.dismiss(event.option.id)


class DisconnectScreen(_ConnectDialog[bool | None]):
    """The confirmation: Cancel comes first and has the focus."""

    DEFAULT_CSS = f"""
    DisconnectScreen {{ align: center middle; }}
    DisconnectScreen > Vertical {{ {BOX} }}
    DisconnectScreen > Vertical {{ border: thick $error; }}
    DisconnectScreen Horizontal {{ height: auto; }}
    DisconnectScreen Button {{ margin-right: 2; }}
    """
    AUTO_FOCUS = "#cancel"

    def __init__(self, question: str) -> None:
        super().__init__()
        self.question = question

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(self.question, id="question", markup=False)
            with Horizontal():
                yield Button("Cancel", id="cancel", variant="primary")
                yield Button("Disconnect", id="disconnect", variant="error")

    @on(Button.Pressed)
    def _pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss(event.button.id == "disconnect")
