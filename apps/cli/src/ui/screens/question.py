"""The `ask_user` dialog: one question from the model. Nothing is preselected; Escape skips it (None)."""

from __future__ import annotations

from typing import ClassVar

from engine.questions import Question
from rich.text import Text
from sdk.text import escape_display
from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical, VerticalScroll
from textual.widgets import Input, OptionList, Static
from textual.widgets.option_list import Option

from src.ui.screens.dialog import Dialog

OTHER = "Type another answer…"


def _literal(text: str) -> Text:
    """The model's text as plain text (never markup), control characters written out and line breaks kept."""
    return Text("\n".join(escape_display(line) for line in text.split("\n")))


class AnswerInput(Input):
    """One line, which keeps all of a pasted text: its line breaks become spaces (`Input` keeps only the first)."""

    def _on_paste(self, event: events.Paste) -> None:
        event.prevent_default()  # `Input`'s own handler
        event.stop()
        self.replace(" ".join(event.text.splitlines()), *self.selection)


class QuestionScreen(Dialog[str | None]):
    DEFAULT_CSS = """
    QuestionScreen { align: center middle; }
    QuestionScreen > Vertical {
        width: 90%;
        max-height: 90%;
        height: auto;
        border: thick $accent;
        background: $surface;
        padding: 0 1;
    }
    QuestionScreen VerticalScroll { height: auto; max-height: 30vh; }
    QuestionScreen OptionList { height: auto; max-height: 40vh; }
    QuestionScreen Input { display: none; }
    QuestionScreen Input.-visible { display: block; }
    """
    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "skip", "Skip the question", show=False, id="dialog.close")]

    AUTO_FOCUS = "OptionList, Input"  # the options when there are any; a hidden input takes no focus

    def __init__(self, question: Question) -> None:
        super().__init__()
        self.question = question

    def compose(self) -> ComposeResult:
        with Vertical():
            with VerticalScroll():
                yield Static(_literal(self.question.question), id="question")
            answer = AnswerInput(placeholder="Your answer, Enter to send", id="answer")
            if not self.question.options:
                answer.add_class("-visible")
            else:
                options = [Option(_literal(text), id=str(n)) for n, text in enumerate(self.question.options)]
                choices = OptionList(*options, Option(OTHER, id="other"))
                choices.highlighted = None  # a stray Enter must never answer
                yield choices
            yield answer

    @on(OptionList.OptionSelected)
    def _selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        if event.option.id == "other":
            answer = self.query_one(Input)
            answer.add_class("-visible")
            answer.focus()
        else:
            self.dismiss(self.question.options[int(event.option.id or 0)])

    @on(Input.Submitted)
    def _typed(self, event: Input.Submitted) -> None:
        event.stop()
        if event.value.strip():
            self.dismiss(event.value.strip())

    def action_skip(self) -> None:
        self.dismiss(None)
