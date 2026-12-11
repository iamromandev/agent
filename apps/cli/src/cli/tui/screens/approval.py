"""The approval dialog. Fail-closed: only an explicit choice allows a call; Escape yields None."""

from __future__ import annotations

from typing import ClassVar

from engine.approval import ApprovalRequest, Choice, Decision
from rich.syntax import Syntax
from rich.text import Text
from sdk.text import escape
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, Label, OptionList, Static
from textual.widgets.option_list import Option

from cli.tui.styles import TOOL_NAME, diff_theme


def _title(what: str) -> Text:
    """`Allow <tool> <rest>?` with the tool name bold; `what` is shown as written."""
    name, space, rest = what.partition(" ")
    text = Text("Allow ")
    text.append(name, TOOL_NAME)
    text.append(f"{space}{rest}?")
    return text


def _save_label(tool: str, rule: str) -> str:
    """The "Always here" option: the rule it writes to `.agent/settings.json`, or "every <tool> call" for a bare tool."""
    what = f"every {escape(tool)} call" if rule == tool else escape(rule)
    return f"Always here: {what}"


class ApprovalScreen(ModalScreen[Decision | None]):
    DEFAULT_CSS = """
    ApprovalScreen { align: center middle; }
    ApprovalScreen > Vertical {
        width: 90%;
        max-height: 90%;
        height: auto;
        border: thick $warning;
        background: $surface;
        padding: 0 1;
    }
    ApprovalScreen #preview { max-height: 20; overflow-y: auto; }
    ApprovalScreen OptionList { height: auto; }
    ApprovalScreen Input { display: none; }
    ApprovalScreen Input.-visible { display: block; }
    """
    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "dismiss_none", "Deny and interrupt", show=False, id="dialog.close")]
    AUTO_FOCUS = "OptionList"

    def __init__(self, request: ApprovalRequest) -> None:
        super().__init__()
        self.request = request
        preview = request.preview
        self.preview_text = preview.body if preview is not None else ""

    def compose(self) -> ComposeResult:
        request, preview = self.request, self.request.preview
        with Vertical():
            yield Label(_title(preview.title if preview else request.label), id="title")
            if request.protected:
                # The path was resolved from the call's argument: escaped, never read as markup.
                yield Static(Text(f"Protected path: {escape(request.protected_path)}", "bold"), id="protected")
            if request.subagent:
                yield Static(Text(f"Subagent: {escape(request.subagent)}", "bold"), id="subagent")
            if preview is not None:
                theme = diff_theme(self.app.current_theme.dark)
                body = (
                    Syntax(preview.body, "diff", theme=theme, word_wrap=True)
                    if preview.kind == "diff"
                    else Text(preview.body)
                )
                yield Static(body, id="preview")
            options = [Option("Allow once", id="once")]
            if request.allow_always:
                options.append(Option("Always", id="always"))
            if request.save_rule is not None:
                # Says what it saves: the rule comes from the call, so it is escaped and never read as markup.
                options.append(Option(Text(_save_label(request.tool, request.save_rule)), id="project"))
            options.append(Option("Deny…", id="deny"))
            choices = OptionList(*options)
            # Default to Deny: a stray Enter (or two) must never approve a call. Set here, not on mount, so a choice
            # made between compose and mount is not reset.
            choices.highlighted = choices.option_count - 1
            yield choices
            yield Input(placeholder="Note for the model (optional), Enter to deny", id="note")

    @on(OptionList.OptionSelected)
    def _selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        match event.option.id:
            case "once":
                self.dismiss(Decision(Choice.ONCE))
            case "always" if self.request.allow_always:
                self.dismiss(Decision(Choice.ALWAYS))
            case "project" if self.request.allow_always and self.request.allow_save:
                self.dismiss(Decision(Choice.PROJECT))
            case "deny":
                note = self.query_one(Input)
                note.add_class("-visible")
                note.focus()

    @on(Input.Submitted)
    def _note_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self.dismiss(Decision(Choice.DENY, event.value.strip()))

    def action_dismiss_none(self) -> None:
        self.dismiss(None)
