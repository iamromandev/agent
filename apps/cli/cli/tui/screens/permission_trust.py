"""The prompt for a project's permission rules and hooks. Fail-safe: Escape, or a stray Enter, does not trust them."""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

from rich.text import Text
from sdk.plugins import TrustItems
from src.format.config import FormatterSpec
from src.hooks.config import HookEntry
from src.lsp.config import ServerSpec
from src.permissions.rules import Rule
from src.trust import TrustAsk, sort_rules, trust_lines
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Label, OptionList
from textual.widgets.option_list import Option


class PermissionTrustScreen(ModalScreen[bool]):
    DEFAULT_CSS = """
    PermissionTrustScreen { align: center middle; }
    PermissionTrustScreen > Vertical {
        width: 90%;
        max-height: 90%;
        height: auto;
        border: thick $warning;
        background: $surface;
        padding: 0 1;
    }
    PermissionTrustScreen Label { width: 100%; }
    PermissionTrustScreen #rules { height: auto; max-height: 15; overflow-x: hidden; }
    PermissionTrustScreen #rules:focus { border-left: thick $accent; }
    PermissionTrustScreen OptionList { height: auto; }
    """
    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "decline", "Don't trust", show=False)]
    AUTO_FOCUS = "OptionList"

    def __init__(
        self,
        rules: Sequence[Rule] = (),
        hooks: Sequence[HookEntry] = (),
        *,
        ask: TrustAsk | None = None,
        lsp: Sequence[ServerSpec] = (),
        formatters: Sequence[FormatterSpec] = (),
        extra: Sequence[TrustItems] = (),
    ) -> None:
        """The project's rules and hooks, or (`ask`) a prompt whose texts were built elsewhere: the daemon's trust
        prompts in `--shared` mode, of any kind."""
        super().__init__()
        self.hooks = list(hooks)
        self.lsp = list(lsp)
        self.formatters = list(formatters)
        self.extra = list(extra)  # what plugins list (their own lines, header and footer)
        # What allows the most comes first: a bare tool, a prefix; then the exact calls, in the file's order.
        self.rules = sort_rules(rules)
        self.ask = ask

    def compose(self) -> ComposeResult:
        ask = self.ask or trust_lines("permission_trust", rules=self.rules, hooks=self.hooks, lsp=self.lsp, formatters=self.formatters, extra=self.extra)
        with Vertical():
            yield Label(Text(ask.title, "bold"), id="title")
            for line in ask.header:
                yield Label(Text(line))
            with VerticalScroll(id="rules"):
                for line in ask.lines:
                    yield Label(Text(line))  # a `Text`, never markup; odd characters escaped, wrapped
            for line in ask.footer:
                yield Label(Text(line))
            # "Don't trust" comes first and is highlighted from the start: a stray Enter must never allow a call.
            choices = OptionList(Option(ask.decline, id="decline"), Option(ask.accept, id="trust"))
            choices.highlighted = 0
            yield choices

    @on(OptionList.OptionSelected)
    def _selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self.dismiss(event.option.id == "trust")

    def action_decline(self) -> None:
        self.dismiss(False)
