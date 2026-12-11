"""The prompt for a project's MCP servers. Fail-safe: Escape, or a stray Enter, does not trust them."""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

from engine.mcp.config import ServerConfig
from engine.trust import command_line, env_note, trust_lines
from rich.text import Text
from sdk.text import escape
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Label, OptionList
from textual.widgets.option_list import Option


def describe(server: ServerConfig) -> Text:
    """One server: its name, the command line, the names of the env vars it sets, and whether it replaces a global
    server. A `Text`, never markup, with every odd character escaped."""
    text = Text()
    name = escape(server.name)
    text.append(f"{name}:" if server.url is not None else name, "bold")
    text.append(f"{' ' if server.url is not None else '  '}{command_line(server)}")
    if note := env_note(server):
        text.append(f"  {note}", "dim")
    if server.overrides_global:
        text.append(f"\n  overrides the global '{name}'", "dim")
    return text


class McpTrustScreen(ModalScreen[bool]):
    DEFAULT_CSS = """
    McpTrustScreen { align: center middle; }
    McpTrustScreen > Vertical {
        width: 90%;
        max-height: 90%;
        height: auto;
        border: thick $warning;
        background: $surface;
        padding: 0 1;
    }
    McpTrustScreen #servers { height: auto; max-height: 15; }
    McpTrustScreen #servers:focus { border-left: thick $accent; }
    McpTrustScreen OptionList { height: auto; }
    """
    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "decline", "Don't trust", show=False, id="dialog.close")]
    AUTO_FOCUS = "OptionList"

    def __init__(self, servers: Sequence[ServerConfig]) -> None:
        super().__init__()
        self.servers = list(servers)

    def compose(self) -> ComposeResult:
        ask = trust_lines("mcp_trust", servers=self.servers)  # the texts; each server is drawn styled
        with Vertical():
            for line in ask.header:
                yield Label(Text(line))
            with VerticalScroll(id="servers"):
                for server in self.servers:
                    yield Label(describe(server))
            for line in ask.footer:
                yield Label(Text(line))
            # "Don't trust" comes first and is highlighted from the start: a stray Enter must never start a process.
            choices = OptionList(Option(ask.decline, id="decline"), Option(ask.accept, id="trust"))
            choices.highlighted = 0
            yield choices

    @on(OptionList.OptionSelected)
    def _selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self.dismiss(event.option.id == "trust")

    def action_decline(self) -> None:
        self.dismiss(False)
