"""The operation contract: what a plugin command gets when it starts an operation (`CommandHost.start_operation`).

An operation holds the host's turn claim while it runs (messages, `/new`, `/undo` and the like are refused with the
busy line the plugin supplied), may ask the main agent's model outside the conversation, may ask the user once to
approve a plan, runs tool calls through the main agent's tools (every normal check applies: deny rules, plan mode,
argument checks, hooks, protected-path asks, guarded settings writes, redaction, the config watch and the undo log)
and shows a status line and transcript lines. Esc, `cancel_operation` and quitting cancel it: the job sees
`asyncio.CancelledError`. The operation ends when its job returns: a kept reference then raises
`RuntimeError("operation has ended")` from `call`, `ask`, `approve` and `unit`.

Every text a plugin passes in is RAW: the host escapes and redacts it (and fails closed when redaction fails).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from typing import Any, Literal, Protocol

from sdk.provider import Message, ProviderError, ToolCall
from sdk.tools.base import Tool, ToolContext, ToolResult


class UndoUnit(Protocol):
    keep: bool  # False: the operation leaves no /undo entry (set it True once something may have changed)


class Operation(Protocol):
    ctx: ToolContext

    def tools(self) -> Sequence[Tool]:
        """The main agent's tools, as offered now."""
        ...

    def denied(self, tool: Tool, args: Mapping[str, Any]) -> str | None:
        """The deny-rule verdict for a call (`denied by rule <rule> (<source>)`), else None."""
        ...

    def plan_mode(self) -> bool:
        """Is the main agent in plan mode (read-only)?"""
        ...

    def unit(self, prompt: str) -> AbstractAsyncContextManager[UndoUnit]:
        """The operation's one undo unit (at most once per operation); `prompt` is what `/undo` puts back in the input."""
        ...

    async def ask(self, messages: Sequence[Message]) -> str | ProviderError:
        """One model request outside the history, no tools: the reply text or the provider's error. Recorded as usage."""
        ...

    async def approve(self, title: str, text: str, ids: Collection[str]) -> bool:
        """One approval dialog (Allow once / Deny, never Always). Only on Allow do `ids` (tool-call ids) join this
        operation's approved set, whose calls skip the per-call dialog and nothing else."""
        ...

    async def call(self, call: ToolCall, progress: Callable[[str], None]) -> ToolResult:
        """Run one tool call through the main agent's tools; `progress` gets the tool's live progress text."""
        ...

    def status(self, text: str | None) -> None:
        """Set the status line (the host adds the spinner and the clock); None clears it."""
        ...

    def line(self, level: Literal["info", "warn", "error"], text: str) -> None:
        """Show a transcript line."""
        ...
