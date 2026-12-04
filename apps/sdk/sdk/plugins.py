"""The plugin contract: what a plugin implements and what it is given.

Discovery and loading live in the engine; this module only holds the types, so a plugin depends on nothing else.

Required (the `Plugin` protocol): `name`, `tool_types()`, `tools(ctx)`.

Optional members, read with `getattr` (they are not in the protocol, so a tools-only plugin stays valid):
- `commands() -> Sequence[PluginCommand]`: slash commands (no arguments, side-effect free; handlers use state the
  plugin built in `tools(ctx)`). A handler runs in the app's message handling, so it must return quickly and use
  `host.start(job)` for anything slow.
- `busy() -> str | None`: a reason while the plugin is busy; `/workflow run` and `/workflow resume` are refused with it.
- `async close() -> None`: shutdown hook, called first when the app quits; it gets 5 seconds.
- `kill() -> None`: synchronous kill hook, called in the final cleanup. It may run after `close()` already ran and
  when the launch failed, so it must be safe to call more than once.

`PluginContext.warn` is collected only during `tools(ctx)`; a later call is ignored. Text a plugin hands to the host
(notices, status, the busy reason, help) is escaped and cut by the host.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NamedTuple, Protocol, runtime_checkable

from sdk.guardrails.setup import Guardrails
from sdk.tools.base import Tool

Level = Literal["info", "warn", "error"]


def _ignore(text: str) -> None:
    return None


class CommandHost(Protocol):
    async def notice(self, level: Level, text: str) -> None:
        """Show a notice (redacted by the host; display only)."""
        ...

    def start(self, job: Callable[[], Awaitable[None]]) -> bool:
        """Run a background job; False when this plugin's job already runs."""
        ...

    def status(self, text: str | None) -> None:
        """Set the status-bar background line; None clears it."""
        ...

    def turn_active(self) -> bool: ...

    def workflow_active(self) -> bool: ...


@dataclass(frozen=True)
class PluginCommand:
    name: str  # [a-z0-9-]{1,32}
    help: str  # one line
    run: Callable[[str, CommandHost], Awaitable[None]]  # (text after the name, stripped; host)


class PluginContext(NamedTuple):
    settings: Any  # the engine's `Settings` (typed loosely: the SDK never imports the engine)
    guard: Guardrails
    root: Path
    warn: Callable[[str], None] = _ignore  # a launch warning; the loader shows it as "plugin <name>: <text>"


@runtime_checkable
class Plugin(Protocol):
    name: str

    def tool_types(self) -> Sequence[type[Tool]]:
        """The tool classes the plugin may offer (side-effect free; used for the rules probe before settings are read)."""
        ...

    def tools(self, ctx: PluginContext) -> Sequence[Tool]:
        """The tool instances for this run; none (an extra is missing) is not an error."""
        ...
