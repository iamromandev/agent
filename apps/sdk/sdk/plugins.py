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
- `prompt_section(window: int, chars_per_token: int) -> str | None`: a section of the main agent's system prompt,
  placed after the skills section and before the agents section; asked each time the prompt is built (`window` is the
  model's context window in tokens). None or empty adds nothing. It may be called more than once per request and
  from a worker thread (the context estimate builds the prompt too), so keep it cheap and thread-safe. A failure
  gives no section and one warning that shows at the next request. Never asked for `task` children, custom agents
  or workflow children.
- `session_reset() -> None`: called when the main agent starts and on every reset (`/new`, `/clear`, session switch,
  resume), always after a config-watch check.
- `watch_folders() -> Sequence[Path]`: folders the config watch fingerprints for this plugin (read once, right after
  `tools(ctx)`; links are not followed; the state at launch is the baseline).
- `watch_changed(paths: Sequence[Path], cause: str) -> WatchReply | None`: called when something changed in those
  folders that the plugin did not write itself (`PluginContext.own_write`). `paths` are only this plugin's, `cause` is
  already escaped. It may run on any thread. None says nothing. Both texts of a `WatchReply` must be `str`: the
  host escapes them (control characters written out) and cuts `alone` to 2,000 and `clause` to 200 characters; any
  other answer is reported as a plugin failure. Folders must be absolute and must not overlap the agent's config or
  another plugin's. A plugin's folders never revoke trust.

A hook that raises is one launch or run warning `plugin <name> failed: <Class>: <text>` and never breaks the host.

`PluginContext.warn` is collected only during `tools(ctx)`; a later call is ignored. Text a plugin hands to the host
(notices, status, the busy reason, help) is escaped and cut by the host.
"""

from __future__ import annotations

import contextlib
from collections.abc import Awaitable, Callable, Iterable, Sequence
from contextlib import AbstractContextManager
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

    # Optional (read with getattr, not part of the contract): `refusal(command) -> str | None`, the host's busy
    # line while a turn, a session switch or a workflow blocks `command`, else None.


@dataclass(frozen=True)
class PluginCommand:
    name: str  # [a-z0-9-]{1,32}
    help: str  # one line
    run: Callable[[str, CommandHost], Awaitable[None]]  # (text after the name, stripped; host)


@dataclass(frozen=True)
class WatchReply:
    """A plugin's answer to a change in its watched folders (the host escapes and cuts both texts)."""

    alone: str  # the whole warning when only this plugin's folders changed
    clause: str  # appended to the engine's warning when engine areas changed too


def _no_own_write(paths: Iterable[Path]) -> AbstractContextManager[None]:
    return contextlib.nullcontext()


class PluginContext(NamedTuple):
    settings: Any  # the engine's `Settings` (typed loosely: the SDK never imports the engine)
    guard: Guardrails
    root: Path
    warn: Callable[[str], None] = _ignore  # a launch warning; the loader shows it as "plugin <name>: <text>"
    # Wrap a write of watched files: `with ctx.own_write([paths]): ...` so the config watch accepts them silently.
    own_write: Callable[[Iterable[Path]], AbstractContextManager[None]] = _no_own_write


@runtime_checkable
class Plugin(Protocol):
    name: str

    def tool_types(self) -> Sequence[type[Tool]]:
        """The tool classes the plugin may offer (side-effect free; used for the rules probe before settings are read)."""
        ...

    def tools(self, ctx: PluginContext) -> Sequence[Tool]:
        """The tool instances for this run; none (an extra is missing) is not an error."""
        ...
