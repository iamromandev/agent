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

- `trust_needs(global_data, project_data, workspace) -> TrustNeeds | None`: what the plugin starts or runs because
  of the settings files and that therefore waits for the user's trust. `project` (items waiting for project trust,
  listed in the project prompt) and `global_items` (listed in the global prompt while the launch marker holds) carry
  prompt `lines` that must already be escaped with `sdk.text.visible` (the engine fails a plugin whose lines change
  under it; `noun`, `plural`, `header` and `footer` are escaped by the engine); `evidence` (bytes) is part of what is
  trusted: the engine hashes, after the project settings' bytes, a framed record of the plugin's name, its listed
  `project` lines (as the prompt shows them) and its evidence, so a changed item list, evidence or plugin asks again.
  Lines are checked: no escapes and no run of 3 or more spaces (two, as in `cmd  (env: A)`, are fine). Called once at launch with
  each file's parsed top-level object (None when it has none), for plugins that are not switched off. It must be
  cheap, free of side effects (but for a bounded, isolated subprocess such as a `git` call, as the lsp plugin's `.venv`
  lookup makes) and independent of the process environment beyond what it fingerprints: it also runs
  in the `--shared` daemon (which loads no plugin otherwise), and the app and the daemon must hash the same bytes.
  A malformed answer (wrong types) or a raise makes the plugin count as failed for the run (one warning, not
  loaded, contributes nothing). Project items with no settings file and no evidence still wait for trust. Gate your
  own work on `PluginContext.project_trusted()` / `global_active()`.
- `async after_write(path: Path, room: int) -> AfterWrite | None`: called after a successful `write` or `edit` by the main
  agent (never for `task` children, custom agents or workflows, and not for files the config watch guards), before
  the language-server diagnostics. `path` is any path a main-agent write/edit changed except config-watched files, so
  the plugin must itself refuse protected paths, paths outside the workspace, symlinks, files with more than one hard
  link and non-regular files (as the format plugin does). `room` is the number of characters left in the result for
  this plugin's notes and block (the tool output limit minus the output so far, minus 2 for the separators: a newline
  before notes, a blank line before a block; never negative, 0 means no room is left; plugins run in name order and
  each sees the file and the output as the earlier ones left them). The engine adds only whole lines and drops what
  overflows at a line boundary. `AfterWrite.notes` (a tuple of str) are appended
  to the tool result, one per line; `changed` is informational (the engine always rehashes); a bare str for `notes` is one note, each note is escaped and cut to 200 characters. The engine rehashes the file in
  the undo log after the plugins ran whatever they answered (even on a raise), so `/undo` restores the pre-call
  content; a raise or a malformed answer is one warning and the next plugin still runs. `AfterWrite.block` (a str,
  possibly multi-line) is placed after a blank line, each line escaped, and the whole addition (notes and block) is cut
  to fit the output limit: the tool's own text is never cut. `AfterWrite.warnings` (a tuple of str) become warn notices,
  each escaped and cut to 200 characters. A `block` that is not a str, or `warnings` that is not a tuple or list of
  str, is that plugin's failure (one warning); its valid notes are kept.
- `trust_withdraw(source: "project" | "global") -> str | None`: called when the config watch saw the project's
  trust-relevant files (or the global settings file) change; stop what that source's trust covered for the rest of
  the run and return a short clause for the warning (None: nothing to say).

Operations: a command can run `host.start_operation(job, label=, busy=)` for work that must hold the turn claim, ask
the model, get one plan approval and run tool calls under every normal check; see `sdk.operations`. All texts it
takes are raw: the host escapes and redacts them.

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

    # Optional (read with getattr, not part of the contract):
    # - `refusal(command) -> str | None`: the host's busy line while a turn, a session switch or a workflow blocks
    #   `command`, else None.
    # - `start_operation(job, *, label, busy) -> str | None`: run `job(op)` as an operation (`sdk.operations`) that holds
    #   the turn claim; `busy` is the line shown to anything it blocks, `label` names it in dialogs. None: started;
    #   else the refusal line (`--shared`, a turn, switch or operation running, a plugin's `busy()`).
    # - `operation_refusal(*, label, busy) -> str | None`: the line `start_operation` would answer with now, without
    #   starting anything (None: it would start).
    # - `cancel_operation() -> bool`: cancel the operation this plugin started; False when none runs.
    # - `plan_mode() -> bool`: is the main agent in plan mode?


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


def _no() -> bool:
    return False


def _unknown() -> Sequence[str] | None:
    return None


class PluginContext(NamedTuple):
    settings: Any  # the engine's `Settings` (typed loosely: the SDK never imports the engine)
    guard: Guardrails
    root: Path
    warn: Callable[[str], None] = _ignore  # a launch warning; the loader shows it as "plugin <name>: <text>"
    # Wrap a write of watched files: `with ctx.own_write([paths]): ...` so the config watch accepts them silently.
    own_write: Callable[[Iterable[Path]], AbstractContextManager[None]] = _no_own_write
    # Is the project's settings trust given (and not revoked)? Is the global config active (no launch marker, no
    # change seen)? Both fail closed on a bare context; gate whatever `trust_needs` described on them.
    project_trusted: Callable[[], bool] = _no
    global_active: Callable[[], bool] = _no
    # The app's workspace file list (workspace-relative paths), or None while it is not known (still being built) and
    # always outside the app. Cheap to call; a raising source gives None.
    files: Callable[[], Sequence[str] | None] = _unknown


@dataclass(frozen=True)
class TrustItems:
    """What a plugin lists in a trust prompt (escaped by the plugin with `sdk.text.visible`)."""

    lines: tuple[str, ...]  # prompt lines
    noun: tuple[str, str]  # ("formatter", "formatters"): for counts like "1 formatter"
    plural: str  # "formatters": the accept button's name list and the decline notice
    header: str = ""  # project prompt header line (the global prompt ignores it)
    footer: str = ""  # project prompt footer line
    # What the engine hashes into the trust decision for each item, instead of `lines`, when given: same length as
    # `lines`, escaped like them. Keys must not depend on the environment (PATH, the current venv, the shell that
    # started the daemon), so the same project is trusted the same way everywhere; the prompt still shows `lines`.
    # `None` (default): the engine hashes the lines as shown.
    keys: tuple[str, ...] | None = None
    # Global items only (never hashed): True when what the item names is read once at launch, so trusting it turns it
    # on only at the next launch. The global prompt's footer and the trust notice then say so, as for the engine's own held config.
    next_launch: bool = False


@dataclass(frozen=True)
class TrustNeeds:
    """What a plugin's settings need the user to trust."""

    project: TrustItems | None = None  # items that wait for project trust
    global_items: TrustItems | None = None  # listed in the global prompt while the launch marker holds
    evidence: bytes = b""  # appended to the project settings' bytes in what is trusted


@dataclass(frozen=True)
class AfterWrite:
    """What a plugin's `after_write` hook did to a file the agent just wrote."""

    notes: tuple[str, ...] = ()  # appended to the tool result, one per line
    changed: bool = False  # informational only: the engine rehashes the file in the undo log after any after_write plugin ran
    block: str = ""  # multi-line text placed after a blank line, escaped per line, cut to fit the output limit
    warnings: tuple[str, ...] = ()  # warn notices, escaped, 200 characters each


@runtime_checkable
class Plugin(Protocol):
    name: str

    def tool_types(self) -> Sequence[type[Tool]]:
        """The tool classes the plugin may offer (side-effect free; used for the rules probe before settings are read)."""
        ...

    def tools(self, ctx: PluginContext) -> Sequence[Tool]:
        """The tool instances for this run; none (an extra is missing) is not an error."""
        ...
