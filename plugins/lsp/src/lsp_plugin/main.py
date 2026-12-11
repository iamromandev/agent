"""The `lsp` plugin: language-server diagnostics after a write or edit, the `lsp` navigation tool, `/lsp`, and what
the settings that turn servers on ask the user to trust."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

from sdk.plugins import AfterWrite, CommandHost, PluginCommand, PluginContext, TrustItems, TrustNeeds
from sdk.programs import read_nofollow
from sdk.text import escape_display
from sdk.tools.base import Tool

from lsp_plugin.clients.hub import LspHub
from lsp_plugin.config.lines import lsp_key, lsp_line
from lsp_plugin.config.settings import load_settings
from lsp_plugin.config.table import LspSetup, ServerSpec, read_lsp
from lsp_plugin.tools.lsp import LspTool

SOURCE_LIMIT = 2 * 1024 * 1024
STOP_REASON = "config changed"  # what /lsp shows for a server the config watch stopped
STOPPED = "LSP servers stopped"  # the clause the config-change warning gets
OFF = 'LSP is off (set "lsp": true in settings)'
HEADER = ".agent/settings.json in this folder wants to start these language servers on your machine:"
FOOTER = "Language servers run in this folder like bash; their messages are added to write and edit results."


def _items(specs: list[ServerSpec]) -> TrustItems | None:
    if not specs:
        return None
    lines = tuple(lsp_line(s) for s in specs)
    keys = tuple(lsp_key(s) for s in specs)
    return TrustItems(lines, ("language server", "language servers"), "language servers", HEADER, FOOTER, keys)


def _read_source(path: Path) -> str | None:
    """The text of a regular UTF-8 file of at most 2 MiB, opened without following a final symlink; None otherwise."""
    try:
        return read_nofollow(path, SOURCE_LIMIT).decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None


class LspPlugin:
    name = "lsp"

    def __init__(self) -> None:
        self._setup: LspSetup | None = None  # read once, in `trust_needs`, and reused by `tools`
        self._hub: LspHub | None = None

    def tool_types(self) -> Sequence[type[Tool]]:
        return (LspTool,)

    def trust_needs(
        self, global_data: Mapping[str, object] | None, project_data: Mapping[str, object] | None, workspace: Path
    ) -> TrustNeeds | None:
        setup = self._setup = read_lsp(global_data, project_data, workspace)  # may run a bounded, isolated git
        if not setup.enabled:
            return None
        project = _items([s for s in setup.servers if s.source == "project"])
        held = _items([s for s in setup.servers if s.source == "global"])
        if project is None and held is None:
            return None
        return TrustNeeds(project, held, b"")

    def tools(self, ctx: PluginContext) -> Sequence[Tool]:
        setup = self._setup if self._setup is not None else LspSetup.off()  # no settings were seen: LSP is off
        for warning in setup.warnings_text:
            ctx.warn(warning)
        if not setup.enabled:
            self._hub = None
            return []
        wait, start_wait, max_lines = load_settings(ctx.root, ctx.warn)
        self._hub = LspHub(
            setup,
            ctx.root,
            ctx.guard.env.filter(os.environ),
            project_active=ctx.project_trusted,
            global_active=ctx.global_active,
            files=ctx.files,
            wait=wait,
            start_wait=start_wait,
            max_lines=max_lines,
        )
        return [LspTool(self._hub)]

    async def after_write(self, path: Path, room: int) -> AfterWrite | None:
        hub = self._hub
        if hub is None:
            return None
        text = await asyncio.to_thread(_read_source, path)
        if text is None:
            return None
        warnings: list[str] = []
        block = await hub.block(path, text, warnings.append, room)  # Esc: the cancel propagates, the file stays written
        if not block and not warnings:
            return None
        return AfterWrite(block=block, warnings=tuple(warnings))

    def trust_withdraw(self, source: str) -> str | None:
        hub = self._hub
        if hub is None:
            return None
        names = [name for name, where in hub.sources().items() if where == source]
        if not names:
            return None
        hub.withdraw(names, STOP_REASON)
        return STOPPED

    def commands(self) -> Sequence[PluginCommand]:
        return (PluginCommand("lsp", "language servers", self._run),)

    async def _run(self, text: str, host: CommandHost) -> None:
        await host.notice("info", self.summary())

    def summary(self) -> str:
        """`<name> (<source>) <state>[: reason]` per language server in table order, then the setup warnings."""
        hub = self._hub
        if hub is None:
            return OFF
        lines = []
        for name, source, state, reason, caps in hub.listing():
            line = f"{escape_display(name)} ({source}) {state}" + (f" ({caps})" if caps else "")
            lines.append(f"{line}: {escape_display(reason)}" if reason else line)
        lines.extend(hub.warnings)
        return "\n".join(lines) if lines else "No language servers found."

    async def close(self) -> None:
        if self._hub is not None:
            await self._hub.close()  # shutdown, then the process groups are killed

    def kill(self) -> None:
        if self._hub is not None:
            self._hub.kill_all()  # a server still running; safe to call twice


def plugin() -> LspPlugin:
    """The entry point: a function, so every discovery builds a fresh plugin (it holds the run's settings and hub)."""
    return LspPlugin()
