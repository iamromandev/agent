"""The `format` plugin: formatters that run on a file after a write or edit, `/format`, and what the settings that turn
them on ask the user to trust. It offers no tool: its work is the `after_write` hook."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from pathlib import Path

from sdk.plugins import AfterWrite, CommandHost, PluginCommand, PluginContext, TrustItems, TrustNeeds
from sdk.programs import read_nofollow
from sdk.tools.base import Tool

from format_plugin.clients.runner import FILE_LIMIT, NOTE_LIMIT, FormatHub
from format_plugin.config.lines import format_key, format_line
from format_plugin.config.settings import load_timeout
from format_plugin.config.table import FormatSetup, FormatterSpec, read_format, trust_evidence

STOP_REASON = "config changed"  # what /format shows for a formatter the config watch stopped
STOPPED = "formatters stopped"  # the clause the config-change warning gets
OFF = 'formatting is off (set "format": true in settings)'
HEADER = ".agent/settings.json in this folder wants to run these formatters on files the agent writes:"
FOOTER = "Formatters run in this folder like bash, on every file you edit that they match."


def _items(specs: list[FormatterSpec]) -> TrustItems | None:
    if not specs:
        return None
    lines = tuple(format_line(s) for s in specs)
    keys = tuple(format_key(s) for s in specs)
    return TrustItems(lines, ("formatter", "formatters"), "formatters", HEADER, FOOTER, keys)


def _note(text: str) -> str:
    """`text` (a note without its closing bracket) as a whole note within the loop's limit, which would cut the `]` off."""
    room = NOTE_LIMIT - 1
    return (text if len(text) <= room else text[: room - 1] + "…") + "]"


class FormatPlugin:
    name = "format"

    def __init__(self) -> None:
        self._setup: FormatSetup | None = None  # read once, in `trust_needs`, and reused by `tools`
        self._hub: FormatHub | None = None

    def tool_types(self) -> Sequence[type[Tool]]:
        return ()

    def trust_needs(
        self, global_data: Mapping[str, object] | None, project_data: Mapping[str, object] | None, workspace: Path
    ) -> TrustNeeds | None:
        setup = self._setup = read_format(global_data, project_data, workspace)
        if not setup.enabled:
            return None
        project = _items([s for s in setup.formatters if s.source == "project"])
        held = _items([s for s in setup.formatters if s.source == "global"])
        evidence = trust_evidence(setup)
        if project is None and held is None and not evidence:
            return None
        return TrustNeeds(project, held, evidence)

    def tools(self, ctx: PluginContext) -> Sequence[Tool]:
        setup = self._setup if self._setup is not None else FormatSetup.off()  # no settings were seen: formatting is off
        for warning in setup.warnings:
            ctx.warn(warning)
        self._hub = (
            FormatHub(
                setup,
                ctx.root,
                ctx.guard,
                timeout=load_timeout(ctx.root, ctx.warn),
                project_active=ctx.project_trusted,
                global_active=ctx.global_active,
            )
            if setup.enabled
            else None
        )
        return []

    async def after_write(self, path: Path, room: int) -> AfterWrite | None:
        hub = self._hub
        if hub is None:
            return None
        try:
            written = await asyncio.to_thread(read_nofollow, path, FILE_LIMIT)
        except OSError:
            return None
        outcomes = await hub.format(path, written)  # Esc: the hub kills the formatter and puts the file back
        if not outcomes:
            return None
        notes = tuple(
            _note(f"[format {o.name} failed: {o.error}" if o.error else f"[formatted by {o.name}: {o.changed_lines} lines changed")
            for o in outcomes
            if o.error or o.changed_lines
        )
        return AfterWrite(notes, any(o.changed_lines for o in outcomes))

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
        return (PluginCommand("format", "formatters that run after write and edit", self._run),)

    async def _run(self, text: str, host: CommandHost) -> None:
        await host.notice("info", self.summary())

    def summary(self) -> str:
        """`<name> (<source>) <found|not found|off[: reason]>  <extensions>` per formatter, then the setup warnings."""
        hub = self._hub
        if hub is None:
            return OFF
        lines = [*hub.listing(), *hub.warnings]
        return "\n".join(lines) if lines else "No formatters found."

    async def close(self) -> None:
        self.kill()  # a formatter still running when the app quits is stopped, as the engine did

    def kill(self) -> None:
        if self._hub is not None:
            self._hub.kill_all()  # a formatter still running; safe to call twice


def plugin() -> FormatPlugin:
    """The entry point: a function, so every discovery builds a fresh plugin (it holds the run's settings and hub)."""
    return FormatPlugin()
