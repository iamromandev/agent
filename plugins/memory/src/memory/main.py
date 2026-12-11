"""The `memory` plugin: the `memory` tool, the `/memory` command, the prompt index and the hold of entries a command
changed behind the agent's back."""

from __future__ import annotations

import asyncio
import contextlib
import os
import threading
from collections.abc import Callable, Iterable, Sequence
from contextlib import AbstractContextManager
from pathlib import Path

from sdk.plugins import CommandHost, PluginCommand, PluginContext, WatchReply
from sdk.text import escape, escape_display
from sdk.tools.base import Tool

from memory.config import settings as config
from memory.files.store import NAME, Memories, MemoryRefused, MemoryStore, Scope, memory_dirs
from memory.tools.memory import MemoryTool

MEMORY_USAGE = "usage: /memory [delete [global:]<name>]"
NOTICE_LIMIT = 4_000  # the host cuts a notice here: longer output goes out in several


def _no_own_write(paths: Iterable[Path]) -> AbstractContextManager[None]:
    return contextlib.nullcontext()


def _chunks(text: str) -> list[str]:
    """`text` in pieces of at most `NOTICE_LIMIT` characters, cut at line boundaries (a longer line is cut hard)."""
    pieces: list[str] = []
    current = ""
    for line in text.split("\n"):
        while len(line) > NOTICE_LIMIT:
            if current:
                pieces.append(current)
                current = ""
            pieces.append(line[:NOTICE_LIMIT])
            line = line[NOTICE_LIMIT:]
        joined = f"{current}\n{line}" if current else line
        if len(joined) > NOTICE_LIMIT:
            pieces.append(current)
            joined = line
        current = joined
    pieces.append(current)
    return pieces


class MemoryPlugin:
    name = "memory"

    def __init__(self) -> None:
        self.share = 0.0
        self.store: MemoryStore | None = None  # None: off (share 0) or unusable
        self.memories = Memories((), ())
        self._problem = False  # the share is above 0 but the store cannot be used
        self._lock = threading.Lock()  # the index is read from the request thread and replaced by the loop
        self._own_write: Callable[[Iterable[Path]], AbstractContextManager[None]] = _no_own_write

    def tool_types(self) -> Sequence[type[Tool]]:
        return (MemoryTool,)

    def tools(self, ctx: PluginContext) -> Sequence[Tool]:
        self.store = None
        self._problem = False
        self.share = config.load_share(ctx.root, ctx.warn)
        if self.share <= 0:
            return []
        store = MemoryStore(ctx.root)
        if store.problem is not None:
            ctx.warn(f"memory is off: {store.problem}")
            self._problem = True
            return []
        for warning in store.load().warnings:
            ctx.warn(warning)
        self.store = store
        self._own_write = ctx.own_write
        self.reload()
        return [MemoryTool(store, self._index, self.reload, ctx.own_write)]

    def _index(self) -> Memories:
        with self._lock:
            return self.memories

    def reload(self) -> None:
        """Read the memory folders again: the next request lists what is there now."""
        store = self.store
        if store is not None:
            loaded = store.load()
            with self._lock:
                self.memories = loaded

    def session_reset(self) -> None:
        self.reload()

    def watch_folders(self) -> Sequence[Path]:
        if self.store is None:
            return ()
        return memory_dirs(self.store.workspace, os.environ, Path.home())

    def prompt_section(self, window: int, chars_per_token: int) -> str | None:
        store = self.store
        if store is None:
            return None
        return self._index().section(int(self.share * window) * chars_per_token, store.held_snapshot())

    def watch_changed(self, paths: Sequence[Path], cause: str) -> WatchReply | None:
        """Hold the entries a command changed out of the prompt for the rest of the run."""
        store = self.store
        if store is None:
            return None
        names: list[str] = []
        for path in paths:
            for scope in ("project", "global"):
                folder = store.folder(scope)
                if path.parent == folder and path.suffix == ".md" and not path.name.startswith("."):
                    store.hold(scope, path.stem)
                    names.append(f"{scope} {path.stem}")
                elif path == folder:  # the folder itself came or went: everything in it is suspect
                    with contextlib.suppress(Exception):
                        for entry in store.load().entries:
                            if entry.scope == scope:
                                store.hold(scope, entry.name)
                    names.append(f"{scope} folder")
                elif path.parent == folder:
                    names.append(f"{scope} {path.name}")
        held = ", ".join(dict.fromkeys(escape(n) for n in names)) or "memory folder"
        return WatchReply(
            f"memory changed by {cause}: {held}; changed memories are left out until the next launch",
            "changed memories are left out until the next launch",
        )

    def commands(self) -> Sequence[PluginCommand]:
        if self.share <= 0:
            return ()
        return (PluginCommand("memory", "saved memories (/memory delete <name>)", self._run),)

    # /memory

    def _summary(self, store: MemoryStore) -> str:
        """The saved memories, the launch warnings and the two folders; `No memories.` when there are none."""
        memories = self._index()
        held = store.held_snapshot()
        lines = [
            f"{m.scope} {escape_display(m.name)}: {escape_display(' '.join(m.description.split()))}"
            + (" (changed by a command; left out of the prompt)" if (m.scope, m.name) in held else "")
            for m in memories.entries
        ] or ["No memories."]
        lines += [f"warning: {w}" for w in memories.warnings]
        lines.append(f"project folder: {escape(str(store.project_dir))}")
        lines.append(f"global folder: {escape(str(store.global_dir))}")
        return "\n".join(lines)

    async def _run(self, rest: str, host: CommandHost) -> None:
        """`/memory` lists; `/memory delete <name>` (or `global:<name>`) deletes without a dialog: the user asked."""
        store = self.store
        words = rest.split()
        if store is None:
            await host.notice("info" if not words else "warn", "memory is off in this run")
            return
        if not words:
            for piece in _chunks(self._summary(store)):
                await host.notice("info", piece)
            return
        if len(words) != 2 or words[0] != "delete":
            await host.notice("warn", MEMORY_USAGE)
            return
        scope, _, name = words[1].rpartition(":")
        if scope not in ("", "project", "global") or not NAME.fullmatch(name):
            await host.notice("warn", MEMORY_USAGE)
            return
        if (reason := _refusal(host, "/memory delete")) is not None:
            await host.notice("warn", reason)
            return
        shown: Scope = "global" if scope == "global" else "project"
        path = store.folder(shown) / f"{name}.md"
        try:
            with self._own_write([path]):
                await asyncio.to_thread(store.delete, shown, name)
        except MemoryRefused as exc:
            await host.notice("error", escape(str(exc)))
            return
        self.reload()
        await host.notice("info", f"deleted {shown} {escape_display(name)}")


def _refusal(host: CommandHost, command: str) -> str | None:
    """The busy line while a turn, a workflow or (when the host reports it) a session switch runs, else None."""
    ask = getattr(host, "refusal", None)
    if callable(ask):
        reason = ask(command)
        if reason is not None:
            return str(reason)
    if host.turn_active() or host.workflow_active():
        return f"busy — press Esc to interrupt, then {command}"
    return None


def plugin() -> MemoryPlugin:
    """The entry point: a function, so every discovery builds a fresh plugin (it holds the run's store)."""
    return MemoryPlugin()
