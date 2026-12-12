"""Persistent memory in a run: the store and the `memory` tool, the index the main system prompt carries, `/memory`, and
the hold of entries a command changed behind the agent's back. One value per launch, read once by `build_runtime`."""

from __future__ import annotations

import asyncio
import contextlib
import os
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Literal

from sdk.text import escape, escape_display
from sdk.tools.base import Tool

from engine.configwatch import WatchReply
from engine.memory import settings
from engine.memory.store import NAME, Memories, MemoryRefused, MemoryStore, Scope, memory_dirs
from engine.memory.tool import MemoryTool

MEMORY_USAGE = "usage: /memory [delete [global:]<name>]"
NOTICE_LIMIT = 4_000  # one notice of the listing: longer output goes out in several
WARNING_LIMIT = 200
ALONE_LIMIT = 2_000
HELD_CLAUSE = "changed memories are left out until the next launch"
Level = Literal["info", "warn", "error"]
OwnWrite = Callable[[Iterable[Path]], AbstractContextManager[None]]


def _no_own_write(paths: Iterable[Path]) -> AbstractContextManager[None]:
    return contextlib.nullcontext()


def chunks(text: str) -> list[str]:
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


class MemoryFeature:
    """`share` is the fraction of the window the index may use (0: memory is off). `store` is None when memory is off
    or unusable (`problem` is set then); `warnings` are the launch warnings, already prefixed `memory:` and escaped."""

    def __init__(self, root: Path, own_write: OwnWrite = _no_own_write, environ: Mapping[str, str] | None = None) -> None:
        said: list[str] = []
        self.share = settings.load_share(root, said.append, environ)
        self.store: MemoryStore | None = None
        self.problem = False  # the share is above 0 but the store cannot be used
        self.memories = Memories((), ())
        self._lock = threading.Lock()  # the index is read from the request thread and replaced by the loop
        self._own_write = own_write
        self.tool: MemoryTool | None = None
        self._pending: list[str] = []  # hook failures not yet shown
        self._reported: set[str] = set()
        if self.share > 0:
            store = MemoryStore(root, environ if environ is not None else os.environ)
            if store.problem is not None:
                said.append(f"memory is off: {store.problem}")
                self.problem = True
            else:
                said.extend(store.load().warnings)
                self.store = store
                self.reload()
                self.tool = MemoryTool(store, self._index, self.reload, own_write)
        self.warnings = tuple(escape(f"memory: {text}"[:WARNING_LIMIT]) for text in said)

    @property
    def active(self) -> bool:
        """Whether memory is on in this run (`/memory` exists, a store problem included)."""
        return self.share > 0

    @property
    def tools(self) -> Sequence[Tool]:
        return () if self.tool is None else (self.tool,)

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

    def _failed(self, hook: str, exc: Exception) -> None:
        with self._lock:
            if hook not in self._reported:
                self._reported.add(hook)
                self._pending.append(escape(f"memory failed: {type(exc).__name__}: {exc}")[:WARNING_LIMIT])

    def take_warnings(self) -> list[str]:
        """The hook failures recorded since the last call (each hook only once per run)."""
        with self._lock:
            taken, self._pending[:] = list(self._pending), []
        return taken

    def session_reset(self) -> None:
        """Reload at a reset; a failure is one warning, never an error."""
        try:
            self.reload()
        except Exception as exc:
            self._failed("session_reset", exc)

    def watch_folders(self) -> Sequence[Path]:
        if self.store is None:
            return ()
        return memory_dirs(self.store.workspace, os.environ, Path.home())

    def prompt_section(self, window: int, chars_per_token: int) -> str | None:
        store = self.store
        if store is None:
            return None
        try:
            return self._index().section(int(self.share * window) * chars_per_token, store.held_snapshot())
        except Exception as exc:
            self._failed("prompt_section", exc)
            return None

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
        return WatchReply(f"memory changed by {cause}: {held}; {HELD_CLAUSE}", HELD_CLAUSE)

    # /memory

    def summary(self) -> str:
        """The saved memories, the launch warnings and the two folders; `No memories.` when there are none."""
        store = self.store
        if store is None:
            return "memory is off in this run"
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

    async def command(self, rest: str, refusal: Callable[[str], str | None]) -> list[tuple[Level, str]]:
        """`/memory` lists; `/memory delete <name>` (or `global:<name>`) deletes without a dialog: the user asked.
        Returns the notices as `(level, text)`; `refusal(command)` is the host's busy line, or None when idle."""
        store = self.store
        words = rest.split()
        if store is None:
            return [("info" if not words else "warn", "memory is off in this run")]
        if not words:
            return [("info", piece) for piece in chunks(self.summary())]
        if len(words) != 2 or words[0] != "delete":
            return [("warn", MEMORY_USAGE)]
        scope, _, name = words[1].rpartition(":")
        if scope not in ("", "project", "global") or not NAME.fullmatch(name):
            return [("warn", MEMORY_USAGE)]
        if (reason := refusal("/memory delete")) is not None:
            return [("warn", reason)]
        shown: Scope = "global" if scope == "global" else "project"
        path = store.folder(shown) / f"{name}.md"
        try:
            with self._own_write([path]):
                await asyncio.to_thread(store.delete, shown, name)
        except MemoryRefused as exc:
            return [("error", escape(str(exc)))]
        self.reload()
        return [("info", f"deleted {shown} {escape_display(name)}")]
