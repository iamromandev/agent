"""The language servers of a run: chosen by file extension, started on the first matching file, one process per name."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Literal

from sdk.text import escape_display

from lsp_plugin.clients.server import LspServer, NavFail
from lsp_plugin.config.table import LspSetup, ServerSpec
from lsp_plugin.text.render import Rendered, fit, render


class LspHub:
    def __init__(
        self,
        setup: LspSetup,
        workspace: Path,
        env: Mapping[str, str],
        *,
        project_active: Callable[[], bool] = lambda: True,
        global_active: Callable[[], bool] = lambda: True,
        files: Callable[[], Sequence[str] | None] | None = None,
        wait: float,
        start_wait: float,
        max_lines: int,
    ) -> None:
        self._setup = setup
        self._workspace = workspace
        self._env = dict(env)
        self._project_active = project_active
        self._global_active = global_active
        self._wait = wait
        self._start_wait = start_wait
        self._max_lines = max_lines
        self._servers: dict[str, LspServer] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._withdrawn: dict[str, str] = {}
        # The workspace's file names (None while not known): `symbols` starts an idle server only when one has a file
        # of its extensions. The app's `FileIndex` answers; unset, an idle server is started anyway.
        self.files = files
        self._told: set[tuple[str, str]] = set()  # (server, reason): each warning once per run

    def _active(self, spec: ServerSpec) -> bool:
        if spec.name in self._withdrawn:
            return False
        return self._trusted(spec)

    def _shown(self, path: Path) -> str:
        try:
            return path.relative_to(self._workspace).as_posix()
        except ValueError:
            return str(path)

    async def block(self, path: Path, text: str, warn: Callable[[str], None], budget: int) -> str:
        """The diagnostics of `path` (its new `text`) as one block per matching server; "" when there are none, the
        budget is spent, or nothing matches. Never raises but for a cancel."""
        suffix = path.suffix.lower()
        blocks: list[Rendered] = []
        for spec in self._setup.servers:
            if suffix not in spec.extensions or not self._active(spec):
                continue
            server = self._servers.get(spec.name)
            if server is None:
                server = self._servers[spec.name] = LspServer(spec, self._workspace, self._env)
            lock = self._locks.setdefault(spec.name, asyncio.Lock())
            async with lock:
                if not self._active(spec):  # withdrawn (or no longer trusted) while it waited for the lock
                    continue
                found = await server.diagnostics(path, text, wait=self._wait, start_wait=self._start_wait)
            self._tell(spec.name, server, warn)
            if found:
                block = render(spec.name, self._shown(path), found, warnings=self._setup.warnings, max_lines=self._max_lines)
                if block is not None:
                    blocks.append(block)
        return fit(blocks, budget)

    async def navigate(
        self,
        action: Literal["def", "refs", "symbols"],
        path: Path | None,
        text: str | None,
        method: str,
        params: Mapping[str, object],
        warn: Callable[[str], None],
    ) -> tuple[str, object] | str:
        """The raw answer of the first server (table order) for `path`'s extension that has the `action` capability,
        as (server name, result), or the error text. Idle servers are started to learn their capabilities; an inactive
        one is never started. Never raises but for a cancel."""
        if path is None:  # `symbols`: every server is a candidate, the request names no file
            suffix, shown, candidates = "", "symbols", list(self._setup.servers)
            if not candidates:
                return "no language server supports symbols"
        else:
            suffix = path.suffix.lower()
            shown = suffix or "this file"
            candidates = [s for s in self._setup.servers if suffix in s.extensions]
            if not candidates:
                return f"no language server for {shown}"
        failures: list[str] = []
        lacking = False
        for spec in candidates:
            name = escape_display(spec.name)
            if not self._active(spec):
                reason = self._withdrawn.get(spec.name, "untrusted")
                failures.append(f"{name} is not available: {escape_display(reason)}")
                continue
            server = self._servers.get(spec.name)
            if server is None:
                server = self._servers[spec.name] = LspServer(spec, self._workspace, self._env)
            lock = self._locks.setdefault(spec.name, asyncio.Lock())
            async with lock:
                if not self._active(spec):
                    failures.append(f"{name} is not available: {escape_display(self._withdrawn.get(spec.name, 'untrusted'))}")
                    continue
                if path is None and server.state == "idle" and not self._has_files(spec):
                    lacking = True  # nothing for it to index: it is not started for this
                    continue
                fail = await server.ensure(wait=self._wait, start_wait=self._start_wait)
                if fail is None and action in server.caps:
                    if path is None or text is None:
                        found = await server.request(method, params, wait=self._wait, start_wait=self._start_wait)
                    else:
                        found = await server.navigate(path, text, method, params, wait=self._wait, start_wait=self._start_wait)
                    fail = found if isinstance(found, NavFail) else None
                    if fail is None:
                        self._tell(spec.name, server, warn)
                        return name, found
                elif fail is None:
                    lacking = True
            self._tell(spec.name, server, warn)
            if fail is not None:
                failures.append(f"{name} {fail.reason}")
                if action in server.caps:
                    return failures[-1]
        if lacking:
            words = {"def": "definition", "refs": "references", "symbols": "symbols"}[action]
            return "no language server supports symbols" if path is None else f"no language server for {shown} supports {words}"
        return failures[0]

    def _has_files(self, spec: ServerSpec) -> bool:
        names = self.files() if self.files is not None else None
        if names is None:
            return True
        return any(Path(name).suffix.lower() in spec.extensions for name in names)

    def _tell(self, name: str, server: LspServer, warn: Callable[[str], None]) -> None:
        if server.state in ("exited", "timed out") and server.reason and (name, server.reason) not in self._told:
            self._told.add((name, server.reason))
            warn(f"lsp {escape_display(name)}: {escape_display(server.reason)}")

    @property
    def warnings(self) -> tuple[str, ...]:
        """The launch warnings of the setup (already escaped)."""
        return self._setup.warnings_text

    def listing(self) -> list[tuple[str, str, str, str | None, str | None]]:
        """(name, source, state, reason, navigation capabilities such as `def, refs` of a running server)."""
        rows: list[tuple[str, str, str, str | None, str | None]] = []
        for spec in self._setup.servers:
            server = self._servers.get(spec.name)
            if spec.name in self._withdrawn:
                rows.append((spec.name, spec.source, "off", self._withdrawn[spec.name], None))
            elif not self._trusted(spec):
                rows.append((spec.name, spec.source, "untrusted", "untrusted", None))
            elif server is None:
                rows.append((spec.name, spec.source, "idle", None, None))
            else:
                caps = ", ".join(c for c in ("def", "refs", "symbols") if c in server.caps) if server.state == "running" else ""
                rows.append((spec.name, spec.source, server.state, server.reason, caps or None))
        return rows

    def _trusted(self, spec: ServerSpec) -> bool:
        return self._project_active() if spec.source == "project" else self._global_active()

    def untrusted(self, source: str = "project") -> list[ServerSpec]:
        """The servers of `source` (project, or global while a launch marker holds it) that wait for the trust prompt:
        none once trusted or withdrawn."""
        return [s for s in self._setup.servers if s.source == source and s.name not in self._withdrawn and not self._trusted(s)]

    def sources(self) -> dict[str, str]:
        return {spec.name: spec.source for spec in self._setup.servers}

    def withdraw(self, names: Sequence[str], reason: str) -> None:
        """Stop these servers now and never start them again in this run."""
        for name in names:
            self._withdrawn[name] = reason
            if (server := self._servers.get(name)) is not None:
                server.withdraw(reason)  # safe from the config guard's thread: see `LspServer.withdraw`

    async def close(self) -> None:
        await asyncio.gather(*(s.stop() for s in self._servers.values()), return_exceptions=True)

    def kill_all(self) -> None:
        for server in self._servers.values():
            with contextlib.suppress(Exception):
                server.kill()
