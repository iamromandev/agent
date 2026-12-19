"""The language servers of a run: chosen by file extension, started on the first matching file, one process per
(server, root)."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Literal

from sdk.programs import inside
from sdk.text import escape_display

from engine.lsp.render import Rendered, fit, render
from engine.lsp.server import Diagnostic, Failed, LspServer
from engine.lsp.table import LspSetup, ServerSpec

OTHER_FILES = 5  # files besides the written one that a `write` shows errors for


class LspHub:
    def __init__(
        self,
        setup: LspSetup,
        workspace: Path,
        env: Mapping[str, str],
        *,
        project_active: Callable[[], bool],
        project_trustable: bool,
        global_active: Callable[[], bool],
        files: Callable[[], Sequence[str] | None] | None = None,
        wait: float,
        start_wait: float,
        max_lines: int,
    ) -> None:
        self._setup = setup
        self._workspace = workspace.resolve()
        self._env = dict(env)
        self._project_active = project_active
        self._global_active = global_active
        self._project_trustable = project_trustable  # False: no settings file whose trust the user could give
        self._wait = wait
        self._start_wait = start_wait
        self._max_lines = max_lines
        self._servers: dict[tuple[str, Path], LspServer] = {}
        self._locks: dict[tuple[str, Path], asyncio.Lock] = {}
        self._withdrawn: dict[str, str] = {}
        # The workspace's file names (None while not known), for the navigation tool: it starts an idle server only
        # when one has a file of its extensions.
        self.files = files
        self._told: set[tuple[str, str]] = set()  # (server, reason): each warning once per run

    def _active(self, spec: ServerSpec) -> bool:
        if spec.name in self._withdrawn:
            return False
        return self._trusted(spec)

    def _trusted(self, spec: ServerSpec) -> bool:
        if spec.source == "builtin":  # no settings file asked for it: nothing to trust
            return True
        return self._project_active() if spec.source == "project" else self._global_active()

    def _shown(self, path: Path) -> str:
        try:
            return path.relative_to(self._workspace).as_posix()
        except ValueError:
            return str(path)

    def root_for(self, spec: ServerSpec, path: Path) -> Path | None:
        """The folder a server for `path` runs in: the nearest one, from the file's folder up to the workspace, that
        holds one of the server's marker files, else the workspace. None for a file outside the workspace."""
        try:
            resolved = path.resolve()
        except (OSError, RuntimeError):
            return None
        if not inside(resolved, self._workspace):
            return None
        folder = resolved.parent
        while spec.markers and folder != self._workspace and folder.is_relative_to(self._workspace):
            with contextlib.suppress(OSError):
                if any((folder / marker).exists() for marker in spec.markers):
                    return folder
            folder = folder.parent
        return self._workspace

    async def block(self, path: Path, text: str, warn: Callable[[str], None], budget: int, *, others: bool = False) -> str:
        """The errors of `path` (its new `text`) as one block per matching server; "" when there are none, the
        budget is spent, or nothing matches. With `others`, also the errors of up to five other files that server has
        open. Never raises but for a cancel."""
        suffix = path.suffix.lower()
        blocks: list[Rendered] = []
        for spec in self._setup.servers:
            if suffix not in spec.extensions or not self._active(spec):
                continue
            root = self.root_for(spec, path)
            if root is None:
                continue
            key = (spec.name, root)
            server = self._servers.get(key)
            if server is None:
                server = self._servers[key] = LspServer(spec, root, self._env)
            lock = self._locks.setdefault(key, asyncio.Lock())
            async with lock:
                if not self._active(spec):  # withdrawn (or no longer trusted) while it waited for the lock
                    continue
                found = await server.diagnostics(path, text, wait=self._wait, start_wait=self._start_wait)
                more = server.others(path, OTHER_FILES) if others and found is not None else []
            self._tell(spec.name, server, warn)
            block = self._merge(spec.name, [(path, found or []), *more])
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
        as (server name, result), or the error text. `symbols` (no path) uses the workspace root and starts an idle
        server only when the workspace has a file of its extensions. A server that is not trusted or was withdrawn is
        never started. Never raises but for a cancel."""
        if path is None:
            suffix, candidates = "", list(self._setup.servers)
        else:
            suffix = path.suffix.lower()
            candidates = [s for s in self._setup.servers if suffix in s.extensions]
            if not candidates:
                return f"no language server for {escape_display(suffix) or 'this file'} (see /lsp)"
        failures: list[str] = []
        for spec in candidates:
            name = escape_display(spec.name)
            root = self._workspace if path is None else self.root_for(spec, path)
            if root is None:
                continue
            if not self._active(spec):
                reason = self._withdrawn.get(spec.name, "untrusted")
                failures.append(f"{name} is not available: {escape_display(reason)}")
                continue
            key = (spec.name, root)
            lock = self._locks.setdefault(key, asyncio.Lock())
            async with lock:
                if not self._active(spec):  # withdrawn (or no longer trusted) while it waited for the lock
                    failures.append(f"{name} is not available: {escape_display(self._withdrawn.get(spec.name, 'untrusted'))}")
                    continue
                server = self._servers.get(key)
                if path is None and (server is None or server.state == "idle") and not self._has_files(spec):
                    continue  # nothing for it to index: it is not created, let alone started, for this
                if server is None:
                    server = self._servers[key] = LspServer(spec, root, self._env)
                fail = await server.ensure(wait=self._wait, start_wait=self._start_wait)
                if fail is None and action in server.caps:
                    if path is None or text is None:
                        found = await server.request(method, params, wait=self._wait, start_wait=self._start_wait)
                    else:
                        found = await server.navigate(path, text, method, params, wait=self._wait, start_wait=self._start_wait)
                    fail = found if isinstance(found, Failed) else None
                    if fail is None:
                        self._tell(spec.name, server, warn)
                        return name, found
            self._tell(spec.name, server, warn)
            if fail is not None:
                if server.state == "exited" and server.reason:
                    failures.append(f"{name} is broken: {escape_display(server.reason)} (see /lsp)")
                else:
                    failures.append(f"{name} {fail.reason}")
                if action in server.caps:
                    return failures[-1]
        if failures:
            return failures[0]
        words = {"def": "definition", "refs": "references", "symbols": "symbols"}[action]
        if path is None:
            return f"no language server supports {words}"
        return f"no language server for {escape_display(suffix)} supports {words}"

    def _has_files(self, spec: ServerSpec) -> bool:
        names = self.files() if self.files is not None else None
        if names is None:
            return True
        return any(Path(name).suffix.lower() in spec.extensions for name in names)

    def _merge(self, name: str, files: Sequence[tuple[Path, list[Diagnostic]]]) -> Rendered | None:
        """One block for one server: each file's lines under its own path, the file's own first."""
        parts = [r for path, found in files if (r := render(name, self._shown(path), found, max_lines=self._max_lines))]
        if not parts:
            return None
        return Rendered(parts[0].header, tuple(row for r in parts for row in r.rows), sum(r.hidden for r in parts))

    def _tell(self, name: str, server: LspServer, warn: Callable[[str], None]) -> None:
        if server.state in ("exited", "timed out") and server.reason and (name, server.reason) not in self._told:
            self._told.add((name, server.reason))
            warn(f"lsp {escape_display(name)}: {escape_display(server.reason)}")

    @property
    def warnings(self) -> tuple[str, ...]:
        """The launch warnings of the setup (already escaped)."""
        return self._setup.warnings_text

    def listing(self) -> list[tuple[str, str, str, str | None, str | None]]:
        """(name, source, state, root, reason) for each configured server, and for each root it was started in."""
        rows: list[tuple[str, str, str, str | None, str | None]] = []
        for spec in self._setup.servers:
            running = [(root, s) for (name, root), s in self._servers.items() if name == spec.name]
            if spec.name in self._withdrawn:
                rows.append((spec.name, spec.source, "off", None, self._withdrawn[spec.name]))
            elif not self._trusted(spec):
                rows.append((spec.name, spec.source, "untrusted", None, "untrusted"))
            elif not running:
                rows.append((spec.name, spec.source, "idle", None, None))
            else:
                rows.extend(
                    (spec.name, spec.source, s.state, self._shown(root) if root != self._workspace else ".", s.reason)
                    for root, s in sorted(running, key=lambda pair: str(pair[0]))
                )
        return rows

    def untrusted_project(self) -> list[ServerSpec]:
        """The project's servers that wait for the user's trust (what the trust prompt lists)."""
        if not self._project_trustable or self._project_active():
            return []
        return [s for s in self._setup.servers if s.source == "project" and s.name not in self._withdrawn]

    def untrusted_global(self) -> list[ServerSpec]:
        """The global file's servers held until the user trusts the global config (what its trust prompt lists)."""
        if self._global_active():
            return []
        return [s for s in self._setup.servers if s.source == "global" and s.name not in self._withdrawn]

    def sources(self) -> dict[str, str]:
        return {spec.name: spec.source for spec in self._setup.servers}

    def withdraw(self, names: Sequence[str], reason: str) -> None:
        """Stop these servers now and never start them again in this run."""
        for name in names:
            self._withdrawn[name] = reason
            for (server_name, _), server in list(self._servers.items()):
                if server_name == name:
                    server.withdraw(reason)  # safe from the config guard's thread: see `LspServer.withdraw`

    async def close(self) -> None:
        await asyncio.gather(*(s.stop() for s in self._servers.values()), return_exceptions=True)

    def kill_all(self) -> None:
        for server in self._servers.values():
            with contextlib.suppress(Exception):
                server.kill()
