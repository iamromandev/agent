"""The MCP hub: one place that owns every configured server's state, starts them in the background and
offers their tools to the agent."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qs, urlsplit

from sdk.text import escape
from sdk.tools.base import Tool

from engine.mcp.config import ServerConfig, auth_like
from engine.mcp.contract import (
    CallResult,
    InteractiveAuth,
    McpConnection,
    McpConnector,
    McpError,
    McpExited,
    McpNeedsLogin,
    ProgressFn,
    ToolInfo,
)
from engine.mcp.names import tool_name
from engine.mcp.oauth import Callback, OAuthStore
from engine.mcp.tool import McpTool

Status = Literal["starting", "ready", "failed", "exited", "untrusted", "stopped", "needs login"]
LOGIN_TIMEOUT = 120.0  # seconds the user has to finish a login in the browser
HubEvent = tuple[Literal["ready", "failed", "exited", "warn"], str, str]  # (kind, server, text)


@dataclass
class ServerState:
    config: ServerConfig
    status: Status
    reason: str = ""
    tools: list[ToolInfo] = field(default_factory=list)


def _count(tools: int) -> str:
    return f"{tools} tool" if tools == 1 else f"{tools} tools"


class McpHub:
    """Server states, background start, the tools of the ready servers, and calls to them.

    Everything runs on one event loop. `start` needs that loop to be running; a server that is slow or
    broken only changes its own state, and tells the listeners.
    """

    def __init__(
        self,
        connector: McpConnector,
        workspace: Path,
        servers: list[ServerConfig],
        timeout: float,
        warnings: Sequence[str] = (),
        *,
        start_timeout: float = 120.0,
        untrusted: Collection[str] = (),
        oauth: OAuthStore | None = None,
    ) -> None:
        self._connector = connector
        self._oauth = oauth
        self._store_warnings_shown = len(oauth.warnings) if oauth is not None else 0  # the launch ones were shown
        self._logging_in: set[str] = set()
        self._workspace = workspace
        self._timeout = timeout  # seconds a tool call may take
        self._start_timeout = start_timeout  # seconds a server may take to connect and list its tools
        # An untrusted server is never started, however `start` is called, until it is named in `start(names)`.
        self._states = {
            s.name: ServerState(s, "untrusted")
            if s.name in untrusted
            else ServerState(s, "starting")
            for s in servers
        }
        self._connections: dict[str, McpConnection] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._inflight: dict[str, set[tuple[asyncio.Future[CallResult], asyncio.Future[CallResult]]]] = {}
        self._tools: dict[tuple[str, str], McpTool] = {}  # by (server, tool): the same object every time
        self._warned: set[tuple[str, str]] = set()
        self._listeners: list[Callable[[HubEvent], None]] = []
        self._backlog: list[HubEvent] = [("warn", "", w) for w in warnings]  # replayed to the first listener
        self._withdrawn: dict[str, bool] = {}  # withdrawn, not yet cleaned up by `stop`: was it starting or running?
        self._loop: asyncio.AbstractEventLoop | None = None  # the loop `start` ran on: it owns the connections
        self._closed = False

    @property
    def loop(self) -> asyncio.AbstractEventLoop | None:
        return self._loop

    def listen(self, fn: Callable[[HubEvent], None]) -> None:
        """Hear every event from now on. The first listener also gets what happened before it came."""
        self._listeners.append(fn)
        backlog, self._backlog = self._backlog, []
        for event in backlog:
            self._deliver(fn, event)

    def _emit(self, kind: Literal["ready", "failed", "exited", "warn"], server: str, text: str) -> None:
        event: HubEvent = (kind, server, text)
        if not self._listeners:
            self._backlog.append(event)
            return
        for fn in list(self._listeners):
            self._deliver(fn, event)

    @staticmethod
    def _deliver(fn: Callable[[HubEvent], None], event: HubEvent) -> None:
        with contextlib.suppress(Exception):  # a broken UI must not break the hub
            fn(event)

    def start(self, names: Iterable[str] | None = None) -> None:
        """Start servers in the background. `None` is every one that is not untrusted; a name that is untrusted
        is started only when it is given here (the user trusted it)."""
        if self._closed:
            return
        with contextlib.suppress(RuntimeError):  # no loop: nothing can start either
            self._loop = asyncio.get_running_loop()
        wanted = [n for n, s in self._states.items() if s.status != "untrusted"] if names is None else list(names)
        for name in wanted:
            state = self._states.get(name)
            if state is not None and name not in self._tasks and state.status != "stopped":  # stopped stays stopped
                if state.status == "untrusted":
                    state.status, state.reason = "starting", ""
                self._tasks[name] = asyncio.create_task(self._run(name))

    async def wait_started(self, limit: float | None = None) -> None:
        """Wait until every server that was started is ready or failed, or `limit` seconds passed (the servers keep
        their own start deadline; the default waits a little past it)."""
        tasks = [t for t in self._tasks.values() if not t.done()]
        if tasks:
            await asyncio.wait(tasks, timeout=self._start_timeout + 5 if limit is None else limit)

    async def _run(self, name: str, interactive: InteractiveAuth | None = None) -> None:
        state = self._states[name]
        connection: McpConnection | None = None
        try:
            # One deadline for the whole start: a server that never answers `initialize` or the tool list
            # must not stay "starting" forever. The connector stops a connect that is cancelled by it. A login
            # also waits for the person in the browser.
            limit = self._start_timeout + (LOGIN_TIMEOUT if interactive is not None else 0)
            async with asyncio.timeout(limit) as deadline:
                if interactive is None:
                    connection = await self._connector.connect(state.config, self._workspace)
                else:
                    connection = await self._connector.connect(state.config, self._workspace, interactive=interactive)
                if self._closed or state.status == "stopped":  # closed or withdrawn while connecting
                    return await connection.aclose()
                self._connections[name] = connection
                connection.on_exit(lambda reason, c=connection: self._exited(name, reason, c))
                tools = await connection.list_tools()
        except McpNeedsLogin:
            if state.status == "starting":
                state.status, state.reason = "needs login", ""
                if interactive is None:
                    self._emit("warn", name, f"needs login: run /mcp login {name}")
            await self._abort_start(state, connection, "needs login", quiet=True)
            return
        except TimeoutError as exc:
            if deadline.expired():
                reason = f"timed out starting after {self._start_timeout:g}s"
            else:  # a timeout of the connection's own, not our deadline: still only this server that failed
                reason = str(exc) or type(exc).__name__
            await self._abort_start(state, connection, reason, quiet=interactive is not None)
            return
        except Exception as exc:
            await self._abort_start(state, connection, str(exc) or type(exc).__name__, quiet=interactive is not None)
            return
        if state.status != "starting":  # it exited while the tools were being listed: that was already reported
            return
        state.tools = tools
        state.status = "ready"
        self._emit("ready", name, _count(len(tools)))

    async def _abort_start(
        self, state: ServerState, connection: McpConnection | None, reason: str, *, quiet: bool = False
    ) -> None:
        """The start failed: say so (unless an exit already did, or `quiet`: a login reports through its result), and
        stop whatever was started."""
        name = state.config.name
        if state.status == "starting":
            state.status = "failed"
            state.reason = reason
            if not quiet:
                self._emit("failed", name, reason)
        if connection is not None:
            self._connections.pop(name, None)
            await connection.aclose()

    def _show_store_warnings(self, name: str) -> None:
        """Warnings the OAuth store found after launch (a file swapped for a link, a corrupt one)."""
        if self._oauth is None:
            return
        for text in self._oauth.warnings[self._store_warnings_shown :]:
            self._emit("warn", name, text)
        self._store_warnings_shown = len(self._oauth.warnings)

    async def _drop_connection(self, name: str, reason: str) -> None:
        """Close a server's connection now (calls in flight fail with `reason`)."""
        self._fail_inflight(name, McpExited(reason))
        if (connection := self._connections.pop(name, None)) is not None:
            await connection.aclose()
        self._states[name].tools = []

    async def login(self, name: str, open_browser: Callable[[str], object]) -> str:
        """Log in to a remote server in the browser, then connect it. `open_browser(url)` gets the authorization URL
        (the app's opener; tests pass a fake; a `False` answer shows the address to open by hand). Returns `"ok"` or
        the reason it failed; a failure stores no login. The connection the server had (a running or a starting one)
        is closed first; a failed login leaves a failed, exited or `needs login` server as it was and any other
        as `needs login`."""
        state = self._states.get(name)
        if state is None or not state.config.remote:
            return f'"{name}" is not a remote MCP server'
        if state.status in ("untrusted", "stopped"):
            return f"the server is {state.status}"
        if self._closed:
            return "the agent is closing"
        if name in self._logging_in:
            return "a login is already running"
        self._logging_in.add(name)
        try:
            return await self._login(name, state, open_browser)
        finally:
            self._logging_in.discard(name)
            self._show_store_warnings(name)

    async def _login(self, name: str, state: ServerState, open_browser: Callable[[str], object]) -> str:
        self._loop = asyncio.get_running_loop()
        before = (state.status, state.reason)

        def restore() -> None:
            if before[0] in ("failed", "exited", "needs login"):
                state.status, state.reason = before
            else:  # it was starting or running and that connection is gone
                state.status, state.reason = "needs login", ""

        await self._cancel_task(name)
        await self._drop_connection(name, "logging in again")
        state.status, state.reason = "starting", ""
        try:
            async with Callback() as callback:
                wanted: list[str] = []

                async def open_url(url: str) -> None:
                    wanted.append(parse_qs(urlsplit(url).query).get("state", [""])[0])
                    callback.expect(wanted[0])
                    try:
                        opened = open_browser(url)
                    except OSError:
                        opened = False
                    if opened is False:
                        self._emit("warn", name, f"could not open the browser; open this address by hand: {escape(url)}")

                async def wait_code() -> tuple[str, str | None]:
                    try:
                        return await callback.wait(wanted[0] if wanted else "", LOGIN_TIMEOUT)
                    except TimeoutError:
                        raise McpError(f"login timed out after {LOGIN_TIMEOUT:g}s") from None

                task = self._tasks[name] = asyncio.create_task(
                    self._run(name, InteractiveAuth(callback.redirect_uri, open_url, wait_code))
                )
                try:
                    await task
                except asyncio.CancelledError:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                    raise
        except BaseException:
            if state.status == "starting":  # cancelled before the run could say how it ended
                restore()
            raise
        if state.status == "ready":
            return "ok"
        failure = state.reason or state.status
        restore()
        return failure

    async def logout(self, name: str) -> str | None:
        """Delete a remote server's stored login and disconnect it; it is left at `needs login`. Returns why the
        stored login could not be deleted (the server is disconnected either way), else None."""
        state = self._states.get(name)
        if state is None or not state.config.remote or state.status in ("untrusted", "stopped"):
            return None
        await self._cancel_task(name)
        await self._drop_connection(name, "logged out")
        state.status, state.reason = "needs login", ""
        problem: str | None = None
        if self._oauth is not None and state.config.url is not None:
            try:
                self._oauth.forget(state.config.url)
            except OSError as exc:
                problem = f"could not delete the stored login ({escape(exc.strerror or type(exc).__name__)}); its tokens remain"
        self._show_store_warnings(name)
        return problem

    async def _cancel_task(self, name: str) -> None:
        task = self._tasks.pop(name, None)
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    def _exited(self, name: str, reason: str, connection: McpConnection | None = None) -> None:
        state = self._states[name]
        if connection is not None and self._connections.get(name) is not connection:
            return  # an old connection's late report: the server has another one now (or none)
        if self._closed or state.status not in ("starting", "ready"):
            return
        state.status = "exited"
        state.reason = reason
        self._fail_inflight(name, McpExited(reason))
        self._emit("exited", name, reason)

    def _fail_inflight(self, name: str, error: McpError) -> None:
        for outcome, runner in list(self._inflight.pop(name, ())):
            if not outcome.done():
                outcome.set_exception(error)
            runner.cancel()

    def tools(self) -> list[Tool]:
        """A tool for each tool of each ready server, in config order. A name that is taken is skipped (warned once)."""
        offered: list[Tool] = []
        taken: set[str] = set()
        for name, state in self._states.items():
            if state.status != "ready":
                continue
            for info in state.tools:
                full = tool_name(name, info.name)
                if full in taken:
                    if (name, info.name) not in self._warned:
                        self._warned.add((name, info.name))
                        self._emit("warn", name, f'tool "{info.name}" skipped: its name {full} is already taken')
                    continue
                taken.add(full)
                tool = self._tools.get((name, info.name))
                if tool is None or tool.name != full:
                    tool = self._tools[(name, info.name)] = McpTool(self, name, info, full, saved_rules=state.config.source != "client")
                offered.append(tool)
        return offered

    def untrusted(self, source: str | None = None) -> list[ServerConfig]:
        """The servers that wait for the user's trust, in config order; only those of `source` when given (the
        project's wait for the project trust prompt, the global ones for the global marker's)."""
        return [
            s.config for s in self._states.values() if s.status == "untrusted" and source in (None, s.config.source)
        ]

    def states(self) -> list[ServerState]:
        return list(self._states.values())

    async def call(
        self, server: str, tool: str, args: dict[str, Any], progress: ProgressFn | None = None
    ) -> CallResult:
        """Call a tool of a ready server. Raises McpError (McpTimeout, McpExited) when it cannot be done."""
        state = self._states.get(server)
        connection = self._connections.get(server)
        if state is None or connection is None or state.status != "ready":
            raise McpError(f'mcp server "{server}" is not running')
        loop = asyncio.get_running_loop()
        outcome: asyncio.Future[CallResult] = loop.create_future()
        runner = asyncio.ensure_future(connection.call_tool(tool, args, state.config.timeout or self._timeout, progress))

        def relay(done: asyncio.Future[CallResult]) -> None:
            if done.cancelled():
                outcome.cancel()
            elif (error := done.exception()) is not None:
                if not outcome.done():
                    outcome.set_exception(error)
            elif not outcome.done():
                outcome.set_result(done.result())

        runner.add_done_callback(relay)
        entry = (outcome, runner)
        self._inflight.setdefault(server, set()).add(entry)
        try:
            return await outcome
        finally:
            self._inflight.get(server, set()).discard(entry)
            if not runner.done():
                runner.cancel()

    def oauth_servers(self) -> list[str]:
        """The remote servers that log in with OAuth (those that send no credential headers of their own; an editor's
        server never uses a stored login)."""
        return [
            n
            for n, s in self._states.items()
            if s.config.remote and s.config.source != "client" and not any(auth_like(h) for h in s.config.headers)
        ]

    def sources(self) -> dict[str, str]:
        """`{server: "global" | "project" | "client"}` for every configured server."""
        return {name: state.config.source for name, state in self._states.items()}

    def withdraw(self, names: Sequence[str], reason: str) -> list[str]:
        """The synchronous half of `stop` (safe from any thread: it only flips states): these servers become `stopped`,
        so `tools()` stops offering them at once and `start` never starts them, also one that is still untrusted or
        was never started. Returns the names that changed; `stop` then closes what runs."""
        changed: list[str] = []
        for name in names:
            state = self._states.get(name)
            if state is None or state.status not in ("starting", "ready", "untrusted"):
                continue
            self._withdrawn.setdefault(name, state.status != "untrusted")
            state.status, state.reason = "stopped", reason
            state.tools = []
            changed.append(name)
        return changed

    async def stop(self, names: Sequence[str], reason: str) -> None:
        """Stop these servers on purpose (their config changed): `withdraw`, then a start in progress is cancelled, a
        running server is closed and calls in flight fail with `reason`. A stopped server is not started again by
        `start`. Unknown or finished servers are left as they are."""
        self.withdraw(names, reason)
        stopping: list[McpConnection] = []
        tasks: list[asyncio.Task[None]] = []
        ended: list[str] = []
        for name in names:
            if name not in self._withdrawn:
                continue
            if self._withdrawn.pop(name):
                ended.append(name)  # it was starting or running: say so once
            self._fail_inflight(name, McpExited(reason))
            if (task := self._tasks.get(name)) is not None and not task.done():
                task.cancel()
                tasks.append(task)
        await asyncio.gather(*tasks, return_exceptions=True)
        for name in names:  # after the starts ended: a connection made meanwhile is closed too
            state = self._states.get(name)
            if state is not None and state.status == "stopped" and (connection := self._connections.pop(name, None)):
                stopping.append(connection)
        for name in ended:
            self._emit("exited", name, reason)
        await asyncio.gather(*(c.aclose() for c in stopping), return_exceptions=True)

    async def close_all(self) -> None:
        """Stop every server and wait until they are gone. Safe to call twice."""
        self._closed = True
        for name in list(self._inflight):
            self._fail_inflight(name, McpExited("the agent is closing"))
        starting = [task for task in self._tasks.values() if not task.done()]
        for task in starting:
            task.cancel()
        await asyncio.gather(*starting, return_exceptions=True)
        connections, self._connections = list(self._connections.values()), {}
        await asyncio.gather(*(c.aclose() for c in connections), return_exceptions=True)
        for state in self._states.values():
            if state.status == "ready":
                state.status = "exited"
                state.reason = "closed"

    def kill_all(self) -> None:
        """Synchronous last resort for when the loop that owns the connections is gone."""
        with contextlib.suppress(Exception):
            self._connector.kill_all()  # also the servers that are still starting: no connection yet
        for connection in list(self._connections.values()):
            with contextlib.suppress(Exception):
                connection.kill()
