"""The MCP client: the official SDK over stdio, behind the McpConnector contract.

This is the only module that imports `mcp`. The SDK runs its transport and session in anyio task groups,
which must be entered and left by the same task, so each connection has one owner task that opens both and
stays inside them until the connection is closed or the server's output ends. Calls are made from the
callers' tasks: the session is safe to use from any task of the loop.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import ipaddress
import logging
import os
import signal
import time
from collections.abc import AsyncGenerator, Callable
from contextvars import ContextVar
from pathlib import Path
from types import TracebackType
from typing import Any, Self
from urllib.parse import urljoin, urlsplit

import anyio
import httpx2
import mcp_types as types
from mcp import ClientSession, StdioServerParameters, stdio_client
from mcp.client.auth.oauth2 import AuthorizationCodeResult, OAuthClientProvider, TokenStorage
from mcp.client.sse import sse_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata, OAuthToken
from mcp.shared.exceptions import MCPError
from sdk.guardrails.setup import Guardrails

from engine.mcp.config import ServerConfig, auth_like, env_names, request_headers, shown_url
from engine.mcp.contract import (
    CallResult,
    InteractiveAuth,
    McpConnection,
    McpError,
    McpExited,
    McpNeedsLogin,
    McpTimeout,
    ProgressFn,
    ToolInfo,
)
from engine.mcp.oauth import OAuthStore

# The SDK logs a line it cannot parse with logger.exception; with no handler, logging would print that
# to stderr, over the full-screen UI. A parse failure is reported through the exit reason instead.
logging.getLogger("mcp").addHandler(logging.NullHandler())
# A remote server's URL may carry a credential in its query and its session id is a bearer secret: the HTTP
# client logs every request URL at INFO and the SDK logs the session id, and `agent serve` writes INFO to its log.
# The SDK's own logs stay inside it (no propagation to the root handler); the HTTP clients log warnings only.
logging.getLogger("mcp").propagate = False
for _name in ("httpx", "httpx2", "httpcore"):
    logging.getLogger(_name).setLevel(logging.WARNING)

CONNECTION_CLOSED = -32000  # the SDK's code for a request that was waiting when the connection ended
_NOT_JSON_RPC = "it wrote output that is not valid JSON-RPC"
_GARBAGE_WINDOW = 5.0  # seconds after such output in which an exit is blamed on it

# stdio_client does not expose the child it starts, and the kills need its pid. The module's spawn function
# is wrapped once to report the pid to the connection being opened (found through a context variable, so each
# owner task reports to its own connection). If a future SDK renames it, there is no pid and the kills do
# nothing; closing still works. A test fails if the function disappears.
_PID_SINK: ContextVar[Callable[[int], None] | None] = ContextVar("mcp_pid_sink", default=None)


def _report_spawned_pids() -> None:
    stdio = importlib.import_module("mcp.client.stdio")
    spawn = getattr(stdio, "_create_platform_compatible_process", None)
    if spawn is None:
        return

    async def spawn_and_report(*args: Any, **kwargs: Any) -> Any:
        process = await spawn(*args, **kwargs)
        if (sink := _PID_SINK.get()) is not None:
            sink(process.pid)
        return process

    vars(stdio)["_create_platform_compatible_process"] = spawn_and_report


_report_spawned_pids()


class _Watched:
    """The server's read stream, noticing when it ends and when the server wrote something that is not JSON-RPC."""

    def __init__(self, inner: Any, on_end: Callable[[], None], on_garbage: Callable[[], None]) -> None:
        self._inner = inner
        self._on_end = on_end
        self._on_garbage = on_garbage

    async def receive(self) -> Any:
        try:
            item = await self._inner.receive()
        except (anyio.EndOfStream, anyio.ClosedResourceError):
            self._on_end()
            raise
        if isinstance(item, Exception):  # the transport hands parse failures over as values
            self._on_garbage()
        return item

    async def aclose(self) -> None:
        await self._inner.aclose()

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> Any:
        try:
            return await self.receive()
        except anyio.EndOfStream:
            raise StopAsyncIteration from None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: TracebackType | None
    ) -> None:
        await self.aclose()


def _leaf(exc: BaseException) -> BaseException:
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return exc


def _text(content: Any) -> str:
    match content:
        case types.TextContent():
            return content.text
        case types.ImageContent():
            return "[image omitted]"
        case types.AudioContent():
            return "[audio omitted]"
        case types.ResourceLink():
            return f"[resource omitted: {content.uri}]"
        case types.EmbeddedResource():
            return f"[resource omitted: {content.resource.uri}]"
        case _:
            return "[content omitted]"


def _redirect_error(response: httpx2.Response, origin: str) -> McpError | None:
    """A redirect off the server's host, or from https to http, is a failure (the SDK follows only same-origin ones;
    this holds for any client it is given)."""
    if not response.is_redirect:
        return None
    here, there = urlsplit(origin), urlsplit(urljoin(origin, response.headers.get("location", "")))
    if there.hostname != here.hostname or (here.scheme == "https" and there.scheme != "https"):
        return McpError(f"redirected to another host: {shown_url(urljoin(origin, response.headers['location']))}")
    return None


def _loopback_host(host: str | None) -> bool:
    """`localhost` or a literal loopback address (127.0.0.0/8, ::1): never a name that merely starts like one."""
    if not host:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _endpoint_refusal(origin: str, url: str) -> str | None:
    """Why a request to `url` is refused for the server at `origin`, or None. https is always fine; http only to a
    loopback host and only when the server's own URL is loopback too (a public server must not be able to point its
    OAuth endpoints at this machine)."""
    parts = urlsplit(url)
    if parts.scheme == "https":
        return None
    if parts.scheme == "http" and _loopback_host(parts.hostname) and _loopback_host(urlsplit(origin).hostname):
        return None
    return f"refusing a request to {shown_url(url)}: it is not https"


class _ProbeAuth(httpx2.Auth):
    """No stored login: a 401 that carries a Bearer challenge means the server wants OAuth (`needs login`); any
    other answer passes through untouched. Nothing is registered or opened."""

    def __init__(self, on_challenge: Callable[[], None]) -> None:
        self._on_challenge = on_challenge

    def auth_flow(self, request: httpx2.Request) -> Any:
        response = yield request
        if response.status_code == 401 and "bearer" in response.headers.get("www-authenticate", "").lower():
            self._on_challenge()
            raise McpNeedsLogin()


class _Provider(OAuthClientProvider):
    """The SDK's provider, taught to treat a stored token as expired when its stored expiry has passed (the SDK keeps
    no expiry across restarts, so it would send the stale token and re-authorize instead of refreshing)."""

    def __init__(self, *args: Any, expiry: Callable[[], float | None], **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._expiry = expiry

    async def _initialize(self) -> None:  # an SDK internal: a test pins that the stored expiry is honoured
        await super()._initialize()
        if self.context.current_tokens is not None and (at := self._expiry()) is not None:
            self.context.token_expiry_time = at


class _FreshClient:
    """Storage for an interactive login: the stored client registration is not used, because its redirect URI has the
    port of an earlier login, and the new one is kept in memory until the tokens arrive, so a login that fails stores
    nothing. Everything else passes through."""

    def __init__(self, inner: TokenStorage) -> None:
        self._inner = inner
        self._pending: OAuthClientInformationFull | None = None

    async def get_tokens(self) -> OAuthToken | None:
        return await self._inner.get_tokens()

    async def set_tokens(self, tokens: OAuthToken) -> None:
        if self._pending is not None:
            await self._inner.set_client_info(self._pending)
            self._pending = None
        await self._inner.set_tokens(tokens)

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        return None

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        self._pending = client_info


def _new_http_client(
    config: ServerConfig,
    headers: dict[str, str] | None = None,
    timeout: httpx2.Timeout | None = None,
    auth: httpx2.Auth | None = None,
) -> httpx2.AsyncClient:
    """The only place a remote server's HTTP client is made. `headers` are the resolved values."""
    origin = config.url or ""

    async def check(response: httpx2.Response) -> None:
        if (error := _redirect_error(response, origin)) is not None:
            raise error

    async def secure(request: httpx2.Request) -> None:
        # The server's own URL passed `check_url`; anything else on http that is not loopback is an OAuth endpoint
        # (metadata, registration, token) the server named, and those must be https.
        if (reason := _endpoint_refusal(origin, str(request.url))) is not None:
            raise McpError(reason)

    return httpx2.AsyncClient(
        headers=headers,
        timeout=timeout or httpx2.Timeout(30.0, read=300.0),
        auth=auth,
        event_hooks={"response": [check], "request": [secure]},
    )


class SdkConnection:
    """One running server. Built by SdkConnector.connect."""

    def __init__(
        self,
        params: StdioServerParameters | None,
        pids: set[int],
        remote: ServerConfig | None = None,
        headers: dict[str, str] | None = None,
        auth: httpx2.Auth | None = None,
    ) -> None:
        self._params = params
        self._remote = remote
        self._headers = headers or {}
        self._auth = auth
        self.needs_login = False  # the server asked for OAuth and there is no usable login
        self._pids = pids  # the connector's set of live server pids: this one is in it from spawn to the end
        self._session: ClientSession | None = None
        self._scope: anyio.CancelScope | None = None
        self._task: asyncio.Task[None] | None = None
        self._ready: asyncio.Future[None] | None = None
        self._ended = asyncio.Event()  # the server's output ended: it exited, or its pipes broke
        self._closing = False  # aclose() was called: the end is ours, not an exit
        self._garbage_at: float | None = None  # when the server last wrote something that is not JSON-RPC
        self._dead = False
        self._pid: int | None = None
        self._exit_listeners: list[Callable[[str], None]] = []
        self._exit_reason: str | None = None  # set once the server was seen to exit on its own

    async def start(self) -> None:
        """Spawn and initialize; raises McpError with a one-line reason."""
        ready = self._ready = asyncio.get_running_loop().create_future()
        self._task = asyncio.create_task(self._own(ready))
        try:
            await ready
        except BaseException:
            await self.aclose()  # also when this task is cancelled: the process must not outlive it
            raise

    def _set_pid(self, pid: int) -> None:
        self._pid = pid
        self._pids.add(pid)

    def _recent_garbage(self) -> bool:
        return self._garbage_at is not None and time.monotonic() - self._garbage_at < _GARBAGE_WINDOW

    def _hint(self) -> str:
        return f" ({_NOT_JSON_RPC})" if self._recent_garbage() else ""

    def _gone(self) -> str:
        """Why a connection that ended on its own is gone: a remote server has no process that could have exited."""
        return "connection lost" if self._remote is not None else f"the server exited{self._hint()}"

    def _kill_group(self) -> None:
        """SIGKILL the server's process group: it leads its own (the SDK starts it in a new session), so this
        reaches its children too, also once the server itself has gone."""
        if self._pid is not None:
            with contextlib.suppress(OSError):
                os.killpg(self._pid, signal.SIGKILL)

    @contextlib.asynccontextmanager
    async def _transport(self, errlog: Any) -> AsyncGenerator[tuple[Any, Any]]:
        """The streams to the server: its stdio pipes, or a remote connection (headers resolved, redirects checked)."""
        if self._remote is None:
            assert self._params is not None
            async with stdio_client(self._params, errlog) as streams:
                yield streams
            return
        config, headers, auth = self._remote, self._headers, self._auth
        assert config.url is not None
        if config.transport == "sse":
            async with sse_client(
                config.url,
                headers=headers,
                auth=auth,
                httpx_client_factory=lambda headers=None, timeout=None, auth=None: _new_http_client(
                    config, headers, timeout, auth
                ),
            ) as streams:
                yield streams[0], streams[1]
            return
        async with (
            _new_http_client(config, headers, auth=auth) as http,
            streamable_http_client(config.url, http_client=http) as streams,
        ):
            yield streams[0], streams[1]

    def mark_needs_login(self) -> None:
        self.needs_login = True

    def _startup_failure(self, exc: BaseException) -> str:
        if self._remote is not None:
            if isinstance(exc, McpError):
                return str(exc)
            if isinstance(exc, httpx2.HTTPStatusError):
                return f"the server answered HTTP {exc.response.status_code}"
            if isinstance(exc, httpx2.TimeoutException):
                return "the server did not answer in time"
            if isinstance(exc, httpx2.HTTPError | OSError):
                return f"cannot connect to {shown_url(self._remote.url or '')}"
            if self._ended.is_set() or (isinstance(exc, MCPError) and exc.code == CONNECTION_CLOSED):
                return "the connection closed during startup"
            return str(exc) or type(exc).__name__
        assert self._params is not None
        command = self._params.command
        if isinstance(exc, FileNotFoundError):
            return f"command not found: {command}"
        if isinstance(exc, OSError):
            return f"cannot start {command}: {exc}"
        if self._ended.is_set() or (isinstance(exc, MCPError) and exc.code == CONNECTION_CLOSED):
            if self._recent_garbage():
                return f"the server {_NOT_JSON_RPC} and exited"
            return "the server exited during startup"
        return str(exc) or type(exc).__name__

    async def _own(self, ready: asyncio.Future[None]) -> None:
        _PID_SINK.set(self._set_pid)
        failure: str | None = None
        try:
            with anyio.CancelScope() as scope, open(os.devnull, "w") as errlog:
                self._scope = scope
                if self._closing:
                    scope.cancel()
                async with self._transport(errlog) as (read, write):
                    watched = _Watched(read, self._ended.set, self._mark_garbage)
                    async with ClientSession(watched, write) as session:
                        await session.initialize()
                        self._session = session
                        if not ready.done():
                            ready.set_result(None)
                        await self._ended.wait()
        except Exception as exc:
            failure = self._startup_failure(_leaf(exc))
        finally:
            self._session = None
            self._dead = True
            self._kill_group()  # the SDK waits only for the server itself: what it started must not outlive it
            if self._pid is not None:
                self._pids.discard(self._pid)
            self._pid = None
            if not ready.done():
                ready.set_exception(McpNeedsLogin() if self.needs_login else McpError(failure or "closed during startup"))
            elif not self._closing:
                self._exit_reason = failure or self._gone()
                for fn in self._exit_listeners:
                    with contextlib.suppress(Exception):
                        fn(self._exit_reason)

    def _mark_garbage(self) -> None:
        self._garbage_at = time.monotonic()

    def _live(self) -> ClientSession:
        if self._session is None or self._dead or self._closing:
            raise McpExited(self._exit_reason or "the server is not running")
        return self._session

    @contextlib.contextmanager
    def _translated(self) -> Any:
        try:
            yield
        except MCPError as exc:
            if exc.code == CONNECTION_CLOSED:
                raise McpExited(self._exit_reason or self._gone()) from exc
            raise McpError(exc.message) from exc
        except (anyio.ClosedResourceError, anyio.BrokenResourceError, anyio.EndOfStream) as exc:
            raise McpExited(self._exit_reason or self._gone()) from exc

    async def list_tools(self) -> list[ToolInfo]:
        session = self._live()
        tools: list[ToolInfo] = []
        cursor: str | None = None
        with self._translated():
            while True:
                params = types.PaginatedRequestParams(cursor=cursor) if cursor else None
                page = await session.list_tools(params=params)
                tools.extend(ToolInfo(t.name, t.description or "", dict(t.input_schema)) for t in page.tools)
                cursor = page.next_cursor
                if not cursor:
                    return tools

    async def call_tool(
        self, name: str, args: dict[str, Any], timeout: float, progress: ProgressFn | None = None
    ) -> CallResult:
        session = self._live()

        sink = progress

        async def on_progress(progress: float, total: float | None, message: str | None) -> None:
            if sink is not None:
                with contextlib.suppress(Exception):  # display only: a broken sink never fails the call
                    sink(progress, total, message)

        with self._translated():
            try:
                result = await asyncio.wait_for(
                    session.call_tool(name, args, progress_callback=on_progress if progress else None), timeout
                )
            except TimeoutError:
                raise McpTimeout(f"timeout after {timeout:g}s") from None
        if not isinstance(result, types.CallToolResult):
            raise McpError("the server asked for more input, which is not supported")
        return CallResult([_text(part) for part in result.content], result.is_error)

    def on_exit(self, fn: Callable[[str], None]) -> None:
        if self._exit_reason is not None:  # it already happened
            with contextlib.suppress(Exception):
                fn(self._exit_reason)
            return
        self._exit_listeners.append(fn)

    def kill(self) -> None:
        if self._dead:
            return
        if self._remote is not None:  # no process: dropping the connection is all there is to do
            if self._scope is not None:
                with contextlib.suppress(Exception):
                    self._scope.cancel()
            return
        self._kill_group()

    async def aclose(self) -> None:
        self._closing = True
        if self._scope is not None:
            self._scope.cancel()
        if self._task is not None:
            await asyncio.wait({self._task})  # the SDK stops the process (stdin closed, then SIGTERM, then SIGKILL)


class SdkConnector:
    def __init__(self, guard: Guardrails | None = None, oauth: OAuthStore | None = None) -> None:
        self._guard = guard if guard is not None else Guardrails.off(Path("."))
        self._oauth = oauth
        self._pids: set[int] = set()  # servers spawned and not yet ended, also those still connecting

    def kill_all(self) -> None:
        for pid in list(self._pids):
            with contextlib.suppress(OSError):
                os.killpg(pid, signal.SIGKILL)

    async def connect(
        self, config: ServerConfig, cwd: Path, *, interactive: InteractiveAuth | None = None
    ) -> McpConnection:
        if config.remote:
            self._check_secret_names(config)
            headers = request_headers(config, os.environ)  # the agent's own environment: keepEnv is not involved
            remote = SdkConnection(None, self._pids, config, headers)
            remote._auth = await self._auth_for(config, headers, remote, interactive)
            await remote.start()
            return remote
        assert config.command is not None
        argv = [config.command, *config.args]
        params = StdioServerParameters(
            command=argv[0],
            args=argv[1:],
            env=self._guard.env.filter(os.environ) | dict(config.env),  # an entry's own env always passes
            cwd=cwd,
        )
        connection = SdkConnection(params, self._pids)
        await connection.start()
        return connection

    def _check_secret_names(self, config: ServerConfig) -> None:
        """A project file is the repository's, not the user's: it may not name a secret-looking variable (the ones the
        child-environment filter removes) as a header source unless the global `keepEnv` lists it."""
        if config.source != "project":
            return
        for name in env_names(config.headers):
            if self._guard.env.removed({name: ""}):
                raise McpError(
                    f"a project file may not send ${{env:{name}}} (a secret-looking variable): "
                    f"list {name} in the global keepEnv to allow it"
                )

    async def _auth_for(
        self, config: ServerConfig, headers: dict[str, str], connection: SdkConnection, interactive: InteractiveAuth | None
    ) -> httpx2.Auth | None:
        """No auth object when the entry sends its own credential headers; the SDK's OAuth provider when there is a
        stored login or the user is logging in; otherwise a probe that only recognises an OAuth challenge. None for a
        server an editor passed: the user's stored logins are not for it."""
        assert config.url is not None
        if config.source == "client" or any(auth_like(name) for name in headers) or self._oauth is None:
            return None
        storage = self._oauth.for_url(config.url)
        if interactive is None and not (self._oauth.has_tokens(config.url) and await storage.get_client_info()):
            return _ProbeAuth(connection.mark_needs_login)
        url = config.url

        async def redirect(authorization_url: str) -> None:
            if interactive is None:  # a stored login that no longer works: the user must log in again
                connection.mark_needs_login()
                raise McpNeedsLogin()
            if _endpoint_refusal(url, authorization_url) is not None:
                raise McpError(f"refusing the authorization endpoint {shown_url(authorization_url)}: it is not https")
            await interactive.open_url(authorization_url)

        async def callback() -> AuthorizationCodeResult:
            assert interactive is not None
            code, state = await interactive.wait_code()
            return AuthorizationCodeResult(code=code, state=state)

        redirect_uri = interactive.redirect_uri if interactive is not None else "http://127.0.0.1/callback"
        metadata = OAuthClientMetadata(
            redirect_uris=[redirect_uri],
            client_name="agent",
            grant_types=["authorization_code", "refresh_token"],
            response_types=["code"],
            token_endpoint_auth_method="none",
        )
        return _Provider(
            url,
            metadata,
            _FreshClient(storage) if interactive is not None else storage,
            redirect_handler=redirect,
            callback_handler=callback,
            expiry=lambda: self._oauth.expiry(url) if self._oauth is not None else None,
        )
