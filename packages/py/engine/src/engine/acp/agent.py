"""The ACP methods an editor calls, over the table of its open sessions."""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from acp import RequestError
from acp.agent.connection import AgentSideConnection
from acp.connection import Connection, MethodHandler, StreamDirection, StreamEvent
from acp.schema import (
    AgentCapabilities,
    ClientCapabilities,
    CloseSessionResponse,
    Implementation,
    InitializeResponse,
    NewSessionResponse,
    PromptResponse,
    SessionCapabilities,
    SessionCloseCapabilities,
    SetSessionConfigOptionResponse,
    SetSessionModeResponse,
)
from pydantic import ValidationError
from sdk.guardrails.setup import prepare as prepare_guardrails

from engine.acp import updates as up
from engine.acp.prompt import Block
from engine.acp.session import AcpSession, RuntimeFactory, check_folder, invalid, log, refused

PROTOCOL_VERSION = 1
CLOSE_WAIT = 4.0  # seconds all sessions together may take to close; then what is left is killed

# The library logs tracebacks and error texts, which can quote anything: nothing of it reaches stderr.
_library = logging.getLogger("acp")
_library.addHandler(logging.NullHandler())
_library.propagate = False


class AcpAgent:
    def __init__(self, factory: RuntimeFactory, *, version: str) -> None:
        self._factory = factory
        self._version = version
        self._notices = False
        self._conn: AgentSideConnection | None = None
        self._sessions: dict[str, AcpSession] = {}  # those the editor can use
        self.live: set[AcpSession] = set()  # and those still closing
        self._building = asyncio.Lock()  # runtimes are built one at a time
        self._closing = False
        self._fallback: up.Clean | None = None

    def on_connect(self, conn: Any) -> None:
        self._conn = conn

    # errors

    async def handle(self, router: MethodHandler, method: str, params: Any, is_notification: bool) -> Any:
        """Every call goes through here: an error reaches the editor redacted, without a traceback in the log and
        without the parameters it was called with."""
        try:
            return await router(method, params, is_notification)
        except RequestError:
            if is_notification:  # nobody hears it
                return None
            raise
        except ValidationError as exc:
            clean = self._clean_for(params)
            errors = [{"at": clean(".".join(map(str, e["loc"]))), "error": e["type"]} for e in exc.errors(include_input=False)]
            raise RequestError.invalid_params({"errors": errors}) from None
        except Exception as exc:
            details = self._clean_for(params)(str(exc))
            log(f"a request failed ({type(exc).__name__}): {details}")
            raise RequestError.internal_error({"details": details}) from None

    def _clean_for(self, params: Any) -> up.Clean:
        """The redactor of the session a request names; for any other request one that knows this process's secrets."""
        session_id = params.get("sessionId") if isinstance(params, dict) else None
        if isinstance(session_id, str) and (session := self._sessions.get(session_id)) is not None:
            return session.clean
        if self._fallback is None:
            self._fallback = up.Clean(prepare_guardrails(Path.home(), None, None, os.environ))
        return self._fallback

    def sent(self, event: StreamEvent) -> None:
        """Watches the connection: once the answer that carries a session's id is out, the session may speak."""
        result = event.message.get("result") if event.direction is StreamDirection.OUTGOING else None
        if isinstance(result, dict) and (session := self._sessions.get(result.get("sessionId", ""))) is not None:
            session.known()

    # methods

    async def initialize(
        self, protocol_version: int, client_capabilities: ClientCapabilities | None = None, **kwargs: Any
    ) -> InitializeResponse:
        session = client_capabilities.session if client_capabilities is not None else None
        self._notices = session is not None and session.notices is not None
        return InitializeResponse(
            protocol_version=PROTOCOL_VERSION,
            agent_capabilities=AgentCapabilities(session_capabilities=SessionCapabilities(close=SessionCloseCapabilities())),
            auth_methods=[],
            agent_info=Implementation(name="agent", title="Agent", version=self._version),
        )

    async def new_session(
        self,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: Sequence[Any] | None = None,
        **kwargs: Any,
    ) -> NewSessionResponse:
        root = check_folder(cwd)
        if additional_directories:
            raise invalid("additionalDirectories is not supported")
        warnings = []
        if mcp_servers:
            names = ", ".join(server.name for server in mcp_servers)
            warnings.append(f"MCP servers set in the editor are not supported yet, so they were not started: {names}")
        assert self._conn is not None
        async with self._building:
            if self._closing:
                raise refused("the agent is closing")
            session = await AcpSession.open(root, self._conn, self._factory, notices=self._notices, warnings=warnings)
            self._sessions[session.id] = session
            self.live.add(session)
        if self._closing:  # `close` did not see it
            await self._close(session)
            raise refused("the agent is closing")
        mode = session.port.mode
        return NewSessionResponse(
            session_id=session.id, modes=up.mode_state(mode), config_options=[*up.config_options(mode)]
        )

    async def prompt(self, session_id: str, prompt: list[Block], **kwargs: Any) -> PromptResponse:
        return await self._session(session_id).prompt(prompt)

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        if (session := self._sessions.get(session_id)) is not None:
            session.cancel()

    async def set_session_mode(self, session_id: str, mode_id: str, **kwargs: Any) -> SetSessionModeResponse:
        self._session(session_id).set_mode(mode_id)
        return SetSessionModeResponse()

    async def set_config_option(
        self, config_id: str, session_id: str, value: str | bool, **kwargs: Any
    ) -> SetSessionConfigOptionResponse:
        session = self._session(session_id)
        if config_id != up.MODE_OPTION or not isinstance(value, str):
            raise invalid("unknown config option or value")
        session.set_mode(value)
        return SetSessionConfigOptionResponse(config_options=[*up.config_options(session.port.mode)])

    async def close_session(self, session_id: str, **kwargs: Any) -> CloseSessionResponse:
        await self._close(self._session(session_id))
        return CloseSessionResponse()

    def _session(self, session_id: str) -> AcpSession:
        session = self._sessions.get(session_id)
        if session is None:
            raise invalid("unknown session")
        return session

    # the end

    async def _close(self, session: AcpSession) -> None:
        self._sessions.pop(session.id, None)  # its id is unknown from now on
        await session.close()
        self.live.discard(session)

    async def close(self) -> None:
        """Close every session, all at the same time and for at most `CLOSE_WAIT` seconds, then kill what is left."""
        self._closing = True
        if closing := [asyncio.ensure_future(self._close(session)) for session in self.live]:
            _, late = await asyncio.wait(closing, timeout=CLOSE_WAIT)
            if late:
                self.kill()

    def kill(self) -> None:
        """The last resort, from any thread: kill every process still running and free the session locks."""
        for session in list(self.live):
            session.kill()
            session.release()


def connect(
    agent: AcpAgent, writer: Any, reader: asyncio.StreamReader | None = None, *, listening: bool = True
) -> Connection:
    """Serve `agent` on a stream pair (or on one of the library's message transports, given as `writer`)."""

    async def handle(method: str, params: Any, is_notification: bool) -> Any:
        return await agent.handle(router, method, params, is_notification)

    connection = Connection(handle, writer, reader, observers=[agent.sent], listening=listening)
    _, router = AgentSideConnection.attach(agent, connection)  # ty: ignore[invalid-argument-type]
    return connection
