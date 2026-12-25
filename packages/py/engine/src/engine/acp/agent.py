"""The ACP methods an editor calls, over the table of its open sessions."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Sequence
from dataclasses import replace
from functools import partial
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
    ListSessionsResponse,
    LoadSessionResponse,
    McpCapabilities,
    NewSessionResponse,
    PromptCapabilities,
    PromptResponse,
    ResumeSessionResponse,
    SessionCapabilities,
    SessionCloseCapabilities,
    SessionInfo,
    SessionListCapabilities,
    SessionResumeCapabilities,
    SetSessionConfigOptionResponse,
    SetSessionModeResponse,
)
from pydantic import ValidationError
from sdk.guardrails.redact import Redactor
from sdk.guardrails.setup import Guardrails
from sdk.guardrails.setup import prepare as prepare_guardrails
from sdk.text import one_line

from engine.acp import updates as up
from engine.acp.prompt import Block
from engine.acp.servers import Passed, convert
from engine.acp.session import AcpSession, OpenError, RuntimeFactory, check_folder, invalid, log, refused
from engine.config import get_settings
from engine.mcp.config import with_client_secrets
from engine.session import SessionError, SessionStore, sessions_root
from engine.session.store import UNTITLED

PROTOCOL_VERSION = 1
PAGE = 50  # sessions in one answer of `session/list`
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
        self._forms = False  # the editor can show the form of `ask_user`
        self._conn: AgentSideConnection | None = None
        self._sessions: dict[str, AcpSession] = {}  # those the editor can use
        self.live: set[AcpSession] = set()  # and those still closing
        self._building = asyncio.Lock()  # runtimes are built one at a time
        self._reopening: dict[str, str] = {}  # the requests that reopen a session: their id -> the session's
        self._closing = False
        self._fallback: Guardrails | None = None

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
        return up.Clean(self._guard())

    def _guard(self) -> Guardrails:
        if self._fallback is None:
            self._fallback = prepare_guardrails(Path.home(), None, None, os.environ)
        return self._fallback

    def sent(self, event: StreamEvent) -> None:
        """Watches the connection: once the answer that opens a session is out, the session may speak. A new session's
        answer carries its id; that of a reopened one does not, so its request is remembered."""
        message = event.message
        if event.direction is StreamDirection.INCOMING:
            params = message.get("params")
            if message.get("method") in ("session/load", "session/resume") and isinstance(params, dict):
                self._reopening[json.dumps(message.get("id"))] = str(params.get("sessionId"))
            return
        if "method" in message:
            return
        result, reopened = message.get("result"), self._reopening.pop(json.dumps(message.get("id")), None)
        if isinstance(result, dict):
            session = self._sessions.get(reopened if reopened is not None else result.get("sessionId", ""))
            if session is not None:
                session.known()

    # methods

    async def initialize(
        self, protocol_version: int, client_capabilities: ClientCapabilities | None = None, **kwargs: Any
    ) -> InitializeResponse:
        session = client_capabilities.session if client_capabilities is not None else None
        self._notices = session is not None and session.notices is not None
        questions = client_capabilities.elicitation if client_capabilities is not None else None
        self._forms = questions is not None and questions.form is not None
        return InitializeResponse(
            protocol_version=PROTOCOL_VERSION,
            agent_capabilities=AgentCapabilities(
                load_session=True,
                prompt_capabilities=PromptCapabilities(image=True),
                mcp_capabilities=McpCapabilities(http=True),
                session_capabilities=SessionCapabilities(
                    list=SessionListCapabilities(), resume=SessionResumeCapabilities(), close=SessionCloseCapabilities()
                ),
            ),
            auth_methods=[],
            agent_info=Implementation(name="agent", title="Agent", version=self._version),
        )

    async def new_session(
        self,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: Sequence[Passed] | None = None,
        **kwargs: Any,
    ) -> NewSessionResponse:
        session = await self._open(cwd, additional_directories, mcp_servers)
        return NewSessionResponse(
            session_id=session.id, modes=up.mode_state(session.port.mode), config_options=[*session.options()]
        )

    async def list_sessions(
        self, cwd: str | None = None, cursor: str | None = None, archived: str | None = None, **kwargs: Any
    ) -> ListSessionsResponse:
        root = check_folder(cwd) if cwd is not None else Path.cwd()
        found = await asyncio.to_thread(self._store(root).list) if archived != "only" else []
        start = 0
        if cursor is not None:  # the last id of the page before
            start = next((at for at, info in enumerate(found, 1) if info.id == cursor), 0)
            if not start:
                raise invalid("unknown cursor")
        page = found[start : start + PAGE]
        clean = self._clean_for(None)
        sessions = [
            SessionInfo(
                session_id=info.id,
                cwd=cwd or str(root),  # as the editor wrote it: it compares
                title=None if info.title == UNTITLED else one_line(clean.cut(info.title), up.TITLE_LIMIT),
                updated_at=info.updated_at.isoformat(),
            )
            for info in page
        ]
        more = start + PAGE < len(found)
        return ListSessionsResponse(sessions=sessions, next_cursor=page[-1].id if more else None)

    async def load_session(
        self,
        cwd: str,
        session_id: str,
        mcp_servers: Sequence[Passed] | None = None,
        additional_directories: list[str] | None = None,
        **kwargs: Any,
    ) -> LoadSessionResponse:
        session = await self._open(cwd, additional_directories, mcp_servers, session_id, replay=True)
        return LoadSessionResponse(modes=up.mode_state(session.port.mode), config_options=[*session.options()])

    async def resume_session(
        self,
        session_id: str,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: Sequence[Passed] | None = None,
        **kwargs: Any,
    ) -> ResumeSessionResponse:
        session = await self._open(cwd, additional_directories, mcp_servers, session_id)
        return ResumeSessionResponse(modes=up.mode_state(session.port.mode), config_options=[*session.options()])

    @staticmethod
    def _store(root: Path) -> SessionStore:
        return SessionStore(sessions_root(get_settings().sessions_dir), root)

    async def _open(
        self,
        cwd: str,
        additional_directories: list[str] | None,
        mcp_servers: Sequence[Passed] | None,
        session_id: str | None = None,
        *,
        replay: bool = False,
    ) -> AcpSession:
        """A new session in `cwd`, or the saved one `session_id` of that folder (with its conversation sent first when
        `replay`). Whatever stops it, nothing stays open."""
        root = check_folder(cwd)
        if additional_directories:
            raise invalid("additionalDirectories is not supported")
        servers, warnings = convert(mcp_servers or ())
        assert self._conn is not None
        async with self._building:
            if self._closing:
                raise refused("the agent is closing")
            saved = None
            if session_id is not None:
                # The session lock is shared within a process, so it would not refuse a second chat on one file here.
                if any(session.id == session_id for session in self.live):
                    raise refused("the session is already open in this editor")
                try:  # before anything is started
                    saved = (await asyncio.to_thread(self._store(root).load, session_id)).info
                except SessionError as exc:
                    raise invalid(self._clean_for(None)(str(exc))) from None
            build = partial(self._factory, root, ask_user=self._forms, client_servers=servers)
            try:
                session = await AcpSession.open(
                    build, self._conn, notices=self._notices, warnings=warnings, saved=saved
                )
            except OpenError as exc:  # it can quote a value of the editor's servers, which only this request knows
                known = with_client_secrets(self._guard().redactor.env_values, servers)
                raise OpenError(up.Clean(replace(self._guard(), redactor=Redactor(known)))(str(exc))) from None
            self.live.add(session)
        try:
            if replay:
                await session.replay()
            session.loaded = None
            if self._closing:  # `close` may not have seen it
                raise refused("the agent is closing")
        except BaseException:
            await self._close(session)
            raise
        self._sessions[session.id] = session
        return session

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
        if config_id not in (up.MODE_OPTION, up.MODEL_OPTION) or not isinstance(value, str):
            raise invalid("unknown config option or value")
        if config_id == up.MODE_OPTION:
            session.set_mode(value)
        else:
            await session.set_model(value)
        return SetSessionConfigOptionResponse(config_options=[*session.options()])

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
