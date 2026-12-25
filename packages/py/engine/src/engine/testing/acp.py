"""An ACP client in the test's own process (`acp_client`): it talks to an `AcpAgent` over the library's in-memory
transport, records every message it gets and answers approvals from a script. A suite's conftest imports the fixture."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest
from acp._transport import memory_transport_pair
from acp.connection import Connection, StreamDirection, StreamEvent
from sdk.provider import Done, ProviderEvent, TextDelta, ToolCall, ToolCallEvent

from engine.acp.agent import AcpAgent, connect
from engine.acp.serve import runtime
from engine.config import get_settings
from engine.testing.fakes import FakeCatalog, FakeConnector, Gate, ScriptedProvider

Script = list[list[Any]]


def call(call_id: str, name: str, /, **args: object) -> list[ProviderEvent]:
    """A scripted reply that is one tool call."""
    return [ToolCallEvent(ToolCall(call_id, name, dict(args))), Done(10, 5)]


def reply(*pieces: str) -> list[ProviderEvent]:
    return [*(TextDelta(piece) for piece in pieces), Done(1, 1)]


def scripted(script: Script | None = None) -> ScriptedProvider:
    """A window large enough that no turn is about compaction."""
    return ScriptedProvider(list(script or []), context_window=100_000)


class AcpHarness:
    """The editor's side. `answers` are used in order, one per approval: an option id, a raw outcome, an exception to
    fail with, or a `Gate` to wait at (its release cancels). `replies` are the same for the forms of `ask_user`: a raw
    response, an exception or a `Gate`."""

    def __init__(self) -> None:
        self.providers: dict[Path, ScriptedProvider] = {}
        self.connector = FakeConnector()
        self.answers: list[Any] = []
        self.asks: list[dict[str, Any]] = []
        self.replies: list[Any] = []
        self.forms: list[dict[str, Any]] = []
        self.catalog = FakeCatalog(["fake"])
        self.messages: list[dict[str, Any]] = []  # everything the agent sent, in order
        self.agent = AcpAgent(self._runtime, version="1.2.3")
        ours, theirs = memory_transport_pair()
        self.server = connect(self.agent, theirs)
        self.client = Connection(self._handle, ours, observers=[self._record])

    def _runtime(self, cwd: Path, **options: Any) -> Any:
        provider = self.providers.setdefault(cwd, scripted())
        return runtime(cwd, provider=provider, catalog=self.catalog, connector=self.connector, **options)

    def _record(self, event: StreamEvent) -> None:
        if event.direction is StreamDirection.INCOMING:
            self.messages.append(event.message)

    async def _handle(self, method: str, params: Any, is_notification: bool) -> Any:
        if method == "elicitation/create":
            self.forms.append(params)
            return await self._reply(self.replies.pop(0) if self.replies else {"action": "decline"})
        if method != "session/request_permission":
            return None
        self.asks.append(params)
        answer = self.answers.pop(0) if self.answers else "deny"
        if isinstance(answer, Gate):
            answer.reached.set()
            await answer.release.wait()
            answer = {"outcome": "cancelled"}
        if isinstance(answer, Exception):
            raise answer
        return {"outcome": {"outcome": "selected", "optionId": answer} if isinstance(answer, str) else answer}

    @staticmethod
    async def _reply(reply: Any) -> Any:
        if isinstance(reply, Gate):
            reply.reached.set()
            await reply.release.wait()
            return {"action": "cancel"}
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def request(self, method: str, **params: Any) -> dict[str, Any]:
        async with asyncio.timeout(15):
            return await self.client.send_request(method, params)

    async def start(self, *, notices: bool = True, **capabilities: Any) -> dict[str, Any]:
        session: dict[str, Any] = {"notices": {}} if notices else {}
        return await self.request("initialize", protocolVersion=1, clientCapabilities={"session": session, **capabilities})

    async def open(self, folder: Path, script: Script | None = None, **params: Any) -> str:
        folder.mkdir(parents=True, exist_ok=True)
        self.providers[folder.resolve()] = scripted(script)
        got = await self.request("session/new", **{"cwd": str(folder), "mcpServers": [], **params})
        return got["sessionId"]

    async def reopen(self, folder: Path, session_id: str, script: Script | None = None, *, how: str = "load") -> dict[str, Any]:
        """`session/load` or `session/resume` (`how`) of a saved session."""
        self.providers[folder.resolve()] = scripted(script)
        return await self.request(f"session/{how}", sessionId=session_id, cwd=str(folder), mcpServers=[])

    async def prompt(self, session_id: str, text: str | list[dict[str, Any]] = "go") -> str:
        blocks = [{"type": "text", "text": text}] if isinstance(text, str) else text
        got = await self.request("session/prompt", sessionId=session_id, prompt=blocks)
        return got["stopReason"]

    async def cancel(self, session_id: str) -> None:
        await self.client.send_notification("session/cancel", {"sessionId": session_id})

    def updates(self, *kinds: str, session_id: str | None = None) -> list[dict[str, Any]]:
        found = [m["params"] for m in self.messages if m.get("method") == "session/update"]
        return [
            p["update"]
            for p in found
            if (not kinds or p["update"]["sessionUpdate"] in kinds) and session_id in (None, p["sessionId"])
        ]

    def text(self, session_id: str | None = None) -> str:
        return "".join(u["content"]["text"] for u in self.updates("agent_message_chunk", session_id=session_id))

    async def close(self) -> None:
        with contextlib.suppress(Exception):
            await self.agent.close()
        await self.client.close()
        await self.server.close()


@pytest.fixture
async def acp_client(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Callable[[], AcpHarness]]:
    """Make clients; each one's agent is closed at the end."""
    monkeypatch.setenv("SHELL", "/bin/sh")
    get_settings.cache_clear()
    made: list[AcpHarness] = []

    def make() -> AcpHarness:
        made.append(AcpHarness())
        return made[-1]

    yield make
    for harness in made:
        await harness.close()
