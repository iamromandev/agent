"""SessionHost: the turn pipeline, its claims and the queue, with no UI (a test client pumps the bus)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from core.engine import Agent
from core.engine.approval import Approver
from core.engine.events import Notice
from core.engine.provider.base import Done, ProviderEvent, TextDelta
from core.engine.session import FileRecorder, SessionStore, sessions_root, workspace_dir
from core.engine.tools import default_tools
from core.engine.tools.base import ToolContext
from core.host.events import TurnOutcome
from core.host.session import SessionHost
from core.testing.fakes import FakeCatalog, Gate, ScriptedProvider

REPLY = [TextDelta("ok"), Done(1, 1)]


class Client:
    """Draws nothing: it keeps every event, marks it handled, and can hold one kind of event to model a slow draw."""

    def __init__(self, host: SessionHost) -> None:
        self.host = host
        self.events: list[object] = []
        self.hold: type | None = None
        self.held = asyncio.Event()
        self.release = asyncio.Event()
        self.sub = host.bus.subscribe(queue_size=0)
        self.task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        while True:
            _, event = await self.sub.queue.get()
            self.events.append(event)
            if self.hold is not None and isinstance(event, self.hold):
                self.held.set()
                await self.release.wait()
            if isinstance(event, TurnOutcome):
                self.host.outcome_applied(event.ack)  # applied: the host may start the next job
            self.sub.queue.task_done()

    def outcomes(self) -> list[TurnOutcome]:
        return [e for e in self.events if isinstance(e, TurnOutcome)]

    def notices(self) -> list[str]:
        return [e.text for e in self.events if isinstance(e, Notice)]


def _host(tmp_path: Path, script: list[list[ProviderEvent | Gate]], *, models: tuple[str, ...] = ("fake",)) -> SessionHost:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    root = ws.resolve()
    provider = ScriptedProvider(script)
    sessions = sessions_root(None)

    def factory(approver: Approver) -> Agent:
        return Agent(provider, default_tools(), approver, ToolContext(root, 5.0), 5, recorder=FileRecorder(workspace_dir(sessions, root), root))

    return SessionHost(
        factory,
        provider,
        root,
        window_cap=8192,
        store=SessionStore(sessions, root),
        recorder_factory=lambda: FileRecorder(workspace_dir(sessions, root), root),
        catalog=FakeCatalog(list(models)),
    )


@pytest.fixture
def made(tmp_path: Path):
    def build(script, **kw) -> tuple[SessionHost, Client]:
        host = _host(tmp_path, script, **kw)
        return host, Client(host)

    return build
































async def test_new_session_is_refused_during_a_turn(made) -> None:
    gate = Gate()
    host, _ = made([[gate, *REPLY]])
    host.send("x")
    await asyncio.wait_for(gate.reached.wait(), 5)
    assert await host.new_session("/clear") == "busy — press Esc to interrupt, then /clear"
    gate.release.set()
    await host.idle()




















