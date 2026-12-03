"""`Agent` with a shared `TurnLedger` and checkpoint store (two sessions of one daemon): what `/undo` leaves alone."""

from __future__ import annotations

import asyncio
import os
import shutil
from datetime import date
from pathlib import Path

import pytest
from core.engine.approval import Choice, Decision
from core.engine.checkpoints.store import CheckpointStore
from core.engine.events import AgentEvent, Notice
from core.engine.guardrails.setup import Guardrails
from core.engine.ledger import TurnLedger
from core.engine.loop import Agent
from core.engine.provider.base import Done, Message, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from core.engine.tools import default_tools
from core.engine.tools.base import ToolContext
from core.testing.fakes import Gate, MemoryRecorder, RecordingApprover, ScriptedProvider

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")

Script = list[list[ProviderEvent | Gate]]
OTHER = "(changed by another session)"


class Events:
    def __init__(self) -> None:
        self.items: list[AgentEvent] = []

    def __call__(self, event: AgentEvent) -> None:
        self.items.append(event)

    def text(self) -> str:
        return " ".join(e.text for e in self.items if isinstance(e, Notice))


def write(n: str, path: str, body: str) -> ToolCallEvent:
    return ToolCallEvent(ToolCall(f"w{n}", "write", {"path": path, "content": body}))


def bash(n: str, command: str) -> ToolCallEvent:
    return ToolCallEvent(ToolCall(f"b{n}", "bash", {"command": command}))


def done() -> list[ProviderEvent | Gate]:
    return [TextDelta("ok"), Done(10, 5)]


class World:
    def __init__(self, tmp_path: Path) -> None:
        self.workspace = (tmp_path / "ws").resolve()
        self.workspace.mkdir()
        self.store = CheckpointStore(self.workspace, tmp_path / "data", Guardrails.off(self.workspace), dict(os.environ))
        self.ledger = TurnLedger()

    def agent(self, owner: str, script: Script, window: int = 100_000) -> Agent:
        return Agent(
            ScriptedProvider(script, context_window=window),
            default_tools(),
            RecordingApprover([Decision(Choice.ONCE)] * 30),
            ToolContext(workspace=self.workspace, bash_timeout=5.0),
            25,
            today=lambda: date(2026, 11, 12),
            recorder=MemoryRecorder(),
            checkpoints=self.store,
            ledger=self.ledger,
            owner=owner,
        )

    def read(self, name: str) -> str:
        return (self.workspace / name).read_text()


async def overlap(world: World) -> tuple[Agent, Agent]:
    """A writes a.py and s.py and is held open at its second request; meanwhile B writes b.py and s.py and ends. A is
    then let finish."""
    gate = Gate()
    a = world.agent("A", [[write("1", "a.py", "A"), write("2", "s.py", "A"), Done(1, 1)], [gate, *done()]])
    b = world.agent("B", [[write("3", "b.py", "B"), write("4", "s.py", "B"), Done(1, 1)], done()])
    running = asyncio.ensure_future(a.run_turn("a", Events()))
    await asyncio.wait_for(gate.reached.wait(), 5)
    await b.run_turn("b", Events())
    gate.release.set()
    await running
    return a, b


async def reset_for_new(agent: Agent) -> None:
    agent.reset(recorder=MemoryRecorder())


async def reset_for_switch(agent: Agent) -> None:
    agent.reset(recorder=MemoryRecorder(), history=[Message("user", "old"), Message("assistant", "reply")])






async def test_undo_skips_a_path_the_other_session_edited_with_bash_on_top_of_the_undone_turns_write(
    tmp_path: Path,
) -> None:
    # Bug caught: every path in the undone turn's own file log dropped from the other turn's diff, so the other
    # session's bash edit of a file this turn wrote was treated as the undone turn's.
    world = World(tmp_path)
    gate = Gate()
    a = world.agent("A", [[gate, bash("1", "echo U > s.py"), Done(1, 1)], done()])
    b = world.agent("B", [[write("2", "s.py", "B"), Done(1, 1)], done()])
    running = asyncio.ensure_future(a.run_turn("a", Events()))
    await asyncio.wait_for(gate.reached.wait(), 5)
    await b.run_turn("b", Events())
    gate.release.set()
    await running
    events = Events()

    await b.undo(events)

    assert world.read("s.py") == "U\n" and f"s.py {OTHER}" in events.text()








