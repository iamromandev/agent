"""`Agent` with a shared `TurnLedger` and checkpoint store (two sessions of one daemon): what `/undo` leaves alone."""

from __future__ import annotations

import asyncio
import os
import shutil
from datetime import date
from pathlib import Path

import pytest
from sdk.guardrails.setup import Guardrails
from sdk.provider import Done, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from sdk.tools.base import ToolContext
from src.approval import Choice, Decision
from src.checkpoints.store import CheckpointStore
from src.events import AgentEvent, Notice
from src.ledger import TurnLedger
from src.loop import Agent
from src.testing.fakes import Gate, MemoryRecorder, RecordingApprover, ScriptedProvider
from src.tools import default_tools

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

    def write(self, name: str, body: str) -> None:
        (self.workspace / name).write_text(body)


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


async def test_a_multi_edit_turn_with_checkpoints_lists_both_files_in_the_diff_and_undo_restores_them(tmp_path: Path) -> None:
    # Bug caught: the checkpoint diff or the undo covering only the first file a multi_edit call changed.
    world = World(tmp_path)
    world.write("a.py", "one\n")
    world.write("b.py", "two\n")
    edits = [
        {"path": "a.py", "old_string": "one", "new_string": "1"},
        {"path": "b.py", "old_string": "two", "new_string": "2"},
    ]
    script: Script = [[ToolCallEvent(ToolCall("m1", "multi_edit", {"edits": edits})), Done(1, 1)], done()]
    a = world.agent("A", script)
    await a.run_turn("change things", Events())

    diff = await a.last_turn_diff()
    assert diff is not None and [item.path for item in diff.items] == ["a.py", "b.py"]

    await a.undo(Events())
    assert world.read("a.py") == "one\n" and world.read("b.py") == "two\n"
