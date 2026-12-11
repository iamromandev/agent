"""`Agent` with a shared `TurnLedger` and checkpoint store (two sessions of one daemon): what `/undo` leaves alone."""

from __future__ import annotations

import os
import shutil
from datetime import date
from pathlib import Path

import pytest
from sdk.guardrails.setup import Guardrails
from sdk.provider import Done, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from sdk.tools.base import ToolContext

from engine.approval import Choice, Decision
from engine.checkpoints.store import CheckpointStore
from engine.events import AgentEvent, Notice
from engine.ledger import TurnLedger
from engine.loop import Agent
from engine.testing.fakes import Gate, MemoryRecorder, RecordingApprover, ScriptedProvider
from engine.tools import default_tools

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")

Script = list[list[ProviderEvent | Gate]]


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
