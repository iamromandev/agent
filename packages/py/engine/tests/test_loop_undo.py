"""Agent.undo: files, history, prompt, session record, and when a turn is not undoable."""

from __future__ import annotations

import asyncio
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from sdk.provider import Done, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from sdk.tools.base import ToolContext

from engine.approval import Choice, Decision
from engine.events import AgentEvent, Notice
from engine.loop import Agent, AgentBusy
from engine.testing.fakes import Gate, MemoryRecorder, RecordingApprover, ScriptedProvider
from engine.tools import default_tools
from engine.uncommitted import NotAvailable

ONCE = Decision(Choice.ONCE)


@pytest.fixture(autouse=True)
def _posix_sh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHELL", "/bin/sh")


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.py").write_text("print('hi')\n")
    return root.resolve()


@pytest.fixture
def ctx(workspace: Path) -> ToolContext:
    return ToolContext(workspace=workspace, bash_timeout=5.0)


class Events:
    def __init__(self) -> None:
        self.items: list[AgentEvent] = []

    def __call__(self, event: AgentEvent) -> None:
        self.items.append(event)

    def notices(self) -> list[tuple[str, str]]:
        return [(e.level, e.text) for e in self.items if isinstance(e, Notice)]


def call(name: str, call_id: str = "c1", **arguments: Any) -> ToolCallEvent:
    return ToolCallEvent(ToolCall(call_id, name, arguments))


def reply(*events: ProviderEvent | Gate) -> list[ProviderEvent | Gate]:
    return [*events, Done(10, 5)]


def make_agent(
    ctx: ToolContext,
    script: list[list[ProviderEvent | Gate]],
    decisions: list[Decision] | None = None,
    **options: Any,
) -> tuple[Agent, MemoryRecorder]:
    recorder = MemoryRecorder()
    window = options.pop("window", 1000)
    approver = options.pop("approver", None) or RecordingApprover(decisions)
    agent = Agent(
        ScriptedProvider(script, context_window=window),
        default_tools(),
        approver,
        ctx,
        25,
        today=lambda: date(2026, 11, 12),
        recorder=recorder,
        **options,
    )
    return agent, recorder


MULTI = [
    reply(call("multi_edit", "c1", edits=[
        {"path": "a.py", "old_string": "hi", "new_string": "bye"},
        {"path": "b.py", "old_string": "two", "new_string": "2"},
    ])),
    reply(TextDelta("done")),
]


async def test_diff_lists_both_files_of_a_multi_edit_turn_without_checkpoints(ctx: ToolContext, workspace: Path) -> None:
    # Bug caught: /diff built from the call's first file only, when checkpoints are off and the file log is used.
    (workspace / "b.py").write_text("two\n")
    agent, _ = make_agent(ctx, MULTI, [ONCE])
    await agent.run_turn("change things", Events())

    diff = await agent.last_turn_diff()

    assert diff is not None and [item.path for item in diff.items] == ["a.py", "b.py"]


async def test_uncommitted_changes_are_refused_while_a_turn_runs(ctx: ToolContext) -> None:
    # Bug caught: files read for the viewer while the turn is changing them (no repository here: read, it says so).
    gate = Gate()
    agent, _ = make_agent(ctx, [reply(gate, TextDelta("done"))])
    turn = asyncio.create_task(agent.run_turn("go", Events()))
    await gate.reached.wait()

    with pytest.raises(AgentBusy):
        await agent.uncommitted()

    gate.release.set()
    await turn
    with pytest.raises(NotAvailable):
        await agent.uncommitted()


async def test_undo_after_a_failed_write_restores_the_file_written_before_it(
    ctx: ToolContext, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: the file written before a failed write not being in the undo log, so the turn cannot be undone.
    (workspace / "b.py").write_text("two\n")
    (workspace / "c.py").write_text("three\n")
    real_write = Path.write_bytes

    def fails_on_b(self: Path, data: bytes) -> int:
        if self.name == "b.py":
            raise OSError(5, "Input/output error")
        return real_write(self, data)

    monkeypatch.setattr(Path, "write_bytes", fails_on_b)
    edits = [
        {"path": "a.py", "old_string": "hi", "new_string": "bye"},
        {"path": "b.py", "old_string": "two", "new_string": "2"},
        {"path": "c.py", "old_string": "three", "new_string": "3"},
    ]
    agent, _ = make_agent(ctx, [reply(call("multi_edit", "c1", edits=edits)), reply(TextDelta("done"))], [ONCE])
    await agent.run_turn("change things", Events())
    monkeypatch.setattr(Path, "write_bytes", real_write)
    assert (workspace / "a.py").read_text() == "print('bye')\n" and (workspace / "c.py").read_text() == "three\n"

    await agent.undo(Events())

    assert (workspace / "a.py").read_text() == "print('hi')\n"
