from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest
from sdk.provider import Done, ProviderEvent, ToolCall, ToolCallEvent
from sdk.tools.base import Tool, ToolContext

from engine.events import (
    AgentEvent,
)
from engine.loop import Agent
from engine.testing.fakes import Gate, RecordingApprover, ScriptedProvider
from engine.tools import default_tools

TODAY = date(2026, 11, 12)

# The system prompt and tool specs alone take about 1,150 tokens, so the window must be above that.
WINDOW = 2000


class Events:
    """An EventSink that keeps what it was given."""

    def __init__(self) -> None:
        self.items: list[AgentEvent] = []

    def __call__(self, event: AgentEvent) -> None:
        self.items.append(event)

    def of(self, kind: type) -> list[Any]:
        return [e for e in self.items if isinstance(e, kind)]

    @property
    def last(self) -> AgentEvent:
        return self.items[-1]


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.py").write_text("print('hi')\n")
    return root.resolve()


@pytest.fixture
def ctx(workspace: Path) -> ToolContext:
    return ToolContext(workspace=workspace, bash_timeout=5.0)


def make_agent(
    ctx: ToolContext,
    script: list[list[ProviderEvent | Gate]],
    approver: RecordingApprover | None = None,
    max_steps: int = 25,
    extra_tools: list[Tool] | None = None,
) -> tuple[Agent, ScriptedProvider, RecordingApprover]:
    provider = ScriptedProvider(script, context_window=WINDOW)
    approver = approver or RecordingApprover()
    agent = Agent(provider, [*default_tools(), *(extra_tools or [])], approver, ctx, max_steps, today=lambda: TODAY)
    return agent, provider, approver


def call(name: str, call_id: str = "c1", **arguments: Any) -> ToolCallEvent:
    return ToolCallEvent(ToolCall(call_id, name, arguments))


def reply(*events: ProviderEvent | Gate) -> list[ProviderEvent | Gate]:
    return [*events, Done(10, 5)]


# --- S3: one turn at a time ------------------------------------------------------------------


async def test_a_cancel_during_multi_edit_writes_waits_for_all_of_them_then_interrupts(
    ctx: ToolContext, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: a cancel abandoning the writes half-way, or interrupting the turn before the last write finished.
    import asyncio
    import threading

    from engine.approval import Choice, Decision
    from engine.testing.fakes import RecordingApprover

    for name in ("a.py", "b.py", "c.py"):
        (workspace / name).write_text("old\n")
    entries = [{"path": name, "old_string": "old", "new_string": "new"} for name in ("a.py", "b.py", "c.py")]
    held, release = threading.Event(), threading.Event()
    last_written = threading.Event()  # set by the write of the last file, after it is on disk
    real_write = Path.write_bytes

    def write(self: Path, data: bytes) -> int:
        if self.name == "b.py":
            held.set()
            assert release.wait(5.0)
        written = real_write(self, data)
        if self.name == "c.py":
            last_written.set()
        return written

    monkeypatch.setattr(Path, "write_bytes", write)
    script = [reply(call("multi_edit", "c1", edits=entries))]
    agent, _, _ = make_agent(ctx, script, RecordingApprover([Decision(Choice.ONCE)]))
    task = asyncio.create_task(agent.run_turn("go", Events()))
    assert await asyncio.to_thread(held.wait, 5.0)

    task.cancel()
    threading.Timer(0.2, release.set).start()  # a loop that does not wait would be interrupted before this
    with pytest.raises(asyncio.CancelledError):
        await task

    assert last_written.is_set()
    assert [(workspace / name).read_text() for name in ("a.py", "b.py", "c.py")] == ["new\n"] * 3
