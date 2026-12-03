"""The seams the workflow runner uses: `preapproved`, `run_call`, `operation` and `ask_json`."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from core.engine.approval import Choice, Decision
from core.engine.checkpoints.store import Snapshot
from core.engine.events import AgentEvent
from core.engine.loop import Agent, AgentBusy
from core.engine.provider.base import ToolCall
from core.engine.tools import default_tools
from core.engine.tools.base import ToolContext
from core.testing.fakes import MemoryRecorder, RecordingApprover, ScriptedProvider

DENY = Decision(Choice.DENY)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    return root.resolve()


def make(workspace: Path, script: list | None = None, decisions: list[Decision] | None = None, **kw) -> tuple[Agent, RecordingApprover, MemoryRecorder, ScriptedProvider]:  # type: ignore[no-untyped-def,type-arg]
    approver = RecordingApprover(decisions)
    recorder = MemoryRecorder()
    provider = ScriptedProvider(script or [], context_window=10_000)
    agent = Agent(
        provider,
        default_tools(),
        approver,
        ToolContext(workspace=workspace, bash_timeout=5.0),
        25,
        today=lambda: date(2026, 11, 20),
        recorder=recorder,
        **kw,
    )
    return agent, approver, recorder, provider


def write(call_id: str, path: str, content: str = "x") -> ToolCall:
    return ToolCall(call_id, "write", {"path": path, "content": content})


def sink(_: AgentEvent) -> None:
    return None












# --- operation --------------------------------------------------------------------------------


class SnapStore:
    def __init__(self, commits: list[str]) -> None:
        self.commits = list(commits)
        self.taken = 0

    async def snapshot(self) -> Snapshot | None:
        self.taken += 1
        return Snapshot(self.commits.pop(0), ())

    def take_warning(self) -> str | None:
        return None






async def test_operation_raises_when_busy_and_clears_busy_after(workspace: Path) -> None:
    agent, _, _, _ = make(workspace)

    async with agent.operation("p", sink):
        assert agent.busy
        with pytest.raises(AgentBusy):
            async with agent.operation("q", sink):
                pytest.fail("entered while busy")
        with pytest.raises(AgentBusy):
            await agent.run_turn("hello", sink)

    assert not agent.busy






# --- ask_json ---------------------------------------------------------------------------------








# --- the boundaries of preapproval --------------------------------------------------------------










