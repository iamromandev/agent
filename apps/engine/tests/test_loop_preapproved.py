"""The seams the workflow runner uses: `approved_calls`, `run_call`, `operation` and `ask_aside`."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from sdk.provider import ToolCall
from sdk.tools.base import ToolContext

from engine.approval import Choice, Decision
from engine.events import AgentEvent
from engine.loop import Agent
from engine.testing.fakes import MemoryRecorder, RecordingApprover, ScriptedProvider
from engine.tools import default_tools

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


