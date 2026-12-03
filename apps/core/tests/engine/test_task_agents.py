"""A custom subagent with write tools: the parent's undo log, gates and protected folders all apply to it."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from core.engine.agents.loader import AgentDef, Agents
from core.engine.approval import Choice, Decision
from core.engine.events import AgentEvent
from core.engine.hooks.setup import Hooks
from core.engine.loop import Agent
from core.engine.mode import Mode
from core.engine.permissions.setup import Rules
from core.engine.provider.base import Done, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from core.engine.tools import default_tools, read_only_tools
from core.engine.tools.base import ToolContext
from core.testing.fakes import Gate, MemoryRecorder, RecordingApprover, ScriptedProvider

ONCE = Decision(Choice.ONCE)
ALWAYS = Decision(Choice.ALWAYS)
DENY = Decision(Choice.DENY)
Script = list[list[ProviderEvent | Gate]]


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


def _call(call_id: str, name: str, /, **args: object) -> list[ProviderEvent | Gate]:
    return [ToolCallEvent(ToolCall(call_id, name, dict(args))), Done(10, 5)]


def _say(text: str) -> list[ProviderEvent | Gate]:
    return [TextDelta(text), Done(1, 1)]


def _def(name: str, tools: tuple[str, ...] | None) -> AgentDef:
    return AgentDef(name, f"{name} agent", "You are the agent.", tools, None, None, "project", Path("/x") / f"{name}.md")


def _delegate(agent: str = "w") -> list[ProviderEvent | Gate]:
    return _call("t1", "task", description="work", prompt="p", agent=agent)


def _make(
    ctx: ToolContext,
    script: Script,
    decisions: list[Decision] | None = None,
    *,
    tools: tuple[str, ...] = ("read", "write", "edit", "bash"),
    mode: Mode = Mode.BUILD,
    rules: Rules | None = None,
    hooks: Hooks | None = None,
) -> tuple[Agent, ScriptedProvider, RecordingApprover]:
    provider = ScriptedProvider(script, context_window=100_000)
    approver = RecordingApprover(decisions)
    agent = Agent(
        provider,
        default_tools(),
        approver,
        ctx,
        25,
        today=lambda: date(2026, 11, 14),
        recorder=MemoryRecorder(),
        task_tools=read_only_tools(None),
        agents=Agents({"w": _def("w", tools)}, ()),
        rules=rules,
        hooks=hooks,
    )
    agent.set_mode(mode)
    return agent, provider, approver


async def _run(agent: Agent, text: str = "go") -> list[AgentEvent]:
    events: list[AgentEvent] = []
    await agent.run_turn(text, events.append)
    return events


def _tool_message(agent: Agent, call_id: str) -> str:
    return next(m.content for m in agent.history if m.role == "tool" and m.tool_call_id == call_id)


# Step 7: the child's write and edit land in the parent's turn


# Step 8: the dialog names the subagent


# Step 10: the pool is the parent's own instances


async def test_ac12_in_plan_mode_the_child_is_not_offered_write_tools_and_a_forced_call_is_refused(
    ctx: ToolContext, workspace: Path
) -> None:
    script = [_delegate(), _call("w1", "write", path="n.txt", content="x"), _say("r"), _say("done")]
    agent, provider, approver = _make(ctx, script, mode=Mode.PLAN)
    await _run(agent)
    assert provider.requests[1][1] == ["read"]
    assert approver.requests == [] and not (workspace / "n.txt").exists()
    child_results = [m for m in provider.requests[2][0] if m.role == "tool"]
    assert child_results and "plan" in child_results[0].content.lower()


# Step 9: `.agent/agents` is guarded


# Live mode: the child reads the parent's mode at every step


# Hard link to a file under .agent/agents


# Hooks on a custom child's calls


# Remaining gaps


async def test_an_always_in_the_parent_covers_the_childs_next_identical_call(ctx: ToolContext) -> None:
    script = [
        _call("b0", "bash", command="ls"),
        _delegate(),
        _call("b1", "bash", command="ls"),
        _say("r"),
        _say("done"),
    ]
    agent, _, approver = _make(ctx, script, [ALWAYS])
    await _run(agent)
    assert len(approver.requests) == 1 and approver.requests[0].subagent == ""


# Step 12: a pinned model for the child (AC16, AC17)


# `read` of an image in a child: the vision answer is by the child's own model (AC8, AC11)
