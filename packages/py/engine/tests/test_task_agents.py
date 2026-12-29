"""A custom subagent with write tools: the parent's undo log, gates and protected folders all apply to it."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest
from sdk.provider import Done, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from sdk.tools.base import ToolContext

from engine.agents.loader import AgentDef, Agents
from engine.approval import Choice, Decision
from engine.events import AgentEvent, UsageUpdate
from engine.hooks.setup import Hooks
from engine.loop import Agent
from engine.mode import Mode
from engine.permissions.setup import Rules
from engine.provider.windows import Windows
from engine.testing.fakes import Gate, MemoryRecorder, RecordingApprover, ScriptedProvider
from engine.tools import default_tools, read_only_tools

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


class _PinnableScripted(ScriptedProvider):
    """A provider whose pins share its script and its log of (model, window) per request, like pins on one server."""

    def pinned(self, model: str, window: int | None = None) -> _PinnableScripted:
        window = self.context_window if window is None else window
        child = _PinnableScripted([], model=model, context_window=window, reports_cost=self.reports_cost)
        child.script, child.requests, child.used = self.script, self.requests, self.used
        return child


async def test_a_child_with_its_own_model_gets_that_models_window(ctx: ToolContext) -> None:
    # Bug caught (AC15): an Ollama child of a hosted parent makes Ollama allocate the parent's 200,000 tokens.
    provider = _PinnableScripted([_delegate(), _say("r"), _say("done")], model="fake/big", context_window=200_000)
    agent = Agent(
        provider,
        default_tools(),
        RecordingApprover(None),
        ctx,
        25,
        task_tools=read_only_tools(None),
        agents=Agents({"w": replace(_def("w", ("read",)), resolved_model="small")}, ()),
        windows=Windows(8192, False, lambda name: name.startswith("fake/")),
    )
    await _run(agent)
    assert provider.used == [("fake/big", 200_000), ("small", 8192), ("fake/big", 200_000)]


async def test_a_childs_calls_are_recorded_in_the_parents_session_under_its_own_model(ctx: ToolContext) -> None:
    # Bug caught: a subagent's money and tokens are missing from the session (or counted under the parent's model), a
    # stopped child leaves no trace, or its calls replace the parent's context size.
    gate = Gate()
    call = [ToolCallEvent(ToolCall("c1", "read", {"path": "a.py"})), Done(300, 20, cost=0.2)]
    script: Script = [
        _delegate(), call, [TextDelta("r"), Done(400, 30, cost=0.3)], [TextDelta("done"), Done(20, 1, cost=0.01)],
        _delegate(), [TextDelta("par"), gate],
    ]  # fmt: skip
    recorder = MemoryRecorder()
    agent = Agent(
        _PinnableScripted(script, model="big", context_window=100_000, reports_cost=True),
        default_tools(),
        RecordingApprover(None),
        ctx,
        25,
        recorder=recorder,
        task_tools=read_only_tools(None),
        agents=Agents({"w": replace(_def("w", ("read",)), resolved_model="small")}, ()),
    )

    events = await _run(agent)
    stopped = asyncio.create_task(_run(agent, "again"))
    await asyncio.wait_for(gate.reached.wait(), 5)
    stopped.cancel()
    await asyncio.wait([stopped], timeout=5)

    calls = [(r.model, r.input_tokens, r.cost) for r in recorder.usage_records]
    first = [("big", 10, None), ("small", 300, 0.2), ("small", 400, 0.3), ("big", 20, 0.01)]
    assert calls == [*first, ("big", 10, None), ("small", 0, None)]
    assert [(name, u.calls) for name, u in agent.usage.by_model] == [("big", 3), ("small", 3)]
    assert [e.used for e in events if isinstance(e, UsageUpdate)] == [15, 21]
