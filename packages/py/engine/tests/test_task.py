"""The `task` tool: a read-only child agent whose final report is all the parent keeps."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, ClassVar

from sdk.provider import Done, ProviderError, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from sdk.tools.base import Prepared, Preview, Tool, ToolContext, ToolResult

from engine.agents.loader import AgentDef, Agents
from engine.approval import Choice, Decision
from engine.events import AgentEvent, Notice, TaskProgress
from engine.loop import Agent
from engine.permissions.config import RuleFile
from engine.permissions.rules import parse_rule
from engine.permissions.setup import Rules
from engine.testing.fakes import Gate, MemoryRecorder, RecordingApprover, ScriptedProvider
from engine.tools import default_tools, read_only_tools

Script = list[list[ProviderEvent | Gate]]


def _call(call_id: str, name: str, **args: object) -> list[ProviderEvent | Gate]:
    return [ToolCallEvent(ToolCall(call_id, name, dict(args))), Done(10, 5)]


def _say(text: str, used: int = 2) -> list[ProviderEvent | Gate]:
    return [TextDelta(text), Done(used, 1)]


def _make(
    ctx: ToolContext,
    script: Script,
    decisions: list[Decision] | None = None,
    *,
    max_steps: int = 15,
    recorder: Any = None,
    extra: list[Tool] | None = None,
    delay: float = 0.0,
    approver: Any = None,
    agents: Agents | None = None,
    extra_tools: list[Tool] | None = None,
    rules: Any = None,
) -> tuple[Agent, ScriptedProvider, RecordingApprover]:
    provider = ScriptedProvider(script, delay=delay, context_window=100_000)
    approver = approver or RecordingApprover(decisions)
    agent = Agent(
        provider,
        default_tools(extra=extra_tools or ()),
        approver,
        ctx,
        25,
        today=lambda: date(2026, 11, 14),
        recorder=recorder if recorder is not None else MemoryRecorder(),
        extra_tools=(lambda: extra) if extra is not None else None,
        task_tools=read_only_tools(),
        task_max_steps=max_steps,
        agents=agents,
        rules=rules,
    )
    return agent, provider, approver


async def _run(agent: Agent, text: str = "go") -> list[AgentEvent]:
    events: list[AgentEvent] = []
    await agent.run_turn(text, events.append)
    return events


def _agents(*items: AgentDef) -> Agents:
    return Agents({a.name: a for a in items}, ())


def _def(name: str, prompt: str = "You are the reviewer.", tools: tuple[str, ...] | None = None) -> AgentDef:
    return AgentDef(name, f"{name} agent", prompt, tools, None, None, "global", Path("/x") / f"{name}.md")


def _agent_task(agent: object, call_id: str = "t1", prompt: str = "p") -> list[ProviderEvent | Gate]:
    return _call(call_id, "task", description="review", prompt=prompt, agent=agent)


class _ExtraTool(Tool):
    name: ClassVar[str] = "myplug"
    description: ClassVar[str] = "x"
    parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}
    needs_approval: ClassVar[bool] = True
    for_children: ClassVar[bool] = True

    async def prepare(self, args: dict[str, Any], ctx: ToolContext) -> Prepared | ToolResult:
        async def execute() -> ToolResult:
            return ToolResult("plug ran")

        return Prepared(Preview("content", "myplug", "x"), execute)


def _child_script() -> Script:
    return [_agent_task("a"), _call("c1", "myplug"), _say("r"), _say("done")]


async def test_a_deny_rule_refuses_an_opted_in_extra_tool_inside_a_child(ctx: ToolContext) -> None:
    # Bug caught: an opted-in tool given to a child skipping the parent's deny rules.
    none = RuleFile((), (), (), None, None)
    rules = Rules(RuleFile((), (parse_rule("myplug"),), (), None, None), none, True)
    agent, provider, approver = _make(
        ctx, _child_script(), agents=_agents(_def("a", tools=("myplug",))), extra_tools=[_ExtraTool()], rules=rules
    )
    await _run(agent)
    assert approver.requests == []
    assert any("denied by rule" in m.content for r in provider.requests for m in r[0] if m.role == "tool")


async def test_an_approval_for_an_opted_in_extra_tool_names_the_subagent(ctx: ToolContext) -> None:
    # Bug caught: the dialog not saying which subagent asks.
    agent, _, approver = _make(
        ctx, _child_script(), [Decision(Choice.ONCE)], agents=_agents(_def("a", tools=("myplug",))), extra_tools=[_ExtraTool()]
    )
    await _run(agent)
    assert [r.subagent for r in approver.requests] == ["a"]


async def test_a_childs_request_that_fails_for_a_moment_is_retried(ctx: ToolContext) -> None:
    # Bug caught: a subagent gives up on the first 503, or its wait is not reported.
    busy: list[ProviderEvent | Gate] = [ProviderError("fake: HTTP 503", temporary=True)]
    script = [_call("t1", "task", description="look", prompt="p"), busy, _say("the report"), _say("done")]
    agent, _, _ = _make(ctx, script)

    events = await _run(agent)

    assert [m.content for m in agent.history if m.role == "tool" and "the report" in m.content]
    child = [e.event for e in events if isinstance(e, TaskProgress) and isinstance(e.event, Notice)]
    assert [(n.level, n.text.split(" in ")[0]) for n in child] == [("warn", "fake: HTTP 503; retrying")]
