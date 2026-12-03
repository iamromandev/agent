"""The `task` tool: a read-only child agent whose final report is all the parent keeps."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, ClassVar

from core.engine.agents.loader import AgentDef, Agents
from core.engine.approval import Decision
from core.engine.events import AgentEvent
from core.engine.loop import Agent
from core.engine.provider.base import Done, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from core.engine.tools import default_tools, read_only_tools
from core.engine.tools.base import Prepared, Tool, ToolContext, ToolResult
from core.engine.web import FetchResponse
from core.testing.fakes import FakeFetcher, Gate, MemoryRecorder, RecordingApprover, ScriptedProvider

URL = "https://example.com/docs"
Script = list[list[ProviderEvent | Gate]]


def _call(call_id: str, name: str, **args: object) -> list[ProviderEvent | Gate]:
    return [ToolCallEvent(ToolCall(call_id, name, dict(args))), Done(10, 5)]


def _task(call_id: str = "t1", prompt: str = "find it") -> list[ProviderEvent | Gate]:
    return _call(call_id, "task", description="look around", prompt=prompt)


def _say(text: str, used: int = 2) -> list[ProviderEvent | Gate]:
    return [TextDelta(text), Done(used, 1)]


def _page() -> FetchResponse:
    return FetchResponse(URL, 200, "OK", "text/plain", None, b"hello", 5)


def _make(
    ctx: ToolContext,
    script: Script,
    decisions: list[Decision] | None = None,
    *,
    fetcher: FakeFetcher | None = None,
    max_steps: int = 15,
    recorder: Any = None,
    extra: list[Tool] | None = None,
    delay: float = 0.0,
    approver: Any = None,
    agents: Agents | None = None,
) -> tuple[Agent, ScriptedProvider, RecordingApprover]:
    provider = ScriptedProvider(script, delay=delay, context_window=100_000)
    approver = approver or RecordingApprover(decisions)
    agent = Agent(
        provider,
        default_tools(fetcher=fetcher),
        approver,
        ctx,
        25,
        today=lambda: date(2026, 11, 14),
        recorder=recorder if recorder is not None else MemoryRecorder(),
        extra_tools=(lambda: extra) if extra is not None else None,
        task_tools=read_only_tools(fetcher),
        task_max_steps=max_steps,
        agents=agents,
    )
    return agent, provider, approver


async def _run(agent: Agent, text: str = "go") -> list[AgentEvent]:
    events: list[AgentEvent] = []
    await agent.run_turn(text, events.append)
    return events


def _tool_message(agent: Agent, call_id: str) -> str:
    return next(m.content for m in agent.history if m.role == "tool" and m.tool_call_id == call_id)










class _Extra(Tool):
    name: ClassVar[str] = "ext_echo"
    description: ClassVar[str] = "an extra tool"
    parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}, "required": []}
    needs_approval: ClassVar[bool] = True

    async def prepare(self, args: dict[str, Any], ctx: ToolContext) -> Prepared | ToolResult:
        async def run() -> ToolResult:
            return ToolResult("echoed", False, "ok")

        return Prepared(None, run)


def _agents(*items: AgentDef) -> Agents:
    return Agents({a.name: a for a in items}, ())


def _def(name: str, prompt: str = "You are the reviewer.", tools: tuple[str, ...] | None = None) -> AgentDef:
    return AgentDef(name, f"{name} agent", prompt, tools, None, None, "global", Path("/x") / f"{name}.md")


def _agent_task(agent: object, call_id: str = "t1", prompt: str = "p") -> list[ProviderEvent | Gate]:
    return _call(call_id, "task", description="review", prompt=prompt, agent=agent)












async def test_a_custom_agent_with_no_valid_tools_gets_none(ctx: ToolContext) -> None:
    agent, provider, _ = _make(ctx, [_agent_task("a"), _say("r"), _say("done")], agents=_agents(_def("a", tools=())))
    await _run(agent)
    assert provider.requests[1][1] == []












