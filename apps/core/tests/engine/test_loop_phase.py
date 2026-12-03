"""`Phase` events: what the main agent reports while a turn runs (display only, never recorded)."""

from __future__ import annotations

from datetime import date

from core.engine.approval import Decision
from core.engine.events import AgentEvent, Phase
from core.engine.hooks.config import DEFAULT_TIMEOUT, Event, HookEntry
from core.engine.hooks.setup import Hooks
from core.engine.loop import Agent
from core.engine.provider.base import Done, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from core.engine.tools import default_tools, read_only_tools
from core.engine.tools.base import ToolContext
from core.testing.fakes import FakeRunner, Gate, MemoryRecorder, RecordingApprover, ScriptedProvider

Script = list[list[ProviderEvent | Gate]]


def call(call_id: str, name: str, **args: object) -> list[ProviderEvent | Gate]:
    return [ToolCallEvent(ToolCall(call_id, name, dict(args))), Done(10, 5)]


def say(text: str = "done") -> list[ProviderEvent | Gate]:
    return [TextDelta(text), Done(1, 1)]


def make(
    ctx: ToolContext,
    script: Script,
    *,
    decisions: list[Decision] | None = None,
    hooks: Hooks | None = None,
    task: bool = False,
    max_steps: int = 25,
    recorder: MemoryRecorder | None = None,
) -> Agent:
    return Agent(
        ScriptedProvider(script, context_window=100_000),
        default_tools(),
        RecordingApprover(decisions),
        ctx,
        max_steps,
        today=lambda: date(2026, 11, 14),
        recorder=recorder or MemoryRecorder(),
        hooks=hooks,
        task_tools=read_only_tools() if task else None,
    )


def hook(event: Event, runner: FakeRunner, ctx: ToolContext) -> Hooks:
    entries = [HookEntry(event, "x", None, DEFAULT_TIMEOUT, "global")]
    return Hooks(entries, [], runner, lambda: True, ctx.workspace)


async def run(agent: Agent) -> list[AgentEvent]:
    events: list[AgentEvent] = []
    await agent.run_turn("go", events.append)
    return events


def phases(events: list[AgentEvent]) -> list[tuple[str, int, str]]:
    return [(e.kind, e.step, e.detail) for e in events if isinstance(e, Phase)]
















async def test_a_refused_call_never_shows_running(ctx: ToolContext) -> None:
    events = await run(make(ctx, [call("c1", "nope"), call("c2", "read"), say()]))  # unknown tool, invalid arguments

    assert phases(events) == [("waiting", 1, ""), ("waiting", 2, ""), ("waiting", 3, ""), ("writing", 3, "")]















