"""Compaction in the loop (R12-R18, AC10-AC15): when it runs, what it keeps, how it fails, what it records."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from sdk.provider import Done, Message, ProviderError, ProviderEvent, Reasoning, TextDelta, ToolCall, ToolCallEvent
from sdk.tools.base import Tool, ToolContext

from engine.compaction import SUMMARY_PREFIX, SUMMARY_TRUNCATED, cap_summary
from engine.events import AgentEvent, Notice
from engine.loop import NOT_SUMMARIZED, Agent
from engine.session import ToolMeta
from engine.testing.fakes import Gate, MemoryRecorder, RecordingApprover, ScriptedProvider

TODAY = date(2026, 11, 12)
WINDOW = 1000  # limit 800; the system prompt alone is about 140 tokens, the default tool specs about 780 more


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

    def of(self, kind: type) -> list[Any]:
        return [e for e in self.items if isinstance(e, kind)]

    def notices(self) -> list[tuple[str, str]]:
        return [(n.level, n.text) for n in self.of(Notice)]


def reply(*events: ProviderEvent | Gate) -> list[ProviderEvent | Gate]:
    return [*events, Done(10, 5)]


def make_agent(
    ctx: ToolContext,
    script: list[list[ProviderEvent | Gate]],
    *,
    window: int = WINDOW,
    tools: Sequence[Tool] = (),
    recorder: Any = None,
    max_steps: int = 25,
    compact_at: float = 0.8,
    keep_turns: int = 2,
) -> tuple[Agent, ScriptedProvider, MemoryRecorder]:
    provider = ScriptedProvider(script, context_window=window)
    recorder = recorder if recorder is not None else MemoryRecorder()
    agent = Agent(
        provider,
        tools,
        RecordingApprover(),
        ctx,
        max_steps,
        today=lambda: TODAY,
        recorder=recorder,
        compact_at=compact_at,
        compact_keep_turns=keep_turns,
    )
    return agent, provider, recorder


def seed(agent: Agent, messages: list[Message], meta: dict[str, ToolMeta] | None = None) -> None:
    """Put a finished conversation in the agent (and in the recorder, as a real run would have)."""
    for m in messages:
        agent._record(m, (meta or {}).get(m.tool_call_id or ""))


@pytest.mark.parametrize("bad", [1.5])
def test_compact_at_must_be_above_zero_and_at_most_one(ctx: ToolContext, bad: float) -> None:
    with pytest.raises(ValueError, match="compact_at"):
        make_agent(ctx, [], compact_at=bad)


def over(call_id: str | None = None) -> list[ProviderEvent | Gate]:
    """A step whose reported count is over the window, with a tool call unless it is the last one."""
    calls: list[ProviderEvent | Gate] = [ToolCallEvent(ToolCall(call_id, "nope", {}))] if call_id else [TextDelta("ok")]
    return [*calls, Done(WINDOW, 100)]


async def cancel(task: asyncio.Task[None]) -> None:
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_compact_folds_the_old_turns_into_a_capped_summary_and_keeps_the_last_ones(ctx: ToolContext) -> None:
    # Bug caught: the summary replaces the kept turns, is never capped, or the history is left unchanged by /compact.
    long_summary = "word " * 2000
    agent, _, recorder = make_agent(ctx, [reply(TextDelta(long_summary))], keep_turns=2)
    seed(agent, [m for i in range(4) for m in (Message("user", f"q{i}"), Message("assistant", f"a{i}"))])
    events = Events()

    await agent.compact(events)

    assert [m.content for m in agent.history[1:]] == ["q2", "a2", "q3", "a3"]
    summary = agent.history[0].content
    assert summary.startswith(SUMMARY_PREFIX) and summary.endswith(SUMMARY_TRUNCATED)
    assert summary == SUMMARY_PREFIX + cap_summary(long_summary, WINDOW) and len(summary) < len(long_summary)
    assert any("ompact" in text or "ummar" in text for _, text in events.notices())
    assert recorder.compactions


BUSY = ProviderError("fake: HTTP 503", temporary=True)


def old_turns_with_a_tool_result(agent: Agent, reasoning: Reasoning | None = None) -> None:
    """With `reasoning`, the weight that stays after pruning is in it instead of in the first question."""
    seed(
        agent,
        [
            Message("user", "q0 " + "x" * (0 if reasoning else 4000)),  # over the limit even once the result is pruned
            Message("assistant", tool_calls=[ToolCall("c0", "read", {})], reasoning=reasoning),
            Message("tool", "y" * 2000, tool_call_id="c0", name="read"),
            *(m for i in range(1, 4) for m in (Message("user", f"q{i}"), Message("assistant", f"a{i}"))),
        ],
    )


async def test_a_summary_request_that_fails_for_a_moment_is_retried(ctx: ToolContext) -> None:
    # Bug caught: one rate limit throws the summary away, or a sink that raises on the retry notice does.
    agent, provider, _ = make_agent(ctx, [[BUSY], reply(TextDelta("the summary"))])
    old_turns_with_a_tool_result(agent)
    shown: list[str] = []

    def sink(event: AgentEvent) -> None:
        if isinstance(event, Notice) and "retrying" in event.text:
            shown.append(event.text)
            raise RuntimeError("broken sink")

    await agent.compact(sink)

    assert agent.history[0].content == SUMMARY_PREFIX + "the summary"
    assert shown == [shown[0]] and shown[0].startswith("fake: HTTP 503; retrying in ")
    assert len(provider.requests) == 2


@pytest.mark.parametrize(
    "reasoning",
    [
        None,
        Reasoning("reasoning_content", "x" * 4000, "fake/m1", ""),
        Reasoning("reasoning_details", [{"type": "reasoning.text", "text": "x" * 4000}], "fake/m1", ""),
    ],
    ids=["in-the-question", "in-reasoning", "in-details"],
)
async def test_a_summary_that_keeps_failing_leaves_the_pruned_history_and_the_turn_goes_on(
    ctx: ToolContext, reasoning: Reasoning | None
) -> None:
    # Bug caught: the failed summary ends the turn, the pruning is lost with it, or returned reasoning counts as nothing
    # and a needed summary never runs.
    busy: list[ProviderEvent | Gate] = [BUSY]
    agent, provider, _ = make_agent(ctx, [*[busy] * 5, reply(TextDelta("answer"))])
    old_turns_with_a_tool_result(agent, reasoning)
    events = Events()

    await agent.run_turn("next", events)

    assert len(provider.requests) == 6
    assert all(r == provider.requests[0] for r in provider.requests[:5])  # all five were the summary
    assert ("warn", NOT_SUMMARIZED) in events.notices()
    assert [m.content for m in agent.history if m.role == "tool"] == ["[output pruned: read]"]
    assert agent.history[-1].content == "answer"
