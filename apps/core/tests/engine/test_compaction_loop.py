"""Compaction in the loop (R12-R18, AC10-AC15): when it runs, what it keeps, how it fails, what it records."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from core.engine.events import AgentEvent, Notice
from core.engine.loop import Agent
from core.engine.provider.base import Done, Message, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from core.engine.session import ToolMeta
from core.engine.tools.base import Tool, ToolContext
from core.testing.fakes import Gate, MemoryRecorder, RecordingApprover, ScriptedProvider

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


# --- settings of the agent ---------------------------------------------------------------------


@pytest.mark.parametrize("bad", [1.5])
def test_compact_at_must_be_above_zero_and_at_most_one(ctx: ToolContext, bad: float) -> None:
    with pytest.raises(ValueError, match="compact_at"):
        make_agent(ctx, [], compact_at=bad)


# --- AC10: pruning ----------------------------------------------------------------------------


# --- AC11: summarizing ------------------------------------------------------------------------


# --- AC12: failures ---------------------------------------------------------------------------


# --- every request -----------------------------------------------------------------------------


# --- the invariant with a real file -----------------------------------------------------------


# --- write failures ---------------------------------------------------------------------------


# --- one failed summary per turn --------------------------------------------------------------


# --- the notices and the record ---------------------------------------------------------------


# --- a summary has to pay for itself ----------------------------------------------------------


# --- the still-full warning, once --------------------------------------------------------------


def over(call_id: str | None = None) -> list[ProviderEvent | Gate]:
    """A step whose reported count is over the window, with a tool call unless it is the last one."""
    calls: list[ProviderEvent | Gate] = [ToolCallEvent(ToolCall(call_id, "nope", {}))] if call_id else [TextDelta("ok")]
    return [*calls, Done(WINDOW, 100)]


# --- AC13: Agent.compact() --------------------------------------------------------------------


# --- AC12: interrupting the summary -----------------------------------------------------------


async def cancel(task: asyncio.Task[None]) -> None:
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


# --- the "compacting" signal for the UI: a summary takes about 10 s on a local model ---------------
