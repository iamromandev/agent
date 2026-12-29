"""Retrying temporary failures of a model request, on its own."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Sequence
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
from sdk.provider import (
    Done,
    Message,
    ProviderError,
    ProviderEvent,
    TextDelta,
    Thinking,
    ToolCall,
    ToolCallEvent,
    ToolSpec,
)
from sdk.tools.base import Prepared, Preview, Tool, ToolContext, ToolResult

from engine import loop, retry
from engine.events import AgentEvent, Notice, TurnEnded
from engine.loop import Agent
from engine.testing.fakes import Gate, MemoryRecorder, RecordingApprover, ScriptedProvider
from engine.usage import UsageRecord

BUSY = ProviderError("fake: HTTP 503", temporary=True)
CUT = ProviderError("connection to fake lost", temporary=True, charged=True)
REPLY: list[ProviderEvent] = [TextDelta("he"), TextDelta("llo"), Done(3, 2)]
DEFAULT_SLEEP = retry._sleep  # read at import, before the autouse fixture replaces it


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The waits asked for, with the jitter at its middle."""
    asked: list[float] = []

    async def record(seconds: float) -> None:
        asked.append(seconds)

    monkeypatch.setattr(retry, "_sleep", record)
    monkeypatch.setattr(retry, "_jitter", lambda low, high: 1.0)
    return asked


class _Clock:
    """The loop's clock. It stands still but for `Timed` (1 s before each event) and the waits between attempts."""

    now = 0.0


@pytest.fixture
def clock(waits: list[float], monkeypatch: pytest.MonkeyPatch) -> _Clock:
    clock = _Clock()

    async def wait(seconds: float) -> None:
        waits.append(seconds)
        clock.now += seconds

    monkeypatch.setattr(retry, "_sleep", wait)
    monkeypatch.setattr(loop, "time", SimpleNamespace(monotonic=lambda: clock.now))
    return clock


class Timed(ScriptedProvider):
    def __init__(self, clock: _Clock, script: Sequence[Sequence[ProviderEvent | Gate]], **options: Any) -> None:
        super().__init__([list(reply) for reply in script], context_window=100_000, **options)
        self.clock = clock

    async def stream(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> AsyncGenerator[ProviderEvent]:
        async for event in super().stream(messages, tools):
            self.clock.now += 1
            yield event


def _scripted(script: Sequence[Sequence[ProviderEvent]], **options: Any) -> ScriptedProvider:
    replies: list[list[ProviderEvent | Gate]] = [list[ProviderEvent | Gate](reply) for reply in script]
    return ScriptedProvider(replies, **options)


async def _ask(*script: Sequence[ProviderEvent]) -> tuple[list[ProviderEvent], list[str], ScriptedProvider]:
    provider = _scripted(script)
    notices: list[str] = []
    events = [event async for event in retry.stream_with_retries(provider, [], [], notices.append)]
    return events, notices, provider


async def test_a_temporary_failure_is_retried_with_growing_waits(waits: list[float]) -> None:
    # Bug caught: the error is passed on at once, the waits don't grow, or a notice is missing or misnumbered.
    events, notices, provider = await _ask([BUSY], [BUSY], REPLY)

    assert events == REPLY
    assert waits == [2.0, 4.0]
    assert notices == ["fake: HTTP 503; retrying in 2 s (1 of 4)", "fake: HTTP 503; retrying in 4 s (2 of 4)"]
    assert len(provider.requests) == 3
    for unshown in (TextDelta(""), Thinking()):  # an empty delta and reasoning show nothing
        events, _, provider = await _ask([unshown, BUSY], REPLY)
        assert events == [unshown, *REPLY] and len(provider.requests) == 2


async def test_a_failed_attempts_stream_is_closed_before_the_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: the failed response stays open, holding its connection, for the whole wait.
    log: list[str] = []

    class Closing(ScriptedProvider):
        async def stream(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> AsyncGenerator[ProviderEvent]:
            try:
                async for event in super().stream(messages, tools):
                    yield event
            finally:
                log.append("closed")

    async def record(seconds: float) -> None:
        log.append("wait")

    monkeypatch.setattr(retry, "_sleep", record)
    provider = Closing([[BUSY], [Done(1, 1)]])

    _ = [event async for event in retry.stream_with_retries(provider, [], [], lambda notice: None)]

    assert log == ["closed", "wait", "closed"]


async def test_it_gives_up_after_four_retries(waits: list[float]) -> None:
    # Bug caught: it retries for ever, one time too few or too many, or the error does not say it was retried.
    events, notices, provider = await _ask(*[[BUSY]] * 6)

    assert events == [ProviderError("fake: HTTP 503 (after 4 retries)")]
    assert waits == [2.0, 4.0, 8.0, 16.0]
    assert len(notices) == 4 and len(provider.requests) == 5


async def test_a_lasting_failure_or_one_after_text_is_passed_on_as_it_is(waits: list[float]) -> None:
    # Bug caught: a wrong key is retried, or a reply that already showed text starts again and shows it twice.
    refused = ProviderError("fake: the API key was refused")
    for script in ([refused], [TextDelta("par"), BUSY], [TextDelta(""), TextDelta("par"), BUSY]):
        events, notices, provider = await _ask(script, REPLY)

        assert events == script
        assert not notices and len(provider.requests) == 1
    assert not waits


@pytest.mark.parametrize(("asked", "waited"), [(5.0, [5.0]), (60.0, [60.0]), (61.0, [])])
async def test_the_servers_wait_is_used_up_to_sixty_seconds(
    waits: list[float], asked: float, waited: list[float]
) -> None:
    # Bug caught: Retry-After is ignored, or the agent sits for however long a server asks.
    events, _notices, _provider = await _ask([ProviderError("slow", True, asked)], REPLY)

    assert waits == waited
    assert events == (REPLY if waited else [ProviderError("slow; the server asked to wait 61 s")])


async def test_tool_calls_of_a_failed_attempt_are_dropped_and_kept_ones_stay_in_order(waits: list[float]) -> None:
    # Bug caught: a call from a dropped attempt runs as well as the retried one, or held calls are lost or reordered.
    first, second = (ToolCallEvent(ToolCall(name, name, {})) for name in ("one", "two"))

    events, _, _ = await _ask([first, BUSY], [first, second, Done(1, 1)])
    assert events == [first, second, Done(1, 1)]
    events, _, _ = await _ask([first, TextDelta("x"), second, Done(1, 1)])
    assert events == [first, TextDelta("x"), second, Done(1, 1)]


async def test_each_wait_varies_by_at_most_a_fifth(monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: parallel subagents retry in step, or the variation is larger than promised.
    asked: list[float] = []

    async def record(seconds: float) -> None:
        asked.append(seconds)

    monkeypatch.setattr(retry, "_sleep", record)
    for _ in range(20):
        await _ask(*[[BUSY]] * 5)

    assert all(0.8 * base <= wait <= 1.2 * base for wait, base in zip(asked, retry.WAITS * 20, strict=True))
    assert len(set(asked[::4])) > 1
    assert DEFAULT_SLEEP is asyncio.sleep  # outside tests the waits are real


class _Count(Tool):
    name: ClassVar[str] = "count"
    description: ClassVar[str] = "Count the runs."
    parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}
    needs_approval: ClassVar[bool] = False

    def __init__(self) -> None:
        self.runs = 0

    async def prepare(self, args: dict[str, Any], ctx: ToolContext) -> Prepared:
        async def execute() -> ToolResult:
            self.runs += 1
            return ToolResult("counted", False, "counted")

        return Prepared(Preview("content", "count", "x"), execute)


def _agent(
    tmp_path: Path, script: Sequence[Sequence[ProviderEvent]], tool: Tool | None = None, max_steps: int = 25
) -> tuple[Agent, ScriptedProvider, MemoryRecorder]:
    provider = _scripted(script, context_window=100_000)
    recorder = MemoryRecorder()
    agent = Agent(
        provider,
        [tool] if tool else [],
        RecordingApprover(),
        ToolContext(workspace=tmp_path.resolve(), bash_timeout=5.0),
        max_steps,
        today=lambda: date(2026, 12, 22),
        recorder=recorder,
    )
    return agent, provider, recorder


async def _turn(agent: Agent, text: str = "go") -> list[AgentEvent]:
    events: list[AgentEvent] = []
    await agent.run_turn(text, events.append)
    return events


def _warnings(events: list[AgentEvent]) -> list[str]:
    return [e.text for e in events if isinstance(e, Notice) and e.level == "warn"]


def _ended(events: list[AgentEvent]) -> list[str]:
    return [e.status for e in events if isinstance(e, TurnEnded)]


async def test_a_failed_attempt_leaves_nothing_behind_in_a_turn(tmp_path: Path, clock: _Clock) -> None:
    # Bug caught: the dropped attempt's tool call runs too, its reply or usage is recorded, the retry counts as a
    # step, the next request inherits its count, or its time and the wait count as the reply's.
    call = ToolCallEvent(ToolCall("c1", "count", {}))
    tool = _Count()
    script: list[list[ProviderEvent]] = [[call, BUSY], [call, Done(10, 5)], [BUSY], [TextDelta("done"), Done(20, 1)]]
    agent, _, recorder = _agent(tmp_path, [], tool, max_steps=2)
    agent.provider = Timed(clock, script)

    events = await _turn(agent)

    assert tool.runs == 1
    assert [m.role for m in agent.history] == ["user", "assistant", "tool", "assistant"]
    assert [(u.input_tokens, u.output_tokens) for u in recorder.usage_records] == [(10, 5), (20, 1)]
    assert [u.duration_ms for u in recorder.usage_records] == [2000, 2000]
    assert [w.split(" s ")[1] for w in _warnings(events)] == ["(1 of 4)", "(1 of 4)"]
    assert _ended(events) == ["done"]


async def test_a_turn_that_runs_out_of_retries_ends_in_error_and_the_next_one_works(
    tmp_path: Path, waits: list[float]
) -> None:
    # Bug caught: giving up leaves a half-made reply in the history, or the agent stays stuck.
    agent, _, _ = _agent(tmp_path, [*[[BUSY]] * 5, [TextDelta("back"), Done(1, 1)]])

    events = await _turn(agent)

    assert _ended(events) == ["error"]
    assert [e.text for e in events if isinstance(e, Notice) and e.level == "error"] == [
        "fake: HTTP 503 (after 4 retries)"
    ]
    assert [m.role for m in agent.history] == ["user"]
    assert _ended(await _turn(agent, "again")) == ["done"]
    assert agent.history[-1].content == "back"


async def test_a_failure_after_text_ends_the_turn_and_keeps_the_text(tmp_path: Path, waits: list[float]) -> None:
    # Bug caught: the agent asks again after text was shown, or drops the partial reply from the history.
    agent, provider, _ = _agent(tmp_path, [[TextDelta("par"), BUSY], [TextDelta("again"), Done(1, 1)]])

    events = await _turn(agent)

    assert len(provider.requests) == 1
    assert (agent.history[-1].role, agent.history[-1].content) == ("assistant", "par")
    assert _ended(events) == ["error"]


async def test_a_cancel_during_a_wait_interrupts_the_turn_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: Esc waits out the delay, the cancel is swallowed, or another request is sent after it.
    waiting = asyncio.Event()

    async def never_ends(seconds: float) -> None:
        waiting.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(retry, "_sleep", never_ends)
    agent, provider, _ = _agent(tmp_path, [[BUSY], [TextDelta("back"), Done(1, 1)]])
    events: list[AgentEvent] = []
    task = asyncio.create_task(agent.run_turn("go", events.append))
    await asyncio.wait_for(waiting.wait(), 1)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)

    assert _ended(events) == ["interrupted"]
    assert len(provider.requests) == 1
    assert _ended(await _turn(agent, "again")) == ["done"]


PAID = [TextDelta("ok"), Done(10, 5, cost=0.1)]


@pytest.mark.parametrize(
    ("script", "stopped", "reports_cost", "costs"),
    [
        pytest.param([["gate"]], True, True, [None], id="stopped before the first event"),
        pytest.param([[TextDelta("par"), "gate"]], True, True, [None], id="stopped after text"),
        pytest.param([[BUSY], PAID], True, True, [], id="stopped in a wait"),
        pytest.param([[BUSY], [BUSY], PAID], False, True, [0.1], id="refused twice, then a reply"),
        pytest.param([[Thinking(), CUT], PAID], False, True, [None, 0.1], id="broken after it began, then a reply"),
        pytest.param([[TextDelta("par"), CUT]], False, True, [None], id="broken after text"),
        pytest.param([[TextDelta("par"), "gate"]], True, False, [], id="stopped, no costs reported"),
    ],
)
async def test_each_attempt_that_may_have_been_charged_is_one_usage_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: _Clock, script: list[list[Any]], stopped: bool, reports_cost: bool, costs: list[float | None]
) -> None:
    # Bug caught: a stopped or broken reply is missing from the total or counted twice, a refused request or a wait is
    # counted, or a lost attempt adds tokens or model time, its own or to the reply that follows.
    gate = Gate()
    if stopped:  # the waits don't end either

        async def wait(seconds: float) -> None:
            gate.reached.set()
            await gate.release.wait()

        monkeypatch.setattr(retry, "_sleep", wait)
    replies = [[gate if event == "gate" else event for event in reply] for reply in script]
    agent, _, recorder = _agent(tmp_path, [])
    agent.provider = Timed(clock, replies, reports_cost=reports_cost)
    task = asyncio.create_task(agent.run_turn("go", lambda event: None))
    if stopped:
        await asyncio.wait_for(gate.reached.wait(), 1)
        task.cancel()
    await asyncio.wait([task], timeout=1)

    records = recorder.usage_records
    assert [r.cost for r in records] == costs
    assert [(r.input_tokens, r.output_tokens, r.reports_cost) for r in records] == [
        (0, 0, True) if cost is None else (10, 5, True) for cost in costs
    ]
    assert [r.duration_ms for r in records] == [0 if cost is None else 2000 for cost in costs]
    assert agent.usage.calls == len(costs)


async def test_a_summarys_attempts_are_recorded_as_compactions_also_for_a_subagent(
    tmp_path: Path, clock: _Clock
) -> None:
    # Bug caught: the money a summary costs is missing, its broken attempt passes for an ordinary call, or the summary
    # is timed from the start of that attempt.
    sent: list[UsageRecord] = []
    child = Agent(
        Timed(clock, [PAID, PAID, [CUT], [TextDelta("sum"), Done(50, 1, cost=0.03)]], reports_cost=True),
        [],
        RecordingApprover(),
        ToolContext(workspace=tmp_path.resolve(), bash_timeout=5.0),
        5,
        compact_keep_turns=1,
        role="task",
        usage_sink=sent.append,
    )
    await _turn(child)
    await _turn(child)
    await child.compact(lambda event: None)

    assert [(r.compaction, r.cost) for r in sent] == [(False, 0.1), (False, 0.1), (True, None), (True, 0.03)]
    assert [r.duration_ms for r in sent] == [2000, 2000, 0, 2000]
