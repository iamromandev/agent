"""Steering in the loop: where a message sent mid-turn goes, what it costs, and that it belongs to its turn."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from sdk.provider import Done, Message, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from sdk.tools.base import ToolContext

from engine.approval import Choice, Decision
from engine.compaction import STOP_NOTE_PREFIX, SUMMARY_PREFIX
from engine.events import AgentEvent, EventSink, TurnEnded
from engine.export.document import build_document
from engine.hooks.config import DEFAULT_TIMEOUT, Event, HookEntry
from engine.hooks.runner import HookRun
from engine.hooks.setup import Hooks
from engine.loop import Agent, Steered
from engine.session import FileRecorder, SessionStore
from engine.session.paths import workspace_dir
from engine.testing.fakes import FakeRunner, Gate, MemoryRecorder, RecordingApprover, ScriptedProvider, exit_run, ok_run
from engine.testing.helpers import assert_calls_answered
from engine.tools import default_tools

Script = list[list[ProviderEvent | Gate]]
FINAL: list[ProviderEvent | Gate] = [TextDelta("ok"), Done(1, 1)]


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.txt").write_text("one\n")
    return root.resolve()


def call(call_id: str, name: str = "read", **args: object) -> ToolCallEvent:
    return ToolCallEvent(ToolCall(call_id, name, args or {"path": "a.txt"}))


def make(workspace: Path, script: Script, *, max_steps: int = 25, **options: Any) -> tuple[Agent, ScriptedProvider]:
    provider = ScriptedProvider(script, context_window=options.pop("window", 100_000))
    agent = Agent(
        provider,
        default_tools(),
        RecordingApprover([Decision(Choice.ONCE)] * 10),
        ToolContext(workspace, 5.0),
        max_steps,
        today=lambda: date(2026, 12, 23),
        recorder=options.pop("recorder", None) or MemoryRecorder(),
        **options,
    )
    return agent, provider


class Waiting:
    """A `steer` callback over a fixed list: it hands out one entry each time it is asked, then nothing."""

    def __init__(self, *messages: Steered | None) -> None:
        self.messages = list(messages)
        self.asked = 0

    async def __call__(self, emit: EventSink) -> Steered | None:
        self.asked += 1
        return self.messages.pop(0) if self.messages else None


def hooks(workspace: Path, *runs: tuple[Event, HookRun]) -> Hooks:
    answers = {event: run for event, run in runs}
    entries = [HookEntry(event, event, None, DEFAULT_TIMEOUT, "global") for event in answers]
    return Hooks(entries, [], FakeRunner(lambda command, _: answers[command]), lambda: True, workspace)  # ty: ignore[invalid-argument-type]


def shape(messages: Sequence[Message]) -> list[tuple[str, str]]:
    """Role and what identifies each message: a tool result's call id, else the text."""
    return [(m.role, m.tool_call_id or m.content) for m in messages]


def nothing(event: AgentEvent) -> None:
    pass


async def test_a_steered_message_follows_every_result_and_the_saved_session_has_it_there(
    tmp_path: Path, workspace: Path
) -> None:
    # Bug caught: the message lands between two results of one reply, or only in memory and not in the session file.
    folder = tmp_path / "sessions"
    agent, provider = make(
        workspace,
        [[call("c1"), call("c2"), Done(1, 1)], FINAL],
        recorder=FileRecorder(workspace_dir(folder, workspace), workspace),
    )
    steer = Waiting(Steered("use b", "use b"))

    await agent.run_turn("go", nothing, steer=steer)

    assert shape(provider.requests[1][0][1:]) == [
        ("user", "go"),
        ("assistant", ""),
        ("tool", "c1"),
        ("tool", "c2"),
        ("user", "use b"),
    ]
    assert steer.asked == 1  # not after the final reply: it would be added to a turn that never sends it
    agent.close()
    store = SessionStore(folder, workspace)
    saved = store.list()[0]
    assert store.load(saved.id).history == agent.history
    info, timeline, unrecorded = store.timeline(saved.id)
    exported = build_document(info, timeline, unrecorded, lambda text: text)
    assert [m.kind for m in exported.messages] == ["user", "assistant", "tool", "tool", "user", "assistant"]


async def test_a_steered_message_costs_no_step_and_also_goes_before_a_stop_continuation(workspace: Path) -> None:
    # Bug caught: a delivery counts as a step (or adds one), is skipped after a `Stop` note, or happens with no step left.
    agent, provider = make(
        workspace,
        [FINAL, [call("c1"), Done(1, 1)], [call("c2"), Done(1, 1)], FINAL],
        max_steps=3,
        hooks=hooks(workspace, ("Stop", exit_run(2, "run the tests"))),
    )
    steer = Waiting(Steered("first", "first"), Steered("second", "second"), Steered("late", "late"))
    events: list[AgentEvent] = []

    await agent.run_turn("go", events.append, steer=steer)

    assert len(provider.requests) == 3 and TurnEnded("step_limit") in events
    assert shape(provider.requests[1][0])[-2:] == [("user", f"{STOP_NOTE_PREFIX}run the tests"), ("user", "first")]
    assert shape(provider.requests[2][0])[-1] == ("user", "second")
    assert steer.asked == 2 and "late" not in [m.content for m in agent.history]


async def test_esc_after_a_delivery_keeps_the_message_and_drops_its_hook_context(workspace: Path) -> None:
    # Bug caught: the finished first request cleared the hook notes, so the count kept for an Esc is stale and the
    # steered message's context goes with the next prompt.
    gate = Gate()
    agent, provider = make(
        workspace,
        [[call("c1"), Done(1, 1)], [gate], FINAL],
        hooks=hooks(workspace, ("SessionStart", ok_run(json.dumps({"context": "from the start"})))),
    )
    await agent.session_started("startup", nothing)
    steer = Waiting(Steered("use b", "use b", context=["only for use b"]))
    task = asyncio.ensure_future(agent.run_turn("go", nothing, steer=steer))
    await asyncio.wait_for(gate.reached.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    await agent.run_turn("again", nothing)

    assert "only for use b" in "".join(m.content for m in provider.requests[1][0])
    last = provider.requests[2][0]
    assert_calls_answered(last)
    assert "use b" in [m.content for m in last] and "only for use b" not in "".join(m.content for m in last)


async def test_undo_takes_the_whole_steered_turn_and_redo_brings_it_back(workspace: Path) -> None:
    # Bug caught: the steered message starts an undo step of its own, or its typed text is lost by `/undo`.
    agent, _ = make(
        workspace,
        [
            FINAL,
            [call("w1", "write", path="b.txt", content="b"), Done(1, 1)],
            [call("w2", "write", path="c.txt", content="c"), Done(1, 1)],
            FINAL,
        ],
    )
    await agent.run_turn("before", nothing)
    earlier = list(agent.history)
    await agent.run_turn("go", nothing, steer=Waiting(None, Steered("expanded prompt", "/typed")))
    whole = list(agent.history)

    for _ in range(2):
        assert await agent.undo(nothing) == "go\n/typed"
        assert agent.history == earlier
        assert not (workspace / "b.txt").exists() and not (workspace / "c.txt").exists()
        assert (await agent.redo(nothing)).prompt == "go\n/typed"
        assert agent.history == whole
        assert (workspace / "b.txt").read_text() == "b" and (workspace / "c.txt").read_text() == "c"


async def test_compaction_right_after_a_delivery_keeps_the_steered_message_and_a_valid_history(workspace: Path) -> None:
    # Bug caught: the message is folded away with the turn it joined, or the cut leaves a result without its call.
    agent, provider = make(
        workspace,
        [[call("c1"), Done(9_990, 5)], [TextDelta("the summary"), Done(1, 1)], FINAL],
        window=10_000,
        compact_keep_turns=1,
    )

    await agent.run_turn("go " + "x" * 8_000, nothing, steer=Waiting(Steered("use b", "use b")))

    last = provider.requests[2][0]
    assert_calls_answered(last)
    assert shape(last[1:]) == [("user", f"{SUMMARY_PREFIX}the summary"), ("user", "use b")]
