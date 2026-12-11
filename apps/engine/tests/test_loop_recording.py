"""Recording (R2, AC2): every message the loop adds to the history goes through the Recorder, in order."""

from __future__ import annotations

import asyncio
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from sdk.guardrails.setup import prepare as prepare_guard
from sdk.provider import (
    Done,
    Message,
    ProviderEvent,
    TextDelta,
    ToolCall,
    ToolCallEvent,
)
from sdk.tools.base import Tool, ToolContext
from src.compaction import message_tokens
from src.events import AgentEvent, Notice, ToolFinished, UsageUpdate
from src.loop import Agent
from src.testing.fakes import Gate, MemoryRecorder, RecordingApprover, ScriptedProvider
from src.tools import default_tools

TODAY = date(2026, 11, 12)

# The system prompt and tool specs alone take about 1,150 tokens, so the window must be above that.
WINDOW = 2000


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


class Events:
    def __init__(self) -> None:
        self.items: list[AgentEvent] = []

    def __call__(self, event: AgentEvent) -> None:
        self.items.append(event)

    def of(self, kind: type) -> list[Any]:
        return [e for e in self.items if isinstance(e, kind)]


def call(name: str, call_id: str = "c1", **arguments: Any) -> ToolCallEvent:
    return ToolCallEvent(ToolCall(call_id, name, arguments))


def reply(*events: ProviderEvent | Gate) -> list[ProviderEvent | Gate]:
    return [*events, Done(10, 5)]


def make_agent(
    ctx: ToolContext,
    script: list[list[ProviderEvent | Gate]],
    approver: Any = None,
    recorder: MemoryRecorder | None = None,
    max_steps: int = 25,
    extra_tools: list[Tool] | None = None,
) -> tuple[Agent, ScriptedProvider, MemoryRecorder]:
    provider = ScriptedProvider(script, context_window=WINDOW)
    recorder = recorder if recorder is not None else MemoryRecorder()
    agent = Agent(
        provider,
        [*default_tools(), *(extra_tools or [])],
        approver or RecordingApprover(),
        ctx,
        max_steps,
        today=lambda: TODAY,
        recorder=recorder,
    )
    return agent, provider, recorder


def recorded(recorder: MemoryRecorder) -> list[Message]:
    return [m for m, _ in recorder.messages]


async def cancel(task: asyncio.Task[None]) -> None:
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


# --- AC2: what was recorded equals the in-memory history, whatever happened ------------------


class BreakingProvider:
    model = "broken"
    context_window = 1000

    async def stream(self, messages: Any, tools: Any) -> Any:
        yield TextDelta("half")
        raise RuntimeError("socket exploded")

    async def check(self) -> str | None:
        return None


# --- tool meta -------------------------------------------------------------------------------


# --- write errors never stop the turn --------------------------------------------------------


def notices(events: Events) -> list[Notice]:
    return events.of(Notice)


# --- usage tracking --------------------------------------------------------------------------


def growth_from_a_new_message(agent: Agent, size: int = 4000) -> int:
    """How much `estimate()` rises when one more user message is appended."""
    before = agent.estimate()
    agent.history.append(Message("user", "n" * size))
    return agent.estimate() - before


async def test_a_reply_that_was_never_recorded_does_not_hide_the_next_message_after_a_failing_sink(
    ctx: ToolContext,
) -> None:
    agent, _, _ = make_agent(ctx, [[call("read", path="a.py"), Done(500, 20)]])

    def emit(event: AgentEvent) -> None:
        if isinstance(event, UsageUpdate):
            raise RuntimeError("ui exploded")

    await agent.run_turn("q", emit)
    assert [m.role for m in agent.history] == ["user"]

    assert growth_from_a_new_message(agent) == message_tokens(Message("user", "n" * 4000))


# --- reset() ---------------------------------------------------------------------------------


# --- estimate() ------------------------------------------------------------------------------


# --- colored display copy: the model and the session file only get the plain text ------------


# --- redaction of an Authorization header (bearer-redaction AC7) -----------------------------


async def test_authorization_credential_is_redacted_in_result_event_and_session(workspace: Path, tmp_path: Path) -> None:
    # Bug caught: the new pass is not in the pipeline the loop uses, so the credential reaches the model,
    # the transcript or the session file, or `/guardrails` does not count it.
    (workspace / "h.txt").write_text("> Authorization: Bearer abcdefgh12345678\n")
    guard = prepare_guard(workspace, None, None, {}, home=tmp_path / "home")
    ctx = ToolContext(workspace=workspace, bash_timeout=5.0, guard=guard)
    agent, _, recorder = make_agent(ctx, [reply(call("read", path="h.txt")), reply(TextDelta("ok"))])
    events = Events()

    await agent.run_turn("go", events)

    expected = "Authorization: Bearer [redacted:bearer-token]"
    tool = next(m for m in agent.history if m.role == "tool")
    assert "abcdefgh12345678" not in tool.content and expected in tool.content
    (finished,) = events.of(ToolFinished)
    assert "abcdefgh12345678" not in finished.result.output and expected in finished.result.output
    saved = next(m for m in recorded(recorder) if m.role == "tool")
    assert "abcdefgh12345678" not in saved.content and expected in saved.content
    assert guard.redactions == 1


# --- redaction of URL passwords and secret parameters (more-redaction Phase 1) ---------------


async def test_url_password_is_redacted_in_result_event_and_session(workspace: Path, tmp_path: Path) -> None:
    # Bug caught: the new passes are not in the pipeline the loop uses, so a connection string's password reaches the
    # model, the transcript or the session file, or `/guardrails` does not count it.
    (workspace / "e.txt").write_text("DATABASE_URL=postgres://app:s3cret@db/app\n")
    guard = prepare_guard(workspace, None, None, {}, home=tmp_path / "home")
    ctx = ToolContext(workspace=workspace, bash_timeout=5.0, guard=guard)
    agent, _, recorder = make_agent(ctx, [reply(call("read", path="e.txt")), reply(TextDelta("ok"))])
    events = Events()

    await agent.run_turn("go", events)

    expected = "DATABASE_URL=postgres://app:[redacted:url-password]@db/app"
    tool = next(m for m in agent.history if m.role == "tool")
    assert "s3cret" not in tool.content and expected in tool.content
    (finished,) = events.of(ToolFinished)
    assert "s3cret" not in finished.result.output and expected in finished.result.output
    saved = next(m for m in recorded(recorder) if m.role == "tool")
    assert "s3cret" not in saved.content and expected in saved.content
    assert guard.redactions == 1
