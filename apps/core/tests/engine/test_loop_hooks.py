"""PreToolUse and PostToolUse inside the loop: order against the dialogs, redaction, limits, resume, no cost without hooks."""

from __future__ import annotations

import asyncio
from datetime import date
from pathlib import Path

import pytest
from core.engine.approval import Decision
from core.engine.events import AgentEvent, Notice, TurnEnded
from core.engine.guardrails.setup import prepare as prepare_guard
from core.engine.hooks.config import DEFAULT_TIMEOUT, Event, HookEntry
from core.engine.hooks.runner import HookRun
from core.engine.hooks.setup import Hooks
from core.engine.loop import Agent
from core.engine.permissions.rules import Source
from core.engine.provider.base import Done, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from core.engine.session import Recorder
from core.engine.tools import default_tools, read_only_tools
from core.engine.tools.base import ToolContext
from core.testing.fakes import FakeRunner, Gate, MemoryRecorder, RecordingApprover, ScriptedProvider

Script = list[list[ProviderEvent | Gate]]
GITHUB = "ghp_abcdefghijklmnopqrstuvwxyz0123456789"


def call(call_id: str, name: str, **args: object) -> list[ProviderEvent | Gate]:
    return [ToolCallEvent(ToolCall(call_id, name, dict(args))), Done(10, 5)]


def done() -> list[ProviderEvent | Gate]:
    return [TextDelta("done"), Done(1, 1)]


@pytest.fixture(autouse=True)
def _posix_sh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHELL", "/bin/sh")


@pytest.fixture
def home(tmp_path: Path) -> Path:
    folder = tmp_path / "home"
    (folder / ".ssh").mkdir(parents=True)
    (folder / ".ssh" / "config").write_text("Host secret-host\n")
    return folder.resolve()


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.txt").write_text("hello\n")
    return root.resolve()


@pytest.fixture
def ctx(workspace: Path, home: Path) -> ToolContext:
    return ToolContext(workspace, 5.0, guard=prepare_guard(workspace, None, None, {}, home=home))


def entry(event: Event, command: str = "x", matcher: str | None = None, source: Source = "global") -> HookEntry:
    return HookEntry(event, command, matcher, DEFAULT_TIMEOUT, source)


def make(
    ctx: ToolContext,
    script: Script,
    runner: FakeRunner,
    *entries: HookEntry,
    decisions: list[Decision] | None = None,
    recorder: Recorder | None = None,
    task: bool = False,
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
        recorder=recorder or MemoryRecorder(),
        hooks=Hooks(entries, [], runner, lambda: True, ctx.workspace),
        task_tools=read_only_tools() if task else None,
    )
    return agent, provider, approver


async def run(agent: Agent, text: str = "go") -> list[AgentEvent]:
    events: list[AgentEvent] = []
    await agent.run_turn(text, events.append)
    return events


def tool_message(agent: Agent, call_id: str) -> str:
    return next(m.content for m in agent.history if m.role == "tool" and m.tool_call_id == call_id)








def post_calls(runner: FakeRunner) -> list[str]:
    return [c[1]["tool"] for c in runner.calls if c[1]["event"] == "PostToolUse"]


class RaisingEmit:
    """An event sink that fails for the hook's notices, as a broken UI callback might."""

    def __init__(self) -> None:
        self.events: list[AgentEvent] = []

    def __call__(self, event: AgentEvent) -> None:
        if isinstance(event, Notice) and event.text.startswith("hook PostToolUse") and "context" in event.text:
            raise RuntimeError("sink broke")
        self.events.append(event)




class HangingRunner:
    """A runner whose hooks never finish: the test cancels the turn while one runs."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.cancelled = False

    async def run(self, command: str, stdin: bytes, timeout: float, env_extra: object, *, event: str = "") -> HookRun:
        self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        raise AssertionError("unreachable")






# UserPromptSubmit, Stop and SessionStart


def reply(text: str = "ok") -> list[ProviderEvent | Gate]:
    return [TextDelta(text), Done(1, 1)]


def system_texts(messages: list) -> list[str]:
    return [m.content for m in messages[1:] if m.role == "system"]




def user_notes(agent: Agent) -> list[str]:
    return [m.content for m in agent.history if m.role == "user" and m.content.startswith("[hook Stop]")]








async def test_esc_during_a_stop_hook_kills_it_and_interrupts_the_turn(ctx: ToolContext) -> None:
    runner = HangingRunner()
    agent, _, _ = make(ctx, [reply()], FakeRunner())
    agent.hooks = Hooks([entry("Stop")], [], runner, lambda: True, ctx.workspace)
    events: list[AgentEvent] = []
    task = asyncio.ensure_future(agent.run_turn("go", events.append))
    await asyncio.wait_for(runner.started.wait(), 5)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert runner.cancelled and TurnEnded("interrupted") in events and not agent.busy




async def _cancel_at(agent: Agent, gate: Gate, text: str, context: list[str]) -> None:
    task = asyncio.ensure_future(agent.run_turn(text, lambda e: None, context=context))
    await asyncio.wait_for(gate.reached.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


