"""Agent.shell (`!cmd`): runs like the bash tool without approval, records one user message, one undo step."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import time
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from sdk.guardrails.setup import Guardrails
from sdk.guardrails.setup import prepare as prepare_guard
from sdk.provider import Done, TextDelta
from sdk.tools.base import ToolContext, ToolResult

import engine.loop as loop_module
from engine.checkpoints.store import CheckpointStore
from engine.events import AgentEvent, Notice, ToolFinished, ToolStarted
from engine.hooks.config import DEFAULT_TIMEOUT, Event, HookEntry
from engine.hooks.setup import Hooks
from engine.loop import Agent, AgentBusy
from engine.mcp.trust import TrustStore
from engine.mode import Mode
from engine.permissions.rules import Source
from engine.permissions.setup import Rules, prepare
from engine.testing.fakes import FakeRunner, MemoryRecorder, RecordingApprover, ScriptedProvider, exit_run, ok_run
from engine.tools import default_tools

SECRET = "abcdefgh12345678"
GITHUB = "ghp_abcdefghijklmnopqrstuvwxyz0123456789"


@pytest.fixture(autouse=True)
def _posix_sh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHELL", "/bin/sh")


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    return root.resolve()


class Events:
    def __init__(self) -> None:
        self.items: list[AgentEvent] = []

    def __call__(self, event: AgentEvent) -> None:
        self.items.append(event)

    def notices(self) -> list[str]:
        return [e.text for e in self.items if isinstance(e, Notice)]


def make_agent(workspace: Path, timeout: float = 5.0, **options: Any) -> tuple[Agent, ScriptedProvider, RecordingApprover, MemoryRecorder]:
    provider = ScriptedProvider([[TextDelta("ok"), Done(1, 1)]], context_window=100_000)
    approver = RecordingApprover([])
    recorder = MemoryRecorder()
    ctx = options.pop("ctx", None) or ToolContext(workspace=workspace, bash_timeout=timeout)
    agent = Agent(
        provider, default_tools(), approver, ctx, 25, today=lambda: date(2026, 11, 12), recorder=recorder, **options
    )
    return agent, provider, approver, recorder


def deny_rules(workspace: Path, tmp_path: Path, *deny: str) -> Rules:
    settings = tmp_path / "config" / "settings.json"
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(json.dumps({"permissions": {"allow": [], "deny": list(deny)}}))
    return prepare(workspace, settings, TrustStore(tmp_path / "data" / "trust.json")).rules


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("echo hi", "I ran a shell command:\n$ echo hi\n(exit 0)\nhi"),
        ("echo oops; exit 3", "I ran a shell command:\n$ echo oops; exit 3\n(exit 3)\noops"),
        ("true", "I ran a shell command:\n$ true\n(exit 0)\n(no output)"),
    ],
)
async def test_shell_records_one_user_message_without_approval_or_a_model_turn(
    workspace: Path, command: str, expected: str
) -> None:
    # Bug caught: a model turn or approval dialog starting, a wrong message shape, or two messages recorded.
    agent, provider, approver, recorder = make_agent(workspace)
    events = Events()

    outcome = await agent.shell(command, events)

    assert outcome.status == "ran"
    assert [(m.role, m.content) for m in agent.history if m.role != "system"] == [("user", expected)]
    assert [m.content for m, _ in recorder.messages] == [expected]  # saved, so a resume shows it
    assert approver.requests == [] and provider.requests == []
    assert [type(e) for e in events.items if isinstance(e, ToolStarted | ToolFinished)] == [ToolStarted, ToolFinished]


@pytest.mark.parametrize("command", ["", "   \t"])
async def test_a_blank_shell_command_does_nothing(workspace: Path, command: str) -> None:
    # Bug caught: a blank command running `sh -c ""` and leaving an empty message and undo step.
    agent, _, _, recorder = make_agent(workspace)

    outcome = await agent.shell(command, Events())

    assert outcome.status == "empty" and agent.history == [] and recorder.messages == []
    assert agent.undo_log.peek() is None


@pytest.mark.parametrize("why", ["deny", "plan"])
async def test_a_denied_or_plan_mode_shell_command_runs_nothing(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, why: str
) -> None:
    # Bug caught: the command starting (a process, a message, an undo step) although a deny rule or plan mode refuses.
    started: list[str] = []

    async def spy(command: str, ctx: ToolContext) -> ToolResult:
        started.append(command)
        return ToolResult("exit 0", summary="exit 0")

    monkeypatch.setattr(loop_module, "run_command", spy)
    options: dict[str, Any] = {"rules": deny_rules(workspace, tmp_path, "bash(curl*)")} if why == "deny" else {}
    agent, _, approver, recorder = make_agent(workspace, **options)
    if why == "plan":
        agent.set_mode(Mode.PLAN)
    events = Events()

    outcome = await agent.shell("curl example.com", events)

    assert outcome.status == ("denied" if why == "deny" else "refused")
    assert started == [] and agent.history == [] and recorder.messages == [] and approver.requests == []
    assert agent.undo_log.peek() is None
    (notice,) = events.notices()
    assert ("denied by rule" if why == "deny" else "plan mode") in notice


async def test_an_allowed_command_runs_while_a_deny_rule_for_another_exists(workspace: Path, tmp_path: Path) -> None:
    # Bug caught: a deny rule for one command blocking every `!cmd`.
    agent, _, approver, _ = make_agent(workspace, rules=deny_rules(workspace, tmp_path, "bash(curl*)"))

    outcome = await agent.shell("true", Events())

    assert outcome.status == "ran" and approver.requests == []


async def test_a_timed_out_command_is_recorded_and_the_next_turn_works(workspace: Path) -> None:
    # Bug caught: the timeout not ending the command, not being recorded, or leaving the agent busy.
    agent, _, _, _ = make_agent(workspace, timeout=1.0)
    started = time.monotonic()

    outcome = await agent.shell("sleep 5", Events())

    assert time.monotonic() - started < 4
    assert outcome.timed_out and "(timed out)" in agent.history[-1].content
    await agent.run_turn("go on", Events())
    assert agent.history[-1].role == "assistant"


async def test_cancelling_a_command_kills_its_process_group_and_records_it(workspace: Path) -> None:
    # Bug caught: Esc leaving the process running, or the cancel leaving no message and the agent busy.
    agent, _, _, _ = make_agent(workspace)
    task = asyncio.ensure_future(agent.shell("echo $$ > pid; sleep 30", Events()))
    for _ in range(100):
        if (workspace / "pid").exists() and (workspace / "pid").read_text().strip():
            break
        await asyncio.sleep(0.02)
    pid = int((workspace / "pid").read_text())

    with pytest.raises(AgentBusy):
        await agent.shell("true", Events())  # one operation at a time
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert "(cancelled)" in agent.history[-1].content and agent.history[-1].role == "user"
    await agent.run_turn("go on", Events())


async def test_a_huge_output_is_kept_within_the_limit_with_head_and_tail(workspace: Path) -> None:
    # Bug caught: the output bypassing the bash tool's head/tail and the loop's output limit.
    agent, _, _, _ = make_agent(workspace)

    outcome = await agent.shell("head -c 200000 /dev/zero | tr '\\0' a; echo END", Events())

    assert len(agent.history[-1].content) < 31_000
    assert outcome.output.endswith("END") and ("omitted" in outcome.output or "truncated" in outcome.output)


async def test_a_secret_in_the_output_is_redacted_in_the_message_and_the_event(workspace: Path, tmp_path: Path) -> None:
    # Bug caught: unredacted output reaching the transcript, the history or the session file.
    guard = prepare_guard(workspace, None, None, {}, home=tmp_path / "home")
    ctx = ToolContext(workspace=workspace, bash_timeout=5.0, guard=guard)
    agent, _, _, recorder = make_agent(workspace, ctx=ctx)
    events = Events()

    outcome = await agent.shell(f"echo Authorization: Bearer {SECRET}", events)

    expected = "Authorization: Bearer [redacted:bearer-token]"
    (finished,) = [e for e in events.items if isinstance(e, ToolFinished)]
    for text in (agent.history[-1].content, recorder.messages[-1][0].content, finished.result.output, outcome.output):
        assert SECRET not in text and expected in text


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
async def test_undo_removes_a_shell_commands_file_and_message_and_gives_back_the_text(tmp_path: Path) -> None:
    # Bug caught: the command not being its own undo step (file stays, message stays, or the box gets nothing back).
    workspace = (tmp_path / "ws").resolve()
    workspace.mkdir()
    store = CheckpointStore(workspace, tmp_path / "data", Guardrails.off(workspace), dict(os.environ))
    agent, _, _, recorder = make_agent(workspace, checkpoints=store)

    await agent.shell("echo made > made.txt", Events())
    assert (workspace / "made.txt").exists()
    prompt = await agent.undo(Events())

    assert prompt == "!echo made > made.txt"
    assert not (workspace / "made.txt").exists() and [m for m in agent.history if m.role != "system"] == []
    assert len(recorder.undos) == 1


async def test_a_failing_redactor_refuses_the_command_with_a_notice(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: a raising redactor escaping `shell` (no notice, draft back silently) or the command running unredacted.
    guard = prepare_guard(workspace, None, None, {}, home=workspace / "home")

    class Boom:
        def redact(self, text: str) -> tuple[str, int]:
            raise RuntimeError("redactor broke")

    monkeypatch.setattr(guard, "redactor", Boom())
    agent, _, _, recorder = make_agent(workspace, ctx=ToolContext(workspace=workspace, bash_timeout=5.0, guard=guard))
    events = Events()

    outcome = await agent.shell("touch ran", events)

    assert outcome.status == "refused" and not (workspace / "ran").exists()
    assert agent.history == [] and recorder.messages == [] and agent.undo_log.peek() is None
    (notice,) = events.notices()
    assert "redact" in notice


async def test_a_cancel_during_the_entry_checkpoint_leaves_no_undo_step(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: Esc during the first checkpoint keeping an empty undo step (spec R9).
    agent, _, _, recorder = make_agent(workspace)
    reached = asyncio.Event()

    async def hang(emit: Any, *, end: bool) -> None:
        if not end:
            reached.set()
            await asyncio.sleep(30)

    monkeypatch.setattr(agent, "_checkpoint", hang)
    task = asyncio.ensure_future(agent.shell("true", Events()))
    await reached.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert agent.undo_log.peek() is None and agent.history == [] and recorder.messages == []
    assert not agent.busy


def hook_agent(workspace: Path, runner: FakeRunner, *entries: HookEntry, trusted: bool = True) -> Agent:
    hooks = Hooks(entries, [], runner, lambda: trusted, workspace)
    return make_agent(workspace, hooks=hooks)[0]


def hook_entry(event: Event, source: Source = "global", matcher: str | None = "bash") -> HookEntry:
    return HookEntry(event, "hook-cmd", matcher, DEFAULT_TIMEOUT, source)


async def test_a_blocking_pre_hook_refuses_the_command_like_a_deny_rule(workspace: Path) -> None:
    # Bug caught: `!cmd` skipping PreToolUse hooks, or a blocked command still running, recorded or kept as an undo step;
    # or the hook's reason reaching the notice unredacted.
    runner = FakeRunner([exit_run(2, f"no shell today {GITHUB}")])
    agent = hook_agent(workspace, runner, hook_entry("PreToolUse"))
    agent.ctx = ToolContext(workspace=workspace, bash_timeout=5.0, guard=prepare_guard(workspace, None, None, {}, home=workspace / "home"))
    events = Events()

    outcome = await agent.shell("touch ran", events)

    assert outcome.status == "refused" and not (workspace / "ran").exists()
    assert agent.history == [] and agent.undo_log.peek() is None
    assert runner.calls[0][1]["tool"] == "bash" and runner.calls[0][1]["args"] == {"command": "touch ran"}
    assert any("blocked by hook: no shell today" in n for n in events.notices())
    assert all(GITHUB not in n for n in events.notices())


async def test_a_raising_pre_hook_refuses_the_command_and_leaves_nothing(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: a broken PreToolUse step letting the command run unchecked, or leaving a message or undo step.
    async def boom(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("hook step broke")

    agent = hook_agent(workspace, FakeRunner(), hook_entry("PreToolUse"))
    monkeypatch.setattr(agent.hooks, "run", boom)
    events = Events()

    outcome = await agent.shell("touch ran", events)

    assert outcome.status == "refused" and not (workspace / "ran").exists()
    assert agent.history == [] and agent.undo_log.peek() is None and not agent.busy
    assert len(events.notices()) == 1


async def test_a_hook_for_another_tool_does_not_run_for_a_shell_command(workspace: Path) -> None:
    # Bug caught: a `Write` hook matching (and blocking) every `!cmd`.
    runner = FakeRunner([exit_run(2, "blocked")])
    agent = hook_agent(workspace, runner, hook_entry("PreToolUse", matcher="Write"))

    outcome = await agent.shell("true", Events())

    assert outcome.status == "ran" and runner.calls == []


@pytest.mark.parametrize("event", ["PreToolUse", "PostToolUse"])
async def test_a_cancel_during_a_hook_is_handled_per_phase(workspace: Path, event: str) -> None:
    # Bug caught: Esc in PreToolUse leaving a message or undo step; Esc in PostToolUse losing the finished command's
    # message or its undo step, or swallowing the cancel.
    def cancel(_c: str, payload: dict[str, Any]) -> Any:
        if payload["event"] == event:
            raise asyncio.CancelledError
        return ok_run()

    agent = hook_agent(workspace, FakeRunner(cancel), hook_entry("PreToolUse"), hook_entry("PostToolUse"))

    with pytest.raises(asyncio.CancelledError):
        await agent.shell("echo hi", Events())

    assert not agent.busy
    if event == "PreToolUse":
        assert agent.history == [] and agent.undo_log.peek() is None
    else:
        assert "hi" in agent.history[-1].content and agent.undo_log.peek() is not None


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
async def test_a_failure_after_the_command_ran_still_keeps_the_undo_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: post-processing raising after the command wrote a file drops the undo step, so /undo can't revert it.
    workspace = (tmp_path / "ws").resolve()
    workspace.mkdir()
    store = CheckpointStore(workspace, tmp_path / "data", Guardrails.off(workspace), dict(os.environ))
    agent, _, _, _ = make_agent(workspace, checkpoints=store)

    def boom(_result: ToolResult) -> tuple[str, str, int | None]:
        raise RuntimeError("post-processing broke")

    monkeypatch.setattr(loop_module, "_shell_parts", boom)
    with pytest.raises(RuntimeError):
        await agent.shell("echo made > made.txt", Events())

    assert agent.undo_log.peek() is not None
    await agent.undo(Events())
    assert not (workspace / "made.txt").exists()


async def test_an_allowing_pre_hook_and_a_post_hook_context_reach_the_recorded_message(workspace: Path) -> None:
    # Bug caught: PostToolUse not running for `!cmd`, or its context not redacted/recorded with the output.
    runner = FakeRunner(lambda _c, payload: ok_run(json.dumps({"context": f"saw {payload['result']} {GITHUB}"}))
                        if payload["event"] == "PostToolUse" else ok_run())
    agent = hook_agent(workspace, runner, hook_entry("PreToolUse"), hook_entry("PostToolUse"))
    guard = prepare_guard(workspace, None, None, {}, home=workspace / "home")
    agent.ctx = ToolContext(workspace=workspace, bash_timeout=5.0, guard=guard)

    outcome = await agent.shell("echo hi", Events())

    assert outcome.status == "ran" and [c[1]["event"] for c in runner.calls] == ["PreToolUse", "PostToolUse"]
    content = agent.history[-1].content
    assert "hi\n[hook PostToolUse] saw hi" in content and GITHUB not in content


async def test_an_untrusted_project_hook_does_not_run_for_a_shell_command(workspace: Path) -> None:
    # Bug caught: a project hook the user has not trusted running (or blocking) because of `!cmd`.
    runner = FakeRunner([exit_run(2, "blocked")])
    agent = hook_agent(workspace, runner, hook_entry("PreToolUse", "project"), trusted=False)

    outcome = await agent.shell("true", Events())

    assert outcome.status == "ran" and runner.calls == []


async def test_the_coloured_display_drops_the_exit_line_like_the_plain_output(workspace: Path) -> None:
    # Bug caught: the coloured transcript copy still ending in `exit N` while the plain output (and message) drops it.
    agent, _, _, _ = make_agent(workspace)
    events = Events()

    await agent.shell("printf '\\033[31mred\\033[0m\\n'", events)

    (finished,) = [e for e in events.items if isinstance(e, ToolFinished)]
    assert finished.result.display is not None and "red" in finished.result.display
    assert "exit 0" not in finished.result.display and "exit 0" not in finished.result.output
