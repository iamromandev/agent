"""`ask_user`: what the model gets back for a question, what is kept of the answer, and what never reaches the user."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from sdk.guardrails.setup import REDACTION_FAILED, Guardrails
from sdk.provider import Done, Message, TextDelta, ToolCall, ToolCallEvent
from sdk.tools.base import ToolContext

from engine.compaction import pruned_stub
from engine.hooks.config import DEFAULT_TIMEOUT, HookEntry
from engine.hooks.setup import Hooks
from engine.loop import Agent
from engine.permissions.config import RuleFile
from engine.permissions.rules import parse_rule
from engine.permissions.setup import Rules
from engine.questions import Question, Questions
from engine.testing.fakes import FakeRunner, MemoryRecorder, RecordingApprover, ScriptedProvider, exit_run
from engine.testing.helpers import assert_calls_answered
from engine.tools.ask_user import AskUserTool

SKIPPED = "The user declined to answer. Go on with your best judgment."


def ask(call_id: str = "q1", **args: object) -> ToolCallEvent:
    return ToolCallEvent(ToolCall(call_id, "ask_user", args or {"question": "Which database?"}))


class User:
    """The handler: records each question and gives the answer it was built with."""

    def __init__(self, answer: str | None = None) -> None:
        self.answer, self.asked = answer, []

    async def __call__(self, question: Question) -> str | None:
        self.asked.append(question)
        return self.answer


def make(
    workspace: Path, handler: Callable[..., Any] | None, *calls: ToolCallEvent, **options: Any
) -> tuple[Agent, ScriptedProvider, MemoryRecorder, RecordingApprover]:
    questions = Questions()
    questions.handler = handler
    provider = ScriptedProvider([[*calls, Done(1, 1)], [TextDelta("ok"), Done(1, 1)]], context_window=100_000)
    recorder, approver = MemoryRecorder(), RecordingApprover([])
    ctx = ToolContext(workspace, 5.0, guard=options.pop("guard", None))
    agent = Agent(provider, [AskUserTool(questions)], approver, ctx, 5, recorder=recorder, **options)
    return agent, provider, recorder, approver


def results(provider: ScriptedProvider) -> list[Message]:
    messages = provider.requests[-1][0]
    assert_calls_answered(messages)
    return [m for m in messages if m.role == "tool"]


async def run(agent: Agent) -> list[Any]:
    events: list[Any] = []
    await agent.run_turn("go", events.append)
    return events


async def test_an_answer_a_skip_and_no_handler_each_give_the_model_a_result_that_is_not_an_error(tmp_path: Path) -> None:
    # Bug caught: a skip is reported as a failure, the options are lost on the way, or an approval is asked.
    user, skipper = User("  Postgres  "), User(None)
    for handler, output, summary in ((user, "The user answered: Postgres", "Postgres"), (skipper, SKIPPED, "skipped"), (None, SKIPPED, "skipped")):
        call = ask(question=" Which database? ", options=["SQLite", " Postgres "])
        agent, provider, _, approver = make(tmp_path, handler, call)
        events = await run(agent)
        assert [m.content for m in results(provider)] == [output]
        finished = next(e for e in events if type(e).__name__ == "ToolFinished")
        assert (finished.result.is_error, finished.result.summary, approver.requests) == (False, summary, [])
    assert user.asked == [Question("Which database?", ("SQLite", "Postgres"))]


async def test_an_invalid_call_returns_an_error_and_never_reaches_the_user(tmp_path: Path) -> None:
    # Bug caught: a limit is off by one or unchecked, or a non-string option crashes the call.
    long = "x" * 201
    invalid = [
        {"question": "   "},
        {"question": "q" * 1001},
        {"question": "q", "options": ["one"]},
        {"question": "q", "options": []},
        {"question": "q", "options": ["a", "b", "c", "d", "e"]},
        {"question": "q", "options": ["a", " "]},
        {"question": "q", "options": ["a", " a"]},
        {"question": "q", "options": ["a", long]},
        {"question": "q", "options": ["a", 2]},
        {"question": "q", "options": "ab"},
    ]
    user = User("a")
    agent, provider, _, _ = make(tmp_path, user, *(ask(f"q{i}", **args) for i, args in enumerate(invalid)))
    events = await run(agent)
    errors = [e.result.is_error for e in events if type(e).__name__ == "ToolFinished"]
    assert errors == [True] * len(invalid) and user.asked == []
    assert all(m.content.startswith("ask_user: ") for m in results(provider))
    # the limits themselves are allowed
    agent, _, _, _ = make(tmp_path, user, ask(question="q" * 1000, options=["a" * 200, "b", "c", "d"]))
    await run(agent)
    assert len(user.asked) == 1


async def test_a_key_in_the_answer_is_redacted_before_the_summary_is_cut(tmp_path: Path) -> None:
    # Bug caught: the summary is cut first, so the head of a key straddling character 200 is saved and shown.
    key = "ghp_abcdefghijklmnopqrstuvwxyz0123456789"
    guard = Guardrails.off(tmp_path)
    agent, provider, recorder, _ = make(tmp_path, User("x" * 185 + " " + key), ask(), guard=guard)
    events = await run(agent)
    finished = next(e for e in events if type(e).__name__ == "ToolFinished")
    saved = next(meta for m, meta in recorder.messages if m.role == "tool")  # what the session file gets
    assert saved is not None
    for text in (results(provider)[0].content, finished.result.summary, saved.summary):
        assert "ghp_" not in text
    assert guard.redactions == 1


class Broken:
    """Fails on the answer only, so the loop's own redaction of the output cannot stand in for the tool's."""

    def redact(self, text: str) -> tuple[str, int]:
        if text == "hunter2":
            raise RuntimeError(text)
        return text, 0


async def test_the_answer_is_withheld_when_the_redactor_raises(tmp_path: Path) -> None:
    # Bug caught: the raw answer is kept in the summary, or the error text quotes it.
    guard = Guardrails.off(tmp_path)
    guard.redactor = Broken()  # ty: ignore[invalid-assignment]
    agent, provider, _, _ = make(tmp_path, User("hunter2"), ask(), guard=guard)
    events = await run(agent)
    finished = next(e for e in events if type(e).__name__ == "ToolFinished")
    assert results(provider)[0].content == REDACTION_FAILED
    assert finished.result.is_error and "hunter2" not in f"{finished.result.summary}{agent.tool_meta['q1']}"


async def test_a_deny_rule_or_a_blocking_hook_stops_the_question_before_the_user(tmp_path: Path) -> None:
    # Bug caught: the dialog opens before the gates, or the refusal never reaches the model.
    none = RuleFile((), (), (), None, None)
    deny = Rules(RuleFile((), (parse_rule("ask_user"),), (), None, None), none, True)
    hook = HookEntry("PreToolUse", "PreToolUse", None, DEFAULT_TIMEOUT, "global")
    hooks = Hooks([hook], [], FakeRunner(lambda *_: exit_run(2, stderr="no questions")), lambda: True, tmp_path)
    for options, told in (({"rules": deny}, "denied by rule"), ({"hooks": hooks}, "no questions")):
        user = User("yes")
        agent, provider, _, _ = make(tmp_path, user, ask(), **options)
        await run(agent)
        assert told in results(provider)[0].content and user.asked == []


async def test_what_pruning_leaves_holds_the_question_and_the_answer_cut_to_200(tmp_path: Path) -> None:
    # Bug caught: the label or the summary drops one of them, or keeps a whole long text.
    agent, _, _, _ = make(tmp_path, User("Postgres " + "y" * 500), ask(question="Which database? " + "z" * 500))
    await run(agent)
    meta = agent.tool_meta["q1"]
    stub = pruned_stub(meta, "ask_user")
    assert "Which database?" in stub and "Postgres" in stub
    assert len(meta.label) <= 200 and len(meta.summary) <= 200


async def test_a_cancel_while_the_question_is_open_ends_the_wait_and_answers_every_call(tmp_path: Path) -> None:
    # Bug caught: the cancel waits for the answer, or a call of the reply is left without a result.
    opened = asyncio.Event()
    closed: list[bool] = []

    async def never(question: Question) -> str | None:
        opened.set()
        try:
            await asyncio.Event().wait()
        finally:
            closed.append(True)
        return None

    agent, _, _, _ = make(tmp_path, never, ask("q1"), ask("q2"))
    turn = asyncio.create_task(agent.run_turn("go", lambda _: None))
    await asyncio.wait_for(opened.wait(), 5)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(turn, 5)
    assert_calls_answered(agent.history)
    assert [m.tool_call_id for m in agent.history if m.role == "tool"] == ["q1", "q2"] and closed == [True]
