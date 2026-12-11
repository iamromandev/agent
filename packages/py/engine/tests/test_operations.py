"""`AgentOperation`: what a plugin's operation can do through the main agent, and what it can never skip."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from sdk.provider import ToolCall
from sdk.testing.tools import make_guard
from sdk.tools.base import ToolContext

from engine.approval import Choice, Decision
from engine.events import AgentEvent, OperationLine, OperationStatus
from engine.loop import Agent
from engine.mode import Mode
from engine.operations import AgentOperation
from engine.permissions.config import RuleFile
from engine.permissions.rules import parse_rule
from engine.permissions.setup import Rules
from engine.testing.fakes import MemoryRecorder, RecordingApprover, ScriptedProvider
from engine.tools import default_tools

ONCE = Decision(Choice.ONCE)
DENY = Decision(Choice.DENY)


class Events:
    def __init__(self) -> None:
        self.items: list[AgentEvent] = []

    def __call__(self, event: AgentEvent) -> None:
        self.items.append(event)


def build(
    workspace: Path, decisions: list[Decision] | None = None, script: list | None = None, rules: Rules | None = None  # type: ignore[type-arg]
) -> tuple[Agent, RecordingApprover, MemoryRecorder, Events]:
    approver = RecordingApprover(decisions)
    recorder = MemoryRecorder()
    ctx = ToolContext(workspace=workspace, bash_timeout=5.0, guard=make_guard(workspace))
    agent = Agent(
        ScriptedProvider(script or [], context_window=10_000),
        default_tools(),
        approver,
        ctx,
        25,
        today=lambda: date(2026, 11, 20),
        recorder=recorder,
        rules=rules,
    )
    return agent, approver, recorder, Events()


def write(call_id: str, path: str) -> ToolCall:
    return ToolCall(call_id, "write", {"path": path, "content": "x"})


def noop(_: str) -> None:
    return None


async def test_the_plan_dialog_is_escaped_with_only_allow_once_and_deny(workspace: Path) -> None:
    # Bug caught: plugin text reaching the dialog unescaped, or an Always offered for a plan.
    agent, approver, _, events = build(workspace, [ONCE])
    op = AgentOperation(agent, events, "plug")

    await op.approve("ti\x1b[31mtle", "line\x1b1\n\tkept", [])

    request = approver.requests[0]
    assert request.allow_always is False and request.label == "ti\\x1b[31mtle"
    assert request.preview is not None and "\x1b" not in request.preview.body
    assert request.preview.body == "line\\x1b1\n\tkept"


async def test_a_deny_rule_refuses_a_listed_id(workspace: Path) -> None:
    # Bug caught: a pre-approved call getting past a deny rule.
    rules = Rules(RuleFile((), (parse_rule("write"),), (), None, None), RuleFile((), (), (), None, None), True)
    agent, _, _, events = build(workspace, [ONCE], rules=rules)
    op = AgentOperation(agent, events, "plug")
    await op.approve("t", "b", ["c1"])

    result = await op.call(write("c1", "a.txt"), noop)

    assert result.is_error and "denied by rule" in result.output and not (workspace / "a.txt").exists()
    tool = next(t for t in op.tools() if t.name == "write")
    assert (op.denied(tool, {"path": "a.txt", "content": "x"}) or "").startswith("denied by rule write (")


async def test_a_protected_path_asks_even_when_listed(workspace: Path) -> None:
    # Bug caught: a pre-approved read skipping the protected-path dialog.
    (workspace / ".env").write_text("SECRET=1")
    agent, approver, _, events = build(workspace, [ONCE, DENY])
    op = AgentOperation(agent, events, "plug")
    await op.approve("t", "b", ["c1"])

    await op.call(ToolCall("c1", "read", {"path": ".env"}), noop)

    assert approver.requests[-1].protected is True


async def test_plan_mode_refuses_a_listed_mutating_call(workspace: Path) -> None:
    # Bug caught: a pre-approved write running in plan mode.
    agent, _, _, events = build(workspace, [ONCE])
    agent.set_mode(Mode.PLAN)
    op = AgentOperation(agent, events, "plug")
    await op.approve("t", "b", ["c1"])

    result = await op.call(write("c1", "a.txt"), noop)

    assert result.is_error and "plan mode" in result.output and not (workspace / "a.txt").exists()
    assert op.plan_mode() is True


async def test_status_and_lines_are_escaped_and_redacted(workspace: Path) -> None:
    # Bug caught: raw plugin text reaching the widgets.
    agent, _, _, events = build(workspace)
    op = AgentOperation(agent, events, "plug")

    op.status("a\x1bb")
    op.status(None)
    op.line("error", "x\x1by")

    assert events.items == [OperationStatus("a\\x1bb"), OperationStatus(""), OperationLine("error", "x\\x1by")]


async def test_a_closed_operation_refuses_everything_and_forgets_approvals(workspace: Path) -> None:
    # Bug caught: a plugin keeping `op` running an approved call (or asking) after its job ended.
    from sdk.provider import Message

    agent, approver, _, events = build(workspace, [ONCE])
    op = AgentOperation(agent, events, "plug")
    await op.approve("t", "b", ["c1"])
    op.close()

    with pytest.raises(RuntimeError, match="operation has ended"):
        await op.call(write("c1", "a.txt"), noop)
    with pytest.raises(RuntimeError, match="operation has ended"):
        await op.approve("t", "b", ["c2"])
    with pytest.raises(RuntimeError, match="operation has ended"):
        await op.ask([Message("user", "q")])
    with pytest.raises(RuntimeError, match="operation has ended"):
        async with op.unit("/plug"):
            pass
    op.status("x")  # a no-op, not an error
    assert not (workspace / "a.txt").exists() and len(approver.requests) == 1


async def test_a_secret_split_by_the_status_cut_is_not_shown_even_in_part(workspace: Path) -> None:
    # Bug caught: cutting before redacting leaves the first characters of a token at the cut.
    agent, _, _, events = build(workspace)
    op = AgentOperation(agent, events, "x" * 70 + "ghp_" + "A" * 36 + " tail")

    op.status("s" * 90 + "ghp_" + "B" * 36)

    status = events.items[0]
    assert isinstance(status, OperationStatus) and "ghp_" not in status.text and len(status.text) <= 100
    assert "ghp_" not in op._label
