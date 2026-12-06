"""`AgentOperation`: what a plugin's operation can do through the main agent, and what it can never skip."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from sdk.provider import Done, TextDelta, ToolCall
from sdk.testing.tools import make_guard
from sdk.tools.base import ToolContext
from src.approval import ApprovalRequest, Choice, Decision
from src.events import AgentEvent, OperationLine, OperationStatus
from src.loop import Agent
from src.mode import Mode
from src.operations import AgentOperation
from src.permissions.config import RuleFile
from src.permissions.rules import parse_rule
from src.permissions.setup import Rules
from src.testing.fakes import MemoryRecorder, RecordingApprover, ScriptedProvider
from src.tools import default_tools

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


async def test_ask_returns_the_reply_records_workflow_usage_and_leaves_the_history(workspace: Path) -> None:
    # Bug caught: an aside that writes into the history/session, or whose usage is not marked as an operation's.
    agent, _, recorder, events = build(workspace, script=[[TextDelta("hi"), Done(3, 2)]])
    from sdk.provider import Message

    reply = await AgentOperation(agent, events, "plug").ask([Message("user", "q")])

    assert reply == "hi"
    assert agent.history == [] and recorder.messages == []
    assert [r.workflow for r in recorder.usage_records] == [True]


async def test_deny_on_the_plan_dialog_approves_nothing(workspace: Path) -> None:
    # Bug caught: ids joining the approved set whatever the user answered.
    agent, approver, _, events = build(workspace, [DENY, DENY])
    op = AgentOperation(agent, events, "plug")

    assert await op.approve("t", "body", ["c1"]) is False
    result = await op.call(write("c1", "a.txt"), noop)  # not approved: asks, and the user says no

    assert result.is_error and not (workspace / "a.txt").exists()
    assert [r.tool for r in approver.requests] == ["plug", "write"]


async def test_the_plan_dialog_is_escaped_with_only_allow_once_and_deny(workspace: Path) -> None:
    # Bug caught: plugin text reaching the dialog unescaped, or an Always offered for a plan.
    agent, approver, _, events = build(workspace, [ONCE])
    op = AgentOperation(agent, events, "plug")

    await op.approve("ti\x1b[31mtle", "line\x1b1\n\tkept", [])

    request = approver.requests[0]
    assert request.allow_always is False and request.label == "ti\\x1b[31mtle"
    assert request.preview is not None and "\x1b" not in request.preview.body
    assert request.preview.body == "line\\x1b1\n\tkept"


async def test_an_unlisted_id_asks_and_a_listed_id_runs_without_the_dialog(workspace: Path) -> None:
    # Bug caught: the approved set skipping the dialog for the wrong ids, or not at all.
    agent, approver, _, events = build(workspace, [ONCE, DENY])
    op = AgentOperation(agent, events, "plug")
    await op.approve("t", "b", ["listed"])

    ok = await op.call(write("listed", "a.txt"), noop)
    other = await op.call(write("unlisted", "b.txt"), noop)

    assert not ok.is_error and (workspace / "a.txt").exists()
    assert other.is_error and not (workspace / "b.txt").exists()
    assert [r.tool for r in approver.requests] == ["plug", "write"]  # the plan, then the unlisted call only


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


async def test_a_guarded_settings_write_asks_even_when_listed(workspace: Path) -> None:
    # Bug caught: a pre-approved write to `.agent/settings.json` skipping its dialog.
    agent, approver, _, events = build(workspace, [ONCE, DENY])
    op = AgentOperation(agent, events, "plug")
    await op.approve("t", "b", ["c1"])

    result = await op.call(write("c1", ".agent/settings.json"), noop)

    assert result.is_error and len(approver.requests) == 2 and approver.requests[-1].allow_always is False
    assert not (workspace / ".agent" / "settings.json").exists()


async def test_plan_mode_refuses_a_listed_mutating_call(workspace: Path) -> None:
    # Bug caught: a pre-approved write running in plan mode.
    agent, _, _, events = build(workspace, [ONCE])
    agent.set_mode(Mode.PLAN)
    op = AgentOperation(agent, events, "plug")
    await op.approve("t", "b", ["c1"])

    result = await op.call(write("c1", "a.txt"), noop)

    assert result.is_error and "plan mode" in result.output and not (workspace / "a.txt").exists()
    assert op.plan_mode() is True


async def test_ids_approved_in_another_operation_do_not_carry_over(workspace: Path) -> None:
    # Bug caught: the approved set living on the agent instead of the operation.
    agent, approver, _, events = build(workspace, [ONCE, DENY])
    first = AgentOperation(agent, events, "plug")
    await first.approve("t", "b", ["c1"])
    second = AgentOperation(agent, events, "plug")

    result = await second.call(write("c1", "a.txt"), noop)

    assert result.is_error and approver.requests[-1].tool == "write"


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


async def test_status_is_one_line_and_cut_and_the_label_is_escaped(workspace: Path) -> None:
    # Bug caught: a multi-line or overlong status line, or an unescaped label reaching the approval dialog.
    agent, approver, _, events = build(workspace, [DENY])
    op = AgentOperation(agent, events, "pl\x1bug")

    op.status("a\n  b\t" + "z" * 300)
    await op.approve("t", "b", [])

    status = events.items[0]
    assert isinstance(status, OperationStatus) and "\n" not in status.text and status.text.startswith("a b z")
    assert len(status.text) == 100
    assert approver.requests[0].tool == "pl\\x1bug"


async def test_a_secret_split_by_the_status_cut_is_not_shown_even_in_part(workspace: Path) -> None:
    # Bug caught: cutting before redacting leaves the first characters of a token at the cut.
    agent, _, _, events = build(workspace)
    op = AgentOperation(agent, events, "x" * 70 + "ghp_" + "A" * 36 + " tail")

    op.status("s" * 90 + "ghp_" + "B" * 36)

    status = events.items[0]
    assert isinstance(status, OperationStatus) and "ghp_" not in status.text and len(status.text) <= 100
    assert "ghp_" not in op._label


async def test_allow_once_after_the_operation_closed_approves_nothing(workspace: Path) -> None:
    # Bug caught: an Allow that lands after close still records ids, so a later call skips its dialog.
    agent, _, _, events = build(workspace)
    op = AgentOperation(agent, events, "plug")

    class Closing(RecordingApprover):
        async def ask(self, request: ApprovalRequest) -> Decision:
            op.close()
            return ONCE

    agent.approver = Closing()
    assert await op.approve("t", "b", ["c1"]) is False
    assert op._approved == set()


@pytest.mark.parametrize("keep", [True, False])
async def test_unit_exposes_keep_and_leaves_no_unit_when_false(workspace: Path, keep: bool) -> None:
    # Bug caught: `keep` not wired to the undo log (an operation that changed nothing leaving an empty unit).
    agent, _, _, events = build(workspace)
    op = AgentOperation(agent, events, "plug")

    async with op.unit("/plug go") as unit:
        unit.keep = keep

    assert (agent.undo_log.peek() is not None) is keep
