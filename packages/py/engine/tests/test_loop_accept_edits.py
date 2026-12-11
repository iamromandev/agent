"""Accept-edits mode inside the loop: write and edit skip the dialog, except config files and `.git`."""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path
from typing import Any, ClassVar

import pytest
from sdk.provider import Done, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from sdk.tools.base import Prepared, Preview, Tool, ToolContext, ToolResult

from engine.approval import Choice, Decision
from engine.events import AgentEvent, Notice
from engine.hooks.setup import Hooks
from engine.loop import Agent
from engine.mcp.trust import TrustStore
from engine.mode import Mode
from engine.permissions.config import project_settings_path
from engine.permissions.setup import Rules, prepare
from engine.terminal.manager import TerminalManager
from engine.testing.fakes import (
    Gate,
    MemoryRecorder,
    RecordingApprover,
    ScriptedProvider,
)
from engine.tools import default_tools

Script = list[list[ProviderEvent | Gate]]
DENY = Decision(Choice.DENY)


def _call(call_id: str, name: str, /, **args: object) -> list[ProviderEvent | Gate]:
    return [ToolCallEvent(ToolCall(call_id, name, dict(args))), Done(10, 5)]


def _done() -> list[ProviderEvent | Gate]:
    return [TextDelta("done"), Done(1, 1)]


def tools_with(terminals: TerminalManager | None, extra: list[Tool] | None) -> list[Tool]:
    """The built-in tools, then `extra`; an extra tool replaces the built-in of the same name (a fake `multi_edit`)."""
    added = extra or []
    return [tool for tool in default_tools(terminals) if all(tool.name != other.name for other in added)] + added


def _agent(
    ctx: ToolContext,
    script: Script,
    decisions: list[Decision] | None = None,
    *,
    mode: Mode = Mode.EDITS,
    rules: Rules | None = None,
    hooks: Hooks | None = None,
    terminals: TerminalManager | None = None,
    extra: list[Tool] | None = None,
) -> tuple[Agent, ScriptedProvider, RecordingApprover]:
    provider = ScriptedProvider(script, context_window=100_000)
    approver = RecordingApprover(decisions)
    agent = Agent(
        provider,
        tools_with(terminals, extra),
        approver,
        ctx,
        25,
        today=lambda: date(2026, 11, 14),
        recorder=MemoryRecorder(),
        rules=rules,
        hooks=hooks,
    )
    agent.set_mode(mode)
    return agent, provider, approver


async def _run(agent: Agent) -> list[AgentEvent]:
    events: list[AgentEvent] = []
    await agent.run_turn("go", events.append)
    return events


def _tool_message(agent: Agent, call_id: str) -> str:
    return next(m.content for m in agent.history if m.role == "tool" and m.tool_call_id == call_id)


class TwoFiles(Tool):
    """A fake `multi_edit` that changes the files it was built with, in one call: one approval, several targets.
    Shared with the plugin and config-watch tests. Named `multi_edit` so the accept-edits and guard rules apply to it."""

    name = "multi_edit"
    description = "fake"
    parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}
    mutating = True
    needs_approval = True

    def __init__(self, *paths: Path, text: str = "changed\n") -> None:
        self.paths = paths
        self.text = text

    async def prepare(self, args: dict[str, object], ctx: ToolContext) -> Prepared | ToolResult:
        paths, text = self.paths, self.text

        async def execute() -> ToolResult:
            for path in paths:
                path.write_text(text)
            return ToolResult("changed", summary="changed")

        return Prepared(Preview("diff", "multi_edit", "body"), execute, targets=paths)


def _rules(workspace: Path, tmp_path: Path, *, allow: tuple[str, ...] = (), deny: tuple[str, ...] = ()) -> Rules:
    settings = tmp_path / "config" / "settings.json"
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(json.dumps({"permissions": {"allow": list(allow), "deny": list(deny)}}))
    return prepare(workspace, settings, TrustStore(tmp_path / "data" / "trust.json")).rules


def _entries(*pairs: tuple[str, str, str]) -> list[dict[str, object]]:
    """`multi_edit` entries from (path, old_string, new_string) triples."""
    return [{"path": path, "old_string": old, "new_string": new} for path, old, new in pairs]


async def test_plan_mode_does_not_offer_multi_edit_and_refuses_a_forced_call(ctx: ToolContext, workspace: Path) -> None:
    # Bug caught: the tool offered in plan mode, or a forced call changing a file there.
    (workspace / "a.txt").write_text("one\n")
    entries = _entries(("a.txt", "one", "1"))
    agent, provider, approver = _agent(ctx, [_call("c1", "multi_edit", edits=entries), _done()], mode=Mode.PLAN)

    await _run(agent)

    assert "multi_edit" not in provider.requests[0][1]
    assert _tool_message(agent, "c1") == "refused: multi_edit is unavailable in plan mode"
    assert approver.requests == [] and (workspace / "a.txt").read_text() == "one\n"


@pytest.mark.parametrize("mode", [Mode.EDITS], ids=["accept-edits"])
async def test_a_deny_rule_refuses_multi_edit_without_a_dialog(ctx: ToolContext, workspace: Path, tmp_path: Path, mode: Mode) -> None:
    # Bug caught: a deny rule for the tool ignored because the call is not a single write or edit.
    (workspace / "a.txt").write_text("one\n")
    rules = _rules(workspace, tmp_path, deny=("multi_edit",))
    agent, _, approver = _agent(ctx, [_call("c1", "multi_edit", edits=_entries(("a.txt", "one", "1"))), _done()], rules=rules, mode=mode)

    await _run(agent)

    assert _tool_message(agent, "c1") == "denied by rule multi_edit (global)"
    assert approver.requests == [] and (workspace / "a.txt").read_text() == "one\n"


async def test_accept_edits_asks_for_a_two_file_call_with_a_file_under_venv_and_deny_writes_neither(
    ctx: ToolContext, workspace: Path
) -> None:
    # Bug caught: the guard looking only at the first file, so a `.venv` file in the second one runs without a dialog.
    (workspace / ".venv" / "lib").mkdir(parents=True)
    (workspace / "a.txt").write_text("old\n")
    (workspace / ".venv" / "lib" / "x.py").write_text("old\n")
    tool = TwoFiles(workspace / "a.txt", workspace / ".venv" / "lib" / "x.py")
    agent, _, approver = _agent(ctx, [_call("c1", "multi_edit"), _done()], [DENY], extra=[tool])

    await _run(agent)

    assert len(approver.requests) == 1
    assert (workspace / "a.txt").read_text() == "old\n"
    assert (workspace / ".venv" / "lib" / "x.py").read_text() == "old\n"


# Review: the macOS firmlink spelling `/System/Volumes/Data/...` of the workspace or the home folder is one place.


# Review: a hard link in the workspace is the same file as its other names, which may be in an asking folder.


def _asks_without_always(approver: RecordingApprover) -> bool:
    request = approver.requests[0] if len(approver.requests) == 1 else None
    return request is not None and request.allow_always is False and request.save_rule is None


async def test_the_guarded_and_linked_files_always_ask_and_never_offer_always_in_accept_edits(
    ctx: ToolContext, workspace: Path, tmp_path: Path
) -> None:
    # Bug caught: accept-edits or an allow rule approving a call whose later file is guarded (.venv, .agent config,
    # agent files, a hard link to one of them), or offering "Always" for it; a denied call must change no file.
    failures: list[str] = []
    allow = _rules(workspace, tmp_path, allow=("multi_edit", "write"))
    (workspace / "a.txt").write_text("one\n")
    cases = [  # (the second file of the call, an allow rule for the tool is on)
        (".venv/lib/x.py", False),
        (".agent/commands/x.md", False),
        ("twin.py", False),
        (".agent/settings.json", True),
        (".agent/mcp.json", True),
        (".agent/agents/x.md", True),
        (".agent/workflows/w.json", True),
    ]
    for path, _ in cases:
        target = workspace / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("one\n" if not path.endswith(".json") else "{}\n")
    os.link(workspace / "twin.py", workspace / "other.py")  # the file now has two hard links
    for path, with_rule in cases:
        old = "{}" if path.endswith(".json") else "one"
        entries = _entries(("a.txt", "one", "1"), (path, old, "2"))
        agent, _, approver = _agent(
            ctx, [_call("c1", "multi_edit", edits=entries), _done()], [DENY], rules=allow if with_rule else None
        )
        await _run(agent)
        before = (workspace / path).read_text()
        guarded = path.startswith(".agent/") and not path.startswith(".agent/commands")
        if len(approver.requests) != 1 or (guarded and not _asks_without_always(approver)):
            failures.append(f"multi_edit {path}: {approver.requests}")
        if (workspace / "a.txt").read_text() != "one\n" or before not in ("one\n", "{}\n"):
            failures.append(f"multi_edit {path} wrote a file after a deny")
    # a hard link to a file in .agent/agents is guarded like the file itself
    os.link(workspace / ".agent" / "agents" / "x.md", workspace / "alias.md")
    agent, _, approver = _agent(ctx, [_call("c2", "write", path="alias.md", content="x\n"), _done()], [DENY], rules=allow)
    await _run(agent)
    if not _asks_without_always(approver) or (workspace / "alias.md").read_text() != "one\n":
        failures.append(f"write through a link to an agent file: {approver.requests}")
    assert not failures, failures


async def test_always_here_saves_the_bare_rule_and_a_failed_save_is_a_warning_that_still_allows_the_call(
    ctx: ToolContext, workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: "Always here" saves a valued rule or nothing, or a failed save aborts the call instead of warning.
    (workspace / "a.txt").write_text("one two\n")
    rules = prepare(workspace, tmp_path / "config" / "settings.json", TrustStore(tmp_path / "data" / "trust.json")).rules
    entries = _entries(("a.txt", "one", "1"))
    agent, _, _ = _agent(ctx, [_call("c1", "multi_edit", edits=entries), _done()], [Decision(Choice.PROJECT)], rules=rules, mode=Mode.BUILD)

    await _run(agent)

    assert json.loads(project_settings_path(workspace).read_text())["permissions"]["allow"] == ["multi_edit"]

    project_settings_path(workspace).unlink()  # a fresh launch with nothing saved yet
    fresh = prepare(workspace, tmp_path / "config" / "settings.json", TrustStore(tmp_path / "data2" / "trust.json")).rules

    def broken(rule: str) -> None:
        raise OSError(13, "Permission denied")

    monkeypatch.setattr(fresh, "save_project", broken)
    entries = _entries(("a.txt", "two", "2"))
    agent, _, _ = _agent(ctx, [_call("c2", "multi_edit", edits=entries), _done()], [Decision(Choice.PROJECT)], rules=fresh, mode=Mode.BUILD)

    events = await _run(agent)

    assert (workspace / "a.txt").read_text() == "1 2\n"
    assert any(isinstance(e, Notice) and "could not save rule" in e.text for e in events)
