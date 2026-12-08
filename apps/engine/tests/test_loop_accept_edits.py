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
from src.approval import Choice, Decision
from src.events import AgentEvent
from src.hooks.setup import Hooks
from src.loop import Agent
from src.mcp.trust import TrustStore
from src.mode import Mode
from src.permissions.config import project_settings_path
from src.permissions.setup import Rules, prepare
from src.terminal.manager import TerminalManager
from src.testing.fakes import (
    Gate,
    MemoryRecorder,
    RecordingApprover,
    ScriptedProvider,
)
from src.tools import default_tools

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


@pytest.mark.parametrize(
    "path", [".agent/agents/x.md"]
)
async def test_the_agent_files_folder_asks_without_always_in_edits_mode(
    ctx: ToolContext, workspace: Path, path: str
) -> None:
    agent, _, approver = _agent(ctx, [_call("c1", "write", path=path, content="x\n"), _done()], [DENY])

    await _run(agent)

    _asks_without_always(approver)
    assert not (workspace / path).exists()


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


# A real call for every built-in tool that needs approval, apart from write and edit. `term_stop` names a terminal
# the test starts first: stopping one that does not exist is refused before the approval step.


def _rules(workspace: Path, tmp_path: Path, *, allow: tuple[str, ...] = (), deny: tuple[str, ...] = ()) -> Rules:
    settings = tmp_path / "config" / "settings.json"
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(json.dumps({"permissions": {"allow": list(allow), "deny": list(deny)}}))
    return prepare(workspace, settings, TrustStore(tmp_path / "data" / "trust.json")).rules


def _allow(workspace: Path, tmp_path: Path, *allow: str) -> Rules:
    return _rules(workspace, tmp_path, allow=allow)


def _entries(*pairs: tuple[str, str, str]) -> list[dict[str, object]]:
    """`multi_edit` entries from (path, old_string, new_string) triples."""
    return [{"path": path, "old_string": old, "new_string": new} for path, old, new in pairs]


# multi_edit: one approval for the whole call, the rules, and the accept-edits and guarded-file checks


async def test_plan_mode_does_not_offer_multi_edit_and_refuses_a_forced_call(ctx: ToolContext, workspace: Path) -> None:
    # Bug caught: the tool offered in plan mode, or a forced call changing a file there.
    (workspace / "a.txt").write_text("one\n")
    entries = _entries(("a.txt", "one", "1"))
    agent, provider, approver = _agent(ctx, [_call("c1", "multi_edit", edits=entries), _done()], mode=Mode.PLAN)

    await _run(agent)

    assert "multi_edit" not in provider.requests[0][1]
    assert _tool_message(agent, "c1") == "refused: multi_edit is unavailable in plan mode"
    assert approver.requests == [] and (workspace / "a.txt").read_text() == "one\n"


@pytest.mark.parametrize(("decision", "changed"), [(Decision(Choice.ONCE), True), (DENY, False)], ids=["allow-once", "deny"])
async def test_build_mode_asks_once_for_a_three_entry_call_and_the_answer_decides_every_file(
    ctx: ToolContext, workspace: Path, decision: Decision, changed: bool
) -> None:
    # Bug caught: one dialog per entry, or Allow writing only the first file, or Deny writing some of them.
    (workspace / "a.txt").write_text("one two\n")
    (workspace / "b.txt").write_text("x\n")
    entries = _entries(("a.txt", "one", "1"), ("a.txt", "two", "2"), ("b.txt", "x", "y"))
    agent, _, approver = _agent(ctx, [_call("c1", "multi_edit", edits=entries), _done()], [decision], mode=Mode.BUILD)

    await _run(agent)

    assert len(approver.requests) == 1 and approver.requests[0].tool == "multi_edit"
    assert (workspace / "a.txt").read_text() == ("1 2\n" if changed else "one two\n")
    assert (workspace / "b.txt").read_text() == ("y\n" if changed else "x\n")
    if not changed:
        assert _tool_message(agent, "c1").startswith("User denied this call.")


@pytest.mark.parametrize("mode", [Mode.BUILD, Mode.EDITS], ids=["build", "accept-edits"])
async def test_a_deny_rule_refuses_multi_edit_without_a_dialog(ctx: ToolContext, workspace: Path, tmp_path: Path, mode: Mode) -> None:
    # Bug caught: a deny rule for the tool ignored because the call is not a single write or edit.
    (workspace / "a.txt").write_text("one\n")
    rules = _rules(workspace, tmp_path, deny=("multi_edit",))
    agent, _, approver = _agent(ctx, [_call("c1", "multi_edit", edits=_entries(("a.txt", "one", "1"))), _done()], rules=rules, mode=mode)

    await _run(agent)

    assert _tool_message(agent, "c1") == "denied by rule multi_edit (global)"
    assert approver.requests == [] and (workspace / "a.txt").read_text() == "one\n"


async def test_an_allow_rule_runs_multi_edit_without_a_dialog(ctx: ToolContext, workspace: Path, tmp_path: Path) -> None:
    # Bug caught: an allow rule for the tool not applying to a call that names several files.
    (workspace / "a.txt").write_text("one\n")
    (workspace / "b.txt").write_text("two\n")
    rules = _allow(workspace, tmp_path, "multi_edit")
    entries = _entries(("a.txt", "one", "1"), ("b.txt", "two", "2"))
    agent, _, approver = _agent(ctx, [_call("c1", "multi_edit", edits=entries), _done()], rules=rules, mode=Mode.BUILD)

    await _run(agent)

    assert approver.requests == [] and (workspace / "b.txt").read_text() == "2\n"


async def test_always_grants_the_later_multi_edit_calls_of_the_run(ctx: ToolContext, workspace: Path) -> None:
    # Bug caught: "Always" covering one call only, so the second call asks again.
    (workspace / "a.txt").write_text("one two\n")
    first = _call("c1", "multi_edit", edits=_entries(("a.txt", "one", "1")))
    second = _call("c2", "multi_edit", edits=_entries(("a.txt", "two", "2")))
    agent, _, approver = _agent(ctx, [first, second, _done()], [Decision(Choice.ALWAYS)], mode=Mode.BUILD)

    await _run(agent)

    assert len(approver.requests) == 1 and (workspace / "a.txt").read_text() == "1 2\n"


async def test_always_here_saves_the_bare_multi_edit_rule_to_the_project_settings(
    ctx: ToolContext, workspace: Path, tmp_path: Path
) -> None:
    # Bug caught: "Always here" saving a valued rule, or nothing, to the project file.
    (workspace / "a.txt").write_text("one\n")
    rules = prepare(workspace, tmp_path / "config" / "settings.json", TrustStore(tmp_path / "data" / "trust.json")).rules
    agent, _, _ = _agent(ctx, [_call("c1", "multi_edit", edits=_entries(("a.txt", "one", "1"))), _done()], [Decision(Choice.PROJECT)], rules=rules, mode=Mode.BUILD)

    await _run(agent)

    saved = json.loads(project_settings_path(workspace).read_text())
    assert saved["permissions"]["allow"] == ["multi_edit"]


async def test_accept_edits_runs_multi_edit_on_ordinary_files_without_a_dialog(ctx: ToolContext, workspace: Path) -> None:
    # Bug caught: accept-edits asking for a call whose files are all ordinary (the single file of an edit not
    # being checked for several).
    (workspace / "a.txt").write_text("one\n")
    (workspace / "b.txt").write_text("two\n")
    entries = _entries(("a.txt", "one", "1"), ("b.txt", "two", "2"))
    agent, _, approver = _agent(ctx, [_call("c1", "multi_edit", edits=entries), _done()], mode=Mode.EDITS)

    await _run(agent)

    assert approver.requests == [] and (workspace / "b.txt").read_text() == "2\n"


@pytest.mark.parametrize("extra", [".venv/lib/x.py", ".agent/commands/x.md", "twin.py"], ids=["venv", "commands", "hard-link"])
async def test_accept_edits_asks_when_one_entry_is_guarded_or_linked_and_deny_changes_no_file(
    ctx: ToolContext, workspace: Path, extra: str
) -> None:
    # Bug caught: accept-edits approving a call because its first file is ordinary, with the second guarded.
    (workspace / "a.txt").write_text("one\n")
    target = workspace / extra
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("one\n")
    if extra == "twin.py":
        os.link(target, workspace / "other.py")  # the file now has two hard links
    entries = _entries(("a.txt", "one", "1"), (extra, "one", "2"))
    agent, _, approver = _agent(ctx, [_call("c1", "multi_edit", edits=entries), _done()], [DENY], mode=Mode.EDITS)

    await _run(agent)

    assert len(approver.requests) == 1
    assert (workspace / "a.txt").read_text() == "one\n" and (workspace / extra).read_text() == "one\n"


@pytest.mark.parametrize("mode", [Mode.BUILD, Mode.EDITS], ids=["build", "accept-edits"])
@pytest.mark.parametrize(
    "path",
    [".agent/settings.json", ".agent/mcp.json", ".agent/agents/x.md", ".agent/workflows/w.json"],
)
async def test_an_entry_on_the_agents_own_config_asks_without_always_even_with_an_allow_rule(
    ctx: ToolContext, workspace: Path, tmp_path: Path, path: str, mode: Mode
) -> None:
    # Bug caught: an allow rule or accept-edits approving a change to the agent's own config, or offering "Always".
    (workspace / "a.txt").write_text("one\n")
    (workspace / Path(path).parent).mkdir(parents=True, exist_ok=True)
    (workspace / path).write_text("{}\n")
    rules = _allow(workspace, tmp_path, "multi_edit")
    entries = _entries(("a.txt", "one", "1"), (path, "{}", "{ }"))
    agent, _, approver = _agent(ctx, [_call("c1", "multi_edit", edits=entries), _done()], [DENY], rules=rules, mode=mode)

    await _run(agent)

    _asks_without_always(approver)
    assert (workspace / path).read_text() == "{}\n" and (workspace / "a.txt").read_text() == "one\n"


def _asks_without_always(approver: RecordingApprover) -> None:
    assert len(approver.requests) == 1
    request = approver.requests[0]
    assert request.allow_always is False and request.save_rule is None


async def test_accept_edits_runs_a_two_file_call_on_ordinary_files_without_a_dialog(ctx: ToolContext, workspace: Path) -> None:
    # Bug caught: a call with several files asking although each file is ordinary (the loop reading one target only).
    (workspace / "a.txt").write_text("old\n")
    (workspace / "b.txt").write_text("old\n")
    tool = TwoFiles(workspace / "a.txt", workspace / "b.txt")
    agent, _, approver = _agent(ctx, [_call("c1", "multi_edit"), _done()], extra=[tool])

    await _run(agent)

    assert approver.requests == []
    assert (workspace / "a.txt").read_text() == "changed\n" and (workspace / "b.txt").read_text() == "changed\n"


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


async def test_a_second_file_in_agent_settings_asks_without_always_even_with_an_allow_rule(
    ctx: ToolContext, workspace: Path, tmp_path: Path
) -> None:
    # Bug caught: an allow rule for the tool approving a call that changes the agent's own settings file.
    (workspace / ".agent").mkdir()
    (workspace / "a.txt").write_text("old\n")
    (workspace / ".agent" / "settings.json").write_text("{}")
    tool = TwoFiles(workspace / "a.txt", workspace / ".agent" / "settings.json")
    rules = _allow(workspace, tmp_path, "multi_edit")
    agent, _, approver = _agent(ctx, [_call("c1", "multi_edit"), _done()], [DENY], rules=rules, extra=[tool])

    await _run(agent)

    _asks_without_always(approver)
    assert (workspace / ".agent" / "settings.json").read_text() == "{}"


# Finding 1: the config guard compares names case-insensitively (APFS), in every mode. Only the lower-case `.agent`
# folder exists, so on a case-sensitive file system the mixed-case name is another path, and the guard must still ask.


# Finding 4: the decision uses the path the tool resolved and checked, not the argument resolved again.


# Review: the macOS firmlink spelling `/System/Volumes/Data/...` of the workspace or the home folder is one place.


# Review: a hard link in the workspace is the same file as its other names, which may be in an asking folder.
