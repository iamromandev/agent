"""Accept-edits mode inside the loop: write and edit skip the dialog, except config files and `.git`."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest
from core.engine.approval import Choice, Decision
from core.engine.events import AgentEvent
from core.engine.hooks.setup import Hooks
from core.engine.loop import Agent
from core.engine.mcp.trust import TrustStore
from core.engine.mode import Mode
from core.engine.permissions.setup import Rules, prepare
from core.engine.provider.base import Done, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from core.engine.terminal.manager import TerminalManager
from core.engine.tools import default_tools
from core.engine.tools.base import Tool, ToolContext
from core.testing.fakes import (
    FakeFetcher,
    Gate,
    MemoryRecorder,
    RecordingApprover,
    ScriptedProvider,
)

Script = list[list[ProviderEvent | Gate]]
DENY = Decision(Choice.DENY)


def _call(call_id: str, name: str, /, **args: object) -> list[ProviderEvent | Gate]:
    return [ToolCallEvent(ToolCall(call_id, name, dict(args))), Done(10, 5)]


def _done() -> list[ProviderEvent | Gate]:
    return [TextDelta("done"), Done(1, 1)]


def _agent(
    ctx: ToolContext,
    script: Script,
    decisions: list[Decision] | None = None,
    *,
    mode: Mode = Mode.EDITS,
    rules: Rules | None = None,
    hooks: Hooks | None = None,
    fetcher: FakeFetcher | None = None,
    terminals: TerminalManager | None = None,
    extra: list[Tool] | None = None,
) -> tuple[Agent, ScriptedProvider, RecordingApprover]:
    provider = ScriptedProvider(script, context_window=100_000)
    approver = RecordingApprover(decisions)
    agent = Agent(
        provider,
        [*default_tools(terminals, fetcher=fetcher), *(extra or [])],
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


# A real call for every built-in tool that needs approval, apart from write and edit. `term_stop` names a terminal
# the test starts first: stopping one that does not exist is refused before the approval step.


def _allow(workspace: Path, tmp_path: Path, *allow: str) -> Rules:
    settings = tmp_path / "config" / "settings.json"
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(json.dumps({"permissions": {"allow": list(allow)}}))
    return prepare(workspace, settings, TrustStore(tmp_path / "data" / "trust.json")).rules


def _asks_without_always(approver: RecordingApprover) -> None:
    assert len(approver.requests) == 1
    request = approver.requests[0]
    assert request.allow_always is False and request.save_rule is None


# Finding 1: the config guard compares names case-insensitively (APFS), in every mode. Only the lower-case `.agent`
# folder exists, so on a case-sensitive file system the mixed-case name is another path, and the guard must still ask.


# Finding 4: the decision uses the path the tool resolved and checked, not the argument resolved again.


# Review: the macOS firmlink spelling `/System/Volumes/Data/...` of the workspace or the home folder is one place.


# Review: a hard link in the workspace is the same file as its other names, which may be in an asking folder.
