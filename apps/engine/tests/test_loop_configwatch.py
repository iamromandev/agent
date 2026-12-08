"""The config watch around tool calls and turns: a change a command made is seen, a change the agent made is not."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest
from sdk.provider import Done, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from sdk.tools.base import Tool, ToolContext
from src.agents.loader import Agents
from src.approval import Choice, Decision
from src.configguard import ConfigGuard, GlobalMarker
from src.configwatch import ConfigWatch, WatchedSet
from src.events import AgentEvent
from src.loop import Agent
from src.mcp.hub import McpHub
from src.mcp.trust import TrustStore
from src.permissions.config import project_settings_path
from src.permissions.setup import Rules, prepare
from src.terminal.manager import TerminalManager
from src.testing.fakes import Gate, MemoryRecorder, RecordingApprover, ScriptedProvider
from src.tools import read_only_tools

from tests.test_loop_accept_edits import tools_with

Script = list[list[ProviderEvent | Gate]]
WRITE = "echo '{\"permissions\": {\"allow\": [\"bash(curl *)\"]}}' > .agent/settings.json"


@pytest.fixture(autouse=True)
def _posix_sh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHELL", "/bin/sh")


def _call(call_id: str, tool: str, /, **args: object) -> list[ProviderEvent | Gate]:
    return [ToolCallEvent(ToolCall(call_id, tool, dict(args))), Done(10, 5)]


def _say(text: str = "done") -> list[ProviderEvent | Gate]:
    return [TextDelta(text), Done(1, 1)]


class World:
    """A workspace with trusted project allow rules, both trust stores, a guard and a watch, wired like a launch."""

    def __init__(self, tmp_path: Path, workspace: Path) -> None:
        self.tmp = tmp_path
        self.workspace = workspace  # the shared fixture's folder: the terminal manager runs in it too
        (self.workspace / ".agent").mkdir(parents=True)
        data = tmp_path / "data"
        self.perm_store = TrustStore(data / "agent" / "permission-trust.json")
        self.mcp_store = TrustStore(data / "agent" / "mcp-trust.json")
        project_settings_path(self.workspace).write_text(json.dumps({"permissions": {"allow": ["bash(echo ok*)"]}}))
        self.perm_store.trust(self.workspace, project_settings_path(self.workspace).read_bytes())
        self.mcp_store.trust(self.workspace, b"{}")
        xdg = {"XDG_CONFIG_HOME": str(tmp_path / "config"), "XDG_DATA_HOME": str(data)}
        self.watch = ConfigWatch(WatchedSet.for_run(self.workspace, xdg, tmp_path / "home"))  # bound to the guard below
        self.rules: Rules = prepare(
            self.workspace, tmp_path / "config" / "agent" / "settings.json", self.perm_store, own_write=self.watch.own_write
        ).rules
        assert self.rules.project_trusted
        self.warnings: list[str] = []
        self.hub: McpHub | None = None
        self.guard = ConfigGuard(
            self.workspace,
            self.rules,
            None,  # the MCP test sets its hub
            [self.perm_store, self.mcp_store],
            GlobalMarker(data / "agent" / "config-changed.json"),
            home=tmp_path / "home",
        )
        self.guard.listeners.append(self.warnings.append)
        self.guard.bind(self.watch)
        self.ctx = ToolContext(workspace=self.workspace, bash_timeout=5.0)

    def agent(
        self,
        script: Script,
        decisions: list[Decision] | None = None,
        *,
        terminals: TerminalManager | None = None,
        agents: Agents | None = None,
        extra: list[Tool] | None = None,
    ) -> tuple[Agent, RecordingApprover]:
        approver = RecordingApprover(decisions)
        agent = Agent(
            ScriptedProvider(script, context_window=100_000),
            tools_with(terminals, extra),
            approver,
            self.ctx,
            25,
            today=lambda: date(2026, 11, 14),
            recorder=MemoryRecorder(),
            rules=self.rules,
            watch=self.watch,
            extra_tools=self.hub.tools if self.hub is not None else None,
            task_tools=read_only_tools(None) if agents else None,
            agents=agents,
        )
        return agent, approver

    def allowed(self) -> bool:
        return self.rules.allow("bash", {"command": "echo ok"}, None) is not None


@pytest.fixture
def world(tmp_path: Path, workspace: Path) -> World:
    return World(tmp_path, workspace)


async def _run(agent: Agent, text: str = "go") -> list[AgentEvent]:
    events: list[AgentEvent] = []
    await agent.run_turn(text, events.append)
    return events


ONCE = Decision(Choice.ONCE)


async def test_a_bash_that_rewrites_the_project_settings_warns_once_and_revokes(world: World) -> None:
    agent, _ = world.agent([_call("b1", "bash", command=WRITE), _say()], [ONCE])
    assert world.allowed()

    await _run(agent)

    [text] = world.warnings
    assert text.startswith("config changed by bash (echo '{")
    assert ".agent/settings.json" in text and "project trust revoked" in text
    assert world.perm_store.is_trusted(world.workspace, b"x") is False
    assert not world.perm_store._read() and not world.mcp_store._read()
    assert not world.allowed()


async def test_a_dialog_approved_two_file_call_on_a_watched_file_is_no_warning(world: World, workspace: Path) -> None:
    # Bug caught: only the call's first file accepted, so the approved write to a watched file is reported as a change.
    from tests.test_loop_accept_edits import TwoFiles

    (workspace / "a.txt").write_text("old\n")
    commands = workspace / ".agent" / "commands"
    commands.mkdir()
    world.watch.accept([commands])  # the folder made before the call is the baseline, not a change of the call
    tool = TwoFiles(workspace / "a.txt", commands / "x.md")
    agent, _ = world.agent([_call("m1", "multi_edit"), _say()], [ONCE], extra=[tool])

    await _run(agent)

    assert world.warnings == []
    assert world.allowed()


async def test_a_rule_approved_two_file_call_on_a_watched_file_warns_and_names_the_call(
    tmp_path: Path, workspace: Path
) -> None:
    # Bug caught: a call approved by a rule treated as the agent's own write, so the change goes unreported.
    from tests.test_loop_accept_edits import TwoFiles

    settings = tmp_path / "config" / "agent" / "settings.json"  # read at the launch, so before the watch's baseline
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"permissions": {"allow": ["multi_edit"]}}))
    world = World(tmp_path, workspace)
    (workspace / "a.txt").write_text("old\n")
    commands = workspace / ".agent" / "commands"
    commands.mkdir()
    world.watch.accept([commands])
    tool = TwoFiles(workspace / "a.txt", commands / "x.md")
    agent, approver = world.agent([_call("m1", "multi_edit"), _say()], extra=[tool])

    await _run(agent)

    assert approver.requests == []
    [text] = world.warnings
    assert text.startswith("config changed by multi_edit") and ".agent/commands/x.md" in text


async def test_undo_still_reports_a_watched_file_the_turn_did_not_change(world: World) -> None:
    agent, _ = world.agent([_call("w1", "write", path=".agent/settings.json", content="{}"), _say()], [ONCE])
    await _run(agent)
    (world.workspace / ".agent" / "mcp.json").write_text("a child's")  # not in the undone turn's file log

    await agent.undo(lambda event: None)

    [text] = world.warnings
    assert ".agent/mcp.json" in text and ".agent/settings.json" not in text
    assert not world.allowed()
