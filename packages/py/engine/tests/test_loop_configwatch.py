"""The config watch around tool calls and turns: a change a command made is seen, a change the agent made is not."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pytest
from sdk.provider import Done, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from sdk.tools.base import Tool, ToolContext

from engine.agents.loader import Agents
from engine.approval import Choice, Decision
from engine.configguard import ConfigGuard, GlobalMarker
from engine.configwatch import ConfigWatch, WatchedSet
from engine.events import AgentEvent
from engine.loop import Agent
from engine.mcp.hub import McpHub
from engine.mcp.trust import TrustStore
from engine.permissions.config import project_settings_path
from engine.permissions.setup import Rules, prepare
from engine.terminal.manager import TerminalManager
from engine.testing.fakes import Gate, MemoryRecorder, RecordingApprover, ScriptedProvider
from engine.tools import read_only_tools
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


class FakeLsp:
    """The language-server hub's side of a reaction: its names with their sources, and what was withdrawn."""

    def __init__(self) -> None:
        self.withdrawn: list[tuple[list[str], str]] = []

    def sources(self) -> dict[str, str]:
        return {"mine": "project", "theirs": "global", "ty": "builtin"}

    def withdraw(self, names: Sequence[str], reason: str) -> None:
        self.withdrawn.append((list(names), reason))


class FakeInstructions:
    """The instruction URLs' side of a reaction: it holds fetched project text until told to drop it."""

    def __init__(self) -> None:
        self.dropped = 0

    def drop_project(self) -> bool:
        self.dropped += 1
        return True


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
        self.lsp = FakeLsp()
        self.instructions = FakeInstructions()
        self.guard = ConfigGuard(
            self.workspace,
            self.rules,
            None,  # the MCP test sets its hub
            [self.perm_store, self.mcp_store],
            GlobalMarker(data / "agent" / "config-changed.json"),
            home=tmp_path / "home",
            lsp=self.lsp,
            instruction_sources=self.instructions,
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


@pytest.mark.parametrize("which", ["project", "global"])
async def test_a_bash_that_rewrites_the_project_settings_warns_once_and_revokes(world: World, which: str) -> None:
    # Bug caught: a settings change that leaves the language servers of that file (or of the other one) running.
    if which == "global":
        target = world.tmp / "config" / "agent" / "settings.json"
        target.parent.mkdir(parents=True)
        target.write_text("{}")
        world.watch.accept([target])
        command = f"echo '{{\"permissions\": {{\"allow\": [\"bash(curl *)\"]}}}}' > {target}"
    else:
        command = WRITE
    agent, _ = world.agent([_call("b1", "bash", command=command), _say()], [ONCE])
    assert world.allowed()

    await _run(agent)

    [text] = world.warnings
    assert text.startswith("config changed by bash (echo '{")
    stopped = [(["theirs"], "config changed")] if which == "global" else [(["mine"], "config changed")]  # never the built-in
    assert "LSP servers stopped" in text and world.lsp.withdrawn == stopped
    # the project's fetched instruction URLs go with its trust (a global change leaves them)
    assert world.instructions.dropped == (which == "project") and ("instruction URLs dropped" in text) is (which == "project")
    if which == "project":
        assert ".agent/settings.json" in text and "project trust revoked" in text
        assert world.perm_store.is_trusted(world.workspace, b"x") is False
        assert not world.perm_store._read() and not world.mcp_store._read()
        assert not world.allowed()


@pytest.mark.parametrize("by_rule", [False, True])
async def test_a_two_file_call_on_a_watched_file_is_no_warning_when_approved_by_dialog_and_warns_when_by_rule(
    tmp_path: Path, workspace: Path, by_rule: bool
) -> None:
    # Bug caught: only the call's first file accepted, so the approved write to a watched file is reported as a change;
    # or a call approved by a rule treated as the agent's own write, so the change goes unreported.
    from tests.test_loop_accept_edits import TwoFiles

    if by_rule:
        settings = tmp_path / "config" / "agent" / "settings.json"  # read at the launch, so before the watch's baseline
        settings.parent.mkdir(parents=True)
        settings.write_text(json.dumps({"permissions": {"allow": ["multi_edit"]}}))
    world = World(tmp_path, workspace)
    (workspace / "a.txt").write_text("old\n")
    commands = workspace / ".agent" / "commands"
    commands.mkdir()
    world.watch.accept([commands])  # the folder made before the call is the baseline, not a change of the call
    tool = TwoFiles(workspace / "a.txt", commands / "x.md")
    agent, approver = world.agent([_call("m1", "multi_edit"), _say()], None if by_rule else [ONCE], extra=[tool])

    await _run(agent)

    if by_rule:
        assert approver.requests == []
        [text] = world.warnings
        assert text.startswith("config changed by multi_edit") and ".agent/commands/x.md" in text
    else:
        assert world.warnings == []
        assert world.allowed()
