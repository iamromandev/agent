"""`Agent(confine=folder)`: a `tasks` child's write and edit inside its own folder run without the dialog."""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

import pytest
from core.engine.approval import Choice, Decision
from core.engine.loop import Agent
from core.engine.mcp.trust import TrustStore
from core.engine.mode import Mode
from core.engine.permissions.setup import Rules, prepare
from core.engine.provider.base import Done, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from core.engine.tools import default_tools
from core.engine.tools.base import Prepared, ToolContext, ToolResult
from core.testing.fakes import Gate, MemoryRecorder, RecordingApprover, ScriptedProvider

DENY = Decision(Choice.DENY)


def _call(call_id: str, name: str, /, **args: object) -> list[ProviderEvent | Gate]:
    return [ToolCallEvent(ToolCall(call_id, name, dict(args))), Done(10, 5)]


def _done() -> list[ProviderEvent | Gate]:
    return [TextDelta("done"), Done(1, 1)]


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    path = tmp_path / "copy"
    path.mkdir()
    return path.resolve()


@pytest.fixture
def real(tmp_path: Path) -> Path:
    path = tmp_path / "real"
    path.mkdir()
    return path.resolve()


async def _run(
    folder: Path,
    script: list[list[ProviderEvent | Gate]],
    decisions: list[Decision] | None = None,
    rules: Rules | None = None,
    confine: Path | None = None,
) -> tuple[Agent, RecordingApprover]:
    approver = RecordingApprover(decisions)
    agent = Agent(
        ScriptedProvider(script, context_window=100_000),
        default_tools(),
        approver,
        ToolContext(workspace=folder, bash_timeout=5.0),
        25,
        today=lambda: date(2026, 11, 14),
        recorder=MemoryRecorder(),
        rules=rules,
        confine=confine or folder,
    )
    agent.set_mode(Mode.BUILD)
    await agent.run_turn("go", lambda e: None)
    return agent, approver


async def test_write_and_edit_inside_the_folder_run_without_a_dialog(folder: Path) -> None:
    (folder / "a.txt").write_text("old\n")
    script = [
        _call("c1", "write", path="sub/new.txt", content="x\n"),
        _call("c2", "edit", path="a.txt", old_string="old", new_string="new"),
        _done(),
    ]

    _, approver = await _run(folder, script)

    assert approver.requests == []
    assert (folder / "sub" / "new.txt").read_text() == "x\n"
    assert (folder / "a.txt").read_text() == "new\n"


async def test_writes_that_leave_the_folder_are_never_accepted_silently(folder: Path, real: Path) -> None:
    (folder / "link").symlink_to(real, target_is_directory=True)
    script = [
        _call("c1", "write", path="../real/one.txt", content="1"),
        _call("c2", "write", path=str(real / "two.txt"), content="2"),
        _call("c3", "write", path="link/three.txt", content="3"),
        _done(),
    ]

    agent, _ = await _run(folder, script, [DENY, DENY, DENY])  # the tools refuse them, or the dialog is asked

    assert list(real.iterdir()) == []
    assert sum(m.role == "tool" for m in agent.history) == 3


async def test_a_deny_rule_still_stops_a_write_inside_the_folder(folder: Path) -> None:
    settings = folder.parent / "config" / "settings.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"permissions": {"deny": ["write"]}}))
    rules = prepare(folder, settings, TrustStore(folder.parent / "data" / "trust.json")).rules
    agent, approver = await _run(folder, [_call("c1", "write", path="a.txt", content="x"), _done()], rules=rules)

    assert approver.requests == []
    assert not (folder / "a.txt").exists()
    assert "denied by rule" in next(m.content for m in agent.history if m.role == "tool")


async def test_a_protected_path_inside_the_folder_is_still_refused(folder: Path) -> None:
    agent, approver = await _run(folder, [_call("c1", "write", path=".env", content="x"), _done()])

    assert approver.requests == []
    assert not (folder / ".env").exists()
    assert "protected path" in next(m.content for m in agent.history if m.role == "tool")


async def test_a_hard_link_to_a_file_outside_the_folder_still_asks(folder: Path, real: Path) -> None:
    (real / "x.txt").write_text("outside\n")
    os.link(real / "x.txt", folder / "alias.txt")  # the tools see a file inside the copy: only `_confined` knows better

    agent, approver = await _run(folder, [_call("c1", "write", path="alias.txt", content="no"), _done()], [DENY])

    assert len(approver.requests) == 1
    assert (real / "x.txt").read_text() == "outside\n"
    assert "denied" in next(m.content for m in agent.history if m.role == "tool").lower()


async def test_a_write_inside_the_workspace_but_outside_the_confine_folder_asks(folder: Path) -> None:
    inner = folder / "inner"
    inner.mkdir()
    script = [
        _call("c1", "write", path="inner/ok.txt", content="1"),
        _call("c2", "write", path="other.txt", content="2"),
        _done(),
    ]

    _, approver = await _run(folder, script, [DENY], confine=inner)

    assert [r.label for r in approver.requests] == ["write other.txt"]
    assert (inner / "ok.txt").read_text() == "1"
    assert not (folder / "other.txt").exists()


async def test_the_agent_settings_file_inside_the_folder_asks_without_always(folder: Path) -> None:
    script = [_call("c1", "write", path=".agent/settings.json", content="{}"), _done()]

    _, approver = await _run(folder, script, [DENY])

    assert len(approver.requests) == 1
    assert approver.requests[0].allow_always is False
    assert not (folder / ".agent" / "settings.json").exists()


async def test_plan_mode_never_confines_a_write(folder: Path) -> None:
    async def run() -> ToolResult:  # pragma: no cover
        raise AssertionError

    agent = Agent(
        ScriptedProvider([], context_window=100_000),
        default_tools(),
        RecordingApprover(),
        ToolContext(workspace=folder, bash_timeout=5.0),
        25,
        today=lambda: date(2026, 11, 14),
        recorder=MemoryRecorder(),
        confine=folder,
    )
    write = next(t for t in agent.tools if t.name == "write")
    prepared = Prepared(None, run, folder / "a.txt")

    assert agent._confined(write, prepared, Mode.BUILD) is True
    assert agent._confined(write, prepared, Mode.PLAN) is False


@pytest.mark.parametrize("path", [".git/hooks/pre-commit", "sub/.GIT/config", ".venv/bin/python", "a/.Venv/x"])
async def test_a_git_or_venv_path_inside_the_folder_asks(folder: Path, path: str) -> None:
    agent, approver = await _run(folder, [_call("c1", "write", path=path, content="x"), _done()], [DENY])

    assert len(approver.requests) == 1
    assert not (folder / path).exists()
    assert "denied" in next(m.content for m in agent.history if m.role == "tool").lower()
