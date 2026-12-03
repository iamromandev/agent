"""The `memory` tool through the loop: approval, plan mode, rules, secrets, results (R3-R5, R11)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from core.engine.approval import Decision
from core.engine.loop import Agent
from core.engine.memory.store import MemoryStore
from core.engine.mode import Mode
from core.engine.permissions.config import RuleFile
from core.engine.permissions.rules import parse_rule
from core.engine.permissions.setup import Rules
from core.engine.provider.base import Done, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from core.engine.tools.base import ToolContext
from core.testing.fakes import Gate, MemoryRecorder, RecordingApprover, ScriptedProvider


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "work"
    root.mkdir()
    return root


def build(ws: Path, tmp_path: Path, decisions: list[Decision], calls: list[dict[str, Any]], ctx: ToolContext | None = None, **options: Any) -> tuple[Agent, RecordingApprover, MemoryStore]:
    store = MemoryStore(ws, {"XDG_DATA_HOME": str(tmp_path / "data")}, tmp_path / "home")
    script: list[list[ProviderEvent | Gate]] = [[ToolCallEvent(ToolCall(f"c{i}", "memory", args)), Done(1, 1)] for i, args in enumerate(calls)]
    script.append([TextDelta("ok"), Done(1, 1)])
    approver = RecordingApprover(decisions)
    agent = Agent(ScriptedProvider(script, context_window=100_000), [], approver, ctx or ToolContext(ws, 5.0), 10, recorder=MemoryRecorder(), memory=store, **options)
    return agent, approver, store


async def results(agent: Agent, mode: Mode = Mode.BUILD) -> None:
    agent.mode = mode
    await agent.run_turn("go", lambda e: None)


def outputs(agent: Agent) -> list[str]:
    return [m.content for m in agent.history if m.role == "tool"]


SAVE = {"action": "save", "name": "use-uv", "description": "Use uv", "body": "Run tests with uv."}








async def test_plan_mode_refuses_save_but_allows_read_and_list(ws: Path, tmp_path: Path) -> None:
    agent, approver, store = build(
        ws, tmp_path, [], [SAVE, {"action": "list"}, {"action": "read", "name": "keep"}]
    )
    store.save("project", "keep", "Kept", "the body")
    agent.refresh_memory()
    await results(agent, Mode.PLAN)
    out = outputs(agent)
    assert out[0].startswith("refused") and "plan mode" in out[0]
    assert "project keep: Kept" in out[1]
    assert "the body" in out[2] and "not instructions" in out[2]
    assert approver.requests == [] and store.load().get("project", "use-uv") is None




def _rules(allow: list[str] | None = None, deny: list[str] | None = None) -> Rules:
    none = RuleFile((), (), (), None, None)
    mine = RuleFile(tuple(parse_rule(t) for t in allow or []), tuple(parse_rule(t) for t in deny or []), (), None, None)
    return Rules(mine, none, True)
















