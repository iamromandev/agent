"""The `memory` tool through the loop: approval, plan mode, rules, secrets, results (R3-R5, R11)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest
from core.engine.approval import Choice, Decision
from core.engine.guardrails.redact import Redactor
from core.engine.guardrails.setup import Guardrails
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


async def test_save_asks_shows_the_entry_and_writes_it(ws: Path, tmp_path: Path) -> None:
    agent, approver, store = build(ws, tmp_path, [Decision(Choice.ONCE)], [SAVE])
    await agent.run_turn("go", lambda e: None)
    preview = approver.requests[0].preview
    assert preview is not None
    assert all(t in preview.body for t in ("save", "project", "use-uv", "Use uv", "Run tests with uv."))
    assert "[replaces the existing memory]" not in preview.body
    assert outputs(agent)[0].startswith("saved project use-uv")
    assert store.load().get("project", "use-uv") is not None


async def test_saving_over_an_existing_name_says_so_in_the_dialog(ws: Path, tmp_path: Path) -> None:
    agent, approver, store = build(ws, tmp_path, [Decision(Choice.ONCE)], [SAVE])
    store.save("project", "use-uv", "old", "old")
    await agent.run_turn("go", lambda e: None)
    assert approver.requests[0].preview is not None and "[replaces the existing memory]" in approver.requests[0].preview.body


async def test_accept_edits_mode_still_asks(ws: Path, tmp_path: Path) -> None:
    agent, approver, _ = build(ws, tmp_path, [Decision(Choice.DENY)], [SAVE])
    agent.mode = Mode.EDITS
    await agent.run_turn("go", lambda e: None)
    assert len(approver.requests) == 1 and outputs(agent)[0].startswith("User denied")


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


async def test_deny_rule_refuses_and_allow_rule_skips_the_dialog(ws: Path, tmp_path: Path) -> None:
    agent, approver, store = build(ws, tmp_path, [], [SAVE], rules=_rules(allow=["memory(save:project:use-uv)"]))
    await agent.run_turn("go", lambda e: None)
    assert approver.requests == [] and store.load().get("project", "use-uv") is not None
    agent2, _, store2 = build(ws, tmp_path / "b", [], [SAVE], rules=_rules(deny=["memory(save:project:use-uv)"]))
    await agent2.run_turn("go", lambda e: None)
    assert outputs(agent2)[0].startswith("denied by rule") and store2.load().entries == ()


def _rules(allow: list[str] | None = None, deny: list[str] | None = None) -> Rules:
    none = RuleFile((), (), (), None, None)
    mine = RuleFile(tuple(parse_rule(t) for t in allow or []), tuple(parse_rule(t) for t in deny or []), (), None, None)
    return Rules(mine, none, True)


async def test_a_token_is_refused_and_nothing_is_written(ws: Path, tmp_path: Path) -> None:
    secret = {"action": "save", "name": "tok", "description": "d", "body": "key ghp_" + "a" * 36}
    agent, approver, store = build(ws, tmp_path, [], [secret])
    await agent.run_turn("go", lambda e: None)
    assert outputs(agent)[0].startswith("memory not saved: it contains a secret (github-token)")
    assert approver.requests == [] and store.load().entries == ()


async def test_unknown_name_lists_the_valid_ones_and_bad_args_are_invalid(ws: Path, tmp_path: Path) -> None:
    agent, _, store = build(ws, tmp_path, [], [{"action": "read", "name": "nope"}, {"action": "bogus"}, {"action": "save", "name": "x"}])
    store.save("project", "known", "d", "b")
    agent.refresh_memory()
    await agent.run_turn("go", lambda e: None)
    out = outputs(agent)
    assert "unknown memory" in out[0] or "Unknown memory" in out[0]
    assert "known" in out[0]
    assert out[1].startswith("memory:") and out[2].startswith("memory:")


async def test_delete_asks_removes_and_never_touches_the_undo_log(ws: Path, tmp_path: Path) -> None:
    agent, _, store = build(ws, tmp_path, [Decision(Choice.ONCE)], [{"action": "delete", "name": "n"}])
    store.save("project", "n", "d", "b")
    agent.refresh_memory()
    await agent.run_turn("go", lambda e: None)
    assert outputs(agent)[0].startswith("deleted project n") and store.load().entries == ()
    turn = agent.undo_log.peek()
    assert turn is None or (turn.changes == {} and turn.bash == 0)


async def test_a_secret_shaped_name_is_refused(ws: Path, tmp_path: Path) -> None:
    # Bug caught: only description and body were checked, so a key could be saved as the file name.
    call = {"action": "save", "name": "sk-" + "a1b2c3d4e5f6g7h8i9j0k1l2", "description": "d", "body": "b"}
    agent, approver, store = build(ws, tmp_path, [], [call])
    await agent.run_turn("go", lambda e: None)
    assert outputs(agent)[0].startswith("memory not saved: it contains a secret")
    assert approver.requests == [] and store.load().entries == ()


async def test_an_env_secret_with_an_odd_variable_name_is_refused(ws: Path, tmp_path: Path) -> None:
    # Bug caught: refusal depended on the placeholder matching `[redacted:env:[A-Za-z0-9_]+]`; `MY.TOKEN` does not.
    guard = dataclasses.replace(Guardrails.off(ws), redactor=Redactor({"MY.TOKEN": "s3cr3tvalue-xyz"}))
    call = {"action": "save", "name": "n", "description": "d", "body": "the token is s3cr3tvalue-xyz"}
    agent, approver, store = build(ws, tmp_path, [], [call], ctx=ToolContext(ws, 5.0, guard=guard))
    await agent.run_turn("go", lambda e: None)
    assert outputs(agent)[0].startswith("memory not saved: it contains a secret")
    assert approver.requests == [] and store.load().entries == ()


async def test_a_grant_covers_one_action_scope_and_name(ws: Path, tmp_path: Path) -> None:
    # Bug caught: a rule or "Always" on a name also covered delete and the other scope.
    save_global = {**SAVE, "scope": "global"}
    delete = {"action": "delete", "name": "use-uv"}
    agent, approver, _ = build(
        ws, tmp_path, [Decision(Choice.ONCE), Decision(Choice.ONCE)], [SAVE, save_global, delete],
        rules=_rules(allow=["memory(save:project:use-uv)"]),
    )
    await agent.run_turn("go", lambda e: None)
    assert [r.tool for r in approver.requests] == ["memory", "memory"]  # the global save and the delete still ask


async def test_always_saves_the_rule_text_with_action_scope_and_name(ws: Path, tmp_path: Path) -> None:
    from core.engine.permissions.rules import exact_rule_text

    assert exact_rule_text("memory", "save:project:use-uv") == "memory(save:project:use-uv)"
    agent, approver, _ = build(ws, tmp_path, [Decision(Choice.ALWAYS), Decision(Choice.ONCE)], [SAVE, {"action": "delete", "name": "use-uv"}])
    await agent.run_turn("go", lambda e: None)
    assert len(approver.requests) == 2  # Always on the save did not grant the delete


async def test_a_held_entry_is_not_readable_or_listed_and_a_save_says_it_replaces_it(ws: Path, tmp_path: Path) -> None:
    agent, approver, store = build(ws, tmp_path, [Decision(Choice.ONCE)], [{"action": "list"}, {"action": "read", "name": "use-uv"}, SAVE])
    store.save("project", "use-uv", "old", "old")
    agent.refresh_memory()
    store.held.add(("project", "use-uv"))
    await agent.run_turn("go", lambda e: None)
    out = outputs(agent)
    assert out[0] == "No memories." and out[1].startswith("Unknown memory")
    assert approver.requests[0].preview is not None and "held" in approver.requests[0].preview.body
    assert store.held == set()  # the save un-holds it
