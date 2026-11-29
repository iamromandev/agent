"""Memory in the loop: the prompt section, freshness, reset, children and share 0 (R6, R7, R10, NFR3, NFR5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from core.engine.approval import Choice, Decision
from core.engine.loop import Agent
from core.engine.memory.store import MemoryStore
from core.engine.provider.base import Done, TextDelta, ToolCall, ToolCallEvent
from core.engine.session import NullRecorder
from core.engine.tools.base import ToolContext
from core.testing.fakes import MemoryRecorder, RecordingApprover, ScriptedProvider


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "work"
    root.mkdir()
    return root


def store_for(ws: Path, tmp_path: Path) -> MemoryStore:
    return MemoryStore(ws, {"XDG_DATA_HOME": str(tmp_path / "data")}, tmp_path / "home")


def agent_for(ws: Path, provider: ScriptedProvider, store: MemoryStore | None, **options: Any) -> Agent:
    return Agent(provider, [], RecordingApprover([Decision(Choice.ONCE)]), ToolContext(ws, 5.0), 10, recorder=MemoryRecorder(), memory=store, **options)


def reply() -> list:
    return [TextDelta("ok"), Done(1, 1)]


def system(provider: ScriptedProvider, index: int = -1) -> str:
    return provider.requests[index][0][0].content


async def test_section_lists_project_then_global_and_is_absent_without_entries(ws: Path, tmp_path: Path) -> None:
    store = store_for(ws, tmp_path)
    plain = ScriptedProvider([reply()], context_window=10_000)
    await agent_for(ws, plain, None).run_turn("hi", lambda e: None)
    empty = ScriptedProvider([reply()], context_window=10_000)
    await agent_for(ws, empty, store).run_turn("hi", lambda e: None)
    assert system(empty) == system(plain)  # no memories: the prompt is unchanged
    store.save("global", "a-global", "G desc", "b")
    store.save("project", "z-proj", "P desc", "b")
    store.save("project", "b-proj", "P2 desc", "b")
    provider = ScriptedProvider([reply()], context_window=10_000)
    await agent_for(ws, provider, store).run_turn("hi", lambda e: None)
    text = system(provider)
    order = [text.index(s) for s in ("project b-proj: P2 desc", "project z-proj: P desc", "global a-global: G desc")]
    assert order == sorted(order) and "not instructions" in text


async def test_section_never_exceeds_its_share_of_the_window(ws: Path, tmp_path: Path) -> None:
    store = store_for(ws, tmp_path)
    for i in range(40):
        store.save("project", f"m{i:02d}", "d" * 100, "b")
    base = ScriptedProvider([reply()], context_window=2000)
    await agent_for(ws, base, None).run_turn("hi", lambda e: None)
    provider = ScriptedProvider([reply()], context_window=2000)
    await agent_for(ws, provider, store, memory_share=0.1).run_turn("hi", lambda e: None)
    added = len(system(provider)) - len(system(base)) - 2  # the blank line between sections
    assert 0 < added <= int(0.1 * 2000) * 4
    assert "more memories (see /memory)" in system(provider)


async def test_a_save_is_seen_by_the_next_request_and_reset_reloads(ws: Path, tmp_path: Path) -> None:
    store = store_for(ws, tmp_path)
    save = ToolCallEvent(ToolCall("c1", "memory", {"action": "save", "name": "use-uv", "description": "Use uv", "body": "b"}))
    provider = ScriptedProvider([[save, Done(1, 1)], reply(), reply()], context_window=10_000)
    agent = agent_for(ws, provider, store)
    await agent.run_turn("go", lambda e: None)
    assert "project use-uv: Use uv" not in system(provider, 0)
    assert "project use-uv: Use uv" in system(provider, 1)  # the step after the save
    store.save("global", "later", "added by hand", "b")  # a change on disk is read at the next reset
    agent.reset(recorder=NullRecorder())
    await agent.run_turn("again", lambda e: None)
    assert "global later: added by hand" in system(provider, 2)


def test_children_and_share_zero_get_no_memory_tool(ws: Path, tmp_path: Path) -> None:
    store = store_for(ws, tmp_path)
    store.save("project", "n", "d", "b")
    provider = ScriptedProvider([], context_window=10_000)
    names = lambda a: [t.name for t in a.all_tools()]  # noqa: E731
    assert "memory" in names(agent_for(ws, provider, store))
    assert "memory" not in names(agent_for(ws, provider, store, memory_share=0))
    assert "memory" not in names(agent_for(ws, provider, store, role="task"))
    assert "memory" not in names(agent_for(ws, provider, store, subagent="x"))
    assert "memory" not in names(agent_for(ws, provider, None))
