"""The repo map in the loop: section, once per turn, signals, children and share 0 (R3, R5, R9, NFR5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from core.engine.approval import Choice, Decision
from core.engine.guardrails.setup import Guardrails
from core.engine.loop import Agent
from core.engine.provider.base import Done, TextDelta, ToolCall, ToolCallEvent
from core.engine.repomap.map import HEADER, RepoMap
from core.engine.session import NullRecorder
from core.engine.tools.base import ToolContext
from core.testing.fakes import MemoryRecorder, RecordingApprover, ScriptedProvider


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "work"
    root.mkdir()
    (root / "a.py").write_text("def alpha(): ...\n")
    (root / "b.py").write_text("def beta(): ...\n")
    return root


def mapped(ws: Path) -> RepoMap:
    rm = RepoMap(ws, Guardrails.off(ws))
    rm.build(["a.py", "b.py"])
    return rm


def agent_for(ws: Path, provider: ScriptedProvider, rm: RepoMap | None, **options: Any) -> Agent:
    return Agent(provider, [], RecordingApprover([Decision(Choice.ONCE)]), ToolContext(ws, 5.0), 10, recorder=MemoryRecorder(), repomap=rm, **options)


def reply() -> list:
    return [TextDelta("ok"), Done(1, 1)]


def system(provider: ScriptedProvider, index: int = -1) -> str:
    return provider.requests[index][0][0].content


async def test_section_is_in_the_prompt_and_absent_when_off(ws: Path) -> None:
    plain = ScriptedProvider([reply()], context_window=10_000)
    await agent_for(ws, plain, None).run_turn("hi", lambda e: None)
    on = ScriptedProvider([reply()], context_window=10_000)
    await agent_for(ws, on, mapped(ws)).run_turn("hi", lambda e: None)
    assert HEADER in system(on) and "def alpha()" in system(on)
    off = ScriptedProvider([reply()], context_window=10_000)
    await agent_for(ws, off, mapped(ws), repomap_share=0).run_turn("hi", lambda e: None)
    assert system(off) == system(plain)  # NFR5: unchanged when off


async def test_children_get_no_map(ws: Path) -> None:
    for options in ({"role": "task"}, {"subagent": "x"}):
        provider = ScriptedProvider([reply()], context_window=10_000)
        await agent_for(ws, provider, mapped(ws), **options).run_turn("hi", lambda e: None)
        assert HEADER not in system(provider)


async def test_map_is_rendered_once_per_turn_even_when_files_change(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rm = mapped(ws)
    call = ToolCallEvent(ToolCall("c1", "nope", {}))
    provider = ScriptedProvider([[call, Done(1, 1)], reply()], context_window=10_000)
    real = provider.stream

    def rebuild_between(messages, tools):
        if provider.requests:  # before the second request
            (ws / "a.py").write_text("def changed_name(): ...\n")
            rm.build(["a.py", "b.py"])
        return real(messages, tools)

    monkeypatch.setattr(provider, "stream", rebuild_between)
    await agent_for(ws, provider, rm).run_turn("go", lambda e: None)
    assert system(provider, 0) == system(provider, 1)
    assert "changed_name" not in system(provider, 1)


async def test_touched_file_rises_and_reset_clears(ws: Path) -> None:
    rm = mapped(ws)
    provider = ScriptedProvider([[ToolCallEvent(ToolCall("c1", "read", {"path": "b.py"})), Done(1, 1)], reply(), reply(), reply()], context_window=10_000)
    agent = agent_for(ws, provider, rm)
    await agent.run_turn("go", lambda e: None)
    await agent.run_turn("again", lambda e: None)
    text = system(provider)
    assert text.index("b.py") < text.index("a.py")
    agent.reset(recorder=NullRecorder())
    await agent.run_turn("fresh", lambda e: None)
    text = system(provider)
    assert text.index("a.py") < text.index("b.py")


async def test_map_is_stable_across_turns_until_a_mention_or_a_content_change(ws: Path) -> None:
    rm = mapped(ws)
    provider = ScriptedProvider([reply(), reply(), reply(), reply(), reply()], context_window=10_000)
    agent = agent_for(ws, provider, rm)
    await agent.run_turn("tell me about beta", lambda e: None)
    await agent.run_turn("now alpha please", lambda e: None)
    assert system(provider, 0) == system(provider, 1)
    rm.build(["a.py", "b.py"])  # a rebuild that finds the same content
    await agent.run_turn("and more words", lambda e: None)
    assert system(provider, 1) == system(provider, 2)
    await agent.run_turn("look at b.py", lambda e: None)
    text = system(provider, 3)
    assert text != system(provider, 2) and text.index("b.py") < text.index("a.py")
    (ws / "a.py").write_text("def gamma(): ...\n")
    rm.build(["a.py", "b.py"])
    await agent.run_turn("nothing new", lambda e: None)
    assert "gamma" in system(provider, 4)
