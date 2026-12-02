"""Who gets `memory`: the app's main agent (images=True) with a share above 0, nobody else (R10)."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path

import pytest
from core.config.settings import get_settings
from core.engine.loop import Agent
from core.engine.provider.base import Done, TextDelta
from core.runtime import build_runtime
from core.testing.fakes import FakeCatalog, RecordingApprover, ScriptedProvider


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _agent(tmp_path: Path, *, images: bool) -> tuple[Agent, list[str]]:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    rt = build_runtime(ws, set(), terminals=False, provider=ScriptedProvider([]), catalog=FakeCatalog([]), images=images)
    agent = rt.agent_factory(RecordingApprover())
    asyncio.run(rt.close())
    return agent, list(rt.warnings)


def _names(agent: Agent) -> list[str]:
    return [t.name for t in agent.all_tools()]


def test_the_app_gets_memory_and_a_runtime_without_images_does_not(tmp_path: Path) -> None:
    assert "memory" in _names(_agent(tmp_path, images=True)[0])
    assert "memory" not in _names(_agent(tmp_path, images=False)[0])


def test_share_zero_turns_memory_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_MEMORY_SHARE", "0")
    get_settings.cache_clear()
    assert "memory" not in _names(_agent(tmp_path, images=True)[0])


def test_a_store_that_cannot_be_used_is_a_launch_warning_and_memory_is_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("XDG_DATA_HOME", str(ws / "data"))
    agent, warnings = _agent(tmp_path, images=True)
    assert "memory" not in _names(agent)
    assert any("memory" in w and "workspace" in w for w in warnings)


def test_the_app_agent_has_no_repo_map_in_its_prompt_or_tools(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.py").write_text("def f(): ...\n")
    provider = ScriptedProvider([[TextDelta("ok"), Done(1, 1)]])
    rt = build_runtime(ws, set(), terminals=False, provider=provider, catalog=FakeCatalog([]), images=True)
    agent = rt.agent_factory(RecordingApprover())
    asyncio.run(agent.run_turn("look at a.py", lambda event: None))
    asyncio.run(rt.close())

    messages, tool_names = provider.requests[0]
    assert not any("[repo map:" in m.content for m in messages if m.role == "system")
    assert "repo_map" not in tool_names
    # The map only had text after a TUI build, so the prompt check alone would pass with it back: check the wiring too.
    assert not hasattr(rt, "repomap")
    assert not any(hasattr(agent, name) for name in ("repomap", "repomap_share", "repomap_signals", "repomap_budget"))
