"""How a run wires the built-in memory: the main agent only (and only where asked), the index in its prompt, the reset,
and the config watch's area for the two memory folders."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from engine.config.settings import get_settings
from engine.configwatch import Cause
from engine.instructions import Instructions
from engine.mode import Mode
from engine.runtime import Runtime, build_runtime
from engine.task import TaskTool
from engine.testing.fakes import FakeCatalog, MemoryRecorder, ScriptedProvider


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("AGENT_MEMORY_SHARE", raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _build(ws: Path, **kwargs: object) -> Runtime:
    return build_runtime(ws, {"memory", "help"}, terminals=False, provider=ScriptedProvider([], context_window=100_000), catalog=FakeCatalog([]), plugins_found=[], **kwargs)  # ty: ignore[invalid-argument-type]


def test_memory_is_the_main_agents_when_asked_and_a_command_that_changes_it_is_held_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: the tool offered to a child, a custom agent or `agent run`; memory on with a share of 0; the index
    # missing from (or misplaced in) the main prompt; the folders not watched, a write of its own that warns, or a
    # command's change that is not held out and not said together with an engine change.
    ws = tmp_path / "ws"
    (ws / ".agent" / "agents").mkdir(parents=True)
    (ws / ".agent" / "agents" / "r.md").write_text("---\ndescription: d\ntools: read, memory\n---\nbody")
    (ws / ".agent" / "commands").mkdir()
    (ws / ".agent" / "commands" / "memory.md").write_text("Say hi")
    rt = _build(ws)  # `agent run`: no memory
    assert rt.memory is None and "memory" not in {t.name for t in rt.agent_factory(None).tools}  # ty: ignore[invalid-argument-type]
    asyncio.run(rt.close())
    assert "memory" in rt.commands.by_name  # off: the name is free for a custom command
    monkeypatch.setenv("AGENT_MEMORY_SHARE", "0")
    rt = _build(ws, memory=True)
    assert rt.memory is None and "memory" not in {t.name for t in rt.agent_factory(None).tools}  # ty: ignore[invalid-argument-type]
    asyncio.run(rt.close())
    monkeypatch.delenv("AGENT_MEMORY_SHARE")
    rt = _build(ws, memory=True)
    try:
        assert rt.memory is not None and rt.memory.store is not None and "memory" not in rt.commands.by_name
        assert any("memory" in w and "r.md" in w for w in rt.agents.warnings)  # a custom agent cannot list it
        agent = rt.agent_factory(None)  # ty: ignore[invalid-argument-type]
        (task,) = (t for t in agent.tools if isinstance(t, TaskTool))
        assert "memory" in {t.name for t in agent.tools} and "memory" not in {t.name for t in task._tools}
        store = rt.memory.store
        folders = set(rt.config_watch.watched.owners)
        assert folders == set(rt.memory.watch_folders()) and all(rt.config_watch.watched.area_of(f) == "memory" for f in folders)
        assert len(rt.warnings) == 1 and "tool 'memory' is not allowed in an agent" in rt.warnings[0]  # nothing else is said
        told: list[str] = []
        rt.config_guard.listeners.append(told.append)
        with rt.config_watch.own_write([store.project_dir / "use-uv.md"]):  # the store's own write: no warning
            store.save("project", "use-uv", "Use uv", "Run tests with uv.")
        store.save("global", "terse", "Short", "Be brief.")  # not through own_write: a command's change
        assert rt.config_watch.check(Cause.tool("bash", "./x.sh")) is not None
        assert told and told[-1].startswith("memory changed by ") and "global terse" in told[-1]
        assert store.held_snapshot() == {("global", "terse")} and not rt.permissions.rules.revoked
        agent.reset(recorder=MemoryRecorder())  # reloads the folders: the held entry stays out of the index, the saved one is in it
        prompt = agent._system(Mode.BUILD, Instructions("", (), None)).content
        assert "project use-uv: Use uv" in prompt and "terse" not in prompt
        def broken() -> None:
            raise OSError("no folder")

        with monkeypatch.context() as patch:
            patch.setattr(rt.memory, "reload", broken)
            agent.reset(recorder=MemoryRecorder())  # the reset completes; the failure is one warning
        assert rt.memory.take_warnings() == ["memory failed: OSError: no folder"]
        (ws / ".agent" / "settings.json").write_text(json.dumps({"permissions": {"allow": ["bash"]}}))
        (store.global_dir / "later.md").write_text("---\nname: later\ndescription: d\n---\nb")
        rt.config_watch.check(Cause.tool("bash", "./y.sh"))
        assert told[-1].startswith("config changed by bash (./y.sh)") and "project trust revoked" in told[-1]
        assert told[-1].endswith("changed memories are left out until the next launch")  # joined to the engine's reaction
        assert rt.permissions.rules.revoked and ("global", "later") in store.held_snapshot()
    finally:
        asyncio.run(rt.close())
