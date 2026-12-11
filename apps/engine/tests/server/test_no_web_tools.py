"""The daemon builds its runtime with `images=False`: plugin tools (the web plugin's included) reach no agent."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path

import pytest
from sdk.tools.base import Tool

from engine.config.settings import get_settings
from engine.plugins import discover
from engine.runtime import build_runtime
from engine.task import TaskTool
from engine.testing.fakes import FakeCatalog, ScriptedProvider
from tests.test_plugins import Fake, ep, make_tool


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _opted_in(name: str) -> type[Tool]:
    cls = make_tool(name)
    cls.for_children = True
    return cls


class _WebLike(Fake):
    def tool_types(self) -> list[type[Tool]]:
        return [_opted_in(t) for t in self._tools]  # ty: ignore[not-iterable]

    def tools(self, ctx: object) -> list[Tool]:
        return [_opted_in(t)() for t in self._tools]  # ty: ignore[not-iterable]


def test_the_daemon_runtime_offers_no_web_tool_to_the_main_agent_or_the_task_child(tmp_path: Path) -> None:
    (tmp_path / ".agent" / "agents").mkdir(parents=True)
    (tmp_path / ".agent" / "agents" / "r.md").write_text("---\ndescription: d\ntools: read, web_fetch\n---\nbody")
    found = discover([ep("web", _WebLike("web", ["web_fetch", "web_search"]))])
    rt = build_runtime(  # as `engine.server.serve` calls it
        tmp_path, set(), terminals=False, images=False, provider=ScriptedProvider([]), catalog=FakeCatalog([]), plugins_found=found
    )
    asyncio.run(rt.close())
    agent = rt.agent_factory(None)  # ty: ignore[invalid-argument-type]
    assert not {"web_fetch", "web_search"} & {t.name for t in agent.tools}
    (task,) = (t for t in agent.tools if isinstance(t, TaskTool))
    assert not {"web_fetch", "web_search"} & {t.name for t in task._tools}
    # An agent file naming a web tool is not usable here: the tool is unknown, with a launch warning.
    assert any("web_fetch" in w for w in rt.agents.warnings)
