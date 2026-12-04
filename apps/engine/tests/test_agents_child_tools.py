"""Plugin tools that opt in with `for_children` can be named by custom agents and reach read-only children."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sdk.tools.base import Tool
from src.agents.loader import load_agents
from src.task import TaskTool
from src.tools import read_only_tools

from tests.test_plugins import make_tool


def _agent_file(ws: Path) -> None:
    folder = ws / ".agent" / "agents"
    folder.mkdir(parents=True)
    (folder / "a.md").write_text("---\ndescription: d\ntools: read, myplug\n---\nbody\n")


def test_loader_accepts_a_child_tool_name_only_when_given(tmp_path: Path) -> None:
    # Bug caught: the name being accepted (or rejected) regardless of the opt-in.
    _agent_file(tmp_path)
    plain = load_agents(tmp_path, {})
    assert any("myplug" in w for w in plain.warnings) and plain.by_name["a"].tools == ("read",)
    opted = load_agents(tmp_path, {}, child_tools={"myplug"})
    assert not opted.warnings and opted.by_name["a"].tools == ("read", "myplug")


def test_read_only_tools_puts_extra_before_skill() -> None:
    # Bug caught: wrong order of the child's tool list.
    extra = make_tool("myplug")()
    assert [t.name for t in read_only_tools(extra=[extra])] == ["read", "glob", "grep", "myplug"]


class _Parent:
    def __init__(self, tools: list[Tool]) -> None:
        self.tools = tools


def test_agent_pool_takes_only_opted_in_plugin_tools(tmp_path: Path) -> None:
    # Bug caught: any plugin tool reaching a child, or the opted-in one being dropped.
    opted_type = make_tool("myplug")
    opted_type.for_children = True
    opted, other = opted_type(), make_tool("other")()
    task = TaskTool.__new__(TaskTool)
    task._parent = _Parent([opted, other])  # ty: ignore
    task._tools = read_only_tools()
    defn: Any = type("D", (), {"tools": ("read", "myplug", "other", "ghost")})()
    pool = task.agent_pool(defn)
    assert [t.name for t in pool] == ["read", "myplug"] and pool[1] is opted


def test_agent_pool_skips_a_mutating_for_children_tool() -> None:
    # Bug caught: a mutating tool that set for_children reaching a custom agent.
    t = make_tool("mutplug")
    t.for_children = True
    t.mutating = True
    task = TaskTool.__new__(TaskTool)
    task._parent = _Parent([t()])  # ty: ignore
    task._tools = read_only_tools()
    defn: Any = type("D", (), {"tools": ("read", "mutplug")})()
    assert [x.name for x in task.agent_pool(defn)] == ["read"]


def test_default_tools_list_includes_child_tools_in_the_childs_order(tmp_path: Path) -> None:
    # Bug caught: /agents showing only read-only tools for an agent that also gets the plugin tools.
    from src.info import agents_summary

    folder = tmp_path / ".agent" / "agents"
    folder.mkdir(parents=True)
    (folder / "a.md").write_text("---\ndescription: d\n---\nbody\n")
    with_plugin = load_agents(tmp_path, {}, child_tools={"web_search", "web_fetch"})
    assert "  tools: read, glob, grep, web_fetch, web_search, skill" in agents_summary(with_plugin)
    assert "  tools: read, glob, grep, skill" in agents_summary(load_agents(tmp_path, {}))
    models = with_plugin.with_models(None) if hasattr(with_plugin, "with_models") else with_plugin
    assert models.default_tools == with_plugin.default_tools
