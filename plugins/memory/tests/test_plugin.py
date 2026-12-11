"""The plugin object: share 0, a store problem, launch warnings, /memory."""

from __future__ import annotations

from pathlib import Path

import pytest
from memory_helpers import FakeHost, make_ctx
from sdk.plugins import Plugin

from memory.main import MEMORY_USAGE, MemoryPlugin
from memory.tools.memory import MemoryTool


@pytest.fixture(autouse=True)
def _data(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


def test_the_plugin_satisfies_the_contract() -> None:
    plugin = MemoryPlugin()
    assert isinstance(plugin, Plugin) and plugin.name == "memory"
    assert plugin.tool_types() == (MemoryTool,)


def test_share_zero_offers_nothing(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_MEMORY_SHARE", "0")
    plugin = MemoryPlugin()
    assert plugin.tools(make_ctx(workspace)) == []
    assert plugin.commands() == () and plugin.watch_folders() == () and plugin.prompt_section(100_000, 4) is None


def test_a_tool_is_offered_with_the_folders_to_watch(workspace: Path) -> None:
    plugin = MemoryPlugin()
    tools = plugin.tools(make_ctx(workspace))
    assert [t.name for t in tools] == ["memory"]
    assert len(plugin.watch_folders()) == 2 and [c.name for c in plugin.commands()] == ["memory"]


async def test_a_store_inside_the_workspace_warns_and_memory_prints_off(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(workspace / "data"))
    warnings: list[str] = []
    plugin = MemoryPlugin()
    assert plugin.tools(make_ctx(workspace, warnings)) == []
    assert len(warnings) == 1 and warnings[0].startswith("memory is off: the memory folder ") and "inside the workspace" in warnings[0]
    assert plugin.watch_folders() == () and plugin.prompt_section(100_000, 4) is None
    host = FakeHost()
    await plugin.commands()[0].run("", host)
    await plugin.commands()[0].run("delete x", host)
    assert [n[1] for n in host.notices] == ["memory is off in this run"] * 2


def test_launch_warnings_reach_the_context(workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = tmp_path / "bad"
    monkeypatch.setenv("XDG_DATA_HOME", str(data))
    plugin = MemoryPlugin()
    plugin.tools(make_ctx(workspace))
    assert plugin.store is not None
    plugin.store.save("project", "ok", "Fine", "body")
    (plugin.store.project_dir / "broken.md").write_text("no front matter")
    warnings: list[str] = []
    MemoryPlugin().tools(make_ctx(workspace, warnings))
    assert len(warnings) == 1 and "broken.md: no front matter" in warnings[0]


async def test_memory_lists_entries_and_folders(workspace: Path) -> None:
    plugin = MemoryPlugin()
    plugin.tools(make_ctx(workspace))
    host = FakeHost()
    await plugin.commands()[0].run("", host)
    assert host.notices[0][0] == "info" and host.notices[0][1].startswith("No memories.\nproject folder: ")
    assert plugin.store is not None
    plugin.store.save("project", "use-uv", "Use uv", "b")
    plugin.reload()
    plugin.store.hold("project", "use-uv")
    host = FakeHost()
    await plugin.commands()[0].run("", host)
    assert host.notices[0][1].startswith("project use-uv: Use uv (changed by a command; left out of the prompt)\nproject folder: ")


async def test_delete_with_scope_prefix_uses_own_write_and_reloads(workspace: Path) -> None:
    from contextlib import contextmanager

    seen: list[list[Path]] = []

    @contextmanager
    def own_write(paths):  # type: ignore[no-untyped-def]
        seen.append(list(paths))
        yield

    plugin = MemoryPlugin()
    plugin.tools(make_ctx(workspace, own_write=own_write))
    assert plugin.store is not None
    plugin.store.save("global", "terse", "Short", "b")
    plugin.store.save("project", "terse", "Short too", "b")
    plugin.reload()
    host = FakeHost()
    await plugin.commands()[0].run("delete global:terse", host)
    assert host.notices == [("info", "deleted global terse")]
    assert seen == [[plugin.store.global_dir / "terse.md"]]
    assert [(m.scope, m.name) for m in plugin.memories.entries] == [("project", "terse")]
    host = FakeHost()
    await plugin.commands()[0].run("delete nope", host)
    assert host.notices == [("error", "unknown memory project nope")]


@pytest.mark.parametrize("rest", ["delete", "remove x", "delete a b", "delete other:x", "delete Bad_Name"])
async def test_bad_usage_prints_the_usage_line(rest: str, workspace: Path) -> None:
    plugin = MemoryPlugin()
    plugin.tools(make_ctx(workspace))
    host = FakeHost()
    await plugin.commands()[0].run(rest, host)
    assert host.notices == [("warn", MEMORY_USAGE)]


async def test_long_output_is_split_so_nothing_is_lost(workspace: Path) -> None:
    plugin = MemoryPlugin()
    plugin.tools(make_ctx(workspace))
    assert plugin.store is not None
    for i in range(60):
        plugin.store.save("project", f"note-{i:02d}", "d" * 150, "b")
    plugin.reload()
    host = FakeHost()
    await plugin.commands()[0].run("", host)
    assert len(host.notices) > 1 and all(len(t) <= 4_000 for _, t in host.notices)
    joined = "\n".join(t for _, t in host.notices)
    assert all(f"project note-{i:02d}:" in joined for i in range(60)) and "global folder: " in joined


def test_the_entry_point_is_a_factory_for_a_fresh_plugin() -> None:
    from memory.main import plugin

    first, second = plugin(), plugin()
    assert isinstance(first, MemoryPlugin) and first is not second


@pytest.mark.parametrize("busy", [{"turn": True}, {"workflow": True}])
async def test_delete_is_refused_while_busy_but_listing_and_idle_delete_work(workspace: Path, busy: dict[str, bool]) -> None:
    plugin = MemoryPlugin()
    plugin.tools(make_ctx(workspace))
    assert plugin.store is not None
    plugin.store.save("project", "keep", "Keep", "b")
    plugin.reload()
    host = FakeHost(**busy)
    await plugin.commands()[0].run("delete keep", host)
    assert host.notices == [("warn", "busy — press Esc to interrupt, then /memory delete")]
    assert (plugin.store.project_dir / "keep.md").exists()
    host = FakeHost(**busy)
    await plugin.commands()[0].run("", host)
    assert host.notices[0][0] == "info" and "project keep: Keep" in host.notices[0][1]
    host = FakeHost()
    await plugin.commands()[0].run("delete keep", host)
    assert host.notices == [("info", "deleted project keep")]
