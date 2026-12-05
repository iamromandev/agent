"""Plugin tools reach the app's main agent only (images=True), and a plugin switched off in settings is not asked."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from sdk.plugins import PluginContext
from sdk.tools.base import Tool
from src.commands.builtins import BUILTINS
from src.config.settings import get_settings
from src.configwatch import Cause
from src.plugins import discover
from src.runtime import Runtime, build_runtime
from src.testing.fakes import FakeCatalog, ScriptedProvider

from tests.test_plugins import Fake, ep, make_tool


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _build(ws: Path, found: list, **kwargs: object) -> Runtime:
    rt = build_runtime(
        ws, set(), terminals=False, provider=ScriptedProvider([]), catalog=FakeCatalog([]), plugins_found=found, **kwargs  # ty: ignore[invalid-argument-type]
    )
    asyncio.run(rt.close())
    return rt


def _names(rt: Runtime) -> set[str]:
    return {t.name for t in rt.agent_factory(None).tools}  # ty: ignore[invalid-argument-type]


def test_plugin_tools_only_with_images(tmp_path: Path) -> None:
    found = discover([ep("p", Fake("p", ["plug_tool"]))])
    assert "plug_tool" in _names(_build(tmp_path, found, images=True))
    assert "plug_tool" not in _names(_build(tmp_path, found, images=False))


def test_without_a_plugin_no_image_tool_is_offered_and_images_is_not_a_command(tmp_path: Path) -> None:
    rt = _build(tmp_path, [], images=True)
    assert not {"generate_image", "edit_image", "upscale_image"} & _names(rt)
    assert not any("image" in w for w in rt.plugins.warnings)
    assert "images" not in BUILTINS
    assert "images" not in {c.command.name for c in rt.plugins.commands}


def test_project_settings_switch_a_plugin_off(tmp_path: Path) -> None:
    calls: list[str] = []
    (tmp_path / ".agent").mkdir()
    (tmp_path / ".agent" / "settings.json").write_text(json.dumps({"plugins": {"p": False}}))
    rt = _build(tmp_path, discover([ep("p", Fake("p", ["plug_tool"], calls))]), images=True)
    assert calls == [] and "plug_tool" not in _names(rt)
    assert rt.plugins.rows[0].state == "off: settings"


def test_plugin_cannot_take_any_builtin_tool_name(tmp_path: Path) -> None:
    names = ["read", "skill", "task", "tasks"]
    rt = _build(tmp_path, discover([ep("p", Fake("p", names))]), images=True)
    assert rt.plugins.tools == ()
    for name in names:
        assert f"plugin p: tool {name} already exists; skipped" in rt.plugins.warnings


# --- commands and hooks ----------------------------------------------------------------------------------------


def _open(ws: Path, found: list, builtins: set[str] | None = None) -> Runtime:
    return build_runtime(
        ws, builtins or set(), terminals=False, provider=ScriptedProvider([]), catalog=FakeCatalog([]), plugins_found=found, images=True
    )


def test_plugin_command_name_skips_a_custom_command_and_off_plugin_reserves_nothing(tmp_path: Path) -> None:
    from tests.test_plugins import Rich, cmd

    (tmp_path / ".agent" / "commands").mkdir(parents=True)
    (tmp_path / ".agent" / "commands" / "hello.md").write_text("say hi")
    (tmp_path / ".agent" / "commands" / "quiet.md").write_text("shh")
    (tmp_path / ".agent" / "settings.json").write_text(json.dumps({"plugins": {"off": False}}))
    on = Rich("on", [cmd("hello"), cmd("model")])
    off = Rich("off", [cmd("quiet")])
    rt = _open(tmp_path, discover([ep("on", on), ep("off", off)]), {"model"})
    asyncio.run(rt.close())
    assert [c.command.name for c in rt.plugins.commands] == ["hello"]
    assert "hello" not in rt.commands.by_name and "quiet" in rt.commands.by_name
    assert any("hello" in w and "skipped" in w for w in rt.commands.warnings)
    assert "plugin on: command model already exists; skipped" in rt.warnings
    assert off.order == []  # an off plugin's hooks are never called


def test_close_runs_plugin_hook_first_then_kill_and_failures_are_late_warnings(tmp_path: Path) -> None:
    from tests.test_plugins import Rich

    a = Rich("a", hooks={"close": RuntimeError("x"), "kill": OSError("y")})
    b = Rich("b")
    rt = _open(tmp_path, discover([ep("a", a), ep("b", b)]))
    asyncio.run(rt.close())
    rt.kill_all()
    assert a.order == ["close", "kill"] and b.order == ["close", "kill"]
    assert rt.late_warnings == ["plugin a failed: RuntimeError: x", "plugin a failed: OSError: y"]


def test_close_awaits_the_plugin_hook_before_the_other_cleanup(tmp_path: Path) -> None:
    from tests.test_plugins import Rich

    order: list[str] = []

    class Slow(Rich):
        async def close(self) -> None:
            await asyncio.sleep(0.01)
            order.append("plugin close done")

    rt = _open(tmp_path, discover([ep("a", Slow("a"))]))
    real = rt.hook_runner.kill_all
    rt.hook_runner.kill_all = lambda: (order.append("hook kill_all"), real())[1]  # ty: ignore[invalid-assignment]
    asyncio.run(rt.close())
    assert order == ["plugin close done", "hook kill_all"]


def test_abort_kills_plugins(tmp_path: Path) -> None:
    from tests.test_plugins import Rich

    a = Rich("a", hooks={"kill": OSError("y")})
    rt = _open(tmp_path, discover([ep("a", a)]))
    rt.abort()
    assert a.order == ["kill"]
    asyncio.run(rt.close())


def test_a_failed_launch_kills_the_loaded_plugins_and_raises_the_original(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.runtime as runtime

    from tests.test_plugins import Rich

    a = Rich("a", hooks={"kill": OSError("y")})

    def boom(*args: object, **kwargs: object) -> None:
        raise ValueError("late step")

    monkeypatch.setattr(runtime, "_last_check", boom)
    with pytest.raises(ValueError, match="late step"):
        _open(tmp_path, discover([ep("a", a)]))
    assert a.order == ["kill"]


# --- read-only children ----------------------------------------------------------------------------------------


def _opted_type() -> type[Tool]:
    t = make_tool("child_tool")
    t.for_children = True
    return t


class _Opted(Fake):
    def tool_types(self) -> list[type[Tool]]:
        return [_opted_type(), make_tool("plain_tool")]

    def tools(self, ctx: PluginContext) -> list[Tool]:
        return [_opted_type()(), make_tool("plain_tool")()]


def _child_names(rt: Runtime) -> set[str]:
    task = next(t for t in rt.agent_factory(None).tools if t.name == "task")  # ty: ignore[invalid-argument-type]
    return {t.name for t in task._tools}  # ty: ignore


def test_task_child_gets_only_opted_in_plugin_tools(tmp_path: Path) -> None:
    # Bug caught: every plugin tool (or none) reaching the child.
    rt = _build(tmp_path, discover([ep("p", _Opted("p"))]), images=True)
    names = _child_names(rt)
    assert "child_tool" in names and "plain_tool" not in names


def test_switched_off_plugin_gives_the_child_nothing(tmp_path: Path) -> None:
    # Bug caught: an off plugin's tool reaching a child.
    (tmp_path / ".agent").mkdir()
    (tmp_path / ".agent" / "settings.json").write_text(json.dumps({"plugins": {"p": False}}))
    rt = _build(tmp_path, discover([ep("p", _Opted("p"))]), images=True)
    assert not {"child_tool", "plain_tool"} & _child_names(rt)


class _Mutating(Fake):
    def _types(self) -> list[type[Tool]]:
        t = make_tool("mut_tool")
        t.for_children = True
        t.mutating = True
        r = make_tool("read")
        r.for_children = True
        return [t, r]

    def tool_types(self) -> list[type[Tool]]:
        return self._types()

    def tools(self, ctx: PluginContext) -> list[Tool]:
        return [t() for t in self._types()]


def test_mutating_for_children_tool_never_reaches_a_child(tmp_path: Path) -> None:
    # Bug caught: a mutating plugin tool reaching the task child or agent files despite the read-only rule.
    from src.tools.fs import ReadTool

    (tmp_path / ".agent" / "agents").mkdir(parents=True)
    (tmp_path / ".agent" / "agents" / "a.md").write_text("---\ndescription: d\ntools: read, mut_tool\n---\nbody\n")
    rt = _build(tmp_path, discover([ep("p", _Mutating("p"))]), images=True)
    task: Any = next(t for t in rt.agent_factory(None).tools if t.name == "task")  # ty: ignore[invalid-argument-type]
    assert "mut_tool" not in {t.name for t in task._tools}
    assert any("mut_tool" in w and "not allowed" in w for w in rt.agents.warnings)
    assert "mut_tool" not in {t.name for t in task.agent_pool(rt.agents.by_name["a"])}
    assert any(w == "plugin p: tool mut_tool changes files and cannot be given to subagents; for_children ignored" for w in rt.warnings)
    # a plugin tool named like a built-in is skipped; the child's `read` is the built-in
    assert all(type(t) is ReadTool for t in task._tools if t.name == "read")


# --- watched folders and own writes ----------------------------------------------------------------------------


def test_plugin_folders_are_watched_quietly_and_own_write_is_the_watchs(tmp_path: Path) -> None:
    # Bug caught: roots never registered, a baseline that reports the existing files, or an own_write that is not
    # the watch's (the plugin's own saves would then warn).
    from sdk.plugins import WatchReply

    from tests.test_plugin_hooks import Hooked

    folder = tmp_path / "plugdata"
    folder.mkdir()
    (folder / "a.md").write_text("one")
    seen: list[PluginContext] = []

    class Spy(Hooked):
        def tools(self, ctx: PluginContext) -> list[Tool]:
            seen.append(ctx)
            return []

    ws = tmp_path / "ws"
    ws.mkdir()
    overlapping = ws / ".agent" / "skills" / "x"
    plugin = Spy("p", folders=[folder, overlapping], reply=WatchReply("p changed", "c"))
    rt = _open(ws, discover([ep("p", plugin)]))
    try:
        assert seen[0].own_write == rt.config_watch.own_write
        assert rt.config_watch.watched.owners == {folder: "p"}
        assert any("overlaps the agent's config" in w for w in rt.plugins.warnings)
        assert rt.config_watch.check(Cause.background()) is None
        told: list[str] = []
        rt.config_guard.listeners.append(told.append)
        with rt.config_watch.own_write([folder / "a.md"]):
            (folder / "a.md").write_text("two")
        assert told == []
        (folder / "a.md").write_text("three")
        rt.config_watch.check(Cause.background())
        assert told == ["p changed"]
    finally:
        asyncio.run(rt.close())


def test_a_plugin_tool_with_a_key_argument_is_known_to_the_rules_probe(tmp_path: Path) -> None:
    # Bug caught: `memory(save:project:x)` (a plugin tool keyed on a derived argument) reported as a rule that never applies.
    from typing import ClassVar

    class Keyed(make_tool("memory")):  # ty: ignore[unsupported-base]
        grant_arg: ClassVar[str | None] = "grant"

    class Keyless(make_tool("plain")):  # ty: ignore[unsupported-base]
        pass

    class P(Fake):
        def tool_types(self) -> list[type[Tool]]:
            return [Keyed, Keyless]

        def tools(self, ctx: PluginContext) -> list[Tool]:
            return []

    (tmp_path / ".agent").mkdir()
    rules = {"permissions": {"allow": ["memory(save:project:x)", "plain(x)"]}}
    (tmp_path / ".agent" / "settings.json").write_text(json.dumps(rules))
    rt = _build(tmp_path, discover([ep("p", P("p"))]), images=True)
    shown = [w for w in rt.warnings if "no argument to match" in w]
    assert len(shown) == 1 and "plain(x)" in shown[0]


def test_a_plugin_gets_the_app_file_list_through_ctx_files(tmp_path: Path) -> None:
    # Bug caught: ctx.files bound to a snapshot (never sees the later source) or raising into the plugin.
    seen: list[PluginContext] = []

    class Spy(Fake):
        def tools(self, ctx: PluginContext) -> list[Tool]:
            seen.append(ctx)
            return []

    ws = tmp_path / "ws"
    ws.mkdir()
    rt = _open(ws, discover([ep("p", Spy("p"))]))
    asyncio.run(rt.close())
    assert seen[0].files() is None
    rt.files.fn = lambda: ["a.py", "b/c.py"]
    assert seen[0].files() == ["a.py", "b/c.py"]

    def boom() -> list[str]:
        raise RuntimeError("x")

    rt.files.fn = boom
    assert seen[0].files() is None
