"""Plugin tools reach the app's main agent only (images=True), and a plugin switched off in settings is not asked."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from sdk.plugins import PluginContext
from sdk.tools.base import Tool

from engine.config.settings import get_settings
from engine.configwatch import Cause
from engine.plugins import discover
from engine.runtime import Runtime, build_runtime
from engine.testing.fakes import FakeCatalog, ScriptedProvider
from tests.test_plugins import Fake, ep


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


def test_project_settings_switch_a_plugin_off_and_no_plugin_takes_a_builtin_tool_name(tmp_path: Path) -> None:
    # Bug caught: a plugin shadows a built-in tool, or a project `false` still builds the plugin's tools.
    names = ["read", "skill", "task", "tasks"]
    rt = _build(tmp_path, discover([ep("p", Fake("p", names))]), images=True)
    assert rt.plugins.tools == ()
    assert [n for n in names if f"plugin p: tool {n} already exists; skipped" not in rt.plugins.warnings] == []
    calls: list[str] = []
    (tmp_path / ".agent").mkdir()
    (tmp_path / ".agent" / "settings.json").write_text(json.dumps({"plugins": {"p": False}}))
    rt = _build(tmp_path, discover([ep("p", Fake("p", ["plug_tool"], calls))]), images=True)
    assert calls == [] and "plug_tool" not in _names(rt) and rt.plugins.rows[0].state == "off: settings"


def _open(ws: Path, found: list, builtins: set[str] | None = None) -> Runtime:
    return build_runtime(
        ws, builtins or set(), terminals=False, provider=ScriptedProvider([]), catalog=FakeCatalog([]), plugins_found=found, images=True
    )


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
