"""The plugin interface: discovery, settings switches, failure isolation, name clashes."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

from src.config.settings import Settings
from src.guardrails.setup import Guardrails
from src.plugins import PluginContext, discover, load_plugins, read_switches
from src.tools.base import Tool


def make_tool(tool_name: str) -> type[Tool]:
    class T(Tool):
        name: ClassVar[str] = tool_name
        description: ClassVar[str] = "x"
        parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}

        async def prepare(self, args: dict[str, Any], ctx: Any) -> Any:  # pragma: no cover
            raise NotImplementedError

    return T


class Fake:
    def __init__(self, name: str, tools: list[str] | Exception = (), calls: list[str] | None = None) -> None:  # ty: ignore[invalid-parameter-default]
        self.name = name
        self._tools = tools
        self._calls = calls if calls is not None else []

    def tool_types(self) -> list[type[Tool]]:
        return [] if isinstance(self._tools, Exception) else [make_tool(t) for t in self._tools]

    def tools(self, ctx: PluginContext) -> list[Tool]:
        self._calls.append(self.name)
        if isinstance(self._tools, Exception):
            raise self._tools
        return [make_tool(t)() for t in self._tools]


def ep(name: str, loaded: object | Exception, dist: str = "other") -> Any:
    def load() -> object:
        if isinstance(loaded, Exception):
            raise loaded
        return loaded

    return SimpleNamespace(name=name, load=load, dist=SimpleNamespace(name=dist))


def ctx(tmp_path: Path) -> PluginContext:
    return PluginContext(Settings(), Guardrails.off(tmp_path), tmp_path)


def load(tmp_path: Path, eps: list[Any], off: frozenset[str] = frozenset(), reserved: frozenset[str] = frozenset()):
    return load_plugins(discover(eps), ctx(tmp_path), off=off, reserved=reserved)


def test_switch_off_from_either_file_and_true_never_reenables() -> None:
    off, warnings = read_switches({"plugins": {"a": False}}, {"plugins": {"a": True, "b": False}})
    assert off == {"a", "b"} and warnings == []


def test_bad_switch_values_warn() -> None:
    off, warnings = read_switches({"plugins": {"a": "no"}}, {"plugins": [1]})
    assert off == frozenset()
    assert len(warnings) == 2 and "plugins.a must be true or false" in warnings[0] and "must be an object" in warnings[1]


def test_loaded_plugin_lists_its_tools(tmp_path: Path) -> None:
    result = load(tmp_path, [ep("a", Fake("a", ["t1", "t2"]))])
    assert [t.name for t in result.tools] == ["t1", "t2"]
    assert (result.rows[0].name, result.rows[0].state, result.rows[0].tools) == ("a", "loaded", ("t1", "t2"))


def test_off_plugin_is_never_asked_for_tools(tmp_path: Path) -> None:
    calls: list[str] = []
    result = load(tmp_path, [ep("a", Fake("a", ["t"], calls))], off=frozenset({"a"}))
    assert calls == [] and result.tools == () and result.rows[0].state == "off: settings"


def test_unknown_switch_name_warns(tmp_path: Path) -> None:
    result = load(tmp_path, [ep("a", Fake("a"))], off=frozenset({"zzz"}))
    assert "settings: plugins: unknown plugin zzz" in result.warnings


def test_failures_are_isolated_and_warn(tmp_path: Path) -> None:
    eps = [
        ep("a", RuntimeError("boom")),
        ep("b", Fake("b", ValueError("bad"))),
        ep("c", object()),
        ep("d", Fake("d", ["ok"])),
    ]
    result = load(tmp_path, eps)
    assert [t.name for t in result.tools] == ["ok"]
    assert "plugin a failed: RuntimeError: boom" in result.warnings
    assert "plugin b failed: ValueError: bad" in result.warnings
    assert any(w.startswith("plugin c failed: TypeError") for w in result.warnings)
    assert [r.state.split(":")[0] for r in result.rows] == ["failed", "failed", "failed", "loaded"]


def test_tool_clash_with_builtin_or_other_plugin_is_skipped(tmp_path: Path) -> None:
    eps = [ep("a", Fake("a", ["read", "x"])), ep("b", Fake("b", ["x", "y"]))]
    result = load(tmp_path, eps, reserved=frozenset({"read"}))
    assert [t.name for t in result.tools] == ["x", "y"]
    assert "plugin a: tool read already exists; skipped" in result.warnings
    assert "plugin b: tool x already exists; skipped" in result.warnings


def test_bad_tool_names_are_skipped(tmp_path: Path) -> None:
    result = load(tmp_path, [ep("a", Fake("a", ["mcp__s__t", "bad name", "ok"]))])
    assert [t.name for t in result.tools] == ["ok"]
    assert len(result.warnings) == 2


def test_warning_cut_before_escape(tmp_path: Path) -> None:
    result = load(tmp_path, [ep("a", RuntimeError("\x1b" * 400))])
    assert not result.warnings[0].endswith("\\")


def test_duplicate_plugin_name_first_wins(tmp_path: Path) -> None:
    result = load(tmp_path, [ep("a1", Fake("same", ["one"])), ep("a2", Fake("same", ["two"]))])
    assert [t.name for t in result.tools] == ["one"]
    assert "plugin same is duplicated; skipped" in result.warnings


def test_warning_text_is_escaped_and_cut(tmp_path: Path) -> None:
    result = load(tmp_path, [ep("a", RuntimeError("x\x1b[31m" + "y" * 500))])
    assert "\x1b" not in result.warnings[0] and len(result.warnings[0]) < 260


def test_real_discovery_finds_media_quickly() -> None:
    start = time.perf_counter()
    found = discover()
    names = [getattr(p, "name", None) for _, p in found]
    assert "media" in names
    assert time.perf_counter() - start < 0.5
