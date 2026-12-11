"""The plugin interface: discovery, settings switches, failure isolation, name clashes."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

from sdk.guardrails.setup import Guardrails
from sdk.plugins import PluginCommand, PluginContext
from sdk.tools.base import Tool

from engine.config.settings import Settings
from engine.plugins import Plugins, discover, load_plugins, read_switches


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


def test_warning_cut_before_escape(tmp_path: Path) -> None:
    result = load(tmp_path, [ep("a", RuntimeError("\x1b" * 400))])
    assert not result.warnings[0].endswith("\\")


def test_warning_text_is_escaped_and_cut(tmp_path: Path) -> None:
    result = load(tmp_path, [ep("a", RuntimeError("x\x1b[31m" + "y" * 500))])
    assert "\x1b" not in result.warnings[0] and len(result.warnings[0]) < 260


async def _noop(text: str, host: Any) -> None: ...


class Rich(Fake):
    def __init__(self, name: str, cmds: Any = (), hooks: dict[str, Any] | None = None, **kw: Any) -> None:
        super().__init__(name, **kw)
        self._cmds = cmds
        self._hooks = hooks or {}
        self.order: list[str] = []

    def commands(self) -> Any:
        if isinstance(self._cmds, Exception):
            raise self._cmds
        return self._cmds

    def busy(self) -> Any:
        return self._hooks.get("busy")

    async def close(self) -> None:
        self.order.append("close")
        if "close" in self._hooks:
            raise self._hooks["close"]

    def kill(self) -> None:
        self.order.append("kill")
        if "kill" in self._hooks:
            raise self._hooks["kill"]


def cmd(name: str) -> Any:
    return PluginCommand(name, "h", _noop)


def test_settings_switch_plugins_off_and_an_off_plugin_is_never_asked_for_tools_or_commands(tmp_path: Path) -> None:
    # Bug caught: `true` re-enables a plugin the other file turned off, or an off plugin still builds tools or commands.
    off, warnings = read_switches({"plugins": {"a": False}}, {"plugins": {"a": True, "b": False}})
    assert off == {"a", "b"} and warnings == []
    off, warnings = read_switches({"plugins": {"a": "no"}}, {"plugins": [1]})
    assert off == frozenset() and len(warnings) == 2 and "plugins.a must be true or false" in warnings[0]
    _, warnings = read_switches({"plugins": {"format": True}}, {"plugins": {"lsp": False}})
    assert warnings == [
        "settings: plugins.format is no longer a plugin; use the hooks/format hook",
        "settings: plugins.lsp is no longer a plugin; use the hooks/check hook",
    ]
    off, warnings = read_switches({"plugins": {"web": False, "memory": True}}, {"plugins": {"web": True}})
    assert off == frozenset() and warnings == [
        "settings: plugins.web is no longer a plugin; the web tools are built in",
        "settings: plugins.memory is no longer a plugin; set AGENT_MEMORY_SHARE=0 to turn memory off",
        "settings: plugins.web is no longer a plugin; the web tools are built in",
    ]
    calls: list[str] = []
    result = load_plugins(
        discover([ep("a", Rich("a", [cmd("hello")], tools=["t"], calls=calls))]), ctx(tmp_path), off=frozenset({"a", "zzz"}), reserved=frozenset()
    )
    assert calls == [] and result.tools == () and result.rows[0].state == "off: settings"
    assert result.commands == () and result.active == ()
    assert "settings: plugins: unknown plugin zzz" in result.warnings


def test_a_failing_duplicate_or_clashing_plugin_never_hides_the_others(tmp_path: Path) -> None:
    # Bug caught: one broken plugin, a name clash or an invalid command aborts the load or removes a good plugin's tools.
    eps = [
        ep("a", RuntimeError("boom")),
        ep("b", Fake("b", ValueError("bad"))),
        ep("c", object()),
        ep("d", Fake("d", ["ok"])),
    ]
    result = load(tmp_path, eps)
    assert [t.name for t in result.tools] == ["ok"]
    assert "plugin a failed: RuntimeError: boom" in result.warnings and "plugin b failed: ValueError: bad" in result.warnings
    assert any(w.startswith("plugin c failed: TypeError") for w in result.warnings)
    assert [r.state.split(":")[0] for r in result.rows] == ["failed", "failed", "failed", "loaded"]

    result = load(tmp_path, [ep("a", Fake("a", ["read", "x", "mcp__s__t", "bad name"])), ep("b", Fake("b", ["x", "y"]))], reserved=frozenset({"read"}))
    assert [t.name for t in result.tools] == ["x", "y"]
    assert "plugin a: tool read already exists; skipped" in result.warnings
    assert "plugin b: tool x already exists; skipped" in result.warnings
    assert len(result.warnings) == 4  # the two clashes and the two invalid names

    result = load(tmp_path, [ep("a1", Fake("same", ["one"])), ep("a2", Fake("same", ["two"]))])
    assert [t.name for t in result.tools] == ["one"] and "plugin same is duplicated; skipped" in result.warnings

    a = Rich("a", [cmd("hello"), cmd("model"), cmd("Bad Name"), "junk", cmd("x" * 33)])
    b = Rich("b", [cmd("hello"), cmd("other")])
    result = load_plugins(discover([ep("a", a), ep("b", b)]), ctx(tmp_path), off=frozenset(), reserved=frozenset(), reserved_commands={"model"})
    assert [(c.plugin, c.command.name) for c in result.commands] == [("a", "hello"), ("b", "other")]
    assert "plugin a: command model already exists; skipped" in result.warnings
    assert "plugin b: command hello already exists; skipped" in result.warnings
    assert sum("is invalid; skipped" in w for w in result.warnings) == 3


async def test_busy_close_and_kill_isolate_each_plugins_failure(tmp_path: Path) -> None:
    # Bug caught: a plugin whose close or kill raises stops the others from being closed, or its error is lost.
    a = Rich("a", hooks={"busy": "pulling", "close": RuntimeError("x"), "kill": OSError("y")})
    b = Rich("b")
    result = load_plugins(discover([ep("a", a), ep("b", b)]), ctx(tmp_path), off=frozenset(), reserved=frozenset())
    assert result.busy() == "pulling" and Plugins.empty().busy() is None
    assert await result.close() == ["plugin a failed: RuntimeError: x"] and b.order == ["close"]
    assert result.kill() == ["plugin a failed: OSError: y"] and b.order == ["close", "kill"]
