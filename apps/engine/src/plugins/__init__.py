"""Tools-only plugins, found through the `agent.plugins` entry-point group of installed distributions.

Installed plugins run in-process with the user's full rights and there is no trust prompt: installing one is the
consent. Settings can only switch one off (`"plugins": {"<name>": false}`); nothing is loaded from a workspace path.
A failing plugin is one launch warning and never stops the launch."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import entry_points
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, runtime_checkable

from src.text import escape
from src.tools.base import Tool

if TYPE_CHECKING:
    from src.config.settings import Settings
    from src.guardrails.setup import Guardrails

GROUP = "agent.plugins"
NAME = re.compile(r"[a-z0-9-]{1,64}")
BUILTIN_DIST = "agent-engine"
TOOL_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
WARNING_LIMIT = 200


class PluginContext(NamedTuple):
    settings: Settings
    guard: Guardrails
    root: Path


@runtime_checkable
class Plugin(Protocol):
    name: str

    def tool_types(self) -> Sequence[type[Tool]]:
        """The tool classes the plugin may offer (side-effect free; used for the rules probe before settings are read)."""
        ...

    def tools(self, ctx: PluginContext) -> Sequence[Tool]:
        """The tool instances for this run; none (an extra is missing) is not an error."""
        ...


@dataclass(frozen=True)
class PluginRow:
    name: str
    source: str  # "builtin" (distribution agent-engine) | "installed"
    state: str  # "loaded" | "off: settings" | "failed: <reason>"
    tools: tuple[str, ...] = ()


@dataclass(frozen=True)
class Plugins:
    rows: tuple[PluginRow, ...] = ()
    tools: tuple[Tool, ...] = ()
    warnings: tuple[str, ...] = ()

    @classmethod
    def empty(cls) -> Plugins:
        return cls()


def _cut(text: str) -> str:
    return escape(text[:WARNING_LIMIT])


def discover(eps: Sequence[Any] | None = None) -> list[tuple[Any, Plugin | Exception]]:
    """Load each entry point of the group, sorted by entry-point name. A load error or a non-plugin is the exception."""
    chosen = list(entry_points(group=GROUP)) if eps is None else list(eps)
    found: list[tuple[Any, Plugin | Exception]] = []
    for point in sorted(chosen, key=lambda e: e.name):
        try:
            obj = point.load()
            if not isinstance(obj, Plugin) and callable(obj):
                obj = obj()
            if not isinstance(obj, Plugin):
                raise TypeError(f"{point.name} is not a plugin")
            if not isinstance(obj.name, str) or not NAME.fullmatch(obj.name):
                raise ValueError("invalid plugin name")
            found.append((point, obj))
        except Exception as exc:
            found.append((point, exc))
    return found


def read_switches(global_data: Mapping[str, Any] | None, project_data: Mapping[str, Any] | None) -> tuple[frozenset[str], list[str]]:
    """The plugin names switched off by either settings file (a `true` never switches one back on), and warnings."""
    off: set[str] = set()
    warnings: list[str] = []
    for data in (global_data, project_data):
        value = (data or {}).get("plugins")
        if value is None:
            continue
        if not isinstance(value, dict):
            warnings.append("settings: plugins must be an object")
            continue
        for name, flag in value.items():
            if not isinstance(flag, bool):
                warnings.append(_cut(f"settings: plugins.{name} must be true or false"))
            elif not flag:
                off.add(str(name))
    return frozenset(off), warnings


def _source(point: Any) -> str:
    dist = getattr(point, "dist", None)
    return "builtin" if getattr(dist, "name", None) == BUILTIN_DIST else "installed"


def load_plugins(
    found: Sequence[tuple[Any, Plugin | Exception]],
    ctx: PluginContext,
    *,
    off: frozenset[str],
    reserved: frozenset[str] | set[str],
) -> Plugins:
    """Ask every plugin that is not off for its tools. `reserved` are the built-in tool names, which always win."""
    rows: list[PluginRow] = []
    tools: list[Tool] = []
    warnings: list[str] = []
    taken = set(reserved)
    seen: set[str] = set()
    known: set[str] = set()
    for point, plugin in found:
        known.add(point.name)
        source = _source(point)
        if isinstance(plugin, Exception):
            text = f"{type(plugin).__name__}: {plugin}"
            warnings.append(_cut(f"plugin {point.name} failed: {text}"))
            rows.append(PluginRow(point.name, source, f"failed: {_cut(text)}"))
            continue
        name = plugin.name
        known.add(name)
        if name in seen:
            warnings.append(_cut(f"plugin {name} is duplicated; skipped"))
            rows.append(PluginRow(name, source, "failed: duplicated"))
            continue
        seen.add(name)
        if name in off:
            rows.append(PluginRow(name, source, "off: settings"))
            continue
        try:
            built = list(plugin.tools(ctx))
        except Exception as exc:
            text = f"{type(exc).__name__}: {exc}"
            warnings.append(_cut(f"plugin {name} failed: {text}"))
            rows.append(PluginRow(name, source, f"failed: {_cut(text)}"))
            continue
        kept: list[str] = []
        for tool in built:
            tool_name = tool.name if isinstance(tool, Tool) else None
            if tool_name is None:
                warnings.append(_cut(f"plugin {name}: an item is not a tool; skipped"))
            elif tool_name.startswith("mcp__") or not TOOL_NAME.fullmatch(tool_name):
                warnings.append(_cut(f"plugin {name}: tool name {tool_name} is not allowed; skipped"))
            elif tool_name in taken:
                warnings.append(_cut(f"plugin {name}: tool {tool_name} already exists; skipped"))
            else:
                taken.add(tool_name)
                tools.append(tool)
                kept.append(tool_name)
        rows.append(PluginRow(name, source, "loaded", tuple(kept)))
    warnings.extend(_cut(f"settings: plugins: unknown plugin {name}") for name in sorted(off - known))
    return Plugins(tuple(rows), tuple(tools), tuple(warnings))
