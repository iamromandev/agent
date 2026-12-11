"""Tools-only plugins, found through the `agent.plugins` entry-point group of installed distributions.

Installed plugins run in-process with the user's full rights and there is no trust prompt: installing one is the
consent. Settings can only switch one off (`"plugins": {"<name>": false}`); nothing is loaded from a workspace path.
A failing plugin is one launch warning and never stops the launch."""

from __future__ import annotations

import asyncio
import re
import threading
from collections.abc import AsyncIterator, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, Literal, NamedTuple

from sdk.plugins import AfterWrite, Plugin, PluginCommand, PluginContext, TrustItems, TrustNeeds, WatchReply
from sdk.text import escape, escape_display
from sdk.tools.base import Tool

GROUP = "agent.plugins"
NAME = re.compile(r"[a-z0-9-]{1,64}")
BUILTIN_DIST = "agent-engine"
COMMAND_NAME = re.compile(r"[a-z0-9-]{1,32}")
TOOL_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
WARNING_LIMIT = 200
HOOK_TIMEOUT = 5.0  # seconds each plugin `close()` gets at quit
ALONE_LIMIT = 2000  # a plugin's whole warning (it may list paths); the clause gets WARNING_LIMIT
MAX_FILES = 5  # changed paths named in a failure reply


@dataclass(frozen=True)
class PluginRow:
    name: str
    source: str  # "builtin" (distribution agent-engine) | "installed"
    state: str  # "loaded" | "off: settings" | "failed: <reason>"
    tools: tuple[str, ...] = ()
    commands: tuple[str, ...] = ()


class LoadedCommand(NamedTuple):
    plugin: str
    command: PluginCommand


def _cut(text: str) -> str:
    return escape(text[:WARNING_LIMIT])


def _valid_command(item: object) -> bool:
    try:
        return (
            isinstance(item, PluginCommand)
            and isinstance(item.name, str)
            and COMMAND_NAME.fullmatch(item.name) is not None
            and isinstance(item.help, str)
            and callable(item.run)
        )
    except Exception:
        return False


def _failed(name: str, exc: Exception) -> str:
    return _cut(f"plugin {name} failed: {type(exc).__name__}: {exc}")


@dataclass(frozen=True)
class Plugins:
    rows: tuple[PluginRow, ...] = ()
    tools: tuple[Tool, ...] = ()
    warnings: tuple[str, ...] = ()
    commands: tuple[LoadedCommand, ...] = ()
    active: tuple[tuple[str, Any], ...] = ()  # the loaded plugin objects by name, in load order
    watch_roots: tuple[tuple[str, Path], ...] = ()  # (plugin name, folder) the config watch fingerprints
    trust: tuple[tuple[str, TrustNeeds], ...] = ()  # what each plugin said its settings need trusted (name order)
    # Hook failures at run time, each reported once per (plugin, hook); read from any thread, so under `lock`.
    _pending: list[str] = field(default_factory=list, compare=False, repr=False)
    _reported: set[tuple[str, str]] = field(default_factory=set, compare=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, compare=False, repr=False)

    @classmethod
    def empty(cls) -> Plugins:
        return cls()

    def _record(self, name: str, hook: str, exc: Exception) -> None:
        with self._lock:
            if (name, hook) not in self._reported:
                self._reported.add((name, hook))
                self._pending.append(_failed(name, exc))

    def take_warnings(self) -> list[str]:
        """The hook failures recorded since the last call (each (plugin, hook) only once per run)."""
        with self._lock:
            taken, self._pending[:] = list(self._pending), []
        return taken

    def prompt_sections(self, window: int, chars_per_token: int) -> list[str]:
        """The non-empty prompt sections of the active plugins in load order; a raising hook gives none."""
        sections: list[str] = []
        for name, plugin in self.active:
            hook = getattr(plugin, "prompt_section", None)
            if hook is None:
                continue
            try:
                text = hook(window, chars_per_token)
            except Exception as exc:
                self._record(name, "prompt_section", exc)
                continue
            if isinstance(text, str) and text:
                sections.append(text)
        return sections

    @property
    def has_session_hook(self) -> bool:
        return any(getattr(plugin, "session_reset", None) is not None for _, plugin in self.active)

    @property
    def has_after_write(self) -> bool:
        return any(getattr(plugin, "after_write", None) is not None for _, plugin in self.active)

    @staticmethod
    def failure(name: str, exc: Exception) -> str:
        """`plugin <name> failed: <Class>: <text>`, escaped and cut like every plugin failure."""
        return _failed(name, exc)

    async def after_write(
        self, path: Path, room_of: Callable[[], int]
    ) -> AsyncIterator[tuple[str, AfterWrite | Exception | None]]:
        """Run each active plugin's `after_write(path, room_of())` one after another in name order (`room_of` is
        asked just before each hook, so it sees the output as the earlier plugins left it); yields `(name,
        AfterWrite | None | the exception it raised)`. A wrong answer is a `TypeError`. A cancel propagates."""
        for name, plugin in sorted(self.active, key=lambda item: item[0]):
            hook = getattr(plugin, "after_write", None)
            if hook is None:
                continue
            try:
                outcome = await hook(path, max(0, room_of()))
                if outcome is not None and not isinstance(outcome, AfterWrite):
                    raise TypeError("after_write must return AfterWrite or None")
            except Exception as exc:
                yield name, exc
                continue
            yield name, outcome

    def session_reset(self) -> None:
        """Tell every active plugin a session starts; a raising hook never stops the others."""
        for name, plugin in self.active:
            hook = getattr(plugin, "session_reset", None)
            if hook is None:
                continue
            try:
                hook()
            except Exception as exc:
                self._record(name, "session_reset", exc)

    def trust_items(self, source: Literal["project", "global"]) -> list[TrustItems]:
        """The plugins' items for the project or the global trust prompt, in name order (none when a plugin has none)."""
        return trust_items_of(self.trust, source)

    def trust_withdraw(self, project: bool, global_settings: bool) -> tuple[list[str], list[str]]:
        """Tell each active plugin that has the hook that its project (and/or global) trust is gone; `(clauses, problems)`.
        A plugin that raises is a problem (`could not stop plugin <name> (<Class>)`), never an error."""
        texts: list[str] = []
        problems: list[str] = []
        for name, plugin in self.active:
            hook = getattr(plugin, "trust_withdraw", None)
            if hook is None:
                continue
            clauses: list[str] = []
            for flag, source in ((project, "project"), (global_settings, "global")):
                if not flag:
                    continue
                try:
                    text = hook(source)
                except Exception as exc:
                    problems.append(escape(f"could not stop plugin {name} ({type(exc).__name__})"))
                    continue
                if isinstance(text, str) and text:
                    clauses.append(_cut(text))
            texts.extend(dict.fromkeys(clauses))  # told for both sources, a plugin's same clause is said once
        return texts, problems

    def react(self, paths: Sequence[Path], cause: str, owner_of: Mapping[Path, str]) -> list[WatchReply]:
        """Give each plugin the changed paths under its own watched folders. Any thread; never raises."""
        grouped: dict[str, list[Path]] = {}
        for path in paths:
            for root, owner in owner_of.items():
                if path == root or root in path.parents:
                    grouped.setdefault(owner, []).append(path)
                    break
        replies: list[WatchReply] = []
        for name, plugin in self.active:
            mine = grouped.get(name)
            hook = getattr(plugin, "watch_changed", None)
            if not mine or hook is None:
                continue
            try:
                reply = hook(list(mine), cause)
            except Exception as exc:
                replies.append(self._failure(name, mine, cause, type(exc).__name__))
                continue
            if reply is None:
                continue
            if isinstance(reply, WatchReply) and isinstance(reply.alone, str) and isinstance(reply.clause, str):
                replies.append(WatchReply(escape(reply.alone[:ALONE_LIMIT]), _cut(reply.clause)))
            else:  # the host escapes and cuts what a plugin says; a malformed answer is a plugin failure
                replies.append(self._failure(name, mine, cause, "invalid reply"))
        return replies

    @staticmethod
    def _failure(name: str, mine: Sequence[Path], cause: str, what: str) -> WatchReply:
        files = ", ".join(escape(str(p)) for p in mine[:MAX_FILES])
        more = f" and {len(mine) - MAX_FILES} more" if len(mine) > MAX_FILES else ""
        clause = _cut(f"plugin {name} failed: {what}")
        return WatchReply(f"{files}{more} changed by {cause}; {clause}", clause)

    def busy(self) -> str | None:
        """The first non-empty reason of an active plugin; a raising `busy()` counts as not busy."""
        for _, plugin in self.active:
            check = getattr(plugin, "busy", None)
            if check is None:
                continue
            try:
                reason = check()
            except Exception:
                continue
            if isinstance(reason, str) and reason:
                return reason
        return None

    async def close(self) -> list[str]:
        """Await each active plugin's `close()`; a hook that raises is one warning and the others still run."""
        warnings: list[str] = []
        for name, plugin in self.active:
            hook = getattr(plugin, "close", None)
            if hook is None:
                continue
            try:
                await asyncio.wait_for(hook(), HOOK_TIMEOUT)
            except TimeoutError:
                warnings.append(_cut(f"plugin {name} failed: close timed out after {HOOK_TIMEOUT:g}s"))
            except Exception as exc:
                warnings.append(_failed(name, exc))
        return warnings

    def kill(self) -> list[str]:
        """Call each active plugin's `kill()`; a hook that raises is one warning and the others still run."""
        warnings: list[str] = []
        for name, plugin in self.active:
            hook = getattr(plugin, "kill", None)
            if hook is None:
                continue
            try:
                hook()
            except Exception as exc:
                warnings.append(_failed(name, exc))
        return warnings


def trust_items_of(trust: Sequence[tuple[str, TrustNeeds]], source: Literal["project", "global"]) -> list[TrustItems]:
    """The non-empty items of the project or the global prompt from plugin contributions, in the given order."""
    picked = [n.project if source == "project" else n.global_items for _, n in trust]
    return [items for items in picked if items is not None and items.lines]


def _checked_items(items: object) -> TrustItems | None:
    """`items` validated and made safe to show: lines must already be `visible`-safe (a plugin that sends an escape
    or a run of spaces is failed, not repaired), the other texts are escaped here. Raises on any wrong shape."""
    if items is None:
        return None
    if not isinstance(items, TrustItems):
        raise TypeError("trust items must be TrustItems or None")
    lines, noun = items.lines, items.noun
    if not isinstance(lines, tuple) or not all(isinstance(line, str) for line in lines):
        raise TypeError("trust items: lines must be a tuple of str")
    if not isinstance(noun, tuple) or len(noun) != 2 or not all(isinstance(word, str) for word in noun):
        raise TypeError("trust items: noun must be a pair of str")
    if not all(isinstance(text, str) for text in (items.plural, items.header, items.footer)):
        raise TypeError("trust items: plural, header and footer must be str")
    # `visible` is not idempotent (its space sign would be escaped again), so compare with `escape_display`, which
    # leaves what `visible` produced alone, plus a ban on runs of 3+ spaces (the engine's own lines join a command and its `(env: ...)` note with two).
    if any(escape_display(line) != line or "   " in line for line in lines):
        raise ValueError("trust items: lines must be escaped with sdk.text.visible")
    keys = items.keys
    if keys is not None:
        if not isinstance(keys, tuple) or not all(isinstance(key, str) for key in keys):
            raise TypeError("trust items: keys must be a tuple of str or None")
        if len(keys) != len(lines):
            raise ValueError("trust items: keys must have one entry per line")
        if any(escape_display(key) != key or "   " in key for key in keys):
            raise ValueError("trust items: keys must be escaped with sdk.text.visible")
    return TrustItems(
        lines,
        (escape_display(noun[0]), escape_display(noun[1])),
        escape_display(items.plural),
        escape_display(items.header),
        escape_display(items.footer),
        keys,
        items.next_launch is True,
    )


def _checked_needs(needs: object) -> TrustNeeds | None:
    if needs is None:
        return None
    if not isinstance(needs, TrustNeeds):
        raise TypeError("trust_needs must return TrustNeeds or None")
    if not isinstance(needs.evidence, bytes):
        raise TypeError("trust needs: evidence must be bytes")
    return TrustNeeds(_checked_items(needs.project), _checked_items(needs.global_items), needs.evidence)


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


def trust_contributions(
    found: Sequence[tuple[Any, Plugin | Exception]],
    global_data: Mapping[str, Any] | None,
    project_data: Mapping[str, Any] | None,
    root: Path,
    off: frozenset[str],
) -> tuple[list[tuple[str, TrustNeeds]], dict[str, str], list[str]]:
    """Ask each plugin that is not off and has `trust_needs` what its settings need trusted: `(contributions in name
    order, the failed names with their reason, warnings)`. A plugin that raises, or answers with anything but a well-formed `TrustNeeds` or None
    (see `_checked_items`: its lines must already be `visible`-safe; the other texts are escaped here), is failed: it contributes nothing and the loader does not load it. Only the first of two plugins with a name counts."""
    contributions: list[tuple[str, TrustNeeds]] = []
    failed: dict[str, str] = {}
    warnings: list[str] = []
    seen: set[str] = set()
    for _, plugin in found:
        if isinstance(plugin, Exception) or plugin.name in seen:
            continue
        name = plugin.name
        seen.add(name)
        hook = getattr(plugin, "trust_needs", None)
        if name in off or hook is None:
            continue
        try:
            needs = _checked_needs(hook(global_data, project_data, root))
        except Exception as exc:
            failed[name] = f"{type(exc).__name__}: {exc}"
            warnings.append(_failed(name, exc))
            continue
        if needs is not None:
            contributions.append((name, needs))
    contributions.sort(key=lambda item: item[0])
    return contributions, failed, warnings


_BUILT_IN_NOW = {
    "web": "the web tools are built in",
    "memory": "set AGENT_MEMORY_SHARE=0 to turn memory off",
    "format": "use the hooks/format hook",
    "lsp": "use the hooks/check hook",
}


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
            if name in _BUILT_IN_NOW:
                warnings.append(_cut(f"settings: plugins.{name} is no longer a plugin; {_BUILT_IN_NOW[name]}"))
            elif not isinstance(flag, bool):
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
    reserved_commands: Collection[str] = (),
    failed: Mapping[str, str] | None = None,
) -> Plugins:
    """Ask every plugin that is not off for its tools and commands. `reserved` are the built-in tool names and
    `reserved_commands` the built-in command names, which always win. `failed` maps a plugin name to the reason it
    must not load (its `trust_needs` raised): such a plugin is a `failed` row and is never asked for tools."""
    rows: list[PluginRow] = []
    tools: list[Tool] = []
    commands: list[LoadedCommand] = []
    active: list[tuple[str, Any]] = []
    warnings: list[str] = []
    watch_roots: list[tuple[str, Path]] = []
    taken = set(reserved)
    taken_commands = set(reserved_commands)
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
        if failed is not None and name in failed:
            rows.append(PluginRow(name, source, f"failed: {_cut(failed[name])}"))
            continue
        own: list[str] = []
        try:
            built = list(plugin.tools(ctx._replace(warn=lambda text, own=own: own.append(text))))
        except Exception as exc:
            text = f"{type(exc).__name__}: {exc}"
            warnings.append(_cut(f"plugin {name} failed: {text}"))
            rows.append(PluginRow(name, source, f"failed: {_cut(text)}"))
            continue
        warnings.extend(_cut(f"plugin {name}: {text}") for text in own)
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
        kept_commands: list[str] = []
        offered = getattr(plugin, "commands", None)
        if offered is not None:
            try:
                listed = list(offered())
            except Exception as exc:
                warnings.append(_failed(name, exc))
                listed = []
            for item in listed:
                if not _valid_command(item):
                    shown = item.name if isinstance(item, PluginCommand) and isinstance(item.name, str) else type(item).__name__
                    warnings.append(_cut(f"plugin {name}: command {shown} is invalid; skipped"))
                elif item.name in taken_commands:
                    warnings.append(_cut(f"plugin {name}: command {item.name} already exists; skipped"))
                else:
                    taken_commands.add(item.name)
                    commands.append(LoadedCommand(name, item))
                    kept_commands.append(item.name)
        offered_folders = getattr(plugin, "watch_folders", None)
        if offered_folders is not None:
            try:
                folders = list(offered_folders())
            except Exception as exc:
                warnings.append(_failed(name, exc))
                folders = []
            for folder in folders:
                if isinstance(folder, Path):
                    watch_roots.append((name, folder))
                else:
                    warnings.append(_cut(f"plugin {name}: watch folder {type(folder).__name__} is not a path; skipped"))
        active.append((name, plugin))
        rows.append(PluginRow(name, source, "loaded", tuple(kept), tuple(kept_commands)))
    warnings.extend(_cut(f"settings: plugins: unknown plugin {name}") for name in sorted(off - known))
    return Plugins(tuple(rows), tuple(tools), tuple(warnings), tuple(commands), tuple(active), tuple(watch_roots))
