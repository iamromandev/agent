"""The full-screen terminal UI."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from engine.runtime import NEW, StartChoice, build_runtime

__all__ = ["NEW", "StartChoice", "installed_command_names", "run"]


def _prefs_and_themes(workspace: Path, prefs: Any) -> tuple[Any, list[Any]]:
    """The custom theme files, and `prefs` with their launch warnings added (they show with the others)."""
    import dataclasses

    from textual.theme import BUILTIN_THEMES

    from src.config.themes import global_themes_dir, load_themes, project_themes_dir

    themes, warnings = load_themes(global_themes_dir(), project_themes_dir(workspace), BUILTIN_THEMES)
    return dataclasses.replace(prefs, warnings=(*prefs.warnings, *warnings)), themes


def installed_command_names(found: Sequence[tuple[Any, Any]] | None = None) -> frozenset[str]:
    """The slash-command names of the installed plugins (`--shared` refuses them: the daemon offers no plugins).
    A broken plugin, one without `commands` or a raising `commands()` is ignored; settings switches are not read."""
    from engine.plugins import discover
    from sdk.plugins import PluginCommand

    names: set[str] = set()
    for _, plugin in discover() if found is None else found:
        offered = None if isinstance(plugin, Exception) else getattr(plugin, "commands", None)
        if offered is None:
            continue
        try:
            names.update(c.name for c in offered() if isinstance(c, PluginCommand) and isinstance(c.name, str))
        except Exception:
            continue
    return frozenset(names)


def run(workspace: Path, start: StartChoice = NEW, model: str | None = None, shared: bool = False) -> int:
    """Open the coding agent for `workspace` (a folder) and block until the user quits; returns the exit code.

    `model` (`--model`) is the model for this launch only: it beats `AGENT_MODEL` and the project's `model` key.
    `shared` (`--shared`): the session lives in the folder's daemon (started when none runs), shared with every other
    `--shared` client of the folder; plain `agent` never touches the daemon."""
    if shared:
        return run_shared(workspace, start, model)
    from engine.host.port import LocalPort
    from engine.host.session import SessionHost
    from engine.mentions_index import FileIndex
    from engine.preferences import save_theme

    from src.config.keymap import build_keymap
    from src.config.prefs import load_prefs
    from src.ui.app import BUILTINS, AgentApp

    rt = build_runtime(workspace, BUILTINS, model=model, checkpoints=True, images=True, memory=True)
    prefs, themes = _prefs_and_themes(rt.root, load_prefs(rt.root))

    async def save_theme_here(name: str) -> None:  # the write is the agent's own: the config watch does not react
        await asyncio.to_thread(save_theme, name, watch=rt.config_watch)

    try:
        # The live session; the app drives it through the in-process port.
        host = SessionHost(
            rt.agent_factory,
            rt.provider,
            rt.root,
            window_cap=rt.settings.num_ctx,
            store=rt.store,
            recorder_factory=rt.recorder_factory,
            catalog=rt.catalog,
            vision=rt.vision,
            guard=rt.guard,
            permissions=rt.permissions.rules,
            hooks=rt.hooks,
        )
        index = FileIndex(rt.root, rt.guard)
        rt.files.fn = lambda: index.files() if index.ready else None  # `PluginContext.files` for plugins
        # Closed by the app on unmount, inside the loop that owns the connections and the terminals' readers.
        app = AgentApp(
            LocalPort(host, index),
            start=start,
            on_close=rt.close,
            terminals=rt.terminals,
            mcp=rt.mcp,
            mcp_trust=rt.setup.remember,
            permission_warnings=rt.warnings,
            launch_notices=rt.model_notices,
            commands=rt.commands,
            skills=rt.skills,
            agents=rt.agents,
            paste=rt.paste,
            tasks=rt.tasks,
            config_guard=rt.config_guard,
            held=rt.held,
            plugins=rt.plugins,
            memory=rt.memory,
            providers=rt.providers,
            prefs=prefs,
            themes=themes,
            save_theme=save_theme_here,
            keymap=build_keymap(prefs.global_keys, prefs.project_keys),
        )
    except BaseException:
        rt.abort()  # the app could not be built, so it can never close them
        raise
    try:
        app.run()
    finally:
        try:
            rt.kill_all()
        finally:
            # Config watch warnings the quit checks saw after the transcript was gone (already escaped).
            for text in rt.config_guard.undelivered():
                print(f"warning: {text}", file=sys.stderr)
            for text in rt.late_warnings:  # plugin hooks that failed at quit (already escaped)
                print(f"warning: {text}", file=sys.stderr)
    return app.return_code or 0


def run_shared(workspace: Path, start: StartChoice = NEW, model: str | None = None) -> int:
    """`agent --shared`: make sure the folder's daemon runs, then open the app on a `RemotePort` to it. No runtime is
    built here: terminals, image tools and pasted images are refused in this mode."""
    from engine.server.paths import RunDirError
    from engine.server.serve import ensure_daemon

    from src.ui.app import AgentApp
    from src.ui.remote import RemotePort

    ws = workspace.resolve()
    try:
        socket = ensure_daemon(ws, model)
    except (RunDirError, OSError, TimeoutError) as exc:
        print(f"agent --shared: {exc}", file=sys.stderr)
        return 1
    from src.config.keymap import build_keymap
    from src.config.prefs import load_prefs

    prefs, themes = _prefs_and_themes(ws, load_prefs(ws, report_unreadable=True))  # read here: no runtime in this mode
    port = RemotePort(socket, ws)
    app = AgentApp(
        port,
        start=start,
        model=model,
        plugin_command_names=installed_command_names(),
        prefs=prefs,
        themes=themes,
        save_theme=port.save_theme,  # the daemon writes, under its own config watch
        keymap=build_keymap(prefs.global_keys, prefs.project_keys),
    )
    app.run()
    return app.return_code or 0
