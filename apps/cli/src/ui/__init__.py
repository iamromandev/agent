"""The full-screen terminal UI."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from engine.runtime import NEW, StartChoice, build_runtime

__all__ = ["NEW", "StartChoice", "run"]


def _prefs_and_themes(workspace: Path, prefs: Any) -> tuple[Any, list[Any]]:
    """The custom theme files, and `prefs` with their launch warnings added (they show with the others)."""
    import dataclasses

    from textual.theme import BUILTIN_THEMES

    from src.config.themes import global_themes_dir, load_themes, project_themes_dir

    themes, warnings = load_themes(global_themes_dir(), project_themes_dir(workspace), BUILTIN_THEMES)
    return dataclasses.replace(prefs, warnings=(*prefs.warnings, *warnings)), themes


def _shared_redact(workspace: Path) -> Callable[[str], str]:
    """The redactor for `--shared`, where no runtime is built here: the same guard a local run builds, from both settings
    files and this process's secret environment values. If it cannot be built, every call raises (nothing is saved)."""
    from engine.export.setup import export_guard

    try:
        guard = export_guard(workspace)
    except Exception as error:
        problem = type(error).__name__

        def refuse(text: str) -> str:
            raise RuntimeError(f"no redactor ({problem})")

        return refuse
    return lambda text: guard.redactor.redact(text)[0]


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
    from src.ui.history import PromptHistory, history_path

    rt = build_runtime(workspace, BUILTINS, model=model, checkpoints=True, images=True, memory=True, lsp=True, ask_user=True)
    prefs, themes = _prefs_and_themes(rt.root, load_prefs(rt.root))

    async def save_theme_here(name: str) -> None:  # the write is the agent's own: the config watch does not react
        await asyncio.to_thread(save_theme, name, watch=rt.config_watch)

    try:
        # The live session; the app drives it through the in-process port.
        host = SessionHost(
            rt.agent_factory,
            rt.provider,
            rt.root,
            windows=rt.windows,
            store=rt.store,
            recorder_factory=rt.recorder_factory,
            catalog=rt.catalog,
            vision=rt.vision,
            guard=rt.guard,
            permissions=rt.permissions.rules,
            hooks=rt.hooks,
        )
        index = FileIndex(rt.root, rt.guard)
        # Closed by the app on unmount, inside the loop that owns the connections and the terminals' readers.
        app = AgentApp(
            LocalPort(host, index),
            start=start,
            on_close=rt.close,
            terminals=rt.terminals,
            mcp=rt.mcp,
            lsp=rt.lsp,
            instruction_sources=rt.instruction_sources,
            questions=rt.questions,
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
            memory=rt.memory,
            providers=rt.providers,
            connections=rt.connections,
            prefs=prefs,
            themes=themes,
            save_theme=save_theme_here,
            keymap=build_keymap(prefs.global_keys, prefs.project_keys),
            history=PromptHistory(history_path(rt.root), lambda text: rt.guard.redactor.redact(text)[0]),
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
    return app.return_code or 0


def run_shared(workspace: Path, start: StartChoice = NEW, model: str | None = None) -> int:
    """`agent --shared`: make sure the folder's daemon runs, then open the app on a `RemotePort` to it. No runtime is
    built here: terminals and pasted images are refused in this mode."""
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
    from src.ui.history import PromptHistory, history_path

    prefs, themes = _prefs_and_themes(ws, load_prefs(ws, report_unreadable=True))  # read here: no runtime in this mode
    port = RemotePort(socket, ws)
    app = AgentApp(
        port,
        start=start,
        model=model,
        prefs=prefs,
        themes=themes,
        save_theme=port.save_theme,  # the daemon writes, under its own config watch
        keymap=build_keymap(prefs.global_keys, prefs.project_keys),
        history=PromptHistory(history_path(ws), _shared_redact(ws)),
    )
    app.run()
    return app.return_code or 0
