from __future__ import annotations

import asyncio
import dataclasses
import importlib
import os
import signal
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest
from engine import Agent
from engine.agents.loader import Agents
from engine.approval import Approver
from engine.checkpoints.store import CheckpointStore
from engine.commands.builtins import BUILTINS
from engine.commands.loader import Commands
from engine.configguard import ConfigGuard, HeldGlobal
from engine.configwatch import Watch
from engine.hooks.setup import Hooks
from engine.host.port import LocalPort
from engine.host.session import SessionHost
from engine.mcp.hub import McpHub
from engine.mentions_index import FileIndex
from engine.permissions.setup import Rules
from engine.plugins import Plugins, discover, load_plugins
from engine.provider.config import ProvidersSetup
from engine.session import (
    FileRecorder,
    Recorder,
    SessionStore,
    ToolMeta,
    sessions_root,
    workspace_dir,
)
from engine.skills.loader import Skills
from engine.tasks.worktree import WorktreeStore
from engine.terminal.manager import TerminalManager
from engine.testing.fakes import FakeCatalog, Gate, ScriptedProvider
from engine.tools import default_tools, read_only_tools
from sdk.guardrails.setup import Guardrails
from sdk.plugins import PluginContext
from sdk.provider import Message, ProviderEvent
from sdk.testing.helpers import assert_all_gone
from sdk.tools.base import Tool, ToolContext
from textual.pilot import Pilot

from src.config.keymap import Keymap
from src.config.prefs import Prefs
from src.config.themes import CustomTheme
from src.ui import NEW, StartChoice
from src.ui.app import AgentApp

WAIT = 5.0  # no test waits longer than this for the app; a regression fails instead of hanging
TEST_LIMIT = 30

AppFactory = Callable[..., AgentApp]


class Terminals:
    """The terminal managers a test made, and every PID they started."""

    def __init__(self) -> None:
        self.managers: list[TerminalManager] = []
        self.pids: list[int] = []

    def make(self, workspace: Path) -> TerminalManager:
        manager = TerminalManager(workspace, grace=0.3)  # a short grace: stopping is quick in tests

        def started(name: str, event: str) -> None:
            if event == "started" and (terminal := manager.get(name)) is not None:
                self.pids.append(terminal.process.pid)

        manager.listen(started)
        self.managers.append(manager)
        return manager


@pytest.fixture(autouse=True)
def _ansi_palette():
    """The palette is process-wide: every test starts and ends on the ANSI one."""
    from src.ui import styles

    styles.set_palette(styles.ANSI)
    yield
    styles.set_palette(styles.ANSI)


@pytest.fixture
async def terminal_pool(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Terminals]:
    """Managers for the test; each is closed afterwards and every process it started must be gone."""
    monkeypatch.setenv("SHELL", "/bin/sh")  # terminals run $SHELL: not the developer's
    made = Terminals()
    yield made
    for manager in made.managers:
        await manager.close_all()
    await assert_all_gone(*made.pids)


@pytest.fixture
def terminal_manager(terminal_pool: Terminals, tmp_path: Path) -> TerminalManager:
    return terminal_pool.make(tmp_path.resolve())


@pytest.fixture
def make_app(tmp_path: Path, terminal_pool: Terminals) -> AppFactory:
    """Build an AgentApp over a ScriptedProvider and a tmp_path workspace."""

    def build(
        script: list[list[ProviderEvent | Gate]] | None = None,
        *,
        delay: float = 0.0,
        model: str = "fake",
        context_window: int = 1000,
        check_result: str | None = None,
        max_steps: int = 5,
        workspace: Path | None = None,
        on_close: Callable[[], Awaitable[None]] | None = None,
        start: StartChoice = NEW,
        compact_at: float = 0.8,
        compact_keep_turns: int = 2,
        tools: bool = True,
        terminals: bool | TerminalManager = False,
        mcp: McpHub | None = None,
        mcp_trust: Callable[[], None] | None = None,
        permissions: Rules | None = None,
        permission_warnings: Sequence[str] = (),
        task: bool = False,
        commands: Commands | None = None,
        skills: Skills | None = None,
        agents: Agents | None = None,
        guard: Guardrails | None = None,
        hooks: Hooks | None = None,
        catalog: FakeCatalog | None = None,
        window_cap: int = 8192,
        launch_notices: Sequence[str] = (),
        checkpoints: CheckpointStore | None = None,
        extra_tools: list[Tool] | None = None,
        config_guard: ConfigGuard | None = None,
        watch: Watch | None = None,
        held: HeldGlobal | None = None,
        tasks: WorktreeStore | None = None,
        plugins: Plugins | None = None,
        providers: ProvidersSetup | None = None,
        prefs: Prefs | None = None,
        themes: Sequence[CustomTheme] = (),
        save_theme: Callable[[str], Awaitable[None]] | None = None,
        keymap: Keymap | None = None,
    ) -> AgentApp:
        """Wired like `src.ui.run`: sessions are saved under the test's own sessions folder."""
        root = (workspace or tmp_path).resolve()
        provider = ScriptedProvider(
            script or [], delay=delay, model=model, context_window=context_window, check_result=check_result
        )
        sessions = sessions_root(None)  # AGENT_SESSIONS_DIR: a folder of this test only
        manager: TerminalManager | None = None
        if isinstance(terminals, TerminalManager):
            manager = terminals
        elif terminals:  # a manager of this test: its processes are stopped (and checked) when the test ends
            manager = terminal_pool.make(root)

        def new_recorder() -> Recorder:
            return FileRecorder(workspace_dir(sessions, root), root)

        def factory(approver: Approver) -> Agent:
            return Agent(
                provider,
                default_tools(manager, skills=skills, extra=plugins.tools if plugins is not None else ()) if tools else [],
                approver,
                ToolContext(root, 5.0, guard=guard),
                max_steps,
                recorder=new_recorder(),
                compact_at=compact_at,
                compact_keep_turns=compact_keep_turns,
                extra_tools=(lambda: [*(mcp.tools() if mcp is not None else []), *(extra_tools or [])])
                if mcp is not None or extra_tools
                else None,
                task_tools=read_only_tools() if task else None,
                agents=agents,
                rules=permissions,
                hooks=hooks,
                checkpoints=checkpoints,
                watch=watch,
                plugins=plugins,
            )

        host = SessionHost(
            factory,
            provider,
            root,
            window_cap=window_cap,
            store=SessionStore(sessions, root),
            recorder_factory=new_recorder,
            catalog=catalog if catalog is not None else FakeCatalog([model]),
            guard=guard,
            permissions=permissions,
            hooks=hooks,
        )
        return AgentApp(
            LocalPort(host, FileIndex(root, host.guard)),
            start=start,
            on_close=on_close,
            terminals=manager,
            mcp=mcp,
            mcp_trust=mcp_trust,
            permission_warnings=permission_warnings,
            commands=commands,
            skills=skills,
            agents=agents,
            launch_notices=launch_notices,
            config_guard=config_guard,
            held=held,
            tasks=tasks,
            plugins=plugins,
            providers=providers,
            prefs=prefs,
            themes=themes,
            save_theme=save_theme,
            keymap=keymap,
        )

    return build


ImagePluginFactory = Callable[..., Plugins]


@pytest.fixture
def image_plugins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ImagePluginFactory:
    """`Plugins` holding a real `ImagePlugin` whose mflux commands are fakes (`image.testing.fake_mflux`).

    The plugin is loaded by name: the image extra exists only on Apple Silicon, so a static import would not resolve
    on Linux CI (the tests that use this fixture are skipped there)."""
    pytest.importorskip("image.main")
    plugin_module = importlib.import_module("image.main")
    gen_module = importlib.import_module("image.clients.mflux")
    fakes = importlib.import_module("image.testing")

    def build(
        *,
        generate: bool = True,
        edit: bool = True,
        upscale: bool = True,
        hf: Path | None = None,
        model: str = "org/gen",
        workspace: Path | None = None,
        guard: Guardrails | None = None,
    ) -> Plugins:
        root = (workspace or tmp_path).resolve()
        folder = tmp_path / "bin"
        folder.mkdir(exist_ok=True)
        mflux = fakes.fake_mflux(folder)
        answers = {
            gen_module.COMMAND: mflux if generate else None,
            gen_module.EDIT_COMMAND: mflux if edit else None,
            gen_module.UPSCALE_COMMAND: mflux if upscale else None,
            "hf": hf,
        }
        monkeypatch.setattr(gen_module, "find_mflux", lambda command=gen_module.COMMAND, **_: answers.get(command))
        monkeypatch.setenv("AGENT_IMAGE_MODEL", model)
        monkeypatch.setenv("AGENT_IMAGE_EDIT_MODEL", "org/edit")
        monkeypatch.setenv("AGENT_IMAGE_UPSCALE_MODEL", "seedvr2-3b")
        found = discover([SimpleNamespace(name="image", load=lambda: plugin_module.ImagePlugin(), dist=None)])
        return load_plugins(
            found,
            PluginContext(None, guard or Guardrails.off(root), root),
            off=frozenset(),
            reserved=set(),
            reserved_commands=BUILTINS,
        )

    return build


@pytest.fixture
def memory_plugins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Plugins]:
    """`Plugins` holding only the real memory plugin (never the venv-discovered ones), over a data folder of this test."""
    from memory.main import MemoryPlugin

    def build(workspace: Path | None = None, share: str | None = None) -> Plugins:
        root = (workspace or tmp_path).resolve()
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path.parent / f"{tmp_path.name}-memdata"))
        monkeypatch.setenv("HOME", str(tmp_path.parent / f"{tmp_path.name}-home"))
        if share is not None:
            monkeypatch.setenv("AGENT_MEMORY_SHARE", share)
        found = discover([SimpleNamespace(name="memory", load=lambda: MemoryPlugin(), dist=None)])
        return load_plugins(
            found,
            PluginContext(None, Guardrails.off(root), root),
            off=frozenset(),
            reserved=set(),
            reserved_commands=BUILTINS,
        )

    return build


@pytest.fixture
def format_plugins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Plugins]:
    """`Plugins` holding only the real format plugin (never the venv-discovered ones), for these `format` settings
    (no real formatter on PATH takes part)."""
    from format_plugin.main import FormatPlugin

    empty = tmp_path.parent / f"{tmp_path.name}-emptybin"
    empty.mkdir(exist_ok=True)
    monkeypatch.setenv("PATH", str(empty))

    def build(settings: dict | None = None, workspace: Path | None = None) -> Plugins:
        root = (workspace or tmp_path).resolve()
        plugin = FormatPlugin()
        plugin.trust_needs(settings, None, root)  # as the host asks before it loads
        found = discover([SimpleNamespace(name="format", load=lambda: plugin, dist=None)])
        return load_plugins(
            found,
            PluginContext(None, Guardrails.off(root), root, global_active=lambda: True, project_trusted=lambda: True),
            off=frozenset(),
            reserved=set(),
            reserved_commands=BUILTINS,
        )

    return build


WorkflowPluginFactory = Callable[..., Plugins]


@pytest.fixture
def workflow_plugins(tmp_path: Path) -> WorkflowPluginFactory:
    """`Plugins` holding the real workflows plugin (never the venv-discovered ones) with these recipes, a run index of
    this test and no real timing file; `also` merges another `Plugins` (e.g. the image plugin) in."""
    from workflows_plugin.main import WorkflowsPlugin
    from workflows_plugin.recipes.loader import Workflows
    from workflows_plugin.runs.index import RunIndex
    from workflows_plugin.runs.timings import TimingStore

    def build(
        recipes: dict | None = None,
        *,
        workspace: Path | None = None,
        also: Plugins | None = None,
        off: bool = False,
    ) -> Plugins:
        root = (workspace or tmp_path).resolve()
        plugin = WorkflowsPlugin(
            workflows=Workflows(recipes or {}, []),
            index=RunIndex(tmp_path / "data" / "runs.json"),
            timings=TimingStore(None),
        )
        found = discover([SimpleNamespace(name="workflows", load=lambda: plugin, dist=None)])
        loaded = load_plugins(
            found,
            PluginContext(None, Guardrails.off(root), root, global_active=lambda: True, project_trusted=lambda: True),
            off=frozenset({"workflows"}) if off else frozenset(),
            reserved=set(),
            reserved_commands=BUILTINS,
        )
        if also is None:
            return loaded
        return dataclasses.replace(
            loaded,
            rows=(*also.rows, *loaded.rows),
            tools=(*also.tools, *loaded.tools),
            commands=(*also.commands, *loaded.commands),
            active=(*also.active, *loaded.active),
            watch_roots=(*also.watch_roots, *loaded.watch_roots),
        )

    return build


SavedMessages = Sequence[tuple[Message, ToolMeta | None]]


@pytest.fixture
def save_session(tmp_path: Path) -> Callable[..., Path]:
    """Write a session file for the test workspace through a real FileRecorder; returns its path.

    `age` is how many seconds ago it was last updated (its mtime), so tests can order sessions.
    """

    def save(messages: SavedMessages, *, workspace: Path | None = None, age: float = 0.0) -> Path:
        root = (workspace or tmp_path).resolve()
        recorder = FileRecorder(workspace_dir(sessions_root(None), root), root)
        for message, meta in messages:
            recorder.message(message, meta)
        recorder.close()
        assert recorder.path is not None
        when = time.time() - age
        os.utime(recorder.path, (when, when))
        return recorder.path

    return save


def chat(user: str, assistant: str) -> list[tuple[Message, ToolMeta | None]]:
    """One saved exchange."""
    return [(Message("user", user), None), (Message("assistant", assistant), None)]


async def until(pilot: Pilot, condition: Callable[[], bool], timeout: float = 5.0) -> None:
    """Let the app process messages until `condition()` holds."""
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached in time")
        await pilot.pause(0.01)
    await asyncio.sleep(0)


async def type_and_send(pilot: Pilot, text: str) -> None:
    await pilot.press(*text)
    await pilot.press("enter")


def scripted(app: AgentApp) -> ScriptedProvider:
    assert isinstance(app.provider, ScriptedProvider)
    return app.provider


def dialog_ready(app: AgentApp) -> bool:
    """The approval dialog is on top and ready for keys: mounted, its options mounted and focused. `push_screen` makes
    it `app.screen` before it is composed, so a key pressed earlier may land elsewhere."""
    from textual.widgets import OptionList

    from src.ui.screens.approval import ApprovalScreen

    screen = app.screen
    if not isinstance(screen, ApprovalScreen) or not screen.is_mounted:
        return False
    options = screen.query(OptionList)
    return bool(options) and options.first().is_mounted and screen.focused is options.first()


async def dialog(pilot: Pilot) -> None:
    """Wait until the approval dialog is ready for keys (see `dialog_ready`)."""
    app = pilot.app
    assert isinstance(app, AgentApp)
    await until(pilot, lambda: dialog_ready(app))


async def choose(pilot: Pilot, option_id: str) -> None:
    """Pick an approval option without depending on where the highlight starts, then press Enter."""
    from textual.widgets import OptionList

    from src.ui.screens.approval import ApprovalScreen

    await dialog(pilot)
    screen = pilot.app.screen
    assert isinstance(screen, ApprovalScreen)
    options = screen.query_one(OptionList)
    options.highlighted = options.get_option_index(option_id)
    await pilot.press("enter")


@pytest.fixture(autouse=True)
def _colour(monkeypatch: pytest.MonkeyPatch) -> None:
    """Textual turns every colour grey when `NO_COLOR` is set at app start, and `uv run` sets `NO_COLOR=1` for the
    processes it starts, so the look tests would depend on how pytest was launched."""
    monkeypatch.delenv("NO_COLOR", raising=False)


@pytest.fixture(autouse=True)
def _test_time_limit():
    """Net for anything not covered by a bounded wait (a shutdown that never ends, a stuck key press).

    The event loop runs in the main thread, so an alarm that raises there fails the test.
    """

    def fail(signum: int, frame: object) -> None:
        raise TimeoutError(f"test ran longer than {TEST_LIMIT}s")

    previous = signal.signal(signal.SIGALRM, fail)
    signal.alarm(TEST_LIMIT)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


async def settled(app: AgentApp) -> None:
    """Wait for the app's workers and the session host's job to finish and their events to be drawn, at most WAIT
    seconds."""

    async def quiet() -> None:
        while True:
            await app.workers.wait_for_complete()
            await app._local().idle()
            if all(worker.is_finished for worker in app.workers) and not app.host.busy_tasks():
                return

    await asyncio.wait_for(quiet(), WAIT)


async def reached(gate: Gate) -> None:
    """Wait for a provider (or other fake) to arrive at its gate, at most WAIT seconds."""
    await asyncio.wait_for(gate.reached.wait(), WAIT)
