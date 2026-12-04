"""The wiring of a run: settings, clients, rules, guardrails, hooks, tools and MCP, shared by the app and the daemon.

UI-free (no Textual): `cli.tui.run` builds the app from a `Runtime`."""

from __future__ import annotations

import asyncio
import builtins
import contextlib
import dataclasses
import os
import sys
import tempfile
from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from src.plugins import Plugins

if TYPE_CHECKING:
    from sdk.guardrails.setup import Guardrails
    from sdk.models import ModelCatalog, ModelInfo
    from sdk.provider import SwitchableProvider

    from src import Agent
    from src.agents.loader import Agents
    from src.approval import Approver
    from src.checkpoints.store import CheckpointStore
    from src.client import OllamaClient, SearxClient, WebClient
    from src.client.clipboard import PasteFolder
    from src.commands.loader import Commands
    from src.config.settings import Settings
    from src.configguard import ConfigGuard, HeldGlobal
    from src.configwatch import ConfigWatch
    from src.format.runner import FormatHub
    from src.hooks.runner import ProcessRunner
    from src.hooks.setup import Hooks
    from src.image_pull import ImagePuller
    from src.imagegen import MfluxGenerator
    from src.lsp.hub import LspHub
    from src.mcp.contract import McpConnector
    from src.mcp.hub import McpHub
    from src.mcp.setup import McpSetup
    from src.memory.store import MemoryStore
    from src.permissions.setup import PermissionSetup
    from src.provider.vision import VisionCheck
    from src.session import Recorder, SessionStore
    from src.skills.loader import Skills
    from src.tasks.worktree import WorktreeStore
    from src.terminal.manager import TerminalManager
    from src.workflows.loader import Workflows


@dataclass(frozen=True)
class StartChoice:
    """How a run begins: a new session, the latest one, the picker, or a session by id prefix."""

    kind: Literal["new", "continue", "pick", "resume"]
    session_id: str | None = None


NEW = StartChoice("new")


def _last_check(watch: ConfigWatch) -> None:
    """A check with the background cause that never raises: the end of the build, and the quit checks after every
    child process group was stopped."""
    from src.configwatch import Cause

    with contextlib.suppress(Exception):
        watch.check(Cause.background())


# every built-in tool name, the conditionally built ones included: a plugin may not take any of them
_BUILTIN_TOOLS = frozenset(
    {
        "read", "glob", "grep", "write", "edit", "bash", "todo", "term_start", "term_read", "term_stop",
        "web_fetch", "web_search", "skill", "generate_image", "edit_image", "upscale_image",
        "task", "tasks", "memory", "lsp",
    }
)  # fmt: skip


def _tool_types(plugin: Any) -> list[Any]:
    """A plugin's tool classes for the rules probe; a plugin that raises here is reported when it loads."""
    try:
        return list(plugin.tool_types())
    except Exception:
        return []


def _image_generators(
    commands: tuple[Path | None, Path | None, Path | None], settings: Settings, guard: Guardrails
) -> tuple[MfluxGenerator | None, MfluxGenerator | None, MfluxGenerator | None]:
    """The mflux generators (generate_image, edit_image, upscale_image) for the main agent; each is None when mflux
    was not asked for or its own command was not found."""
    from src.imagegen import EDIT_EXTRA, UPSCALE_EXTRA, MfluxGenerator

    generate, edit, upscale = commands
    imager = None if generate is None else MfluxGenerator(generate, settings.image_model, settings.image_timeout, guard)
    editor = (
        None
        if edit is None
        else MfluxGenerator(edit, settings.image_edit_model, settings.image_timeout, guard, extra=EDIT_EXTRA)
    )
    upscaler = (
        None
        if upscale is None
        else MfluxGenerator(
            upscale, settings.image_upscale_model, settings.image_timeout, guard, extra=UPSCALE_EXTRA, kind="upscale"
        )
    )
    return imager, editor, upscaler


@dataclass
class Runtime:
    """Everything a launch builds once. `close` (async, inside the loop that owns the connections) and `kill_all`
    (sync fallback after that loop is gone) stop what the run started; `abort` is for a launch that fails before
    anything could call `close`."""

    settings: Settings
    root: Path
    client: OllamaClient
    web: WebClient
    search: SearxClient | None
    provider: SwitchableProvider
    store: SessionStore
    recorder_factory: Callable[[], Recorder]
    agent_factory: Callable[[Approver], Agent]
    mcp: McpHub
    setup: McpSetup
    permissions: PermissionSetup
    hooks: Hooks
    hook_runner: ProcessRunner
    guard: Guardrails
    lsp: LspHub | None
    checkpoints: CheckpointStore | None
    terminals: TerminalManager | None
    commands: Commands
    skills: Skills
    agents: Agents
    workflows: Workflows
    catalog: ModelCatalog
    vision: VisionCheck  # shared by the app, the daemon and the agents: one answer per model
    config_watch: ConfigWatch  # the agent's own config and trust files, checked around every command
    config_guard: ConfigGuard  # what happens on a change; its `listeners` hear the warning text
    global_held: bool  # the global marker was set at launch: global allow rules, hooks and servers wait for trust
    held: HeldGlobal  # and what else it holds until the next launch: global keepEnv, commands, skills, agents, workflows
    model_notices: list[str]
    warnings: tuple[str, ...]
    close: Callable[[], Awaitable[None]]
    paste: PasteFolder
    images: ImagePuller | None = None  # the app only: `/images` and the tools' refusal while a warm-up runs
    format: FormatHub | None = None  # formatters after write/edit; None unless the settings turn them on
    tasks: WorktreeStore | None = None  # private copies for the `tasks` tool: the app in a git repository only
    memory: MemoryStore | None = None  # persistent memory: the app's main agent only, when the share is above 0 and the store is usable
    plugins: Plugins = field(default_factory=Plugins.empty)  # installed plugins (the app only): rows, tools, warnings
    late_warnings: list[str] = field(default_factory=list)  # from plugin hooks at quit: printed on stderr after `kill_all`

    def kill_all(self) -> None:
        """Synchronous fallback once the loop is gone: whatever `close` did not stop is killed."""
        if self.images is not None:
            self.images.kill_all()  # a warm-up's mflux (a no-op once `close` ran)
        with contextlib.suppress(Exception):
            self.late_warnings.extend(self.plugins.kill())  # a plugin's kill hook; a failure is a warning
        self.hook_runner.kill_all()  # nor a hook (a no-op once `close` ran)
        if self.lsp is not None:
            self.lsp.kill_all()  # a language server's process group (a no-op once `close` ran)
        if self.format is not None:
            self.format.kill_all()  # a formatter still running
        self.paste.remove()  # pasted images (idempotent)
        if self.tasks is not None:
            self.tasks.close()  # idempotent
        if self.checkpoints is not None:
            self.checkpoints.close()  # idempotent: the shadow folder is gone after the first call
        self.mcp.kill_all()  # a server still running means `close` never ran, and its loop is gone
        if self.terminals is not None and self.terminals.names():  # none when `close` ran
            self.terminals.kill_all()
        _last_check(self.config_watch)  # what they wrote before they died

    def abort(self) -> None:
        """Close the web and search clients of a launch that failed before it could be closed (no loop is running)."""
        with contextlib.suppress(Exception):
            self.plugins.kill()
        _abort(self.web, self.search)


def _tasks_store(root: Path, guard: Guardrails, images: bool) -> WorktreeStore | None:
    """The copies behind the `tasks` tool: the app's main agent only (`images`), in a git repository, with git found."""
    from src.checkpoints.git import MIN_GIT, find_git, git_version
    from src.mcp.trust import trust_store_path
    from src.tasks.worktree import WorktreeStore, prune_runs

    if not images or not any((folder / ".git").exists() for folder in (root, *root.parents)):
        return None
    env = guard.env.filter(os.environ)
    git = find_git(env, root.resolve())
    found = git_version(git, env) if git is not None else None
    if git is None or found is None or found < MIN_GIT:
        return None
    tasks_root = trust_store_path(os.environ, "tasks")
    prune_runs(tasks_root)  # dead runs' folders (`<hash>-<pid>`), 7 days after their newest copy: kept for review
    return WorktreeStore(root, tasks_root, guard, env, git)


class _ListOnce:
    """A catalog whose `list()` asks once per launch (the launch model and the agents' models share the answer;
    a `CatalogError` is kept too). A call that is cancelled or times out is not kept."""

    def __init__(self, inner: ModelCatalog) -> None:
        self._inner = inner
        self._models: builtins.list[ModelInfo] | None = None
        self._error: Exception | None = None

    async def list(self) -> builtins.list[ModelInfo]:
        if self._error is not None:
            raise self._error
        if self._models is None:
            try:
                self._models = await self._inner.list()
            except Exception as error:
                self._error = error
                raise
        return builtins.list(self._models)

    async def context_length(self, name: str) -> int | None:
        return await self._inner.context_length(name)

    async def capabilities(self, name: str) -> tuple[str, ...]:
        return await self._inner.capabilities(name)


def _abort(web: WebClient, search: SearxClient | None) -> None:
    try:
        asyncio.run(web.aclose())
    finally:
        if search is not None:
            asyncio.run(search.aclose())


def build_runtime(
    workspace: Path,
    builtins: Collection[str],
    *,
    model: str | None = None,
    terminals: bool = True,
    provider: SwitchableProvider | None = None,
    connector: McpConnector | None = None,
    checkpoints: bool = False,
    catalog: ModelCatalog | None = None,
    images: bool = False,
    plugins_found: list[Any] | None = None,
) -> Runtime:
    """Read the settings files once and wire the run for `workspace` (a folder).

    `model` (`--model`) is the model for this launch only: it beats `AGENT_MODEL` and the project's `model` key.
    `builtins` are the slash commands a custom command may not shadow. With `terminals=False` there is no
    terminal manager and no `term_*` tool. `provider` replaces the Ollama one and skips the launch model lookup
    (for tests), and so does `connector` for the MCP servers. `images=True` (the app) offers `generate_image` to the main agent when
    mflux is found. `checkpoints=True` (the app) snapshots the workspace around each turn for `/undo`."""
    from sdk.guardrails.setup import Guardrails
    from sdk.guardrails.setup import prepare as prepare_guardrails
    from sdk.models import SHOW_TIMEOUT, SLOW_AFTER, CatalogError, launch_model, shown_name
    from sdk.plugins import PluginContext
    from sdk.tools.base import ToolContext

    from src import Agent
    from src.agents.loader import load_agents
    from src.checkpoints.setup import prepare_checkpoints
    from src.client import OllamaClient, SearxClient, WebClient
    from src.client.clipboard import PasteFolder
    from src.client.clipboard import prune_stale as prune_pastes
    from src.client.mcp import SdkConnector
    from src.client.ollama import OllamaCatalog, OllamaUnreachable
    from src.commands.loader import load_commands
    from src.config.settings import get_settings
    from src.configguard import ConfigGuard, GlobalMarker, HeldGlobal, marker_path
    from src.configwatch import Cause, ConfigWatch, WatchedSet
    from src.format.config import read_format
    from src.format.runner import FormatHub
    from src.hooks.runner import ProcessRunner
    from src.hooks.setup import prepare as prepare_hooks
    from src.image_pull import HF_COMMAND, ImagePuller
    from src.imagegen import EDIT_COMMAND, UPSCALE_COMMAND, find_mflux
    from src.lsp.config import read_lsp
    from src.lsp.hub import LspHub
    from src.mcp.config import global_config_path, normalise_url
    from src.mcp.hub import McpHub
    from src.mcp.oauth import OAuthStore, oauth_store_path
    from src.mcp.setup import prepare
    from src.mcp.trust import TrustStore, trust_store_path
    from src.memory.store import MemoryStore
    from src.permissions import setup as permission_setup
    from src.permissions.config import global_settings_path, project_settings_path
    from src.plugins import discover, load_plugins, read_switches
    from src.provider.ollama import OllamaProvider
    from src.provider.vision import VisionCheck
    from src.session import FileRecorder, SessionStore, sessions_root, workspace_dir
    from src.skills.loader import builtin_skills_dir, load_skills
    from src.terminal.manager import TerminalManager
    from src.tools import default_tools, read_only_tools
    from src.workflows.loader import load_workflows

    root = workspace.resolve()
    # The config watch's baseline comes first, before any loader reads a config file: a change between this and the
    # end of the build is reported by the first check. Its reaction object is bound once the rules and the hub exist.
    settings = get_settings()
    config_watch = ConfigWatch(WatchedSet.for_run(root, os.environ, Path.home(), memory=images and settings.memory_share > 0))
    client = OllamaClient(settings.ollama_url)
    sessions = sessions_root(settings.sessions_dir)
    store = SessionStore(sessions, root)
    web = WebClient(settings.fetch_timeout, settings.fetch_max_bytes)
    search: SearxClient | None = None
    loaded_plugins = Plugins.empty()  # for the failure path below
    try:
        search = SearxClient(settings.search_url, settings.fetch_timeout) if settings.search_url else None
        mcp_store = TrustStore(trust_store_path())
        permission_store = TrustStore(trust_store_path(name="permission-trust.json"))
        # An earlier run saw a command change the global config (the marker): until the user trusts it, its allow
        # rules, hooks and MCP servers are off, its keepEnv is ignored and its commands, skills, agents and workflows
        # are not loaded (the app asks). Read before any loader. Deny rules always apply.
        marker = GlobalMarker(marker_path())
        global_held = marker.active

        skills = load_skills(root, builtin=builtin_skills_dir(), hold_global=global_held)  # read once, like the commands
        # None: no tool, no warning (not macOS arm64, or no extra); each command is found on its own
        image_commands = (
            (find_mflux(), find_mflux(command=EDIT_COMMAND), find_mflux(command=UPSCALE_COMMAND))
            if images
            else (None, None, None)
        )
        # Installed plugins (entry points), found once; their tools reach the app's main agent only (`images`)
        found_plugins = (plugins_found if plugins_found is not None else discover()) if images else []
        plugin_types = [t for _, p in found_plugins if not isinstance(p, Exception) for t in _tool_types(p)]
        agents = load_agents(root, hold_global=global_held)  # same; `model:` names are checked at launch in Phase 3
        workflows = load_workflows(root, hold_global=global_held)  # same: read once (the app's `/workflow` only)
        probe_imager, probe_editor, probe_upscaler = _image_generators(image_commands, settings, Guardrails.off(root))
        # The permission rules: global ones are active; the project's allow rules wait for the user's trust. "Always
        # here" and the trust writes are the agent's own (`own_write`).
        permissions = permission_setup.prepare(
            root,
            global_settings_path(),
            permission_store,
            # to warn about rules that never apply; the manager is only asked for its tools' names, it starts nothing
            permission_setup.tool_keys(
                [*plugin_types, *default_tools(
                    TerminalManager(root),
                    fetcher=web,
                    searcher=search,
                    skills=skills,
                    imager=probe_imager,
                    editor=probe_editor,
                    upscaler=probe_upscaler,
                )],
            ),
            own_write=config_watch.own_write,
        )
        rules = permissions.rules
        # Both MCP files are read once, here; the project's servers stay untrusted until the user says yes, and the
        # trust write is refused once the rules were revoked.
        setup = prepare(root, global_config_path(), mcp_store, config_watch.own_write, revoked=lambda: rules.revoked)
        # The model: --model, then AGENT_MODEL, then the project's `model` key (read without trust: it only picks an
        # installed model), then the default. A throwaway client, because this loop is closed before the app's starts.
        model_notices: list[str] = []

        def say_slow(name: str) -> None:  # before anything is drawn: the user is waiting on Ollama
            print(f"Asking Ollama about {shown_name(name)}…", file=sys.stderr, flush=True)

        async def pick_model() -> tuple[str, int, list[str], Agents]:
            probe = OllamaClient(settings.ollama_url)
            try:
                found = _ListOnce(catalog if catalog is not None else OllamaCatalog(probe))
                chosen_model, chosen_window, notes = await launch_model(
                    settings,
                    model,
                    permissions.project_data,
                    found,
                    notices=model_notices,
                    on_slow=say_slow,
                    slow_after=SLOW_AFTER,
                )
                installed: list[str] | None = None
                if agents.needs_models():  # one listing, only when an agent file names a model
                    try:
                        installed = [m.name for m in await asyncio.wait_for(found.list(), SHOW_TIMEOUT)]
                    except (CatalogError, TimeoutError, OllamaUnreachable):
                        installed = None  # unknown: the names are taken as written
                return chosen_model, chosen_window, notes, agents.with_models(installed)
            finally:
                await probe.aclose()

        model_warnings: list[str] = []
        if provider is None:
            chosen, window, model_warnings, agents = asyncio.run(pick_model())
            provider = OllamaProvider(client, chosen, window)
        else:
            agents = agents.with_models(None)  # an injected provider: no catalog call
        run_provider = provider
        # Guardrails come from the same two settings files, already parsed: protected paths and the child environment.
        guard = prepare_guardrails(
            root,
            permissions.global_data,
            permissions.project_data,
            os.environ,
            global_path=global_settings_path(),
            project_path=project_settings_path(root),
            sessions=sessions,  # accept-edits never writes it
            hold_keep_env=global_held,
        )
        if global_held:
            permissions.rules.disable_global(until_trusted=True)
        # Hooks too: both files already parsed; project hooks stay off until the same trust as the allow rules.
        hook_runner = ProcessRunner(root, guard, config_watch)
        hooks = prepare_hooks(permissions, root, hook_runner)
        # Language servers: off unless the settings turn them on; the hub only records what may run, nothing starts yet.
        lsp_setup = read_lsp(permissions.global_data, permissions.project_data, root)
        lsp = (
            LspHub(
                lsp_setup,
                root,
                guard.env.filter(os.environ),
                project_active=lambda: permissions.rules.project_trusted,
                global_active=lambda: permissions.rules.global_active,
                wait=settings.lsp_wait,
                start_wait=settings.lsp_start_wait,
                max_lines=settings.lsp_max_diagnostics,
            )
            if lsp_setup.enabled
            else None
        )
        # Formatters: off unless the settings turn them on; project entries wait for project trust.
        format_setup = read_format(permissions.global_data, permissions.project_data, root)
        format_hub = (
            FormatHub(
                format_setup,
                root,
                guard,
                timeout=settings.format_timeout,
                project_active=lambda: permissions.rules.project_trusted,
                global_active=lambda: permissions.rules.global_active,
            )
            if format_setup.enabled
            else None
        )
        # Plugins: every installed one loads unless either settings file switches it off; a failure is a warning only.
        plugins = Plugins.empty()
        if images:
            off, switch_warnings = read_switches(permissions.global_data, permissions.project_data)
            reserved = _BUILTIN_TOOLS
            loaded = load_plugins(found_plugins, PluginContext(settings, guard, root), off=off, reserved=reserved, reserved_commands=builtins)
            plugins = loaded_plugins = dataclasses.replace(loaded, warnings=(*switch_warnings, *loaded.warnings))
        shadow, shadow_warnings = prepare_checkpoints(
            root, guard, guard.env.filter(os.environ), enabled=checkpoints
        )
        tasks_store = _tasks_store(root, guard, images)
        memory_store: MemoryStore | None = None
        memory_warnings: tuple[str, ...] = ()
        if images and settings.memory_share > 0:
            memory_store = MemoryStore(root)
            if memory_store.problem is not None:
                memory_warnings = (f"memory is off: {memory_store.problem}",)
                memory_store = None
            else:
                memory_warnings = memory_store.load().warnings
        run_catalog = catalog if catalog is not None else OllamaCatalog(client)
        vision = VisionCheck(run_catalog)  # the uncached catalog: the check keeps its own answers
        ctx = ToolContext(root, settings.bash_timeout, guard=guard)
        # lives for the whole run; /new and session switches do not touch it
        manager = TerminalManager(root, guard=guard) if terminals else None
        commands = load_commands(root, {*builtins, *(c.command.name for c in plugins.commands)}, hold_global=global_held)  # read once, like the settings files
        held = HeldGlobal(guard.held_keep_env, commands.held, skills.held, agents.held, workflows.held)
        oauth_store = OAuthStore(oauth_store_path(), root, own_write=config_watch.own_write)
        config_watch.watched.oauth_urls.extend(normalise_url(s.url) for s in setup.servers if s.url is not None)
        config_watch.accept([oauth_store.path] if oauth_store.path is not None else [])  # the baseline had no servers yet
        for server in setup.servers:  # a store that is refused or corrupt is said once at launch
            if server.url is not None:
                oauth_store.has_tokens(server.url)
        setup.warnings.extend(oauth_store.warnings)
        mcp = McpHub(  # nothing starts yet
            connector if connector is not None else SdkConnector(guard=guard, oauth=oauth_store),
            root,
            setup.servers,
            settings.mcp_timeout,
            setup.warnings,
            start_timeout=settings.mcp_start_timeout,
            oauth=oauth_store,
            untrusted=setup.untrusted
            | (frozenset(s.name for s in setup.servers if s.source == "global") if global_held else frozenset()),
        )
        config_guard = ConfigGuard(root, permissions.rules, mcp, [permission_store, mcp_store], marker, lsp=lsp, format=format_hub, memory=memory_store)
        config_guard.bind(config_watch)  # from here a change is reacted to (one seen before is handed over)

        puller: ImagePuller | None = None
        if images:
            pull_gen, pull_edit, pull_upscale = _image_generators(image_commands, settings, guard)
            puller = ImagePuller(
                {"generate": pull_gen, "edit": pull_edit, "upscale": pull_upscale}, find_mflux(command=HF_COMMAND), guard
            )

        def recorder_factory() -> Recorder:
            return FileRecorder(workspace_dir(sessions, root), root)  # lazy: no file until the first message

        def agent_factory(approver: Approver) -> Agent:
            imager, editor, upscaler = _image_generators(image_commands, settings, guard)
            return Agent(
                run_provider,
                default_tools(
                    manager,
                    fetcher=web,
                    searcher=search,
                    skills=skills,
                    imager=imager,
                    editor=editor,
                    upscaler=upscaler,
                    pull=puller,
                    extra=plugins.tools,
                ),
                approver,
                ctx,
                settings.max_steps,
                recorder=recorder_factory(),
                compact_at=settings.compact_at,
                compact_keep_turns=settings.compact_keep_turns,
                instructions_share=settings.instructions_share,
                extra_tools=mcp.tools,
                task_tools=read_only_tools(web, search, skills),
                agents=agents,
                task_max_steps=settings.task_max_steps,
                rules=permissions.rules,
                hooks=hooks,
                checkpoints=shadow,
                vision=vision,
                watch=config_watch,
                lsp=lsp,
                lsp_nav=images,
                format=format_hub,
                tasks=tasks_store,
                tasks_max_parallel=settings.tasks_max_parallel,
                memory=memory_store,
                memory_share=settings.memory_share,
            )

        prune_pastes(Path(tempfile.gettempdir()), Path.home() / ".cache" / "agent")  # folders of dead runs
        paste = PasteFolder(root)
        # Every loader has read its files: a change made during the build is reacted to now, before anything runs
        # (the first listener hears it).
        _last_check(config_watch)

        late_warnings: list[str] = []

        async def close() -> None:
            with contextlib.suppress(Exception):  # a failing check must not keep the cleanup below from running
                config_watch.check(Cause.background())  # first: a process that outlived the last turn, before anything is stopped
                await config_guard.settle()  # the servers the reaction stops
            with contextlib.suppress(Exception):
                late_warnings.extend(await plugins.close())  # a plugin may own a background job: stop it before the rest
            if puller is not None:
                await puller.cancel()  # first: it may be downloading, and its mflux must not outlive the run
            paste.remove()
            hook_runner.kill_all()  # a hook still running is killed with its process group, and no more start
            if format_hub is not None:
                format_hub.kill_all()  # a formatter still running
            if lsp is not None:
                with contextlib.suppress(Exception):
                    await lsp.close()  # language servers: shutdown, then their process groups are killed
            if shadow is not None:
                shadow.close()  # the run's shadow repository is deleted
            if tasks_store is not None:
                tasks_store.close()  # a git still running for a `tasks` copy
            try:
                await mcp.close_all()  # no server process outlives the agent
            finally:
                try:
                    if manager is not None:
                        await manager.close_all()  # nor any terminal process
                finally:
                    try:
                        await web.aclose()
                    finally:
                        try:
                            if search is not None:
                                await search.aclose()
                        finally:
                            try:
                                await client.aclose()
                            finally:
                                _last_check(config_watch)  # the hooks, servers and terminals are gone now

        return Runtime(
            settings=settings,
            root=root,
            client=client,
            web=web,
            search=search,
            provider=run_provider,
            store=store,
            recorder_factory=recorder_factory,
            agent_factory=agent_factory,
            mcp=mcp,
            setup=setup,
            permissions=permissions,
            hooks=hooks,
            hook_runner=hook_runner,
            guard=guard,
            lsp=lsp,
            format=format_hub,
            checkpoints=shadow,
            terminals=manager,
            commands=commands,
            skills=skills,
            agents=agents,
            workflows=workflows,
            catalog=run_catalog,
            vision=vision,
            config_watch=config_watch,
            config_guard=config_guard,
            global_held=global_held,
            held=held,
            model_notices=model_notices,
            warnings=(*permissions.warnings, *agents.warnings, *workflows.warnings, *model_warnings, *guard.warnings, *hooks.warnings, *lsp_setup.warnings_text, *format_setup.warnings, *plugins.warnings, *shadow_warnings, *memory_warnings),
            close=close,
            paste=paste,
            images=puller,
            tasks=tasks_store,
            memory=memory_store,
            plugins=plugins,
            late_warnings=late_warnings,
        )
    except BaseException:
        with contextlib.suppress(Exception):
            loaded_plugins.kill()  # a plugin may already own a background job
        _abort(web, search)  # setup failed before anyone could close them (no loop is running here)
        raise
