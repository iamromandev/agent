"""The wiring of a run: settings, clients, rules, guardrails, hooks, tools and MCP, shared by the app and the daemon.

UI-free (no Textual): `src.ui.run` builds the app from a `Runtime`."""

from __future__ import annotations

import asyncio
import builtins
import contextlib
import dataclasses
import os
import sys
import tempfile
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from sdk.text import escape as sdk_escape

from engine.plugins import Plugins

if TYPE_CHECKING:
    from sdk.guardrails.setup import Guardrails
    from sdk.models import ModelCatalog, ModelInfo
    from sdk.provider import SwitchableProvider

    from engine import Agent
    from engine.agents.loader import Agents
    from engine.approval import Approver
    from engine.checkpoints.store import CheckpointStore
    from engine.client import OllamaClient
    from engine.client.clipboard import PasteFolder
    from engine.commands.loader import Commands
    from engine.config.settings import Settings
    from engine.configguard import ConfigGuard, HeldGlobal
    from engine.configwatch import ConfigWatch
    from engine.hooks.runner import ProcessRunner
    from engine.hooks.setup import Hooks
    from engine.mcp.contract import McpConnector
    from engine.mcp.hub import McpHub
    from engine.mcp.setup import McpSetup
    from engine.memory.feature import MemoryFeature
    from engine.permissions.setup import PermissionSetup
    from engine.provider.config import ProvidersSetup
    from engine.provider.vision import VisionCheck
    from engine.session import Recorder, SessionStore
    from engine.skills.loader import Skills
    from engine.tasks.worktree import WorktreeStore
    from engine.terminal.manager import TerminalManager
    from engine.tools.web.setup import WebTools


@dataclass(frozen=True)
class StartChoice:
    """How a run begins: a new session, the latest one, the picker, or a session by id prefix."""

    kind: Literal["new", "continue", "pick", "resume"]
    session_id: str | None = None


NEW = StartChoice("new")


def _last_check(watch: ConfigWatch) -> None:
    """A check with the background cause that never raises: the end of the build, and the quit checks after every
    child process group was stopped."""
    from engine.configwatch import Cause

    with contextlib.suppress(Exception):
        watch.check(Cause.background())


# every built-in tool name, the conditionally built ones included: a plugin may not take any of them
_BUILTIN_TOOLS = frozenset(
    {
        "read", "glob", "grep", "write", "edit", "multi_edit", "bash", "todo", "term_start", "term_read", "term_stop",
        "skill",
        "task", "tasks",
        "web_fetch", "web_search", "memory",
    }
)  # fmt: skip


def _tool_types(plugin: Any) -> list[Any]:
    """A plugin's tool classes for the rules probe; a plugin that raises here is reported when it loads."""
    try:
        return list(plugin.tool_types())
    except Exception:
        return []


class FileSource:
    """The app's workspace file list for plugins (`PluginContext.files`): `fn` is set by the app once it has an index;
    until then, and when `fn` raises, the answer is None."""

    def __init__(self) -> None:
        self.fn: Callable[[], Sequence[str] | None] | None = None

    def __call__(self) -> Sequence[str] | None:
        fn = self.fn
        if fn is None:
            return None
        try:
            return fn()
        except Exception:
            return None


def _no_providers() -> ProvidersSetup:
    from engine.provider.config import ProvidersSetup

    return ProvidersSetup.empty()


@dataclass
class Runtime:
    """Everything a launch builds once. `close` (async, inside the loop that owns the connections) and `kill_all`
    (sync fallback after that loop is gone) stop what the run started; `abort` is for a launch that fails before
    anything could call `close`."""

    settings: Settings
    root: Path
    client: OllamaClient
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
    checkpoints: CheckpointStore | None
    terminals: TerminalManager | None
    commands: Commands
    skills: Skills
    agents: Agents
    catalog: ModelCatalog
    vision: VisionCheck  # shared by the app, the daemon and the agents: one answer per model
    config_watch: ConfigWatch  # the agent's own config and trust files, checked around every command
    config_guard: ConfigGuard  # what happens on a change; its `listeners` hear the warning text
    global_held: bool  # the global marker was set at launch: global allow rules, hooks and servers wait for trust
    held: HeldGlobal  # and what else it holds until the next launch: global keepEnv, commands, skills, agents
    model_notices: list[str]
    warnings: tuple[str, ...]
    close: Callable[[], Awaitable[None]]
    paste: PasteFolder
    tasks: WorktreeStore | None = None  # private copies for the `tasks` tool: the app in a git repository only
    plugins: Plugins = field(default_factory=Plugins.empty)  # installed plugins (the app only): rows, tools, warnings
    files: FileSource = field(default_factory=FileSource)  # the app's file list for plugins (`ctx.files`)
    late_warnings: list[str] = field(default_factory=list)  # from plugin hooks at quit: printed on stderr after `kill_all`
    providers: ProvidersSetup = field(default_factory=_no_providers)  # the global `providers` key, read once at launch
    web: WebTools | None = None  # `web_fetch` and `web_search`: their clients are closed with the run
    memory: MemoryFeature | None = None  # the `memory` tool, `/memory` and the prompt index (the app and the daemon; None: off)

    def kill_all(self) -> None:
        """Synchronous fallback once the loop is gone: whatever `close` did not stop is killed."""
        with contextlib.suppress(Exception):
            self.late_warnings.extend(self.plugins.kill())  # a plugin's kill hook; a failure is a warning
        if self.web is not None:
            self.web.kill()
        self.hook_runner.kill_all()  # nor a hook (a no-op once `close` ran)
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
        """Kill what a launch that failed before it could be closed started (no loop is running)."""
        with contextlib.suppress(Exception):
            self.plugins.kill()
        if self.web is not None:
            self.web.kill()


def _tasks_store(root: Path, guard: Guardrails, images: bool) -> WorktreeStore | None:
    """The copies behind the `tasks` tool: the app's main agent only (`images`), in a git repository, with git found."""
    from engine.checkpoints.git import MIN_GIT, find_git, git_version
    from engine.mcp.trust import trust_store_path
    from engine.tasks.worktree import WorktreeStore, prune_runs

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
    tasks: bool | None = None,
    plugins_found: list[Any] | None = None,
    plugin_evidence: bool = False,
    memory: bool = False,
) -> Runtime:
    """Read the settings files once and wire the run for `workspace` (a folder).

    `model` (`--model`) is the model for this launch only: it beats `AGENT_MODEL` and the project's `model` key.
    `builtins` are the slash commands a custom command may not shadow. With `terminals=False` there is no
    terminal manager and no `term_*` tool. `provider` replaces the Ollama one and skips the launch model lookup
    (for tests), and so does `connector` for the MCP servers. `images=True` (the app: the main agent) offers it the plugins' tools. `tasks` (default: `images`) decides whether the main agent is offered the `tasks` tool (`agent run` passes False). `checkpoints=True` (the app) snapshots the workspace around each turn for `/undo`. `plugin_evidence=True` (the
    shared daemon, which loads no plugins) still discovers them, only to take their trust items and evidence into the
    project trust (`permissions.plugin_trust`), so the app and the daemon agree on one entry and show the same list. This means the daemon now discovers
    (imports) the installed plugins, though it loads none of them."""
    from sdk.guardrails.setup import prepare as prepare_guardrails
    from sdk.models import SHOW_TIMEOUT, SLOW_AFTER, CatalogError, launch_model, shown_name
    from sdk.plugins import PluginContext, TrustNeeds
    from sdk.tools.base import ToolContext

    from engine import Agent
    from engine.agents.loader import load_agents
    from engine.checkpoints.setup import prepare_checkpoints
    from engine.client import OllamaClient
    from engine.client.clipboard import PasteFolder
    from engine.client.clipboard import prune_stale as prune_pastes
    from engine.client.mcp import SdkConnector
    from engine.client.ollama import OllamaCatalog, OllamaUnreachable
    from engine.client.openai import OpenAIClient
    from engine.commands.loader import load_commands
    from engine.config.settings import get_settings
    from engine.configguard import ConfigGuard, GlobalMarker, HeldGlobal, marker_path
    from engine.configwatch import Cause, ConfigWatch, WatchedSet
    from engine.hooks.runner import ProcessRunner
    from engine.hooks.setup import prepare as prepare_hooks
    from engine.mcp.config import global_config_path, normalise_url
    from engine.mcp.hub import McpHub
    from engine.mcp.oauth import OAuthStore, oauth_store_path
    from engine.mcp.setup import prepare
    from engine.mcp.trust import TrustStore, trust_store_path
    from engine.memory.feature import MemoryFeature
    from engine.memory.tool import MemoryTool
    from engine.permissions import setup as permission_setup
    from engine.permissions.config import global_settings_path, project_settings_path
    from engine.plugins import discover, load_plugins, read_switches, trust_contributions
    from engine.provider.config import OLLAMA, load_providers
    from engine.provider.names import route, unknown_prefix
    from engine.provider.ollama import OllamaProvider
    from engine.provider.openai import OpenAICatalog, OpenAIProvider
    from engine.provider.router import RoutedCatalog, RoutedProvider
    from engine.provider.vision import VisionCheck
    from engine.session import FileRecorder, SessionStore, sessions_root, workspace_dir
    from engine.skills.loader import builtin_skills_dir, load_skills
    from engine.terminal.manager import TerminalManager
    from engine.tools import child_capable, default_tools, read_only_tools
    from engine.tools.web.setup import WebTools
    from engine.tools.web.tools.fetch import WebFetch
    from engine.tools.web.tools.search import WebSearch

    root = workspace.resolve()
    # The config watch's baseline comes first, before any loader reads a config file: a change between this and the
    # end of the build is reported by the first check. Its reaction object is bound once the rules and the hub exist.
    settings = get_settings()
    config_watch = ConfigWatch(WatchedSet.for_run(root, os.environ, Path.home()))
    client = OllamaClient(settings.ollama_url)
    sessions = sessions_root(settings.sessions_dir)
    store = SessionStore(sessions, root)
    loaded_plugins = Plugins.empty()  # for the failure path below
    web = WebTools(root)  # `web_fetch` and `web_search`: every agent run has them, settings read once here
    try:
        mcp_store = TrustStore(trust_store_path())
        permission_store = TrustStore(trust_store_path(name="permission-trust.json"))
        # An earlier run saw a command change the global config (the marker): until the user trusts it, its allow
        # rules, hooks and MCP servers are off, its keepEnv is ignored and its commands, skills and agents are not
        # loaded, and the workflows plugin holds its global recipes the same way (the app asks). Read before any loader. Deny rules always apply.
        marker = GlobalMarker(marker_path())
        global_held = marker.active

        skills = load_skills(root, builtin=builtin_skills_dir(), hold_global=global_held)  # read once, like the commands
        # Installed plugins (entry points), found once; their tools reach the app's main agent only (`images`)
        found_plugins = (plugins_found if plugins_found is not None else discover()) if images else []
        plugin_types = [t for _, p in found_plugins if not isinstance(p, Exception) for t in _tool_types(p)]
        child_tools = {t.name for t in (WebFetch, WebSearch)} | {t.name for t in plugin_types if child_capable(t)}
        agents = load_agents(root, hold_global=global_held, child_tools=child_tools)  # same; `model:` names are checked at launch in Phase 3
        # What plugins say their settings need trusted: asked inside `prepare`, once both files are parsed. The daemon
        # (no plugins loaded) only adds their evidence to the hashed bytes.
        trust_found = found_plugins if images else ((plugins_found if plugins_found is not None else discover()) if plugin_evidence else [])
        trust_failed: dict[str, str] = {}
        trust_warnings: list[str] = []

        def plugin_trust(
            global_data: Mapping[str, object] | None, project_data: Mapping[str, object] | None
        ) -> list[tuple[str, TrustNeeds]]:
            if not trust_found:
                return []
            switched_off, _ = read_switches(global_data, project_data)
            contributions, failed, said = trust_contributions(trust_found, global_data, project_data, root, switched_off)
            trust_failed.update(failed)  # the daemon loads no plugin, so only the app reads this
            trust_warnings.extend(said)
            return contributions

        # The permission rules: global ones are active; the project's allow rules wait for the user's trust. "Always
        # here" and the trust writes are the agent's own (`own_write`).
        permissions = permission_setup.prepare(
            root,
            global_settings_path(),
            permission_store,
            # to warn about rules that never apply; the manager is only asked for its tools' names, it starts nothing
            permission_setup.tool_keys(
                [WebFetch, WebSearch, MemoryTool, *plugin_types, *default_tools(
                    TerminalManager(root),
                    skills=skills,
                )],
            ),
            own_write=config_watch.own_write,
            plugin_trust=plugin_trust,
        )
        rules = permissions.rules
        # Both MCP files are read once, here; the project's servers stay untrusted until the user says yes, and the
        # trust write is refused once the rules were revoked.
        setup = prepare(root, global_config_path(), mcp_store, config_watch.own_write, revoked=lambda: rules.revoked)
        # OpenAI-compatible providers: the global file only, read once; held (parsed, not loaded) while the marker is
        # set. Their keys come from this process's environment at each request, never from a file.
        providers = load_providers(permissions.global_data, permissions.project_data, held=global_held)
        provider_names = [spec.name for spec in providers.specs]
        # Without a `providers` key the run is today's: the Ollama provider and catalog themselves, no router (NFR4)
        routed_run = bool(providers.specs or providers.held)

        def routed_catalog(ollama: ModelCatalog, clients: Mapping[str, OpenAIClient]) -> ModelCatalog:
            if not routed_run:
                return ollama
            return RoutedCatalog(ollama, {name: OpenAICatalog(c) for name, c in clients.items()})

        # The model: --model, then AGENT_MODEL, then the project's `model` key (read without trust: it only picks an
        # installed model), then the default. A throwaway client, because this loop is closed before the app's starts.
        model_notices: list[str] = []

        def backend_label(name: str) -> str:
            backend = route(name, provider_names).backend
            return "Ollama" if backend == OLLAMA else backend

        def say_slow(name: str) -> None:  # before anything is drawn: the user is waiting on Ollama or a provider
            print(f"Asking {backend_label(name)} about {shown_name(name)}…", file=sys.stderr, flush=True)

        async def pick_model() -> tuple[str, int, list[str], Agents]:
            probe = OllamaClient(settings.ollama_url)
            probe_clients = {spec.name: OpenAIClient(spec, os.environ) for spec in providers.specs}
            try:
                routed = routed_catalog(catalog if catalog is not None else OllamaCatalog(probe), probe_clients)
                lists: dict[str, _ListOnce] = {}  # one listing per backend, shared by the launch model and the agents

                def listed(name: str) -> _ListOnce:
                    # only the backend that decides is listed (NFR7); lookups route by full name
                    if not isinstance(routed, RoutedCatalog):
                        return lists.setdefault(OLLAMA, _ListOnce(routed))
                    return lists.setdefault(routed.backend_of(name), _ListOnce(routed.scoped(name)))

                project = permissions.project_data.get("model") if permissions.project_data is not None else None
                deciding = project.strip() if isinstance(project, str) and project.strip() else settings.model
                found = listed(deciding)
                chosen_model, chosen_window, notes = await launch_model(
                    settings,
                    model,
                    permissions.project_data,
                    found,
                    notices=model_notices,
                    on_slow=say_slow,
                    slow_after=SLOW_AFTER,
                )
                explicit = "model" in settings.model_fields_set and settings.model.strip()
                asked = model or (settings.model.strip() if explicit else None)
                # only in a routed run: without a `providers` key `mannix/llama3` is an ordinary Ollama namespace
                if routed_run and asked and (prefix := unknown_prefix(asked, provider_names)) is not None:
                    notes.append(f"no provider '{prefix}' is configured; asking Ollama for {shown_name(asked)}")
                installed: list[str] | None = None
                if agents.needs_models():  # one listing per backend an agent file names, only then
                    named = {route(a.model, provider_names).backend: a.model for a in agents.by_name.values() if a.model}
                    try:
                        installed = []
                        for name in named.values():  # one name per backend
                            installed += [m.name for m in await asyncio.wait_for(listed(name).list(), SHOW_TIMEOUT)]
                    except (CatalogError, TimeoutError, OllamaUnreachable):
                        installed = None  # unknown: the names are taken as written
                return chosen_model, chosen_window, notes, agents.with_models(installed)
            finally:
                await probe.aclose()
                for probe_client in probe_clients.values():
                    await probe_client.aclose()

        model_warnings: list[str] = []
        clients = {spec.name: OpenAIClient(spec, os.environ) for spec in providers.specs}  # nothing connects yet
        if provider is None:
            chosen, window, model_warnings, agents = asyncio.run(pick_model())
            provider = (
                RoutedProvider(
                    OllamaProvider(client, settings.model, window),
                    {name: OpenAIProvider(c, c.spec, "", window) for name, c in clients.items()},
                    chosen,
                    window,
                )
                if routed_run
                else OllamaProvider(client, chosen, window)
            )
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
            secret_names=providers.secret_names,  # a provider's key variable, whatever its name
        )
        if global_held:
            permissions.rules.disable_global(until_trusted=True)
        # Hooks too: both files already parsed; project hooks stay off until the same trust as the allow rules.
        hook_runner = ProcessRunner(root, guard, config_watch)
        hooks = prepare_hooks(permissions, root, hook_runner)
        # Plugins: every installed one loads unless either settings file switches it off; a failure is a warning only.
        plugins = Plugins.empty()
        file_source = FileSource()
        if images:
            off, switch_warnings = read_switches(permissions.global_data, permissions.project_data)
            reserved = _BUILTIN_TOOLS
            loaded = load_plugins(
                found_plugins,
                PluginContext(
                    settings,
                    guard,
                    root,
                    own_write=config_watch.own_write,
                    project_trusted=lambda: permissions.rules.project_trusted,
                    global_active=lambda: permissions.rules.global_active,
                    files=file_source,
                ),
                off=off,
                reserved=reserved,
                reserved_commands=builtins,
                failed=trust_failed,
            )
            active = {n for n, _ in loaded.active}
            ignored = tuple(
                sdk_escape(f"plugin {p.name}: tool {t.name} changes files and cannot be given to subagents; for_children ignored")
                for _, p in found_plugins
                if not isinstance(p, Exception) and getattr(p, "name", None) in active
                for t in _tool_types(p)
                if t.for_children and not child_capable(t)
            )
            root_warnings: list[str] = []
            for owner in dict.fromkeys(o for o, _ in loaded.watch_roots):  # the baseline is the state right now
                root_warnings += config_watch.add_roots(owner, [f for o, f in loaded.watch_roots if o == owner])
            plugins = loaded_plugins = dataclasses.replace(
                loaded,
                warnings=(*switch_warnings, *trust_warnings, *loaded.warnings, *ignored, *root_warnings),
                trust=permissions.plugin_trust,
            )
        elif trust_warnings:  # the daemon loads no plugin; a failing `trust_needs` is still said
            plugins = Plugins(warnings=tuple(trust_warnings))
        # Built-in memory (the app and the daemon, `memory=True`; `agent run` has none): off with `AGENT_MEMORY_SHARE=0`.
        # Its two folders are watched like a plugin's, under their own area.
        memory_feature = MemoryFeature(root, config_watch.own_write) if memory else None
        memory_warnings: list[str] = list(memory_feature.warnings) if memory_feature is not None else []
        if memory_feature is not None and memory_feature.store is not None:
            memory_warnings += config_watch.add_roots("memory", memory_feature.watch_folders(), "memory")
        if memory_feature is not None and not memory_feature.active:
            memory_feature = None
        shadow, shadow_warnings = prepare_checkpoints(
            root, guard, guard.env.filter(os.environ), enabled=checkpoints
        )
        tasks_store = _tasks_store(root, guard, images if tasks is None else tasks)
        # Ollama's catalog (an injected one stays the Ollama side) behind the router: names are full names
        run_catalog = routed_catalog(catalog if catalog is not None else OllamaCatalog(client), clients)
        vision = VisionCheck(run_catalog)  # the uncached catalog: the check keeps its own answers
        ctx = ToolContext(root, settings.bash_timeout, guard=guard)
        # lives for the whole run; /new and session switches do not touch it
        manager = TerminalManager(root, guard=guard) if terminals else None
        # `/memory` is a built-in only while memory is on: with it off the name is free for a custom command, as before
        reserved_commands = {*(b for b in builtins if b != "memory" or memory_feature is not None), *(c.command.name for c in plugins.commands)}
        commands = load_commands(root, reserved_commands, hold_global=global_held)  # read once, like the settings files
        held = HeldGlobal(guard.held_keep_env, commands.held, skills.held, agents.held, tuple(s.held_text() for s in providers.held))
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
        config_guard = ConfigGuard(root, permissions.rules, mcp, [permission_store, mcp_store], marker, plugins=plugins, memory=memory_feature)
        config_guard.bind(config_watch)  # from here a change is reacted to (one seen before is handed over)

        def recorder_factory() -> Recorder:
            return FileRecorder(workspace_dir(sessions, root), root)  # lazy: no file until the first message

        def agent_factory(approver: Approver) -> Agent:
            return Agent(
                run_provider,
                default_tools(
                    manager,
                    skills=skills,
                    extra=[*web.tools, *plugins.tools, *(memory_feature.tools if memory_feature is not None else ())],
                ),
                approver,
                ctx,
                settings.max_steps,
                recorder=recorder_factory(),
                compact_at=settings.compact_at,
                compact_keep_turns=settings.compact_keep_turns,
                instructions_share=settings.instructions_share,
                extra_tools=mcp.tools,
                task_tools=read_only_tools(skills, extra=[*web.tools, *(t for t in plugins.tools if child_capable(t))]),
                agents=agents,
                task_max_steps=settings.task_max_steps,
                rules=permissions.rules,
                hooks=hooks,
                checkpoints=shadow,
                vision=vision,
                watch=config_watch,
                tasks=tasks_store,
                tasks_max_parallel=settings.tasks_max_parallel,
                plugins=plugins,
                memory=memory_feature,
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
            with contextlib.suppress(Exception):
                await web.close()  # the HTTP clients
            paste.remove()
            hook_runner.kill_all()  # a hook still running is killed with its process group, and no more start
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
                        await client.aclose()
                        for provider_client in clients.values():
                            with contextlib.suppress(Exception):
                                await provider_client.aclose()
                    finally:
                        _last_check(config_watch)  # the hooks, servers and terminals are gone now

        return Runtime(
            settings=settings,
            root=root,
            client=client,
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
            checkpoints=shadow,
            terminals=manager,
            commands=commands,
            skills=skills,
            agents=agents,
            catalog=run_catalog,
            vision=vision,
            config_watch=config_watch,
            config_guard=config_guard,
            global_held=global_held,
            held=held,
            model_notices=model_notices,
            warnings=(*permissions.warnings, *agents.warnings, *providers.warnings, *model_warnings, *guard.warnings, *hooks.warnings, *web.warnings, *memory_warnings, *plugins.warnings, *shadow_warnings),
            close=close,
            paste=paste,
            tasks=tasks_store,
            files=file_source,
            plugins=plugins,
            late_warnings=late_warnings,
            providers=providers,
            web=web,
            memory=memory_feature,
        )
    except BaseException:
        with contextlib.suppress(Exception):
            loaded_plugins.kill()  # a plugin may already own a background job
        web.kill()
        raise
