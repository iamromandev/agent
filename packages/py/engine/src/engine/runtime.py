"""The wiring of a run: settings, clients, rules, guardrails, hooks, tools and MCP, shared by the app and the daemon.

UI-free (no Textual): `src.ui.run` builds the app from a `Runtime`."""

from __future__ import annotations

import asyncio
import builtins
import contextlib
import os
import sys
import tempfile
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import httpx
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
    from engine.instruction_settings import InstructionSources
    from engine.lsp.hub import LspHub
    from engine.mcp.config import ServerConfig
    from engine.mcp.contract import McpConnector
    from engine.mcp.hub import McpHub
    from engine.mcp.setup import McpSetup
    from engine.memory.feature import MemoryFeature
    from engine.permissions.setup import PermissionSetup
    from engine.provider.config import ProviderSpec, ProvidersSetup
    from engine.provider.connect import Connections
    from engine.provider.connected import Connected
    from engine.provider.vision import VisionCheck
    from engine.provider.windows import Windows
    from engine.questions import Questions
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
    windows: Windows  # the context window of each model
    config_watch: ConfigWatch  # the agent's own config and trust files, checked around every command
    config_guard: ConfigGuard  # what happens on a change; its `listeners` hear the warning text
    global_held: bool  # the global marker was set at launch: global allow rules, hooks and servers wait for trust
    held: HeldGlobal  # and what else it holds until the next launch: global keepEnv, commands, skills, agents
    model_notices: list[str]
    warnings: tuple[str, ...]
    close: Callable[[], Awaitable[None]]
    paste: PasteFolder
    tasks: WorktreeStore | None = None  # private copies for the `tasks` tool: the app in a git repository only
    providers: ProvidersSetup = field(default_factory=_no_providers)  # the global `providers` key and what `/connect` saved, at launch
    connections: Connections | None = None  # what `/connect` changes during the run (None with an injected provider)
    web: WebTools | None = None  # `web_fetch` and `web_search`: their clients are closed with the run
    memory: MemoryFeature | None = None  # the `memory` tool, `/memory` and the prompt index (the app and the daemon; None: off)
    lsp: LspHub | None = None  # language servers behind write/edit results (the app only; None: off)
    instruction_sources: InstructionSources | None = None  # the `instructions` list and the URLs fetched for it
    questions: Questions | None = None  # who answers `ask_user` (the local app only; None: the tool is not offered)

    def kill_all(self) -> None:
        """Synchronous fallback once the loop is gone: whatever `close` did not stop is killed."""
        if self.web is not None:
            self.web.kill()
        self.hook_runner.kill_all()  # nor a hook (a no-op once `close` ran)
        self.paste.remove()  # pasted images (idempotent)
        if self.tasks is not None:
            self.tasks.close()  # idempotent
        if self.checkpoints is not None:
            self.checkpoints.close()  # idempotent: the shadow folder is gone after the first call
        self.mcp.kill_all()  # a server still running means `close` never ran, and its loop is gone
        if self.lsp is not None:
            self.lsp.kill_all()
        if self.terminals is not None and self.terminals.names():  # none when `close` ran
            self.terminals.kill_all()
        _last_check(self.config_watch)  # what they wrote before they died

    def abort(self) -> None:
        """Kill what a launch that failed before it could be closed started (no loop is running)."""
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
    memory: bool = False,
    lsp: bool = False,
    instruction_transport: httpx.AsyncBaseTransport | None = None,
    ask_user: bool = False,
    client_servers: Sequence[ServerConfig] = (),
) -> Runtime:
    """Read the settings files once and wire the run for `workspace` (a folder).

    `model` (`--model`) is the model for this launch only: it beats `AGENT_MODEL` and the project's `model` key.
    `builtins` are the slash commands a custom command may not shadow. With `terminals=False` there is no
    terminal manager and no `term_*` tool. `provider` replaces the Ollama one and skips the launch model lookup
    (for tests), and so does `connector` for the MCP servers. `images=True` (the app: the main agent) offers it the `tasks` tool by default. `tasks` (default: `images`) decides whether the main agent is offered the `tasks` tool (`agent run` passes False). `checkpoints=True` (the app) snapshots the workspace around each turn for `/undo`. `lsp=True` (the app: its main
    agent) builds the language-server hub unless settings turn it off. `instruction_transport` is the HTTP transport the
    `instructions` URLs are fetched over (for tests). `ask_user=True` (the local app, which can show the question)
    offers the main agent the `ask_user` tool. `client_servers` are the MCP servers an editor passed for this session:
    they start without the trust prompt, are in no file and stay when a config file changes; their `env` and header
    values are redacted like the run's own secrets."""
    from sdk.guardrails.redact import Redactor
    from sdk.guardrails.setup import prepare as prepare_guardrails
    from sdk.models import SHOW_TIMEOUT, SLOW_AFTER, CatalogError, launch_model, shown_name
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
    from engine.instruction_settings import InstructionSources
    from engine.lsp.hub import LspHub
    from engine.lsp.settings import load_settings as load_lsp_settings
    from engine.lsp.table import read_lsp
    from engine.mcp.config import add_client, global_config_path, normalise_url, with_client_secrets
    from engine.mcp.hub import McpHub
    from engine.mcp.oauth import OAuthStore, oauth_store_path
    from engine.mcp.setup import prepare
    from engine.mcp.trust import TrustStore, trust_store_path
    from engine.memory.feature import MemoryFeature
    from engine.memory.tool import MemoryTool
    from engine.permissions import setup as permission_setup
    from engine.permissions.config import global_settings_path, project_settings_path
    from engine.provider.config import OLLAMA, load_providers
    from engine.provider.connect import Connections
    from engine.provider.connected import (
        STORE_NAME,
        ConnectedStore,
        StoreRefused,
        connected_store_path,
        protected_patterns,
        with_saved_keys,
    )
    from engine.provider.keys import SavedKey
    from engine.provider.names import route, unknown_prefix
    from engine.provider.ollama import OllamaProvider
    from engine.provider.openai import OpenAICatalog, OpenAIProvider
    from engine.provider.router import RoutedCatalog, RoutedProvider
    from engine.provider.vision import VisionCheck
    from engine.provider.windows import Windows
    from engine.questions import Questions
    from engine.session import FileRecorder, SessionStore, sessions_root, workspace_dir
    from engine.skills.loader import builtin_skills_dir, load_skills
    from engine.terminal.manager import TerminalManager
    from engine.tools import default_tools, read_only_tools
    from engine.tools.ask_user import AskUserTool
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
    web = WebTools(root)  # `web_fetch` and `web_search`: every agent run has them, settings read once here
    try:
        mcp_store = TrustStore(trust_store_path())
        permission_store = TrustStore(trust_store_path(name="permission-trust.json"))
        # An earlier run saw a command change the global config (the marker): until the user trusts it, its allow
        # rules, hooks and MCP servers are off, its keepEnv is ignored and its commands, skills and agents are not
        # loaded. Read before any loader. Deny rules always apply.
        marker = GlobalMarker(marker_path())
        global_held = marker.active

        skills = load_skills(root, builtin=builtin_skills_dir(), hold_global=global_held)  # read once, like the commands
        child_tools = {t.name for t in (WebFetch, WebSearch)}
        agents = load_agents(root, hold_global=global_held, child_tools=child_tools)  # same; `model:` names are checked at launch in Phase 3

        # The permission rules: global ones are active; the project's allow rules wait for the user's trust. "Always
        # here" and the trust writes are the agent's own (`own_write`).
        permissions = permission_setup.prepare(
            root,
            global_settings_path(),
            permission_store,
            # to warn about rules that never apply; the manager is only asked for its tools' names, it starts nothing
            permission_setup.tool_keys(
                [WebFetch, WebSearch, MemoryTool, AskUserTool, *default_tools(
                    TerminalManager(root),
                    skills=skills,
                )],
            ),
            own_write=config_watch.own_write,
        )
        rules = permissions.rules
        # Both MCP files are read once, here; the project's servers stay untrusted until the user says yes, and the
        # trust write is refused once the rules were revoked.
        setup = prepare(root, global_config_path(), mcp_store, config_watch.own_write, revoked=lambda: rules.revoked)
        # OpenAI-compatible providers: the global file only, read once; held (parsed, not loaded) while the marker is
        # set. Their keys come from this process's environment at each request, or from the private file of `/connect`.
        connected_store = ConnectedStore(connected_store_path(os.environ), root, config_watch.own_bytes, config_watch.holds)
        connected: tuple[Connected, ...] = ()
        not_used: tuple[str, ...] = ()
        try:
            connected = connected_store.read()  # what `/connect` saved
        except StoreRefused as refused:
            not_used = (f"connected providers are not used: {refused}",)
        providers = load_providers(permissions.global_data, permissions.project_data, held=global_held, connected=connected)
        providers = replace(providers, warnings=(*providers.warnings, *not_used))
        saved_keys = {entry.name: entry.key for entry in connected}

        def openai_client(spec: ProviderSpec) -> OpenAIClient:  # nothing connects yet
            key = saved_keys.get(spec.name) if spec.saved_key else None  # never for a hand-written one of that name
            return OpenAIClient(spec, os.environ, key=SavedKey(key) if key is not None else None)

        provider_names = [spec.name for spec in providers.specs]
        clients = {spec.name: openai_client(spec) for spec in providers.specs}

        def routed_catalog(ollama: ModelCatalog, clients: Mapping[str, OpenAIClient]) -> RoutedCatalog:
            # always a router, so a provider can be added during the run; with none in it names go to Ollama unchanged
            catalogs = {name: OpenAICatalog(c) for name, c in clients.items()}
            return RoutedCatalog(ollama, catalogs, prefixed=bool(providers.held))

        # Ollama's catalog (an injected one stays the Ollama side) behind the router: names are full names
        run_catalog = routed_catalog(catalog if catalog is not None else OllamaCatalog(client), clients)
        windows = Windows(
            settings.num_ctx,
            "num_ctx" in settings.model_fields_set,
            lambda name: run_catalog.backend_of(name) != OLLAMA,
            run_catalog,
        )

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
            probe_clients = {spec.name: openai_client(spec) for spec in providers.specs}
            try:
                routed = routed_catalog(catalog if catalog is not None else OllamaCatalog(probe), probe_clients)
                lists: dict[str, _ListOnce] = {}  # one listing per backend, shared by the launch model and the agents

                def listed(name: str) -> _ListOnce:
                    # only the backend that decides is listed (NFR7); lookups route by full name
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
                    window=windows.resolve,
                    fallback=windows.fallback,
                )
                explicit = "model" in settings.model_fields_set and settings.model.strip()
                asked = model or (settings.model.strip() if explicit else None)
                # only beside a provider: without one `mannix/llama3` is an ordinary Ollama namespace
                if (providers.specs or providers.held) and asked and (prefix := unknown_prefix(asked, provider_names)) is not None:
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
        router: RoutedProvider | None = None  # none with an injected provider
        if provider is None:
            chosen, window, model_warnings, agents = asyncio.run(pick_model())
            provider = router = RoutedProvider(
                OllamaProvider(client, settings.model, settings.num_ctx),
                {name: OpenAIProvider(c, c.spec, "", window) for name, c in clients.items()},
                chosen,
                window,
                prefixed=bool(providers.held),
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
            # the usual place, also when a relative `XDG_DATA_HOME` keeps this run from using the file there
            protected=protected_patterns(trust_store_path(name=STORE_NAME)),
        )
        known = with_saved_keys(guard.redactor.env_values, connected)  # also those held or not used
        guard.redactor = Redactor(connected_store.with_refused_keys(known) if not_used else known)
        if client_servers:  # before anything shares the guard
            guard.redactor = Redactor(with_client_secrets(guard.redactor.env_values, client_servers))
        if global_held:
            permissions.rules.disable_global(until_trusted=True)
        connections = None
        if router is not None:
            connections = Connections(
                connected_store,
                providers,
                connected,
                clients,
                router,
                run_catalog,
                guard,
                permissions,
                recheck=lambda: config_watch.check(Cause.background()),
            )
        project_raw = permissions.project_raw
        instruction_sources = InstructionSources(
            global_settings=global_settings_path(),
            project_settings=project_settings_path(root),
            # The project's bytes, the same hash as its allow rules and hooks (revoked by a change in this run). No file:
            # nothing to have trusted.
            project_ok=lambda: rules.project_trusted and project_raw is not None,
            transport=instruction_transport,
        )
        instruction_entries, instruction_warnings = instruction_sources.entries()  # said once at launch; later ones ride on the notice
        if project_raw is not None and any(e.origin == "project" and e.kind == "url" for e in instruction_entries):
            # A file with only an `instructions` key has no rules or hooks to ask about: its URLs hold the project
            # untrusted until the user says yes (or the store already knows these bytes).
            rules.hold_for_urls(untrusted=not permission_store.is_trusted(root, project_raw))
        # Hooks too: both files already parsed; project hooks stay off until the same trust as the allow rules.
        hook_runner = ProcessRunner(root, guard, config_watch)
        hooks = prepare_hooks(permissions, root, hook_runner)
        # Built-in memory (the app and the daemon, `memory=True`; `agent run` has none): off with `AGENT_MEMORY_SHARE=0`.
        # Its two folders are watched under their own area.
        memory_feature = MemoryFeature(root, config_watch.own_write) if memory else None
        memory_warnings: list[str] = list(memory_feature.warnings) if memory_feature is not None else []
        if memory_feature is not None and memory_feature.store is not None:
            memory_warnings += config_watch.add_roots("memory", memory_feature.watch_folders(), "memory")
        if memory_feature is not None and not memory_feature.active:
            memory_feature = None
        lsp_hub, lsp_warnings = None, []
        if lsp:
            lsp_setup = read_lsp(
                permissions.global_data,
                permissions.project_data,
                root,
                files={"global": str(global_settings_path()), "project": str(project_settings_path(root))},
            )
            lsp_warnings = list(lsp_setup.warnings_text)
            if lsp_setup.enabled:
                wait, start_wait, max_lines = load_lsp_settings(root, lsp_warnings.append)
                project_raw = permissions.project_raw
                if project_raw is not None and any(spec.source == "project" for spec in lsp_setup.servers):
                    # A file with only an `lsp` key has no rules or hooks to ask about: its servers hold the project
                    # untrusted until the user says yes (or the store already knows these bytes).
                    rules.hold_for_lsp(untrusted=not permission_store.is_trusted(root, project_raw))

                def project_active() -> bool:
                    # The project's trust (its bytes, the same hash as its allow rules and hooks; revoked by a change
                    # in this run; it follows the file after "Always here"). No file: nothing to have trusted.
                    return rules.project_trusted and project_raw is not None

                lsp_hub = LspHub(
                    lsp_setup,
                    root,
                    guard.env.filter(os.environ),
                    project_active=project_active,
                    project_trustable=project_raw is not None,
                    global_active=lambda: rules.global_active,
                    wait=wait,
                    start_wait=start_wait,
                    max_lines=max_lines,
                )
        shadow, shadow_warnings = prepare_checkpoints(
            root, guard, guard.env.filter(os.environ), enabled=checkpoints
        )
        tasks_store = _tasks_store(root, guard, images if tasks is None else tasks)
        vision = VisionCheck(run_catalog)  # the uncached catalog: the check keeps its own answers
        ctx = ToolContext(root, settings.bash_timeout, guard=guard)
        # lives for the whole run; /new and session switches do not touch it
        manager = TerminalManager(root, guard=guard) if terminals else None
        # `/memory` is a built-in only while memory is on: with it off the name is free for a custom command, as before
        reserved_commands = {b for b in builtins if b != "memory" or memory_feature is not None}
        commands = load_commands(root, reserved_commands, hold_global=global_held)  # read once, like the settings files
        held = HeldGlobal(guard.held_keep_env, commands.held, skills.held, agents.held, tuple(s.held_text() for s in providers.held))
        oauth_store = OAuthStore(oauth_store_path(), root, own_write=config_watch.own_write)
        config_watch.watched.oauth_urls.extend(normalise_url(s.url) for s in setup.servers if s.url is not None)
        config_watch.accept([oauth_store.path] if oauth_store.path is not None else [])  # the baseline had no servers yet
        for server in setup.servers:  # a store that is refused or corrupt is said once at launch
            if server.url is not None:
                oauth_store.has_tokens(server.url)
        setup.warnings.extend(oauth_store.warnings)
        servers, client_warnings = add_client(setup.servers, client_servers)
        mcp = McpHub(  # nothing starts yet
            connector if connector is not None else SdkConnector(guard=guard, oauth=oauth_store),
            root,
            servers,
            settings.mcp_timeout,
            [*setup.warnings, *client_warnings],
            start_timeout=settings.mcp_start_timeout,
            oauth=oauth_store,
            untrusted=setup.untrusted
            | (frozenset(s.name for s in setup.servers if s.source == "global") if global_held else frozenset()),
        )
        config_guard = ConfigGuard(root, permissions.rules, mcp, [permission_store, mcp_store], marker, memory=memory_feature, lsp=lsp_hub, instruction_sources=instruction_sources)
        config_guard.bind(config_watch)  # from here a change is reacted to (one seen before is handed over)

        def recorder_factory() -> Recorder:
            return FileRecorder(workspace_dir(sessions, root), root)  # lazy: no file until the first message

        questions = Questions() if ask_user else None
        asking = [AskUserTool(questions)] if questions is not None else []

        def agent_factory(approver: Approver) -> Agent:
            return Agent(
                run_provider,
                default_tools(
                    manager,
                    skills=skills,
                    extra=[*web.tools, *(memory_feature.tools if memory_feature is not None else ()), *asking],
                ),
                approver,
                ctx,
                settings.max_steps,
                recorder=recorder_factory(),
                compact_at=settings.compact_at,
                compact_keep_turns=settings.compact_keep_turns,
                instructions_share=settings.instructions_share,
                extra_tools=mcp.tools,
                task_tools=read_only_tools(skills, extra=web.tools),
                agents=agents,
                task_max_steps=settings.task_max_steps,
                rules=permissions.rules,
                hooks=hooks,
                checkpoints=shadow,
                vision=vision,
                watch=config_watch,
                tasks=tasks_store,
                tasks_max_parallel=settings.tasks_max_parallel,
                memory=memory_feature,
                lsp=lsp_hub,
                lsp_nav=lsp_hub is not None,
                instruction_sources=instruction_sources,
                windows=windows,
            )

        prune_pastes(Path(tempfile.gettempdir()), Path.home() / ".cache" / "agent")  # folders of dead runs
        paste = PasteFolder(root)
        # Every loader has read its files: a change made during the build is reacted to now, before anything runs
        # (the first listener hears it).
        _last_check(config_watch)

        async def close() -> None:
            with contextlib.suppress(Exception):  # a failing check must not keep the cleanup below from running
                config_watch.check(Cause.background())  # first: a process that outlived the last turn, before anything is stopped
                await config_guard.settle()  # the servers the reaction stops
            with contextlib.suppress(Exception):
                await web.close()  # the HTTP clients
            paste.remove()
            hook_runner.kill_all()  # a hook still running is killed with its process group, and no more start
            if shadow is not None:
                shadow.close()  # the run's shadow repository is deleted
            if tasks_store is not None:
                tasks_store.close()  # a git still running for a `tasks` copy
            if lsp_hub is not None:
                with contextlib.suppress(Exception):
                    await lsp_hub.close()  # language servers: shut down, the stragglers killed with their groups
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
            windows=windows,
            config_watch=config_watch,
            config_guard=config_guard,
            global_held=global_held,
            held=held,
            model_notices=model_notices,
            warnings=(*permissions.warnings, *agents.warnings, *providers.warnings, *model_warnings, *guard.warnings, *hooks.warnings, *web.warnings, *memory_warnings, *shadow_warnings, *lsp_warnings, *instruction_warnings),
            close=close,
            paste=paste,
            tasks=tasks_store,
            providers=providers,
            connections=connections,
            web=web,
            memory=memory_feature,
            lsp=lsp_hub,
            instruction_sources=instruction_sources,
            questions=questions,
        )
    except BaseException:
        web.kill()
        raise
