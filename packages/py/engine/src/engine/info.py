"""The text of the listing commands (`/skills`, `/agents`, `/permissions`, `/hooks`, `/mcp`, `/guardrails`), UI-free so
the app and the daemon's `info` route show the same lines. Everything that came from a file is escaped."""

from __future__ import annotations

from collections.abc import Mapping

from sdk.guardrails.paths import (
    BUILTIN_HOME,
    BUILTIN_NAMES,
    MAX_TRACKED_DEPTH,
    MAX_TRACKED_DIRS,
    MAX_TRACKED_FILES,
)
from sdk.guardrails.setup import Guardrails
from sdk.text import escape, escape_display

from engine.agents.loader import Agents
from engine.configguard import ConfigGuard
from engine.hooks.setup import Hooks
from engine.lsp.hub import LspHub
from engine.mcp.config import header_note, shown_url
from engine.mcp.hub import McpHub
from engine.mcp.names import tool_name
from engine.memory.feature import MemoryFeature
from engine.permissions.setup import Rules
from engine.provider.config import ProviderSpec, ProvidersSetup
from engine.skills.loader import Skills

__all__ = [
    "agents_summary",
    "guardrails_summary",
    "hooks_summary",
    "lsp_summary",
    "mcp_summary",
    "memory_summary",
    "permissions_summary",
    "providers_summary",
    "skills_summary",
]


def skills_summary(skills: Skills) -> str:
    """`<name> (<source>): <description>` per skill, then the launch warnings (file text, so escaped)."""
    lines = [f"{escape(s.name)} ({s.source}): {escape_display(' '.join(s.description.split()))}" for s in skills.sorted()]
    lines.extend(skills.warnings)
    return "\n".join(lines) if lines else "No skills."


def agents_summary(agents: Agents) -> str:
    """Per agent `<name> (<source>)[ model <model>]: <description>` and its tools, then the launch warnings."""
    lines: list[str] = []
    for a in agents.sorted():
        shown = a.resolved_model or a.model
        model = f" model {escape_display(shown)}" if shown else ""
        if a.missing:
            model += " (not installed)"
        lines.append(f"{escape(a.name)} ({a.source}){model}: {escape_display(' '.join(a.description.split()))}")
        tools = agents.default_tools if a.tools is None else a.tools
        lines.append(f"  tools: {', '.join(tools) or 'none'}")
    lines.extend(agents.warnings)
    return "\n".join(lines) if lines else "No agents."


def memory_summary(memory: MemoryFeature | None) -> str:
    """The saved memories and the two folders (what `/memory` shows), or the line that memory is off."""
    return "memory is off in this run" if memory is None else memory.summary()


def _provider_line(spec: ProviderSpec, env: Mapping[str, str]) -> str:
    """`<name> <shown URL> [connected ]key: saved|<VAR> (set|not set)|none models: <N> overrides`; never a key."""
    if spec.saved_key:
        key = "saved"
    elif spec.key_env is None:
        key = "none"
    else:
        key = f"{escape_display(spec.key_env)} ({'set' if env.get(spec.key_env) else 'not set'})"
    count = len(spec.models)
    return f"{escape_display(spec.name)} {spec.shown_url()}{' connected' if spec.connected else ''} key: {key} models: {count} override{'' if count == 1 else 's'}"


def providers_summary(setup: ProvidersSetup, env: Mapping[str, str]) -> str:
    """The loaded providers, then the held ones, then the launch warnings; `No providers.` when there is nothing."""
    lines = [_provider_line(spec, env) for spec in setup.specs]
    if setup.held:
        lines.append("Held until the global config is trusted:")
        lines.extend(f"  {_provider_line(spec, env)}" for spec in setup.held)
    lines.extend(escape_display(w) for w in setup.warnings)
    return "\n".join(lines) if lines else "No providers."


def permissions_summary(rules: Rules) -> str:
    lines = rules.listing()
    return "\n".join(lines) if lines else "no permission rules"


def hooks_summary(hooks: Hooks) -> str:
    lines = hooks.listing()
    return "\n".join(lines) if lines else "No hooks."


def guardrails_summary(guard: Guardrails, config_guard: ConfigGuard | None) -> str:
    """What the guardrails do in this run. Names and paths only, never a value; all of it escaped."""
    lines: list[str] = []
    # `.env` and `.env.*` are shown as one `.env*` (matching is unchanged: the template files stay unprotected)
    names = [".env*" if name == ".env" else name for name in BUILTIN_NAMES if name != ".env.*"]
    builtin = [pattern.removesuffix("/**") for pattern in BUILTIN_HOME] + names
    extra = guard.paths.extra_count
    lines.append("Protected: " + ", ".join(builtin) + (f" (+{extra} from settings)" if extra else ""))
    homes = guard.paths.home_folders
    if len(homes) > 1:  # `$HOME` and the account's recorded home differ: `~` in a pattern means both
        lines.append("Home folders: " + ", ".join(escape(str(home)) for home in homes))
    if guard.paths.tracking_truncated:
        lines.append(
            f"Hard links to protected files are tracked for the first {MAX_TRACKED_FILES:,} files only "
            f"(and {MAX_TRACKED_DEPTH} folder levels, {MAX_TRACKED_DIRS:,} folders) under protected folders "
            "and, for protected names, in the workspace"
        )
    removed = ", ".join(escape(name) for name in guard.removed_env) or "none"
    lines.append(f"Removed from child environment: {removed}")
    lines.append(f"Redacted this run: {guard.redactions}")
    if config_guard is not None:  # the changes the config watch saw (escaped there) and the global marker
        lines.extend(config_guard.summary())
    return "\n".join(lines)


def mcp_summary(mcp: McpHub | None) -> str:
    """`<name> (<source>) <status>[: reason]` per server, the tool names of a ready one indented below it."""
    states = mcp.states() if mcp is not None else []
    if not states:
        return "No MCP servers configured (global: ~/.config/agent/mcp.json, project: .agent/mcp.json)"
    lines: list[str] = []
    for state in states:
        config = state.config
        line = f"{config.name} ({config.source}) {state.status}"
        if config.url is not None:
            line += f" {config.transport} {shown_url(config.url)}"
            if config.headers:
                # an editor's values are literal, also one that looks like a template: names only
                headers = dict.fromkeys(config.headers, "") if config.source == "client" else config.headers
                line += f" (headers: {header_note(headers)})"
        line = f"{line}: {state.reason}" if state.reason else line
        if config.overrides_global:
            line += f" · overrides the global '{config.name}'"
        lines.append(line)
        if state.status == "ready":
            lines.extend(f"  {name}" for name in dict.fromkeys(tool_name(config.name, i.name) for i in state.tools))
    return "\n".join(lines)


def lsp_summary(hub: LspHub | None, shared: bool) -> str:
    """`<name> (<source>) <state>[ (<root>)][: reason]` per server (a process per root), then the setup's warnings."""
    if shared:
        return "LSP is not available in shared sessions"
    if hub is None:
        return 'LSP is off ("lsp": false in settings)'
    lines = []
    for name, source, state, root, reason in hub.listing():
        line = f"{escape(name)} ({source}) {state}"
        if root is not None:
            line += f" ({escape(root)})"
        if reason and reason != state:
            line += f": {escape_display(reason)}"
        lines.append(line)
    return "\n".join([*(lines or ["No language servers found."]), *hub.warnings])
