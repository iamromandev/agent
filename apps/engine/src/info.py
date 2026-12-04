"""The text of the listing commands (`/skills`, `/agents`, `/permissions`, `/hooks`, `/mcp`, `/guardrails`), UI-free so
the app and the daemon's `info` route show the same lines. Everything that came from a file is escaped."""

from __future__ import annotations

from sdk.guardrails.paths import (
    BUILTIN_HOME,
    BUILTIN_NAMES,
    MAX_TRACKED_DEPTH,
    MAX_TRACKED_DIRS,
    MAX_TRACKED_FILES,
)
from sdk.guardrails.setup import Guardrails
from sdk.text import escape, escape_display

from src.agents.loader import READ_ONLY_TOOLS, Agents
from src.configguard import ConfigGuard
from src.format.runner import FormatHub
from src.hooks.setup import Hooks
from src.lsp.hub import LspHub
from src.mcp.config import header_note, shown_url
from src.mcp.hub import McpHub
from src.mcp.names import tool_name
from src.memory.store import Memories, MemoryStore
from src.permissions.setup import Rules
from src.plugins import Plugins
from src.skills.loader import Skills

__all__ = [
    "agents_summary",
    "format_summary",
    "guardrails_summary",
    "hooks_summary",
    "lsp_summary",
    "mcp_summary",
    "permissions_summary",
    "plugins_summary",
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
        tools = READ_ONLY_TOOLS if a.tools is None else a.tools
        lines.append(f"  tools: {', '.join(tools) or 'none'}")
    lines.extend(agents.warnings)
    return "\n".join(lines) if lines else "No agents."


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
                line += f" (headers: {header_note(config.headers)})"
        line = f"{line}: {state.reason}" if state.reason else line
        if config.overrides_global:
            line += f" · overrides the global '{config.name}'"
        lines.append(line)
        if state.status == "ready":
            lines.extend(f"  {name}" for name in dict.fromkeys(tool_name(config.name, i.name) for i in state.tools))
    return "\n".join(lines)


def lsp_summary(lsp: LspHub | None) -> str:
    """`<name> (<source>) <state>[: reason]` per language server in table order, then the setup warnings."""
    if lsp is None:
        return 'LSP is off (set "lsp": true in settings)'
    lines = []
    for name, source, state, reason, caps in lsp.listing():
        line = f"{escape_display(name)} ({source}) {state}" + (f" ({caps})" if caps else "")
        lines.append(f"{line}: {escape_display(reason)}" if reason else line)
    lines.extend(lsp.warnings)
    return "\n".join(lines) if lines else "No language servers found."


def plugins_summary(plugins: Plugins, *, offered: bool = True) -> str:
    """`<name> (<source>) <state>` per plugin with its tool names, then the warnings. The daemon (`offered=False`) has
    no plugin tools: they belong to the app's main agent."""
    if not offered:
        return "plugin tools are not offered in --shared mode (the app's main agent only)"
    lines: list[str] = []
    for row in plugins.rows:
        lines.append(f"{escape_display(row.name)} ({row.source}) {escape_display(row.state)}")
        lines.extend(f"  {escape_display(tool)}" for tool in row.tools)
        lines.extend(f"  /{escape_display(command)}" for command in row.commands)
    lines.extend(escape_display(w) for w in plugins.warnings)
    return "\n".join(lines) if lines else "No plugins."


def format_summary(fmt: FormatHub | None) -> str:
    """`<name> (<source>) <found|not found|off[: reason]>  <extensions>` per formatter, then the setup warnings."""
    if fmt is None:
        return 'formatting is off (set "format": true in settings)'
    lines = [*fmt.listing(), *fmt.warnings]
    return "\n".join(lines) if lines else "No formatters found."


def memory_summary(store: MemoryStore | None, memories: Memories | None) -> str:
    """`/memory`: the saved memories, the launch warnings and the two folders; `No memories.` when there are none."""
    if store is None or memories is None:
        return "memory is off in this run"
    held = store.held
    lines = [
        f"{m.scope} {escape_display(m.name)}: {escape_display(' '.join(m.description.split()))}"
        + (" (changed by a command; left out of the prompt)" if (m.scope, m.name) in held else "")
        for m in memories.entries
    ] or ["No memories."]
    lines += [f"warning: {w}" for w in memories.warnings]
    lines.append(f"project folder: {escape(str(store.project_dir))}")
    lines.append(f"global folder: {escape(str(store.global_dir))}")
    return "\n".join(lines)
