"""The launch trust prompts without a UI: what each one shows (`TrustAsk`) and what a yes or a no does
(`apply_trust`). The TUI's three screens and, later, the session server's `Ask` messages are built on this."""

from __future__ import annotations

import re
import shlex
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from core.engine.configguard import MAX_SHOWN, NEXT_LAUNCH, HeldGlobal, MarkerInfo
from core.engine.configwatch import TrustRevoked
from core.engine.format.config import FormatterSpec
from core.engine.hooks.config import HookEntry
from core.engine.lsp.config import ServerSpec
from core.engine.mcp.config import ServerConfig, header_note, shown_url
from core.engine.permissions.rules import Rule
from core.engine.text import escape

TrustKind = Literal["global_trust", "mcp_trust", "permission_trust"]
Level = Literal["info", "warn"]

_SPACES = re.compile(r" {2,}")


@dataclass(frozen=True)
class TrustAsk:
    """What a trust prompt shows, top to bottom: `title`, the `header` lines, the items (`lines`), the `footer` lines,
    then the two choices (`decline` first: a stray Enter must never trust). All of it escaped and ready to show."""

    kind: TrustKind
    lines: list[str]  # one per item, escaped and ready to show
    note: str | None = None  # the global prompt: when and which files the marker names (also the header's first line)
    title: str = ""
    header: list[str] = field(default_factory=list)
    footer: list[str] = field(default_factory=list)
    decline: str = ""
    accept: str = ""


@dataclass
class TrustOutcome:
    notices: list[tuple[Level, str]] = field(default_factory=list)
    start: list[str] = field(default_factory=list)  # MCP servers to start now (on the caller's event loop)


class GlobalGuard(Protocol):
    def trust_global(self) -> None: ...


class ProjectPermissions(Protocol):
    def trust_project(self) -> None: ...


def visible(text: str) -> str:
    """`text` as a file wrote it, shown whole: odd characters escaped, and each run of 2+ spaces written as a space
    sign and a count, so padding cannot push the rest of a command out of sight."""
    return _SPACES.sub(lambda run: f"\u2420\u00d7{len(run.group())}", escape(text))


def command_line(server: ServerConfig) -> str:
    """The full command line as the shell would see it (quoted), so odd arguments are visible. A remote server is
    its transport and address (no query, fragment or user details); its header names are in `env_note`."""
    if server.url is not None:
        return f"{server.transport} {shown_url(server.url)}"
    return shlex.join([escape(server.command or ""), *(escape(arg) for arg in server.args)])


def env_note(server: ServerConfig | ServerSpec | FormatterSpec) -> str:
    if isinstance(server, ServerConfig) and server.url is not None:  # templates (`${env:NAME}`), never values
        return f"(headers: {header_note(server.headers)})" if server.headers else ""
    return f"(env: {', '.join(escape(key) for key in server.env)})" if server.env else ""


def sort_rules(rules: Sequence[Rule]) -> list[Rule]:
    """What allows the most comes first: a bare tool, a prefix; then the exact calls, in the file's order."""
    return sorted(rules, key=lambda rule: not (rule.value is None or rule.prefix))


def hook_line(hook: HookEntry) -> str:
    return f"hook {escape(hook.label)} (timeout {hook.timeout:g}s) {visible(hook.command)}"


def lsp_line(server: ServerSpec) -> str:
    """`lsp <name>: <command line>  (env: KEYS)` as the shell would see it, odd characters escaped, space runs
    written out; the env keys as the MCP prompt shows them (the server gets the env unfiltered: `PATH`, `LD_PRELOAD`)."""
    env = f"  {env_note(server)}" if server.env else ""
    return f"lsp {visible(server.name)}: {visible(shlex.join([server.command, *server.args]))}{env}"


def format_line(spec: FormatterSpec) -> str:
    """`format <name>: <command line>  (env: KEYS)`, escaped like `lsp_line`."""
    env = f"  {env_note(spec)}" if spec.env else ""
    return f"format {visible(spec.name)}: {visible(shlex.join(spec.argv))}{env}"


def marker_text(marker: MarkerInfo | None) -> str:
    """When and which files, as the marker recorded them (escaped; at most MAX_SHOWN names, then a count)."""
    if marker is None:
        return "A command changed the agent's global config during an earlier run."
    when = f" ({marker.at.astimezone().strftime('%Y-%m-%d %H:%M:%S')})" if marker.at is not None else ""
    text = f"A command changed the agent's global config during an earlier run{when}"
    if not marker.files:
        return text + "."
    shown = ", ".join(visible(name) for name in marker.files[:MAX_SHOWN])
    more = len(marker.files) - MAX_SHOWN
    return f"{text}: {shown}{f' and {more} more' if more > 0 else ''}."


def mcp_line(server: ServerConfig) -> str:
    name = escape(server.name)
    note = env_note(server)
    env = f"  {note}" if note else ""
    over = f"\n  overrides the global '{name}'" if server.overrides_global else ""
    head = f"{name}:" if server.url is not None else f"{name} "
    return f"{head} {command_line(server)}{env}{over}"


def trust_lines(
    kind: TrustKind,
    *,
    rules: Sequence[Rule] = (),
    hooks: Sequence[HookEntry] = (),
    servers: Sequence[ServerConfig] = (),
    marker: MarkerInfo | None = None,
    deny: Sequence[Rule] = (),
    held: HeldGlobal | None = None,
    lsp: Sequence[ServerSpec] = (),
    formatters: Sequence[FormatterSpec] = (),
) -> TrustAsk:
    """What the prompt of `kind` lists, in the order the screens show it, with its title, texts and choices."""
    if kind == "mcp_trust":
        return TrustAsk(
            kind,
            [mcp_line(server) for server in servers],
            header=[".agent/mcp.json in this folder wants to start these MCP servers on your machine:"],
            footer=["Files these commands run (scripts, packages) are not checked. Tab scrolls the list."],
            decline="Don't trust (keep them stopped)",
            accept="Trust and start them",
        )
    lines = [f"allow {visible(rule.text)}" for rule in sort_rules(rules)]
    lines += [hook_line(hook) for hook in hooks]
    if kind == "permission_trust":
        lines += [lsp_line(server) for server in lsp]
        lines += [format_line(spec) for spec in formatters]
        parts = [
            _count(len(items), what)
            for items, what in ((rules, "allow rule"), (hooks, "hook"), (lsp, "language server"), (formatters, "formatter"))
            if items
        ]
        header, footer = [], []
        if rules:
            header.append(".agent/settings.json in this folder wants to allow these calls without asking:")
            footer.append("Matching calls will run without asking you. Tab scrolls the list.")
        if hooks:
            header.append(".agent/settings.json in this folder wants to run these commands at these events:")
            footer.append("Hooks run in this folder like bash, and can refuse your tool calls. Tab scrolls the list.")
        if lsp:
            header.append(".agent/settings.json in this folder wants to start these language servers on your machine:")
            footer.append("Language servers run in this folder like bash; their messages are added to write and edit results.")
        if formatters:
            header.append(".agent/settings.json in this folder wants to run these formatters on files the agent writes:")
            footer.append("Formatters run in this folder like bash, on every file you edit that they match.")
        what = " and ".join(
            name for name, items in (("rules", rules), ("hooks", hooks), ("language servers", lsp), ("formatters", formatters)) if items
        )
        return TrustAsk(
            kind,
            lines,
            title=f"Trust this project's settings? ({', '.join(parts)})",
            header=header,
            footer=footer,
            decline="Don't trust (keep them off)",
            accept=f"Trust these {what}",
        )
    held = held if held is not None else HeldGlobal()
    parts = [
        _count(len(items), what)
        for items, what in (
            (rules, "allow rule"),
            (hooks, "hook"),
            (servers, "MCP server"),
            (lsp, "language server"),
            (formatters, "formatter"),
        )
        if items
    ]
    parts += [_count(len(names), f"global {label}") for label, names in held.kinds()]
    if held.keep_env:
        parts.append(_count(len(held.keep_env), "keepEnv name"))
    note = marker_text(marker)
    header = [
        note,
        "Until you trust it, these stay off (the files may hold what the command added):"
        if parts
        else "It holds no allow rules, hooks or MCP servers now.",
    ]
    footer = ["Deny rules and protected paths apply either way. Tab scrolls the list."]
    if held.any:
        footer.append(f"Trust turns the allow rules, hooks, MCP servers and language servers on now; {NEXT_LAUNCH}.")
    for server in servers:
        env = f" {env_note(server)}" if env_note(server) else ""
        lines.append(f"mcp {visible(server.name)}  {visible(command_line(server))}{env}")
    lines += [lsp_line(server) for server in lsp]
    lines += [format_line(spec) for spec in formatters]
    lines += [f"keepEnv {visible(name)}" for name in held.keep_env]
    for label, names in held.kinds():
        lines += [f"{label} {visible(name)}" for name in names]
    lines += [f"deny rule {visible(rule.text)} (applies either way)" for rule in deny]
    return TrustAsk(
        kind,
        lines,
        note,
        title="Trust the global config again?" + (f" ({', '.join(parts)})" if parts else ""),
        header=header,
        footer=footer,
        decline="Don't trust (keep them off; the next launch asks again)",
        accept="Trust the global config",
    )


def _count(n: int, what: str) -> str:
    return f"{n} {what}{'s' if n != 1 else ''}"


def pending_trust(
    *,
    global_waiting: bool,
    marker: MarkerInfo | None,
    global_rules: Sequence[Rule],
    global_hooks: Sequence[HookEntry],
    global_servers: Sequence[ServerConfig],
    global_deny: Sequence[Rule],
    held: HeldGlobal,
    project_servers: Sequence[ServerConfig],
    project_rules: Sequence[Rule],
    project_hooks: Sequence[HookEntry],
    project_lsp: Sequence[ServerSpec] = (),
    global_lsp: Sequence[ServerSpec] = (),
    project_format: Sequence[FormatterSpec] = (),
    global_format: Sequence[FormatterSpec] = (),
) -> list[TrustAsk]:
    """The prompts to show at launch, in the order they are asked: global, MCP, permissions."""
    asks: list[TrustAsk] = []
    if global_waiting:
        asks.append(
            trust_lines(
                "global_trust",
                rules=global_rules,
                hooks=global_hooks,
                servers=global_servers,
                marker=marker,
                deny=global_deny,
                held=held,
                lsp=global_lsp,
                formatters=global_format,
            )
        )
    if project_servers:
        asks.append(trust_lines("mcp_trust", servers=project_servers))
    if project_rules or project_hooks or project_lsp or project_format:
        asks.append(
            trust_lines("permission_trust", rules=project_rules, hooks=project_hooks, lsp=project_lsp, formatters=project_format)
        )
    return asks


def apply_trust(
    kind: TrustKind,
    yes: bool,
    *,
    guard: GlobalGuard | None = None,
    permissions: ProjectPermissions | None = None,
    mcp_trust: Callable[[], None] | None = None,
    servers: Sequence[str] = (),
    held_any: bool = False,
    has_rules: bool = True,
    has_hooks: bool = False,
    has_lsp: bool = False,
    has_format: bool = False,
) -> TrustOutcome:
    """What a yes or a no does. Blocking (writes the trust stores): call it off the event loop. The caller shows the
    notices and starts `start` (MCP servers) itself."""
    out = TrustOutcome()
    if kind == "global_trust":
        if not yes:
            out.notices.append(
                ("info", "global config not trusted: global allow rules, hooks, MCP servers and language servers are off for this run")
            )
            return out
        if guard is None:
            return out
        try:
            guard.trust_global()  # removes the marker
        except OSError as exc:  # TrustRevoked too: nothing was turned on, the marker stays
            out.notices.append(("warn", escape(f"global config: {exc}")))
            return out
        out.start = list(servers)
        later = f"; {NEXT_LAUNCH}" if held_any else ""
        out.notices.append(
            ("info", f"global config trusted: global allow rules, hooks, MCP servers and language servers are on{later}")
        )
    elif kind == "mcp_trust":
        if not yes:
            out.notices.append(("info", f"mcp: project servers not trusted, so not started: {', '.join(servers)}"))
            return out
        if mcp_trust is not None:
            try:
                mcp_trust()
            except TrustRevoked as exc:  # project trust was revoked meanwhile: nothing starts
                out.notices.append(("warn", escape(f"mcp: {exc}")))
                return out
            except OSError as exc:  # the servers still start for this run; it will ask again next time
                out.notices.append(("warn", f"mcp: could not remember the trust: {exc}"))
        out.start = list(servers)
    else:
        if not yes:
            if has_lsp or has_format:
                off = [name for name, on in (("allow rules", has_rules), ("hooks", has_hooks)) if on]
                off += [name for name, on in (("language servers", has_lsp), ("formatters", has_format)) if on]
                text = f"project settings not trusted: {', '.join(off)} are off for this run"
            elif has_rules and has_hooks:
                text = "project permission rules and hooks not trusted: allow rules and hooks are off for this run"
            elif has_hooks:
                text = "project hooks not trusted: hooks are off for this run"
            else:
                text = "project permission rules not trusted: allow rules are off for this run"
            out.notices.append(("info", text))
            return out
        if permissions is None:
            return out
        try:
            permissions.trust_project()
        except TrustRevoked as exc:  # the config watch revoked project trust meanwhile: nothing was trusted
            out.notices.append(("warn", escape(f"permissions: {exc}")))
        except OSError as exc:  # the rules are on for this run; it will ask again next time
            out.notices.append(("warn", escape(f"permissions: could not remember the trust: {exc}")))
    return out
