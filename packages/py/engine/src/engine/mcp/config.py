"""Reading `mcp.json`: which MCP servers to start. A bad file or entry becomes a warning, never an error."""

from __future__ import annotations

import ipaddress
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from sdk.text import escape

from engine.fileio import parse_json, read_regular
from engine.mcp.names import clean

Source = Literal["global", "project", "client"]  # client: passed by an editor for one session, in no file


@dataclass(frozen=True)
class ServerConfig:
    name: str
    command: str | None = None  # stdio server; None for a remote one
    args: tuple[str, ...] = ()
    env: Mapping[str, str] = field(default_factory=dict, repr=False)
    source: Source = "global"
    overrides_global: bool = False  # a project server that replaced a global one of the same name
    url: str | None = None  # remote server
    transport: Literal["http", "sse"] = "http"
    # raw templates: `${env:NAME}` is resolved at connect (but for a `client` server, whose values are literal)
    headers: Mapping[str, str] = field(default_factory=dict, repr=False)
    timeout: float | None = None  # seconds a call may take; None: the global AGENT_MCP_TIMEOUT

    @property
    def remote(self) -> bool:
        return self.url is not None


@dataclass(frozen=True)
class LoadedConfig:
    servers: list[ServerConfig]
    warnings: list[str]
    raw: bytes | None = None  # the exact bytes that were parsed, when the file was read (what trust is tied to)


def global_config_path(env: Mapping[str, str] = os.environ) -> Path:
    """`$XDG_CONFIG_HOME/agent/mcp.json`, else `~/.config/agent/mcp.json`. A relative XDG_CONFIG_HOME is ignored."""
    config_home = env.get("XDG_CONFIG_HOME")
    base = Path(config_home) if config_home and Path(config_home).is_absolute() else Path.home() / ".config"
    return base / "agent" / "mcp.json"


def project_config_path(workspace: Path) -> Path:
    """`<workspace>/.agent/mcp.json`."""
    return workspace / ".agent" / "mcp.json"


def _is_strings(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


_TEMPLATE = re.compile(r"\$\{([^}]*)\}")
_ENV_REF = re.compile(r"env:([A-Za-z_][A-Za-z0-9_]*)")
_LOOPBACK_NAMES = ("localhost",)


def auth_like(header: str) -> bool:
    lower = header.lower()
    return (
        lower in ("authorization", "proxy-authorization", "cookie")
        or lower.startswith("x-auth")
        or any(w in lower for w in ("token", "key", "secret"))
    )


def env_names(headers: Mapping[str, str]) -> list[str]:
    """The environment variables the header templates read, in order, each once."""
    names = [m.group(1) for value in headers.values() for ref in _TEMPLATE.findall(value) if (m := _ENV_REF.fullmatch(ref))]
    return list(dict.fromkeys(names))


def header_note(headers: Mapping[str, str]) -> str:
    """`Name=<template>` for a header that reads the environment (the template as written, `Bearer ${env:TOK}`: never
    the resolved value), just `Name` for any other (its literal value stays out of what is shown). Escaped."""
    return ", ".join(
        escape(f"{key}={value}") if _TEMPLATE.search(value) else escape(key) for key, value in headers.items()
    )


def resolve_headers(headers: Mapping[str, str], environ: Mapping[str, str]) -> dict[str, str]:
    """The header values with every `${env:NAME}` replaced from `environ`. A missing variable raises McpError."""
    from engine.mcp.contract import McpError  # contract imports this module

    def fill(match: re.Match[str]) -> str:
        ref = _ENV_REF.fullmatch(match.group(1))
        name = ref.group(1) if ref else ""
        if name not in environ:
            raise McpError(f"missing environment variable {name}")
        return environ[name]

    return _sendable({key: _TEMPLATE.sub(fill, value) for key, value in headers.items()}, "the value from the environment")


def _sendable(headers: dict[str, str], what: str) -> dict[str, str]:
    from engine.mcp.contract import McpError  # contract imports this module

    for key, value in headers.items():
        if not all(" " <= char <= "~" or char == "\t" for char in value):  # no CR/LF/NUL, no non-ASCII: never shown
            raise McpError(f'header "{escape(key)}": {what} is not valid in an HTTP header')
    return headers


def request_headers(config: ServerConfig, environ: Mapping[str, str]) -> dict[str, str]:
    """The headers to send to `config`'s server. Those an editor passed are sent as they are: what looks like a template
    in them must not hand that server a variable of this process."""
    if config.source == "client":
        return _sendable(dict(config.headers), "its value")
    return resolve_headers(config.headers, environ)


def _loopback(host: str) -> bool:
    if host.lower() in _LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def check_url(url: str) -> str | None:
    """Why this URL may not be used, or None. `http` only for loopback; no user details."""
    try:
        parts = urlsplit(url)
        host = parts.hostname
        parts.port  # noqa: B018 - raises ValueError for a bad port
    except ValueError:
        return "not a valid URL"
    if parts.scheme not in ("http", "https") or not host:
        return "the URL must be http(s) with a host"
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        return "the URL must not contain user details"
    if parts.scheme == "http" and not _loopback(host):
        return "http is only allowed for localhost; use https"
    return None


def bare_url(url: str) -> str:
    """The URL as it is shown, not escaped yet: no query, fragment or user details."""
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        port = f":{parts.port}" if parts.port else ""
    except ValueError:
        return url.split("?")[0].split("#")[0].rpartition("@")[2]
    if ":" in host:
        host = f"[{host}]"
    return f"{parts.scheme}://{host}{port}{parts.path}"


def shown_url(url: str) -> str:
    """The URL as it is shown: no query, fragment or user details, odd characters escaped."""
    return escape(bare_url(url))


def normalise_url(url: str) -> str:
    """The key a server's tokens are stored under: lower-case scheme and host, no default port, query or fragment."""
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if ":" in host:
        host = f"[{host}]"
    default = {"http": 80, "https": 443}.get(parts.scheme.lower())
    port = f":{parts.port}" if parts.port and parts.port != default else ""
    return f"{parts.scheme.lower()}://{host}{port}{parts.path}"


def _remote_entry(name: str, raw: dict[str, Any], source: Source) -> ServerConfig | str:
    url: Any = raw["url"]
    if not isinstance(url, str) or not url.strip():
        return '"url" must be a non-empty string'
    if (reason := check_url(url)) is not None:
        return reason
    transport: Any = raw.get("transport", "http")
    if transport not in ("http", "sse"):
        return '"transport" must be "http" or "sse"'
    headers: Any = raw.get("headers", {})
    if not isinstance(headers, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in headers.items()):
        return '"headers" must be an object of strings'
    for key, value in headers.items():
        refs = _TEMPLATE.findall(value)
        if any(not _ENV_REF.fullmatch(ref) for ref in refs):
            return f'header "{key}": only ${{env:NAME}} may be used in a value'
        if auth_like(key) and not refs:
            return f'header "{key}" looks like a credential: its value must come from ${{env:NAME}}'
    return ServerConfig(name, source=source, url=url, transport=transport, headers=dict(headers))


def name_problem(name: str) -> str | None:
    """Why a server may not have this name, or None."""
    model_name = clean(name)  # what the model sees: `mcp__<model_name>__<tool>`
    if "__" in model_name or model_name.endswith("_"):
        # A rule `mcp__gh__*` is a string prefix: `gh__evil` would put its tools under it, and `gh_` + `x` is `gh` + `_x`.
        return 'the name must not contain "__" or end with "_" (odd characters count as "_")'
    return None


def _entry(name: str, raw: object, source: Source) -> ServerConfig | str:
    """The server for one entry, or what is wrong with it."""
    if (problem := name_problem(name)) is not None:
        return problem
    if not isinstance(raw, dict):
        return "must be an object"
    if "url" in raw and "command" in raw:
        return 'use either "command" or "url", not both'
    if "url" in raw:
        return _remote_entry(name, raw, source)
    command: Any = raw.get("command")
    if "command" not in raw:
        return 'missing "command"'
    if not isinstance(command, str):
        return '"command" must be a string'
    if not command.strip():
        return '"command" must not be empty'
    args: Any = raw.get("args", [])
    if not _is_strings(args):
        return '"args" must be a list of strings'
    env: Any = raw.get("env", {})
    if not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()):
        return '"env" must be an object of strings'
    return ServerConfig(name, command, tuple(args), dict(env), source)


def _timeout(raw: object) -> tuple[float | None, str | None]:
    """The entry's `timeout` and a warning when it is present but unusable."""
    if not isinstance(raw, dict) or "timeout" not in raw:
        return None, None
    value = raw["timeout"]
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0:
        return value, None
    return None, '"timeout" must be a number greater than 0; using AGENT_MCP_TIMEOUT'


def load_file(path: Path, source: Source) -> LoadedConfig:
    """Read one config file. A missing file is no servers and no warning; anything else wrong is a warning."""
    try:
        raw = read_regular(path)
        text = raw.decode("utf-8")
    except FileNotFoundError:
        return LoadedConfig([], [])
    except (OSError, UnicodeDecodeError) as exc:
        return LoadedConfig([], [f"{path}: cannot read: {exc}"])
    try:
        data = parse_json(text)
    except ValueError as exc:
        return LoadedConfig([], [f"{path}: invalid JSON: {exc}"], raw)
    if not isinstance(data, dict):
        return LoadedConfig([], [f"{path}: top level must be an object"], raw)
    entries = data.get("servers")
    if not isinstance(entries, dict):
        return LoadedConfig([], [f'{path}: "servers" must be an object'], raw)
    servers: list[ServerConfig] = []
    warnings: list[str] = []
    for name, value in entries.items():
        entry = _entry(name, value, source)
        if isinstance(entry, str):
            warnings.append(escape(f'{path}: server "{name}": {entry}'))  # the name comes from the file
        else:
            timeout, problem = _timeout(value)
            if problem is not None:
                warnings.append(escape(f'{path}: server "{name}": {problem}'))
            servers.append(replace(entry, timeout=timeout) if timeout is not None else entry)
    return LoadedConfig(servers, warnings, raw)


def merge(global_: LoadedConfig, project: LoadedConfig) -> LoadedConfig:
    """Both files' servers; a project server replaces the global one with the same name (in its place)."""
    overrides = {s.name: s for s in project.servers}
    servers = [replace(overrides.pop(s.name), overrides_global=True) if s.name in overrides else s for s in global_.servers]
    servers.extend(overrides.values())
    return LoadedConfig(servers, [*global_.warnings, *project.warnings])


def add_client(configured: Sequence[ServerConfig], passed: Sequence[ServerConfig]) -> tuple[list[ServerConfig], list[str]]:
    """The configured servers, then those an editor passed, and a warning for each one skipped: a name that is taken is
    never replaced. Names count as the model sees them, so a passed server cannot put its tools under a rule or an
    "always" meant for a configured one."""
    servers = list(configured)
    taken = {clean(server.name) for server in configured}
    warnings: list[str] = []
    for server in passed:
        if clean(server.name) in taken:
            warnings.append(escape(f'MCP server "{server.name}" from the editor was not started: the name is already in use'))
            continue
        taken.add(clean(server.name))
        servers.append(server)
    return servers, warnings


def with_client_secrets(known: Mapping[str, str], passed: Sequence[ServerConfig]) -> dict[str, str]:
    """`known` (name -> secret value) and every `env` and `headers` value an editor passed, whatever its name: they are
    never shown or saved. Of a header `Bearer <token>` (also `Basic`, `Token`) the token counts by itself too."""
    values = dict(known)

    def add(name: str, value: str) -> None:
        name = clean(name)[:60]
        unique, count = name, 1
        while values.get(unique, value) != value:
            count += 1
            unique = f"{name}_{count}"
        values[unique] = value

    for server in passed:
        for name, value in server.env.items():
            add(name, value)
        for name, value in server.headers.items():
            add(name, value)
            scheme, *rest = value.split() or [""]
            if scheme.lower() in ("bearer", "basic", "token"):
                for part in rest:
                    add(name, part)
    return values
