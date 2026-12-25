"""The MCP servers an editor passes with a session, as the engine's own `ServerConfig`s. They are for that session only:
nothing here writes a file, and no warning shows a value of theirs."""

from __future__ import annotations

from collections.abc import Sequence

from acp.schema import AcpMcpServer, HttpMcpServer, McpServerStdio, SseMcpServer
from sdk.text import escape

from engine.mcp.config import ServerConfig, check_url, name_problem

Passed = HttpMcpServer | SseMcpServer | AcpMcpServer | McpServerStdio


def convert(passed: Sequence[Passed]) -> tuple[list[ServerConfig], list[str]]:
    """The servers that can be started, and a warning for each of the others."""
    servers: list[ServerConfig] = []
    warnings: list[str] = []
    for given in passed:
        server = _server(given)
        if isinstance(server, str):
            warnings.append(escape(f'MCP server "{given.name}" from the editor was not started: {server}'))
        else:
            servers.append(server)
    return servers, warnings


def _server(given: Passed) -> ServerConfig | str:
    """The server, or why it cannot be used."""
    if not given.name.strip():
        return "it has no name"
    if (problem := name_problem(given.name)) is not None:
        return problem
    if isinstance(given, McpServerStdio):
        if not given.command.strip():
            return "it has no command"
        env = {variable.name: variable.value for variable in given.env}
        return ServerConfig(given.name, given.command, tuple(given.args), env, "client")
    if isinstance(given, HttpMcpServer):
        if (problem := check_url(given.url)) is not None:
            return problem
        headers = {header.name: header.value for header in given.headers}
        return ServerConfig(given.name, source="client", url=given.url, headers=headers)
    return f"the {given.type} transport is not supported (use stdio or HTTP)"
