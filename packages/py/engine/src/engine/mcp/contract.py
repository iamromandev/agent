"""What the agent needs from an MCP client (no MCP library here): a connector that opens one server connection."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from engine.mcp.config import ServerConfig

ProgressFn = Callable[[float, float | None, str | None], None]  # (progress, total, message) of a running call


@dataclass(frozen=True)
class ToolInfo:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class CallResult:
    parts: list[str]  # text parts; non-text content is already a placeholder such as "[image omitted]"
    is_error: bool


class McpError(Exception):
    """An MCP operation failed; str(exc) is a one-line reason such as 'timeout after 60s'."""

    def __init__(self, message: str, summary: str | None = None) -> None:
        super().__init__(message)
        self.summary = summary or "error"


class McpTimeout(McpError):
    def __init__(self, message: str) -> None:
        super().__init__(message, "timeout")


class McpNeedsLogin(McpError):
    """A remote server wants OAuth and there is no usable login: not a failure, the user runs `/mcp login`."""

    def __init__(self, message: str = "needs login") -> None:
        super().__init__(message, "needs login")


@dataclass(frozen=True)
class InteractiveAuth:
    """What an interactive login needs: where the browser sends the user back (`redirect_uri`, a loopback address),
    a function that opens the authorization URL, and one that waits for the `(code, state)` of the redirect."""

    redirect_uri: str
    open_url: Callable[[str], Awaitable[None]]
    wait_code: Callable[[], Awaitable[tuple[str, str | None]]]


class McpExited(McpError):
    def __init__(self, message: str) -> None:
        super().__init__(message, "server exited")


class McpConnection(Protocol):
    async def list_tools(self) -> list[ToolInfo]: ...

    async def call_tool(
        self, name: str, args: dict[str, Any], timeout: float, progress: ProgressFn | None = None
    ) -> CallResult:
        """Raises McpTimeout (the server keeps running), McpExited, or McpError."""
        ...

    def on_exit(self, fn: Callable[[str], None]) -> None:
        """Call `fn(reason)` once if the server stops without `aclose()` having been called."""
        ...

    def kill(self) -> None:
        """Synchronous last resort: SIGKILL the server process if it is still alive. Never raises."""
        ...

    async def aclose(self) -> None:
        """Stop the server. Idempotent."""
        ...


class McpConnector(Protocol):
    async def connect(
        self, config: ServerConfig, cwd: Path, *, interactive: InteractiveAuth | None = None
    ) -> McpConnection:
        """Start the server and initialize the session. Raises McpError with a one-line reason, or McpNeedsLogin when a
        remote server wants OAuth and `interactive` is None (or the stored login no longer works)."""
        ...

    def kill_all(self) -> None:
        """Synchronous last resort: SIGKILL every server process this connector started that is still alive,
        also those still connecting. Never raises."""
        ...
