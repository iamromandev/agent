"""Serves `sdk.tools.Tool` instances as MCP tools on stdio.

The server is the only path guard for its tools: the workspace is the process's working folder (the agent starts the
server there), the guardrails are the built-in protected patterns plus every `.agent` and `.git` folder (the user's
`guardrails.protected` settings are not read), and a call has no undo journal. The environment is the one the agent
passed, handed on to the children unchanged: the agent has already filtered it. A tool's `prepare` refusal or error result is an MCP error result; `ToolProgress` events are MCP
progress notifications; cancelling the request cancels the tool's task, so its process group is killed."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import mcp_types as types
from mcp.server.mcpserver import Context, MCPServer
from sdk.events import ToolProgress
from sdk.guardrails.env import SECRET_NAME
from sdk.guardrails.setup import Guardrails, prepare
from sdk.tools.base import Prepared, Tool, ToolContext, ToolResult, check_args

# Folders no output may land in and no input may be read from, besides the built-in protected patterns.
EXTRA_PROTECTED = [".agent/", ".git/"]
TEXT_LIMIT = 100_000  # the agent cuts results to its own limit; this only bounds what leaves this process


def workspace_guard(workspace: Path, environ: Mapping[str, str]) -> Guardrails:
    """The built-in guardrails for `workspace`, with `.agent` and `.git` folders protected as well.

    The children get all of `environ` (`keepEnv` `*`: the agent filtered it before it started the server, and what it
    left in is what the user chose), while the values of its secret-looking variables are still redacted from output."""
    secret_names = [name for name in environ if SECRET_NAME.search(name)]
    return prepare(
        workspace,
        {"guardrails": {"keepEnv": ["*"]}},
        {"guardrails": {"protected": EXTRA_PROTECTED}},
        environ,
        secret_names=secret_names,
    )


def _error(text: str) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(text=text[:TEXT_LIMIT])], is_error=True)


class ToolServer(MCPServer):
    """An MCP server whose tools are `Tool` instances, with their own names, descriptions and JSON schemas."""

    def __init__(
        self, name: str, tools: Sequence[Tool], workspace: Path, guard: Guardrails, instructions: str | None = None
    ) -> None:
        super().__init__(name, instructions=instructions)
        self.tools = {tool.name: tool for tool in tools}
        self.workspace = workspace
        self.guard = guard
        self.running: set[asyncio.Task[Any]] = set()  # the calls in flight, cancelled on SIGTERM

    async def list_tools(self) -> list[types.Tool]:
        return [
            types.Tool(name=tool.name, description=tool.description, input_schema=tool.parameters)
            for tool in self.tools.values()
        ]

    async def call_tool(
        self, name: str, arguments: dict[str, Any], context: Context[Any, Any] | None = None
    ) -> types.CallToolResult:
        tool = self.tools.get(name)
        if tool is None:
            return _error(f"Unknown tool: {name}")
        queue: asyncio.Queue[str | None] = asyncio.Queue()

        def progress(event: Any) -> None:
            if isinstance(event, ToolProgress):
                queue.put_nowait(event.text)

        async def pump() -> None:
            count = 0
            while (text := await queue.get()) is not None:
                count += 1
                if context is not None:
                    with contextlib.suppress(Exception):  # a lost client must not fail the call
                        await context.report_progress(count, None, text)

        ctx = ToolContext(workspace=self.workspace, bash_timeout=0.0, guard=self.guard, progress=progress)
        pumping = asyncio.ensure_future(pump())
        current = asyncio.current_task()
        if current is not None:
            self.running.add(current)
        try:
            result = await self._run(tool, arguments, ctx)
        finally:
            if current is not None:
                self.running.discard(current)
            queue.put_nowait(None)  # progress sent before the end reaches the client before the result
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(pumping, 5)
        result = self.guard.redact_result(result)
        if result.is_error:
            return _error(result.output)
        return types.CallToolResult(content=[types.TextContent(text=result.output[:TEXT_LIMIT])])

    @staticmethod
    async def _run(tool: Tool, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        args = dict(arguments)
        if (problem := check_args(tool.parameters, args)) is not None:
            return ToolResult(f"invalid arguments: {problem}", is_error=True, summary="invalid arguments")
        try:
            prepared = await tool.prepare(args, ctx)
            if isinstance(prepared, Prepared):
                return await prepared.execute()
            return prepared
        except Exception as exc:  # a tool's bug: the class only, never text that may hold paths or secrets
            print(f"{tool.name} raised {type(exc).__name__}", file=sys.stderr)
            return ToolResult(f"{tool.name} failed: {type(exc).__name__}", is_error=True, summary="failed")


async def _stop(server: ToolServer) -> None:
    """SIGTERM or SIGHUP: cancel every call in flight, so each tool kills its process group, then leave. The stdin
    reader is a thread that a cancel cannot interrupt, so the exit is not left to a normal shutdown."""
    calls = list(server.running)
    for call in calls:
        call.cancel()
    await asyncio.gather(*calls, return_exceptions=True)
    sys.stdout.flush()
    os._exit(0)


async def _run(server: ToolServer) -> None:
    """Serve on stdio until the client goes away. The end of stdin, which is how a SIGKILLed agent looks from here,
    cancels the calls in flight like SIGTERM does. A SIGKILLed server cannot clean up: its children run until they end."""
    loop = asyncio.get_running_loop()
    stopping: set[asyncio.Task[None]] = set()  # a reference, so the task is not collected before it exits

    def stop() -> None:
        stopping.add(asyncio.ensure_future(_stop(server)))

    for number in (signal.SIGTERM, signal.SIGHUP):
        loop.add_signal_handler(number, stop)
    await server.run_stdio_async()


def serve(name: str, build: Callable[[Guardrails], Sequence[Tool]], empty: Callable[[], str] | None = None) -> None:
    """Run the server on stdio in the current folder (the workspace); `build` makes the tools for the guard, and
    `empty` says why there are none (it becomes the server's instructions, since the agent drops stderr)."""
    workspace = Path(os.getcwd()).resolve()
    guard = workspace_guard(workspace, os.environ)
    tools = build(guard)
    reason = empty() if not tools and empty is not None else None
    asyncio.run(_run(ToolServer(name, tools, workspace, guard, reason)))
