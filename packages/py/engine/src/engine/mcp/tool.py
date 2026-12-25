"""One tool of an MCP server, as the model sees it: every call needs approval and is refused in plan mode."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import Callable
from typing import Any, ClassVar, Protocol

from sdk.events import ToolProgress
from sdk.text import one_line
from sdk.tools.base import Prepared, Preview, Tool, ToolContext, ToolResult, check_args
from sdk.tools.text import TOOL_OUTPUT_LIMIT

from engine.mcp.contract import CallResult, McpError, ProgressFn, ToolInfo


class Caller(Protocol):
    async def call(
        self, server: str, tool: str, args: dict[str, Any], progress: ProgressFn | None = None
    ) -> CallResult: ...


MIN_GAP = 0.25  # seconds between two progress lines
SHOWN = 100  # characters of a progress line


def progress_text(progress: float, total: float | None, message: str | None) -> str:
    """The status line for one progress notification: the server's message, else `done/total`, else `done`."""
    if message:
        text = message
    elif total is not None:
        text = f"{progress:g}/{total:g}"
    else:
        text = f"{progress:g}"
    return one_line(text, SHOWN)


class _Timer(Protocol):
    def cancel(self) -> None: ...


Scheduler = Callable[[float, Callable[[], None]], _Timer | None]


def _call_later(delay: float, fn: Callable[[], None]) -> _Timer | None:
    try:
        return asyncio.get_running_loop().call_later(delay, fn)
    except RuntimeError:  # no loop: `finish` still sends the held update
        return None


class ProgressReporter:
    """Turns a server's progress notifications into `ToolProgress` events, at most one per `MIN_GAP`; an update held
    back is sent when the gap is up, or by `finish`. After `finish` nothing is sent. A sink that raises never fails
    the call. Display only: nothing here reaches the result, history or session."""

    def __init__(
        self,
        sink: Callable[[Any], None],
        clock: Callable[[], float] = time.monotonic,
        schedule: Scheduler = _call_later,
    ) -> None:
        self._sink = sink
        self._clock = clock
        self._schedule = schedule
        self._last: float | None = None
        self._pending: str | None = None
        self._timer: _Timer | None = None
        self._closed = False

    def _send(self, text: str) -> None:
        with contextlib.suppress(Exception):
            self._sink(ToolProgress(text))

    def update(self, progress: float, total: float | None, message: str | None) -> None:
        if self._closed:
            return
        with contextlib.suppress(Exception):  # a bad notification never fails the call
            text = progress_text(progress, total, message)
            now = self._clock()
            if self._last is None or now - self._last >= MIN_GAP:
                self._last, self._pending = now, None
                self._send(text)
            else:
                self._pending = text
                if self._timer is None:
                    self._timer = self._schedule(MIN_GAP - (now - self._last), self._flush)

    def _flush(self) -> None:
        self._timer = None
        if self._closed or self._pending is None:
            return
        text, self._pending = self._pending, None
        self._last = self._clock()
        self._send(text)

    def finish(self) -> None:
        self._closed = True
        timer, self._timer = self._timer, None
        if timer is not None:
            with contextlib.suppress(Exception):
                timer.cancel()
        if self._pending is not None:
            text, self._pending = self._pending, None
            self._send(text)


def _note(shown: int, total: int) -> str:
    return f"\n[truncated: showing {shown} of {total} chars]"


def _join(parts: list[str]) -> str:
    text = "\n".join(parts)
    if not text:
        return "(no output)"
    total = len(text)
    if total <= TOOL_OUTPUT_LIMIT:
        return text
    room = TOOL_OUTPUT_LIMIT - len(_note(TOOL_OUTPUT_LIMIT, total))
    return text[:room] + _note(room, total)


class McpTool(Tool):
    # The name, description and schema come from the server, so they are set per instance.
    name: str  # ty: ignore[invalid-attribute-override]
    description: str  # ty: ignore[invalid-attribute-override]
    parameters: dict[str, Any]  # ty: ignore[invalid-attribute-override]
    needs_approval: ClassVar[bool] = True  # nothing a server offers is trusted to run unasked
    mutating: ClassVar[bool] = True  # unknown effects: hidden and refused in plan mode, like write and edit
    uncancellable: ClassVar[bool | None] = False  # but a call to a server can be interrupted: Esc must not wait for it
    grant_arg: ClassVar[str | None] = None  # "Always" covers this tool (by name), not one argument value

    def __init__(self, caller: Caller, server: str, info: ToolInfo, name: str, *, saved_rules: bool = True) -> None:
        self.saved_rules = saved_rules  # False for an editor's server: a saved allow rule was written for another one
        self._caller = caller
        self._server = server
        self._tool = info.name
        self.name = name
        self.description = info.description
        self.parameters = info.input_schema

    async def prepare(self, args: dict[str, Any], ctx: ToolContext) -> Prepared | ToolResult:
        if (problem := check_args(self.parameters, args)) is not None:
            return ToolResult(f"{self.name}: {problem}", True, "invalid arguments")

        reporter = ProgressReporter(ctx.progress) if ctx.progress is not None else None

        async def execute() -> ToolResult:
            try:
                result = await self._caller.call(
                    self._server, self._tool, args, reporter.update if reporter is not None else None
                )
            except McpError as exc:
                return ToolResult(str(exc), True, exc.summary)
            finally:
                if reporter is not None:
                    reporter.finish()
            return ToolResult(_join(result.parts), result.is_error, "error" if result.is_error else "ok")

        return Prepared(Preview("content", self.name, json.dumps(args, indent=2, ensure_ascii=False)), execute)
