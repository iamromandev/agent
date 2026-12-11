"""Live progress of an MCP tool call: the text, the throttle and the whole path from a real server."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from sdk.events import ToolProgress
from sdk.testing.helpers import wait_until
from sdk.tools.base import Prepared, ToolContext

from engine.client.mcp import SdkConnector
from engine.mcp.config import ServerConfig
from engine.mcp.contract import CallResult, ToolInfo
from engine.mcp.hub import McpHub
from engine.mcp.tool import MIN_GAP, McpTool, ProgressReporter, progress_text
from tests.fixtures.http_mcp import serve_mcp


def test_progress_text_prefers_the_message_then_the_numbers_and_is_escaped_and_cut() -> None:
    # Bug caught: wrong precedence, a control character reaching the status bar, or an unbounded line.
    cases = [
        ((3, 10, "reading"), "reading"),
        ((3, 10, None), "3/10"),
        ((2.5, None, None), "2.5"),
        ((1, 2, "a\x1b[31mb"), "a\\x1b[31mb"),
    ]
    assert [progress_text(*args) for args, _ in cases] == [want for _, want in cases]
    assert len(progress_text(1, None, "x" * 500)) <= 100
    for edge in ("\x1b", "\u202e"):  # an escape is never cut in two at the boundary
        shown = progress_text(0, None, "x" * 99 + edge)
        assert len(shown) <= 100 and not shown.endswith("\\") and "\\x" not in shown[-3:]


async def test_the_reporter_throttles_flushes_after_the_gap_closes_and_survives_a_bad_sink(tmp_path: Path) -> None:
    # Bug caught: a flood reaches the UI, a held update waits for the call to end, a late update re-shows a stale
    # line, or a raising sink fails the call.
    now = [0.0]
    events: list[object] = []
    timers: list[tuple[float, Callable[[], None]]] = []

    class Handle:
        def cancel(self) -> None:
            timers.clear()

    def schedule(delay: float, fn: Callable[[], None]) -> Handle:
        timers.append((delay, fn))
        return Handle()

    reporter = ProgressReporter(events.append, clock=lambda: now[0], schedule=schedule)
    for i in range(10):
        now[0] = i * 0.01
        reporter.update(i, 10, None)
    assert events == [ToolProgress("0/10")] and len(timers) == 1  # one flush scheduled, not ten
    delay, flush = timers[0]
    assert abs(delay - (MIN_GAP - 0.01)) < 1e-9
    now[0] = MIN_GAP
    flush()
    assert events == [ToolProgress("0/10"), ToolProgress("9/10")]  # sent without `finish`
    now[0] += 0.01
    reporter.update(10, 10, None)
    reporter.finish()
    assert events[-1] == ToolProgress("10/10") and not timers
    reporter.update(11, 10, None)
    now[0] += 1
    reporter.update(12, 10, None)
    assert len(events) == 3  # nothing after finish

    def boom(_event: object) -> None:
        raise RuntimeError("sink")

    bad = ProgressReporter(boom, clock=lambda: now[0], schedule=schedule)
    bad.update(1, 2, None)
    bad.update(2, 2, None)
    bad.finish()
    tool = McpTool(
        _Reports(), "s", ToolInfo("w", "d", {"type": "object", "properties": {}}), "mcp__s__w"
    )
    prepared = await tool.prepare({}, ToolContext(tmp_path, 5.0, progress=boom))
    assert isinstance(prepared, Prepared)
    assert (await prepared.execute()).output == "fine"  # the result survives a sink that raises


class _Reports:
    async def call(self, server: str, tool: str, args: dict[str, Any], progress: Any = None) -> CallResult:
        progress(1, 3, "a")
        progress(2, 3, "b")
        return CallResult(["fine"], False)


async def test_progress_from_a_real_server_reaches_the_context_and_stays_out_of_the_result(tmp_path: Path) -> None:
    # Bug caught: the callback is never handed to the SDK, or progress text leaks into the result.
    async with serve_mcp() as remote:
        hub = McpHub(SdkConnector(), tmp_path, [ServerConfig("fake", url=remote.url)], 30.0)
        hub.start()
        await wait_until(lambda: hub.states()[0].status == "ready", timeout=15)
        events: list[object] = []
        tool = McpTool(hub, "fake", ToolInfo("work", "d", {"type": "object", "properties": {}}), "mcp__fake__work")
        prepared = await tool.prepare({}, ToolContext(tmp_path, 5.0, progress=events.append))
        assert isinstance(prepared, Prepared)
        result = await prepared.execute()
        assert result.output == "finished"
        assert events == [ToolProgress("halfway"), ToolProgress("2/2")]
        await hub.close_all()
