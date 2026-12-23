"""Helpers shared by the tests: wait for a condition, check that a PID is gone, check a request's history."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from sdk.provider import Message
from sdk.testing.helpers import wait_until


def assert_calls_answered(messages: Sequence[Message]) -> None:
    """Every tool call has exactly one result, before the next user or assistant message."""
    open_calls: list[str] = []
    for message in messages:
        if message.role == "tool":
            assert message.tool_call_id in open_calls, f"a result with no open call: {message.tool_call_id}"
            open_calls.remove(message.tool_call_id)
        elif message.role != "system":
            assert not open_calls, f"calls without a result: {open_calls}"
            open_calls = [call.id for call in message.tool_calls]
    assert not open_calls, f"calls without a result: {open_calls}"


async def wait_for_pids(*files: Path) -> list[int]:
    await wait_until(lambda: all(f.exists() and f.read_text().strip() for f in files))
    return [int(f.read_text().strip()) for f in files]
