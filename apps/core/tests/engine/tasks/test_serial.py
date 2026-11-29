"""SerialApprover: dialogs of parallel children are shown one at a time, first come first served."""

from __future__ import annotations

import asyncio

import pytest
from core.engine.approval import ApprovalRequest, Choice, Decision
from core.engine.tasks.serial import SerialApprover
from core.testing.fakes import BlockingApprover


def _request(label: str) -> ApprovalRequest:
    return ApprovalRequest("bash", label, None, True)


async def test_asks_reach_the_inner_approver_one_at_a_time_in_arrival_order() -> None:
    inner = BlockingApprover()
    serial = SerialApprover(inner)
    first = asyncio.create_task(serial.ask(_request("a")))
    await inner.asked.wait()
    second = asyncio.create_task(serial.ask(_request("b")))
    third = asyncio.create_task(serial.ask(_request("c")))
    await asyncio.sleep(0)
    await asyncio.sleep(0)

    assert [r.label for r in inner.requests] == ["a"]  # b and c wait

    inner.release.set()
    results = await asyncio.gather(first, second, third)

    assert [r.label for r in inner.requests] == ["a", "b", "c"]
    assert all(r.choice is Choice.ONCE for r in results)


async def test_cancelling_a_waiting_or_asking_call_frees_the_next_one() -> None:
    inner = BlockingApprover()
    serial = SerialApprover(inner)
    asking = asyncio.create_task(serial.ask(_request("a")))
    await inner.asked.wait()
    waiting = asyncio.create_task(serial.ask(_request("b")))
    later = asyncio.create_task(serial.ask(_request("c")))
    await asyncio.sleep(0)

    waiting.cancel()
    asking.cancel()
    inner.release.set()
    with pytest.raises(asyncio.CancelledError):
        await asking
    with pytest.raises(asyncio.CancelledError):
        await waiting

    assert await later == Decision(Choice.ONCE)
    assert [r.label for r in inner.requests] == ["a", "c"]
