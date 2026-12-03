"""The ask broker: a question to whichever client answers first."""

from __future__ import annotations

import asyncio

import pytest
from core.engine.approval import ApprovalRequest
from core.host.asks import AskBroker
from core.host.bus import EventBus

REQUEST = ApprovalRequest("bash", "bash ls", None, allow_always=True)


def _events(bus: EventBus, sub) -> list[object]:
    out = []
    while not sub.queue.empty():
        out.append(sub.queue.get_nowait()[1])
    return out


async def _asked(broker: AskBroker, request: ApprovalRequest = REQUEST) -> tuple[asyncio.Task[object], str]:
    task = asyncio.create_task(broker.ask("approval", request))
    await asyncio.sleep(0)
    (pending,) = broker.pending()
    return task, pending.ask_id












async def test_a_late_subscriber_sees_the_pending_ask() -> None:
    bus = EventBus()
    broker = AskBroker(bus)
    task, ask_id = await _asked(broker)
    assert [p.ask_id for p in broker.pending()] == [ask_id]  # what a client that connects now is shown
    broker.cancel_all("done")
    with pytest.raises(asyncio.CancelledError):
        await task




