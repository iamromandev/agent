"""`McpHub.stop`: individual servers stopped on purpose (the config watch), their tools withdrawn."""

from __future__ import annotations

import asyncio
from pathlib import Path

from core.engine.mcp.config import ServerConfig
from core.engine.mcp.hub import HubEvent, McpHub
from core.testing.fakes import FakeConnection, FakeConnector
from core.testing.helpers import wait_until

SCHEMA = {"type": "object", "properties": {}}


def _hub(connector: FakeConnector) -> tuple[McpHub, list[HubEvent]]:
    servers = [ServerConfig("a", "cmd", source="project"), ServerConfig("b", "cmd", source="global")]
    hub = McpHub(connector, Path("/ws"), servers, 7.0)
    events: list[HubEvent] = []
    hub.listen(events.append)
    return hub, events


async def _ready(hub: McpHub, events: list[HubEvent]) -> None:
    hub.start()
    await wait_until(lambda: sum(e[0] == "ready" for e in events) == 2)






async def test_a_stopped_server_is_not_restarted_by_start() -> None:
    connector = FakeConnector({"a": FakeConnection(), "b": FakeConnection()})
    hub, events = _hub(connector)
    await _ready(hub, events)
    await hub.stop(["a"], "config changed")

    hub.start()
    await asyncio.sleep(0)

    assert [c for c, _ in connector.connects].count("a") == 1
    await hub.close_all()














