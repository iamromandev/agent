from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from core.engine.mcp.config import ServerConfig
from core.engine.mcp.contract import ToolInfo
from core.engine.mcp.hub import HubEvent, McpHub
from core.testing.fakes import FakeConnection, FakeConnector
from core.testing.helpers import wait_until

SCHEMA = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}


def tool(name: str, description: str = "") -> ToolInfo:
    return ToolInfo(name, description or f"the {name} tool", SCHEMA)


def servers(*names: str) -> list[ServerConfig]:
    return [ServerConfig(name, "cmd") for name in names]


def make_hub(
    connector: FakeConnector,
    *names: str,
    workspace: Path = Path("/ws"),
    timeout: float = 7.0,
    start_timeout: float = 120.0,
    warnings: Sequence[str] = (),
) -> tuple[McpHub, list[HubEvent]]:
    hub = McpHub(connector, workspace, servers(*names), timeout, warnings, start_timeout=start_timeout)
    events: list[HubEvent] = []
    hub.listen(events.append)
    return hub, events


async def ready(hub: McpHub, events: list[HubEvent], count: int = 1) -> None:
    await wait_until(lambda: sum(e[0] in ("ready", "failed") for e in events) >= count)














async def test_kill_all_kills_every_connection_synchronously() -> None:
    a, b = FakeConnection(), FakeConnection()
    hub, events = make_hub(FakeConnector({"a": a, "b": b}), "a", "b")
    hub.start()
    await ready(hub, events, 2)
    hub.kill_all()
    assert (a.killed, b.killed) == (1, 1)
    await hub.close_all()










def make_untrusted_hub(connector: FakeConnector, untrusted: frozenset[str] = frozenset({"db"})) -> tuple[McpHub, list[HubEvent]]:
    configs = [ServerConfig("notes", "cmd"), ServerConfig("db", "psql", ("-h", "x"), source="project")]
    hub = McpHub(connector, Path("/ws"), configs, 7.0, untrusted=untrusted)
    events: list[HubEvent] = []
    hub.listen(events.append)
    return hub, events
