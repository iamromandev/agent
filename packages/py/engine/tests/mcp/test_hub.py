from __future__ import annotations

import asyncio
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from sdk.testing.helpers import wait_until

from engine.client.mcp import SdkConnector
from engine.mcp.config import ServerConfig
from engine.mcp.contract import McpNeedsLogin, McpTimeout, ToolInfo
from engine.mcp.hub import HubEvent, McpHub
from engine.testing.fakes import FakeConnection, FakeConnector
from tests.fixtures.http_mcp import serve_mcp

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


class LoginConnector(FakeConnector):
    """A remote server that needs a login: without `interactive` it says so; with it, the browser round trip is real
    (`open_url`, then `wait_code` on the hub's loopback callback)."""

    def __init__(self) -> None:
        super().__init__()
        self.codes: list[tuple[str, str | None]] = []  # (code, state)

    async def connect(self, config: ServerConfig, cwd: Path, *, interactive: Any = None) -> FakeConnection:
        if interactive is None:
            raise McpNeedsLogin
        self.redirect = interactive.redirect_uri
        await interactive.open_url("https://as.example/authorize?state=S1")
        self.codes.append(await interactive.wait_code())
        return FakeConnection([tool("t")])


def _visit(url: str) -> int:
    try:
        return urllib.request.urlopen(url, timeout=5).status
    except urllib.error.HTTPError as exc:
        return exc.code


async def test_login_opens_the_browser_ignores_a_wrong_state_and_connects_with_the_code() -> None:
    # Bug caught: a request with another state ends the login, the browser is never opened, or the server is not
    # connected (and left at `needs login`) after the code arrives.
    connector = LoginConnector()
    hub = McpHub(connector, Path("/ws"), [ServerConfig("r", url="https://r.example/mcp")], 7.0)
    events: list[HubEvent] = []
    hub.listen(events.append)
    hub.start()
    await wait_until(lambda: hub.states()[0].status == "needs login")
    assert [e for e in events if e[0] == "warn"] == [("warn", "r", "needs login: run /mcp login r")]
    opened: list[str] = []
    answers: list[int] = []
    browsing: list[asyncio.Task[None]] = []

    def open_browser(url: str) -> bool:
        opened.append(url)

        async def browse() -> None:
            redirect = connector.redirect
            answers.append(await asyncio.to_thread(_visit, f"{redirect}?state=other&code=bad"))
            answers.append(await asyncio.to_thread(_visit, f"{redirect}?state=S1&code=C1"))

        browsing.append(asyncio.get_running_loop().create_task(browse()))
        return True

    assert await hub.login("r", open_browser) == "ok"
    await asyncio.gather(*browsing)

    assert opened == ["https://as.example/authorize?state=S1"] and answers == [400, 200]
    assert connector.codes == [("C1", "S1")] and hub.states()[0].status == "ready"
    assert await hub.login("missing", open_browser) == '"missing" is not a remote MCP server'
    await hub.close_all()


async def test_a_servers_own_timeout_beats_the_global_one() -> None:
    # Bug caught: the hub ignores `timeout` of the server's config, or applies it to servers without one.
    a, b = FakeConnection([tool("t")]), FakeConnection([tool("t")])
    configs = [ServerConfig("a", "cmd", timeout=1.5), ServerConfig("b", "cmd")]
    hub = McpHub(FakeConnector({"a": a, "b": b}), Path("/ws"), configs, 7.0)
    events: list[HubEvent] = []
    hub.listen(events.append)
    hub.start()
    await ready(hub, events, 2)
    await hub.call("a", "t", {})
    await hub.call("b", "t", {})
    assert (a.calls[0][2], b.calls[0][2]) == (1.5, 7.0)
    await hub.close_all()


async def test_a_call_past_the_servers_timeout_fails_and_the_server_stays_ready(tmp_path: Path) -> None:
    # Bug caught: a per-server timeout is not enforced by the real client, or kills the server.
    async with serve_mcp() as remote:
        config = ServerConfig("fake", url=remote.url, timeout=1)
        hub = McpHub(SdkConnector(), tmp_path, [config], 60.0)
        hub.start()
        await wait_until(lambda: hub.states()[0].status == "ready", timeout=15)
        with pytest.raises(McpTimeout, match="timeout after 1s"):
            await hub.call("fake", "sleepy", {"seconds": 5})
        assert hub.states()[0].status == "ready"
        await hub.close_all()
