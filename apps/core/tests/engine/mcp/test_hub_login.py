"""`McpHub.login` and `logout` without a network: scripted connections (the real flow is in tests/client/test_mcp_oauth.py)."""

from __future__ import annotations

import asyncio
import json
import stat
from pathlib import Path

import pytest
from core.engine.mcp.config import ServerConfig
from core.engine.mcp.contract import McpError, ToolInfo
from core.engine.mcp.hub import HubEvent, McpHub
from core.engine.mcp.oauth import OAuthStore
from core.testing.fakes import FakeConnection, FakeConnector
from core.testing.helpers import wait_until

TOOL = ToolInfo("t", "the t tool", {"type": "object", "properties": {}})


def remote(name: str = "fake") -> ServerConfig:
    return ServerConfig(name, url="https://x.example/mcp")


def hub_for(connector: FakeConnector, oauth: OAuthStore | None = None) -> tuple[McpHub, list[HubEvent]]:
    hub = McpHub(connector, Path("/ws"), [remote()], 5, start_timeout=10, oauth=oauth)
    events: list[HubEvent] = []
    hub.listen(events.append)
    return hub, events


def statuses(hub: McpHub) -> list[str]:
    return [s.status for s in hub.states()]


async def test_relogin_closes_the_old_connection_and_its_late_exit_does_not_kill_the_new_one() -> None:
    old, new = FakeConnection([TOOL]), FakeConnection([TOOL])
    connector = FakeConnector({"fake": old})
    hub, _ = hub_for(connector)
    hub.start()
    await hub.wait_started()
    assert statuses(hub) == ["ready"]
    connector.connections["fake"] = new
    assert await hub.login("fake", lambda url: None) == "ok"
    assert (old.closed, new.closed, statuses(hub)) == (1, 0, ["ready"])
    old.trigger_exit("stale")  # the old connection's listener fires late
    assert statuses(hub) == ["ready"]
    assert (await hub.call("fake", "t", {})).parts == ["ok t"]
    assert [c for c in hub._connections.values()] == [new]


async def test_a_failed_relogin_leaves_needs_login_not_a_ready_server_with_a_dead_connection() -> None:
    old = FakeConnection([TOOL])
    connector = FakeConnector({"fake": old})
    hub, _ = hub_for(connector)
    hub.start()
    await hub.wait_started()
    connector.failures["fake"] = McpError("denied")
    assert await hub.login("fake", lambda url: None) == "denied"
    assert (old.closed, statuses(hub), hub.tools()) == (1, ["needs login"], [])


async def test_login_while_the_server_is_still_starting_does_not_leave_it_starting() -> None:
    connector = FakeConnector()
    connector.gates["fake"] = asyncio.Event()  # the first connect never answers
    hub, _ = hub_for(connector)
    hub.start()
    await wait_until(lambda: len(connector.connects) == 1)
    del connector.gates["fake"]
    connector.failures["fake"] = McpError("denied")
    assert await hub.login("fake", lambda url: None) == "denied"
    assert statuses(hub) == ["needs login"]
    del connector.failures["fake"]
    assert await hub.login("fake", lambda url: None) == "ok"
    assert statuses(hub) == ["ready"]


async def test_a_failed_login_is_reported_once_by_its_result_not_as_a_hub_event() -> None:
    connector = FakeConnector(failures={"fake": McpError("denied")})
    hub, events = hub_for(connector)
    assert await hub.login("fake", lambda url: None) == "denied"
    assert [e for e in events if e[0] == "failed"] == []


async def test_logout_reports_a_store_that_cannot_be_written(tmp_path: Path) -> None:
    store = OAuthStore(tmp_path / "data" / "o.json", tmp_path / "ws")
    store._set("https://x.example/mcp", "tokens", {"access_token": "AT"})
    hub, _ = hub_for(FakeConnector(), store)
    (tmp_path / "data").chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        problem = await hub.logout("fake")
    finally:
        (tmp_path / "data").chmod(stat.S_IRWXU)
    assert problem is not None and "could not delete the stored login" in problem
    assert statuses(hub) == ["needs login"]


async def test_a_store_problem_found_later_is_shown(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    store = OAuthStore(data / "o.json", tmp_path / "ws")
    hub, events = hub_for(FakeConnector(), store)
    (tmp_path / "real.json").write_text(json.dumps({}))
    (data / "o.json").symlink_to(tmp_path / "real.json")  # swapped for a link while the app runs
    assert await hub.logout("fake") is None
    assert any(kind == "warn" and "symlink" in text for kind, _, text in events)


async def test_a_browser_that_cannot_be_opened_shows_the_address_to_open_by_hand() -> None:
    from core.engine.mcp.contract import InteractiveAuth

    class Connector(FakeConnector):
        async def connect(self, config, cwd, *, interactive=None):  # type: ignore[no-untyped-def]
            assert isinstance(interactive, InteractiveAuth)
            await interactive.open_url("https://auth.example/authorize?state=S1&x=a‮b")
            return await super().connect(config, cwd)

    hub, events = hub_for(Connector())
    assert await hub.login("fake", lambda url: False) == "ok"
    [warning] = [text for kind, _, text in events if kind == "warn"]
    assert "https://auth.example/authorize?state=S1&x=a\\u202eb" in warning and "by hand" in warning


async def test_a_login_nobody_completes_says_it_timed_out(monkeypatch: pytest.MonkeyPatch) -> None:
    from core.engine.mcp import hub as hub_module
    from core.engine.mcp.contract import InteractiveAuth

    monkeypatch.setattr(hub_module, "LOGIN_TIMEOUT", 0.2)

    class Connector(FakeConnector):
        async def connect(self, config, cwd, *, interactive=None):  # type: ignore[no-untyped-def]
            assert isinstance(interactive, InteractiveAuth)
            await interactive.open_url("https://auth.example/authorize?state=S1")
            await interactive.wait_code()
            return await super().connect(config, cwd)

    hub, _ = hub_for(Connector())
    outcome = await hub.login("fake", lambda url: None)
    assert outcome.startswith("login timed out")
