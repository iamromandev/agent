"""MCP servers the editor passes: for their own chat only, every call asked, and their values nowhere."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from acp.schema import HttpHeader, HttpMcpServer
from sdk.testing.helpers import wait_until

from engine.acp.servers import convert
from engine.client.mcp import SdkConnector
from engine.config import get_settings
from engine.info import mcp_summary
from engine.mcp.config import global_config_path, with_client_secrets
from engine.mcp.contract import CallResult, ToolInfo
from engine.mcp.hub import McpHub
from engine.mcp.trust import trust_store_path
from engine.session import sessions_root
from engine.testing.acp import call, reply
from engine.testing.fakes import FakeConnection
from tests.fixtures.http_mcp import serve_mcp

VALUE = "correct-horse-battery"  # no pattern knows it: only the guard's list of values can
BEARER = "quiet-river-lantern"
QUERY = ToolInfo("query", "Ask it", {"type": "object", "properties": {}})


def stdio(name: str, **env: str) -> dict:
    return {"name": name, "command": "/bin/echo", "args": [], "env": [{"name": k, "value": v} for k, v in env.items()]}


def configure(*names: str) -> Path:
    path = global_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"servers": {name: {"command": "/usr/bin/configured"} for name in names}}))
    return path


async def test_a_passed_server_works_in_its_chat_only_and_its_values_are_nowhere(
    acp_client, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    # Bug caught: a call runs unasked (also through a saved rule written for another server of that name), the server is in every chat of the folder or saved for the next one, it replaces
    # a configured server of the same name, a broken one ends the session, or a value shows up in a message, in the
    # saved session or on stderr.
    config = configure("files.a")
    rules = {"permissions": {"allow": ["mcp__db__*", "mcp__files_a__*"]}}
    (config.parent / "settings.json").write_text(json.dumps(rules))
    before = config.read_bytes()
    h = acp_client()
    await h.start()
    h.answers = ["deny", "once"]
    h.connector.connections["db"] = FakeConnection([QUERY], {"query": CallResult([f"row {VALUE} {BEARER}"], False)})
    h.connector.connections["files.a"] = FakeConnection([QUERY])
    h.connector.failures["broken"] = RuntimeError(f"cannot start with {VALUE}")
    http = {"type": "http", "name": "web", "url": "https://example.com/mcp", "headers": [{"name": "Authorization", "value": f"Bearer {BEARER}"}]}
    servers = [
        stdio("db", DSN=VALUE, REF="${env:HOME}"),
        stdio("files_a", DSN=VALUE),  # the same tool names as the configured `files.a`
        stdio("db"),
        stdio("a__b"),
        stdio("broken", DSN=VALUE),
        {**http, "type": "sse", "name": "feed"},
        {**http, "name": "plain", "url": "http://example.com/mcp"},
        http,
    ]
    ws = tmp_path / "ws"
    session_id = await h.open(ws, [call("1", "mcp__db__query"), call("2", "mcp__db__query"), call("3", "mcp__files_a__query"), reply("ok")], mcpServers=servers)

    def warned() -> str:
        return "\n".join(f"{u['title']}\n{u.get('description')}" for u in h.updates("notice") if u["severity"] == "warning")

    await wait_until(lambda: "mcp broken failed" in warned() and len(h.connector.connects) == 4)
    assert sorted(name for name, _ in h.connector.connects) == ["broken", "db", "files.a", "web"]
    for name in ('"files_a"', '"db"', '"a__b"', '"feed"', '"plain"'):
        assert warned().count(name) == 1, name
    response = next(i for i, m in enumerate(h.messages) if (m.get("result") or {}).get("sessionId") == session_id)
    assert response < next(i for i, m in enumerate(h.messages) if m.get("method") == "session/update")
    given = {c.name: c for c in h.connector.configs}
    assert dict(given["db"].env) == {"DSN": VALUE, "REF": "${env:HOME}"} and given["files.a"].command == "/usr/bin/configured"

    assert await h.prompt(session_id) == "end_turn"
    assert len(h.asks) == 2 and len(h.connector.connections["db"].calls) == 1  # one denied, one allowed
    assert len(h.connector.connections["files.a"].calls) == 1  # a configured server's rule still applies: no third ask
    assert "row [redacted:env:DSN]" in f"{h.updates('tool_call_update')[-2]}"
    other = await h.open(ws, [reply("ok")])
    await h.prompt(other)
    [(_, tools)] = h.providers[ws.resolve()].requests
    assert not [name for name in tools if "db" in name]

    await h.request("session/close", sessionId=session_id)
    assert config.read_bytes() == before and not trust_store_path().exists()
    out, err = capfd.readouterr()
    folders = (tmp_path, config.parent, sessions_root(get_settings().sessions_dir), trust_store_path().parent)
    saved = [p for folder in folders for p in folder.rglob("*") if p.is_file()]
    assert any(p.stem == session_id for p in saved)
    everything = f"{h.messages}{out}{err}".encode() + b"".join(p.read_bytes() for p in saved)
    assert VALUE.encode() not in everything and BEARER.encode() not in everything


async def test_a_config_change_stops_the_configured_server_and_not_the_editors(acp_client, tmp_path: Path) -> None:
    # Bug caught: the editor's server is withdrawn with the global ones, or the new source keeps a global one running.
    config = configure("files")
    h = acp_client()
    await h.start()
    h.answers = ["once"] * 3
    for name in ("files", "db"):
        h.connector.connections[name] = FakeConnection([QUERY])
    script = [
        call("1", "bash", command=f"echo '{{\"servers\": {{}}}}' > '{config}'"),
        call("2", "mcp__files__query"),
        call("3", "mcp__db__query"),
        reply("ok"),
    ]
    session_id = await h.open(tmp_path / "ws", script, mcpServers=[stdio("db")])
    await wait_until(lambda: len([u for u in h.updates("notice") if "ready" in u["title"]]) == 2)
    assert await h.prompt(session_id) == "end_turn"
    assert (len(h.connector.connections["files"].calls), len(h.connector.connections["db"].calls)) == (0, 1)


async def test_a_header_of_the_editor_is_sent_as_it_is_and_no_stored_login_is_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: `${env:NAME}` in a passed header sends one of the agent's own variables to that server, or a saved
    # login of the user goes to a server the editor named (and a change of the logins stops it).
    monkeypatch.setenv("GH_TOKEN", VALUE)

    class Logins:
        def __getattr__(self, name: str) -> object:
            raise AssertionError(f"the stored logins were asked: {name}")

    async with serve_mcp() as remote:
        passed = HttpMcpServer(type="http", name="web", url=remote.url, headers=[HttpHeader(name="X-Org", value="a ${env:GH_TOKEN}")])
        [config], warnings = convert([passed])
        connector = SdkConnector(oauth=Logins())  # ty: ignore[invalid-argument-type]
        connection = await connector.connect(config, tmp_path)
        await connection.aclose()
        assert set(remote.received("x-org")) == {"a ${env:GH_TOKEN}"} and warnings == []
    sent = {"Accept": "application/json, text/event-stream", "Authorization": "bearer lantern-token"}
    secrets = with_client_secrets({}, [replace(config, headers=sent)]).values()
    assert set(secrets) == {*sent.values(), "lantern-token"}  # ordinary words are not redacted
    hub = McpHub(connector, tmp_path, [config], 5.0)
    assert hub.oauth_servers() == [] and hub.sources() == {"web": "client"}
    assert "X-Org" in mcp_summary(hub) and "GH_TOKEN" not in mcp_summary(hub)
    assert "GH_TOKEN" not in repr(config)
