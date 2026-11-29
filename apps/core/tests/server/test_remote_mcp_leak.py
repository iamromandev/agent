"""An OAuth access token, a header from the environment and a URL query secret reach no event on the wire, no session
file and no log line of a daemon that uses a remote MCP server (NFR1)."""

from __future__ import annotations

import io
import json
import logging
import os
from pathlib import Path

import pytest
from core.client.mcp import SdkConnector
from core.engine.mcp.oauth import OAuthStore
from core.engine.provider.base import Done, TextDelta, ToolCall, ToolCallEvent
from core.testing.helpers import wait_until
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken

from tests.fixtures.http_mcp import OAuthState, oauth_intercept, serve_mcp

ACCESS, REFRESH, QUERY, HEADER = "AT-LEAK-7f3a9c2e", "RT-LEAK-51b0d8aa", "QSECRET-4c1e77", "HDRSECRET-9d02ab"


async def test_remote_mcp_secrets_reach_no_event_session_file_or_log(
    serve, data_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("LEAK_HEADER", HEADER)
    (tmp_path / "config" / "agent").mkdir(parents=True)
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)  # what `agent serve` installs
    root = logging.getLogger()
    old_level = root.level
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    ws = tmp_path / "ws"
    ws.mkdir()
    state = OAuthState(valid={ACCESS})
    try:
        async with serve_mcp(intercept=oauth_intercept(state)) as remote:
            url = f"{remote.url}?api_key={QUERY}"
            (tmp_path / "config" / "agent" / "mcp.json").write_text(
                json.dumps({"servers": {"r": {"url": url, "headers": {"X-Org": "${env:LEAK_HEADER}"}}}})
            )
            store = OAuthStore(data_home / "agent" / "mcp-oauth.json", ws)
            storage = store.for_url(url)
            await storage.set_tokens(
                OAuthToken(access_token=ACCESS, token_type="Bearer", refresh_token=REFRESH, expires_in=3600)
            )
            await storage.set_client_info(OAuthClientInformationFull(client_id="c", redirect_uris=["http://127.0.0.1:1/cb"]))
            call = [ToolCallEvent(ToolCall("t1", "mcp__r__echo", {"text": "hi"})), Done(1, 1)]
            served = await serve([call, [TextDelta("done"), Done(1, 1)]], connector=SdkConnector(oauth=store))
            client = served.client()
            await wait_until(lambda: [s.status for s in served.daemon.rt.mcp.states()] == ["ready"], 15)
            session_id = (await served.open(client))["session_id"]
            events = served.stream(client, session_id, after=0)
            await client.post(f"/v1/sessions/{session_id}/messages", json={"text": "call it"})
            await events.until(lambda s: bool(s.of("ask")))
            await client.post(f"/v1/asks/{events.of('ask')[0]['ask_id']}", json={"choice": "once"})
            await events.until(lambda s: "turn_outcome" in s.types())
            assert events.of("tool_finished")[0]["output"] == "hi"
            assert ACCESS in "".join(remote.received("authorization"))  # it was really used
            wire = bytes(events.raw).decode()
            summary = (await client.get("/v1/info/mcp")).text
    finally:
        root.removeHandler(handler)
        root.setLevel(old_level)
    sessions = "".join(p.read_text() for p in Path(os.environ["AGENT_SESSIONS_DIR"]).rglob("*") if p.is_file())
    assert sessions, "a session file was written"
    for secret in (ACCESS, REFRESH, QUERY, HEADER):
        for where, text in (("wire", wire), ("session", sessions), ("log", stream.getvalue()), ("/mcp", summary)):
            assert secret not in text, f"{secret} leaked into the {where}"
