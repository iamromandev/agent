"""NFR1/AC5: a header value from the environment appears in no text the hub, `/mcp` or the trust prompt produce (the `${env:NAME}` template does)."""

from __future__ import annotations

from pathlib import Path

import pytest
from core.client.mcp import SdkConnector
from core.engine.mcp.config import ServerConfig
from core.engine.mcp.hub import HubEvent, McpHub
from core.info import mcp_summary
from core.trust import trust_lines

from tests.fixtures.http_mcp import serve_mcp

TOKEN = "TOKEN-ABC123-DO-NOT-LEAK"


async def test_the_token_is_in_no_event_summary_or_prompt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOK", TOKEN)
    headers = {"Authorization": "Bearer ${env:TOK}"}
    async with serve_mcp(require_header=("authorization", "Bearer other")) as rejecting, serve_mcp() as fine:
        servers = [
            ServerConfig("good", url=fine.url, headers=headers, source="project"),
            ServerConfig("bad", url=rejecting.url, headers=headers, source="project"),
        ]
        hub = McpHub(SdkConnector(), tmp_path, servers, 5, start_timeout=10)
        events: list[HubEvent] = []
        hub.listen(events.append)
        hub.start()
        await hub.wait_started()
        states = {s.config.name: s.status for s in hub.states()}
        assert states == {"good": "ready", "bad": "failed"}
        texts = [repr(events), mcp_summary(hub), *trust_lines("mcp_trust", servers=servers).lines]
        assert "${env:TOK}" in mcp_summary(hub)  # the template is shown ...
        assert TOKEN not in "".join(texts)  # ... never what it resolved to
        await hub.close_all()


async def test_an_untrusted_project_remote_makes_no_request_until_trusted_then_a_change_withdraws_it(
    tmp_path: Path,
) -> None:
    async with serve_mcp() as remote:
        server = ServerConfig("api", url=remote.url, source="project")
        hub = McpHub(SdkConnector(), tmp_path, [server], 5, start_timeout=10, untrusted={"api"})
        hub.start()
        await hub.wait_started()
        assert (remote.requests, [s.status for s in hub.states()]) == (0, ["untrusted"])
        hub.start(["api"])
        await hub.wait_started()
        assert [s.status for s in hub.states()] == ["ready"]
        assert remote.requests > 0
        await hub.stop(["api"], "config changed")
        assert [s.status for s in hub.states()] == ["stopped"]
        assert hub.tools() == []
        await hub.close_all()
