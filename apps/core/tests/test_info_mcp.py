from __future__ import annotations

from pathlib import Path

from core.engine.mcp.config import ServerConfig
from core.engine.mcp.hub import McpHub
from core.info import mcp_summary
from core.testing.fakes import FakeConnector


def test_the_summary_shows_transport_and_url_without_query_or_user_details(tmp_path: Path) -> None:
    server = ServerConfig("api", url="https://u:pw@x.example/mcp?key=SECRETQ", headers={"X-Org": "acme"})
    hub = McpHub(FakeConnector(), tmp_path, [server], 5)
    assert mcp_summary(hub) == "api (global) starting http https://x.example/mcp (headers: X-Org)"


def test_the_summary_shows_header_templates_but_no_literal_values(tmp_path: Path) -> None:
    server = ServerConfig(
        "api", url="https://x.example/mcp", headers={"Authorization": "Bearer ${env:GH_PAT}", "X-Org": "acme-LITERAL"}
    )
    hub = McpHub(FakeConnector(), tmp_path, [server], 5)
    assert mcp_summary(hub) == (
        "api (global) starting http https://x.example/mcp (headers: Authorization=Bearer ${env:GH_PAT}, X-Org)"
    )
