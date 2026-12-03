"""The SDK client against a real remote server (tests/fixtures/http_mcp.py, on the loopback interface)."""

from __future__ import annotations

import asyncio
import dataclasses
from pathlib import Path
from typing import Literal

import pytest
from core.client.mcp import SdkConnector
from core.engine.guardrails.env import EnvFilter
from core.engine.guardrails.setup import Guardrails
from core.engine.mcp.config import ServerConfig
from core.engine.mcp.contract import McpError

from tests.fixtures.http_mcp import serve_mcp


def remote_config(url: str, transport: Literal["http", "sse"] = "http", **headers: str) -> ServerConfig:
    return ServerConfig("fake", url=url, transport=transport, headers=headers)






async def test_a_missing_variable_fails_the_connect_without_a_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TOK", raising=False)
    async with serve_mcp() as remote:
        with pytest.raises(McpError, match="missing environment variable TOK"):
            await SdkConnector().connect(remote_config(remote.url, Authorization="${env:TOK}"), tmp_path)
        assert remote.requests == 0


















def guarded(keep: frozenset[str] = frozenset()) -> Guardrails:
    return dataclasses.replace(Guardrails.off(Path(".")), env=EnvFilter(keep))


@pytest.mark.parametrize(
    ("source", "keep", "connects"),
    [("project", frozenset(), False)],
)
async def test_a_project_header_may_use_a_secret_named_variable_only_when_kept(
    source: Literal["global", "project"],
    keep: frozenset[str],
    connects: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GH_TOKEN", "ghp-value")
    async with serve_mcp() as remote:
        config = ServerConfig("fake", url=remote.url, headers={"X-Org": "${env:GH_TOKEN}"}, source=source)
        connector = SdkConnector(guard=guarded(keep))
        if connects:
            await (await asyncio.wait_for(connector.connect(config, tmp_path), 15)).aclose()
            assert set(remote.received("x-org")) == {"ghp-value"}
        else:
            with pytest.raises(McpError, match=r"GH_TOKEN.*keepEnv") as info:
                await connector.connect(config, tmp_path)
            assert "ghp-value" not in str(info.value) and remote.requests == 0


