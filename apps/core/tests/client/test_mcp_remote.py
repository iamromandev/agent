"""The SDK client against a real remote server (tests/fixtures/http_mcp.py, on the loopback interface)."""

from __future__ import annotations

import asyncio
import dataclasses
from pathlib import Path
from typing import Literal

import pytest
from core.client import mcp as client_mcp
from core.client.mcp import SdkConnector
from core.engine.guardrails.env import EnvFilter
from core.engine.guardrails.setup import Guardrails
from core.engine.mcp.config import ServerConfig
from core.engine.mcp.contract import McpError
from core.engine.mcp.hub import McpHub

from tests.fixtures.http_mcp import serve_mcp


def remote_config(url: str, transport: Literal["http", "sse"] = "http", **headers: str) -> ServerConfig:
    return ServerConfig("fake", url=url, transport=transport, headers=headers)


@pytest.mark.parametrize("transport", ["http", "sse"])
async def test_a_remote_tool_is_listed_and_called(transport: Literal["http", "sse"], tmp_path: Path) -> None:
    async with serve_mcp(transport) as remote:
        connection = await asyncio.wait_for(SdkConnector().connect(remote_config(remote.url, transport), tmp_path), 15)
        try:
            assert [t.name for t in await connection.list_tools()] == ["echo"]
            result = await connection.call_tool("echo", {"text": "hi"}, 10)
            assert (result.parts, result.is_error) == (["hi"], False)
        finally:
            await connection.aclose()


@pytest.mark.parametrize("transport", ["http", "sse"])
async def test_a_header_from_the_environment_reaches_the_server(
    transport: Literal["http", "sse"], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TOK", "s3cret")
    async with serve_mcp(transport, require_header=("authorization", "Bearer s3cret")) as remote:
        config = remote_config(remote.url, transport, Authorization="Bearer ${env:TOK}")
        connection = await asyncio.wait_for(SdkConnector().connect(config, tmp_path), 15)
        await connection.aclose()
        assert set(remote.received("authorization")) == {"Bearer s3cret"}


async def test_a_missing_variable_fails_the_connect_without_a_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TOK", raising=False)
    async with serve_mcp() as remote:
        with pytest.raises(McpError, match="missing environment variable TOK"):
            await SdkConnector().connect(remote_config(remote.url, Authorization="${env:TOK}"), tmp_path)
        assert remote.requests == 0


async def test_a_redirect_to_another_host_fails(tmp_path: Path) -> None:
    async with serve_mcp(mode="redirect") as remote:
        with pytest.raises(McpError):
            await asyncio.wait_for(SdkConnector().connect(remote_config(remote.url), tmp_path), 15)


async def test_a_server_that_hangs_fails_within_the_start_bound(tmp_path: Path) -> None:
    async with serve_mcp(mode="hang") as remote:
        hub = McpHub(SdkConnector(), tmp_path, [remote_config(remote.url)], 5, start_timeout=1.0)
        hub.start()
        started = asyncio.get_running_loop().time()
        await hub.wait_started()
        assert asyncio.get_running_loop().time() - started < 3.5
        [state] = hub.states()
        assert (state.status, "timed out starting" in state.reason) == ("failed", True)
        await hub.close_all()


async def test_no_http_client_is_created_without_remote_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[int] = []
    monkeypatch.setattr(client_mcp, "_new_http_client", lambda *a, **k: made.append(1))
    from tests.client.test_mcp import fake_config

    connection = await asyncio.wait_for(SdkConnector().connect(fake_config(), tmp_path), 15)
    await connection.aclose()
    assert made == []


@pytest.mark.parametrize("host", ["127.evil.com", "127.0.0.1.nip.io", "localhost.evil.com", "128.0.0.1"])
def test_a_host_that_only_starts_like_loopback_is_not_loopback(host: str) -> None:
    assert not client_mcp._loopback_host(host)


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "127.9.9.9", "::1"])
def test_loopback_hosts_are_loopback(host: str) -> None:
    assert client_mcp._loopback_host(host)


async def test_a_public_server_cannot_point_its_endpoints_at_loopback() -> None:
    config = ServerConfig("fake", url="https://example.com/mcp")
    async with client_mcp._new_http_client(config) as http:
        with pytest.raises(McpError, match="not https"):
            await http.get("http://127.0.0.1:9/token")


async def test_a_redirect_within_the_same_host_is_not_an_error(tmp_path: Path) -> None:
    async def intercept(remote, scope, receive, send) -> bool:  # type: ignore[no-untyped-def]
        if scope["path"] != "/old":
            return False
        await send({"type": "http.response.start", "status": 307, "headers": [(b"location", b"/mcp")]})
        await send({"type": "http.response.body", "body": b""})
        return True

    async with (
        serve_mcp(intercept=intercept) as remote,
        client_mcp._new_http_client(remote_config(remote.url)) as http,
    ):
        response = await http.get(remote.url.replace("/mcp", "/old"))
        assert response.status_code == 307


async def test_no_query_secret_or_session_id_reaches_the_log(tmp_path: Path) -> None:
    import io
    import logging

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)  # what `agent serve` installs on the root logger, at INFO
    root = logging.getLogger()
    old_level = root.level
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    try:
        async with serve_mcp() as remote:
            config = remote_config(remote.url + "?api_key=QUERYSECRET")
            connection = await asyncio.wait_for(SdkConnector().connect(config, tmp_path), 15)
            await connection.call_tool("echo", {"text": "x"}, 10)
            await connection.aclose()
    finally:
        root.removeHandler(handler)
        root.setLevel(old_level)
    assert "QUERYSECRET" not in stream.getvalue()
    assert "mcp-session-id" not in stream.getvalue().lower()


def guarded(keep: frozenset[str] = frozenset()) -> Guardrails:
    return dataclasses.replace(Guardrails.off(Path(".")), env=EnvFilter(keep))


@pytest.mark.parametrize(
    ("source", "keep", "connects"),
    [("project", frozenset(), False), ("project", frozenset({"GH_TOKEN"}), True), ("global", frozenset(), True)],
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


async def test_a_dropped_remote_connection_says_connection_lost_not_server_exited(tmp_path: Path) -> None:
    # SSE only: a streamable-HTTP connection has no standing stream, so a drop shows at the next call instead
    reasons: list[str] = []
    async with serve_mcp("sse") as remote:
        connection = await asyncio.wait_for(SdkConnector().connect(remote_config(remote.url, "sse"), tmp_path), 15)
        connection.on_exit(reasons.append)
    for _ in range(300):  # the server is gone: the stream ends
        if reasons:
            break
        await asyncio.sleep(0.05)
    await connection.aclose()
    assert reasons and "connection lost" in reasons[0] and "exited" not in reasons[0]
