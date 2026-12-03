"""OAuth through the SDK against the local OAuth server of tests/fixtures/http_mcp.py (no network, no browser)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx2
import pytest
from core.client.mcp import SdkConnector
from core.engine.mcp.config import ServerConfig
from core.engine.mcp.hub import McpHub
from core.engine.mcp.oauth import OAuthStore
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken

from tests.fixtures.http_mcp import OAuthState, oauth_intercept, serve_mcp


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    path = tmp_path / "ws"
    path.mkdir()
    return path


def config(url: str) -> ServerConfig:
    return ServerConfig("fake", url=url)


async def seed(store: OAuthStore, url: str, access: str, *, expires_at: float | None = None) -> None:
    storage = store.for_url(url)
    await storage.set_tokens(OAuthToken(access_token=access, token_type="Bearer", refresh_token="RT-1", expires_in=3600))
    await storage.set_client_info(OAuthClientInformationFull(client_id="client-0", redirect_uris=["http://127.0.0.1:1/callback"]))
    if expires_at is not None:
        assert store.path is not None
        data = json.loads(store.path.read_text())
        for entry in data.values():
            entry["expires_at"] = expires_at
        store.path.write_text(json.dumps(data))




async def test_stored_tokens_connect_and_are_sent(tmp_path: Path, ws: Path) -> None:
    state = OAuthState()
    async with serve_mcp(intercept=oauth_intercept(state)) as remote:
        store = OAuthStore(tmp_path / "o.json", ws)
        await seed(store, remote.url, "AT-NEW")
        connection = await asyncio.wait_for(SdkConnector(oauth=store).connect(config(remote.url), ws), 15)
        await connection.aclose()
        assert "Bearer AT-NEW" in remote.received("authorization")








# --- login and logout through the hub (R9, R10, NFR2) ---

Browser = Callable[[str], None]


def browser_that(follow: Callable[[str, str], str | None], hits: list[str]) -> Browser:
    """A fake browser: parses the authorization URL and GETs what `follow(redirect_uri, state)` returns."""

    def open_(url: str) -> None:
        query = parse_qs(urlsplit(url).query)
        target = follow(query["redirect_uri"][0], query["state"][0])
        hits.append(url)
        if target:
            async def go() -> None:
                async with httpx2.AsyncClient() as http:
                    await http.get(target)

            asyncio.get_running_loop().create_task(go())

    return open_


async def make_hub(remote_url: str, ws: Path, store: OAuthStore) -> McpHub:
    hub = McpHub(SdkConnector(oauth=store), ws, [config(remote_url)], 5, start_timeout=10, oauth=store)
    hub.start()
    await hub.wait_started()
    return hub
















