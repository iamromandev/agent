"""OAuth through the SDK against the local OAuth server of tests/fixtures/http_mcp.py (no network, no browser)."""

from __future__ import annotations

import asyncio
import json
import stat
from collections.abc import Callable
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx2
import pytest
from core.client.mcp import SdkConnector
from core.engine.mcp.config import ServerConfig
from core.engine.mcp.contract import McpError, McpNeedsLogin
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


async def test_a_401_without_tokens_is_needs_login_and_registers_nothing(tmp_path: Path, ws: Path) -> None:
    state = OAuthState()
    async with serve_mcp(intercept=oauth_intercept(state)) as remote:
        store = OAuthStore(tmp_path / "o.json", ws)
        with pytest.raises(McpNeedsLogin):
            await asyncio.wait_for(SdkConnector(oauth=store).connect(config(remote.url), ws), 15)
        assert state.registrations == 0
        assert not (tmp_path / "o.json").exists()


async def test_stored_tokens_connect_and_are_sent(tmp_path: Path, ws: Path) -> None:
    state = OAuthState()
    async with serve_mcp(intercept=oauth_intercept(state)) as remote:
        store = OAuthStore(tmp_path / "o.json", ws)
        await seed(store, remote.url, "AT-NEW")
        connection = await asyncio.wait_for(SdkConnector(oauth=store).connect(config(remote.url), ws), 15)
        await connection.aclose()
        assert "Bearer AT-NEW" in remote.received("authorization")


async def test_an_expired_token_is_refreshed_and_stored(tmp_path: Path, ws: Path) -> None:
    state = OAuthState()
    async with serve_mcp(intercept=oauth_intercept(state)) as remote:
        store = OAuthStore(tmp_path / "o.json", ws)
        await seed(store, remote.url, "AT-OLD", expires_at=1.0)
        connection = await asyncio.wait_for(SdkConnector(oauth=store).connect(config(remote.url), ws), 15)
        await connection.aclose()
        assert state.grants == ["refresh_token"]
        stored = await store.for_url(remote.url).get_tokens()
        assert stored is not None and stored.access_token == "AT-REFRESHED"


async def test_a_failed_refresh_is_needs_login(tmp_path: Path, ws: Path) -> None:
    state = OAuthState(refresh_ok=False)
    async with serve_mcp(intercept=oauth_intercept(state)) as remote:
        store = OAuthStore(tmp_path / "o.json", ws)
        await seed(store, remote.url, "AT-OLD", expires_at=1.0)
        with pytest.raises(McpNeedsLogin):
            await asyncio.wait_for(SdkConnector(oauth=store).connect(config(remote.url), ws), 15)


async def test_a_server_without_oauth_that_answers_401_is_a_plain_error(tmp_path: Path, ws: Path) -> None:
    async with serve_mcp(require_header=("x-none", "1")) as remote:
        with pytest.raises(McpError, match="error response") as info:
            await asyncio.wait_for(SdkConnector(oauth=OAuthStore(tmp_path / "o.json", ws)).connect(config(remote.url), ws), 15)
        assert not isinstance(info.value, McpNeedsLogin)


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


async def test_login_stores_tokens_0600_and_connects(tmp_path: Path, ws: Path) -> None:
    state = OAuthState()
    async with serve_mcp(intercept=oauth_intercept(state)) as remote:
        store = OAuthStore(tmp_path / "o.json", ws)
        hub = await make_hub(remote.url, ws, store)
        assert [s.status for s in hub.states()] == ["needs login"]
        hits: list[str] = []
        outcome = await hub.login("fake", browser_that(lambda uri, st: f"{uri}?code=CODE1&state={st}", hits))
        assert outcome == "ok"
        assert [s.status for s in hub.states()] == ["ready"]
        assert state.codes == ["CODE1"] and len(hits) == 1
        assert stat.S_IMODE((tmp_path / "o.json").stat().st_mode) == 0o600
        assert store.has_tokens(remote.url)
        await hub.close_all()


async def test_a_callback_with_the_wrong_state_is_ignored_and_the_login_then_times_out_storing_nothing(
    tmp_path: Path, ws: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from core.engine.mcp import hub as hub_module

    monkeypatch.setattr(hub_module, "LOGIN_TIMEOUT", 1.0)
    state = OAuthState()
    async with serve_mcp(intercept=oauth_intercept(state)) as remote:
        store = OAuthStore(tmp_path / "o.json", ws)
        hub = await make_hub(remote.url, ws, store)
        outcome = await hub.login("fake", browser_that(lambda uri, st: f"{uri}?code=CODE1&state=EVIL", []))
        assert outcome.startswith("login timed out")
        assert state.codes == [] and store.urls() == []  # no tokens, and the registration was not kept either
        assert [s.status for s in hub.states()] == ["needs login"]
        await hub.close_all()


async def test_a_wrong_state_then_the_right_one_logs_in(tmp_path: Path, ws: Path) -> None:
    state = OAuthState()
    async with serve_mcp(intercept=oauth_intercept(state)) as remote:
        store = OAuthStore(tmp_path / "o.json", ws)
        hub = await make_hub(remote.url, ws, store)

        def follow(uri: str, st: str) -> str | None:
            async def evil() -> None:
                async with httpx2.AsyncClient() as http:
                    await http.get(f"{uri}?code=EVIL&state=EVIL")

            asyncio.get_running_loop().create_task(evil())
            return f"{uri}?code=CODE1&state={st}"

        assert await hub.login("fake", browser_that(follow, [])) == "ok"
        assert state.codes == ["CODE1"]
        await hub.close_all()


async def test_relogin_on_a_connected_server_replaces_the_connection(tmp_path: Path, ws: Path) -> None:
    state = OAuthState()
    async with serve_mcp(intercept=oauth_intercept(state)) as remote:
        store = OAuthStore(tmp_path / "o.json", ws)
        await seed(store, remote.url, "AT-NEW")
        hub = await make_hub(remote.url, ws, store)
        assert [s.status for s in hub.states()] == ["ready"]
        first = hub._connections["fake"]
        assert await hub.login("fake", browser_that(lambda uri, st: f"{uri}?code=CODE1&state={st}", [])) == "ok"
        assert [s.status for s in hub.states()] == ["ready"]
        assert getattr(first, "_dead", False) and hub._connections["fake"] is not first
        assert (await hub.call("fake", "echo", {"text": "hi"})).parts == ["hi"]
        await hub.close_all()


async def test_a_401_with_a_challenge_over_sse_is_needs_login(tmp_path: Path, ws: Path) -> None:
    state = OAuthState()
    async with serve_mcp("sse", intercept=oauth_intercept(state)) as remote:
        store = OAuthStore(tmp_path / "o.json", ws)
        with pytest.raises(McpNeedsLogin):
            await asyncio.wait_for(
                SdkConnector(oauth=store).connect(ServerConfig("fake", url=remote.url, transport="sse"), ws), 15
            )
        assert state.registrations == 0


async def test_a_browser_that_does_not_open_shows_the_authorization_address(tmp_path: Path, ws: Path) -> None:
    state = OAuthState()
    async with serve_mcp(intercept=oauth_intercept(state)) as remote:
        store = OAuthStore(tmp_path / "o.json", ws)
        hub = await make_hub(remote.url, ws, store)
        events: list[tuple[str, str, str]] = []
        hub.listen(events.append)
        hits: list[str] = []
        inner = browser_that(lambda uri, st: f"{uri}?code=CODE1&state={st}", hits)

        def broken(url: str) -> bool:
            inner(url)
            return False

        assert await hub.login("fake", broken) == "ok"
        [warning] = [text for kind, _, text in events if kind == "warn" and "by hand" in text]
        assert "by hand" in warning and hits[0].split("?")[0] in warning and "state=" in warning
        await hub.close_all()


async def test_an_authorization_endpoint_that_is_not_https_is_refused(tmp_path: Path, ws: Path) -> None:
    state = OAuthState(token_endpoint="http://example.com/token")  # not loopback, not https: never contacted
    async with serve_mcp(intercept=oauth_intercept(state)) as remote:
        store = OAuthStore(tmp_path / "o.json", ws)
        hub = await make_hub(remote.url, ws, store)
        hits: list[str] = []
        outcome = await hub.login("fake", browser_that(lambda uri, st: f"{uri}?code=C&state={st}", hits))
        assert outcome != "ok" and state.codes == []
        await hub.close_all()


async def test_logout_deletes_the_tokens_and_leaves_needs_login(tmp_path: Path, ws: Path) -> None:
    state = OAuthState()
    async with serve_mcp(intercept=oauth_intercept(state)) as remote:
        store = OAuthStore(tmp_path / "o.json", ws)
        await seed(store, remote.url, "AT-NEW")
        hub = await make_hub(remote.url, ws, store)
        assert [s.status for s in hub.states()] == ["ready"]
        await hub.logout("fake")
        assert [s.status for s in hub.states()] == ["needs login"]
        assert not store.has_tokens(remote.url) and hub.tools() == []
        await hub.close_all()
