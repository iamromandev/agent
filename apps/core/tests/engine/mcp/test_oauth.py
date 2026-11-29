"""The OAuth token store (AC11, R11) and the loopback callback (R9, NFR2)."""

from __future__ import annotations

import asyncio
import json
import os
import stat
from pathlib import Path

import httpx2
import pytest
from core.engine.mcp.oauth import Callback, OAuthStore
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken

URL = "https://x.example/mcp"
TOKENS = OAuthToken(access_token="AT-1", token_type="Bearer", refresh_token="RT-1", expires_in=3600)
INFO = OAuthClientInformationFull(client_id="cid", redirect_uris=["http://127.0.0.1:1/callback"])


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    path = tmp_path / "ws"
    path.mkdir()
    return path


async def test_tokens_and_client_info_round_trip_in_a_0600_file(tmp_path: Path, ws: Path) -> None:
    path = tmp_path / "data" / "mcp-oauth.json"
    storage = OAuthStore(path, ws).for_url(URL)
    await storage.set_tokens(TOKENS)
    await storage.set_client_info(INFO)
    fresh = OAuthStore(path, ws).for_url("HTTPS://X.example:443/mcp?q=1")
    tokens, info = await fresh.get_tokens(), await fresh.get_client_info()
    assert (tokens and tokens.access_token, info and info.client_id) == ("AT-1", "cid")
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert sorted(p.name for p in path.parent.iterdir()) == ["mcp-oauth.json", "mcp-oauth.json.lock"]  # no temp file left


async def test_forget_removes_only_that_server(tmp_path: Path, ws: Path) -> None:
    store = OAuthStore(tmp_path / "o.json", ws)
    await store.for_url(URL).set_tokens(TOKENS)
    await store.for_url("https://y.example/mcp").set_tokens(TOKENS)
    store.forget(URL)
    assert (store.has_tokens(URL), store.has_tokens("https://y.example/mcp")) == (False, True)


async def test_a_symlinked_store_is_refused_with_one_warning(tmp_path: Path, ws: Path) -> None:
    real = tmp_path / "real.json"
    real.write_text(json.dumps({"https://x.example/mcp": {"tokens": TOKENS.model_dump(mode="json")}}))
    link = tmp_path / "link.json"
    link.symlink_to(real)
    store = OAuthStore(link, ws)
    assert await store.for_url(URL).get_tokens() is None
    with pytest.raises(OSError, match="symlink"):
        await store.for_url(URL).set_tokens(TOKENS)
    assert len(store.warnings) == 1


async def test_a_store_inside_the_workspace_is_refused(ws: Path) -> None:
    path = ws / "mcp-oauth.json"
    store = OAuthStore(path, ws)
    with pytest.raises(OSError, match="inside the workspace"):
        await store.for_url(URL).set_tokens(TOKENS)
    assert not path.exists()
    assert await store.for_url(URL).get_tokens() is None


async def test_a_corrupt_store_counts_as_empty_with_one_warning(tmp_path: Path, ws: Path) -> None:
    path = tmp_path / "o.json"
    path.write_text("{not json")
    store = OAuthStore(path, ws)
    assert await store.for_url(URL).get_tokens() is None
    assert store.has_tokens(URL) is False
    assert len(store.warnings) == 1
    await store.for_url(URL).set_tokens(TOKENS)  # a write replaces it
    assert store.has_tokens(URL)


async def get(url: str) -> int:
    async with httpx2.AsyncClient() as http:
        return (await http.get(url)).status_code


async def test_the_callback_returns_the_code_for_the_matching_state() -> None:
    async with Callback() as cb:
        assert cb.redirect_uri.startswith("http://127.0.0.1:")
        waiting = asyncio.create_task(cb.wait("S1", 5))
        assert await get(f"{cb.redirect_uri}?code=C1&state=S1") == 200
        assert await waiting == ("C1", "S1")


async def get_text(url: str) -> tuple[int, str]:
    async with httpx2.AsyncClient() as http:
        response = await http.get(url)
        return response.status_code, response.text


async def test_a_wrong_state_is_answered_400_and_the_callback_keeps_listening() -> None:
    async with Callback() as cb:
        waiting = asyncio.create_task(cb.wait("S1", 5))
        assert await get(f"{cb.redirect_uri}?code=EVIL&state=EVIL") == 400
        assert await get(f"{cb.redirect_uri}?code=C1") == 400  # no state at all
        assert not waiting.done()
        assert await get(f"{cb.redirect_uri}?code=C1&state=S1") == 200
        assert await waiting == ("C1", "S1")


async def test_an_error_answer_fails_the_wait_and_the_page_says_the_login_failed() -> None:
    from core.engine.mcp.contract import McpError

    async with Callback() as cb:
        waiting = asyncio.create_task(cb.wait("S1", 5))
        status, page = await get_text(f"{cb.redirect_uri}?error=access_denied&state=S1")
        assert status == 200 and "failed" in page.lower() and "finished" not in page.lower()
        with pytest.raises(McpError, match="access_denied"):
            await waiting


async def test_an_oversized_request_line_is_refused_quietly_and_the_callback_keeps_listening() -> None:
    problems: list[object] = []
    asyncio.get_running_loop().set_exception_handler(lambda loop, context: problems.append(context))
    async with Callback() as cb:
        waiting = asyncio.create_task(cb.wait("S1", 5))
        port = int(cb.redirect_uri.split(":")[2].split("/")[0])
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(b"GET /callback?x=" + b"a" * 200_000 + b" HTTP/1.1\r\n\r\n")
        await writer.drain()
        try:
            answer = await asyncio.wait_for(reader.read(), 5)
        except ConnectionResetError:
            answer = b""
        writer.close()
        assert answer.startswith(b"HTTP/1.1 414") or answer == b""
        assert await get(f"{cb.redirect_uri}?code=C1&state=S1") == 200
        assert await waiting == ("C1", "S1")
    assert problems == []


async def test_a_second_callback_is_not_served() -> None:
    async with Callback() as cb:
        waiting = asyncio.create_task(cb.wait("S1", 5))
        await get(f"{cb.redirect_uri}?code=C1&state=S1")
        await waiting
        with pytest.raises(httpx2.TransportError):
            await get(f"{cb.redirect_uri}?code=C2&state=S1")


async def test_the_callback_times_out() -> None:
    async with Callback() as cb:
        with pytest.raises(TimeoutError):
            await cb.wait("S1", 0.2)


def test_concurrent_writers_do_not_lose_each_others_entries(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    store = OAuthStore(tmp_path / "o.json", tmp_path / "ws")
    urls = [f"https://s{i}.example/mcp" for i in range(60)]

    def write(url: str) -> None:
        store._set(url, "client_info", {"client_id": url})  # a second store object per writer: another instance

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(write, urls))
    assert sorted(store.urls()) == sorted(f"https://s{i}.example/mcp" for i in range(60))
