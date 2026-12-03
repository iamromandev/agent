"""The OAuth token store (AC11, R11) and the loopback callback (R9, NFR2)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx2
import pytest
from core.engine.mcp.oauth import Callback
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken

URL = "https://x.example/mcp"
TOKENS = OAuthToken(access_token="AT-1", token_type="Bearer", refresh_token="RT-1", expires_in=3600)
INFO = OAuthClientInformationFull(client_id="cid", redirect_uris=["http://127.0.0.1:1/callback"])


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    path = tmp_path / "ws"
    path.mkdir()
    return path












async def get(url: str) -> int:
    async with httpx2.AsyncClient() as http:
        return (await http.get(url)).status_code




async def get_text(url: str) -> tuple[int, str]:
    async with httpx2.AsyncClient() as http:
        response = await http.get(url)
        return response.status_code, response.text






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






