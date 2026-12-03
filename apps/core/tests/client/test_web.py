from __future__ import annotations

from collections.abc import Callable

import httpx
from core.client import WebClient

URL = "http://site.test/page"


def _client(handler: Callable[[httpx.Request], httpx.Response], max_bytes: int = 1000) -> WebClient:
    return WebClient(15.0, max_bytes, transport=httpx.MockTransport(handler))






















async def test_a_page_that_was_not_redirected_says_so_even_when_httpx_normalises_the_url() -> None:
    r = await _client(lambda request: httpx.Response(200, content=b"x")).fetch("https://EXAMPLE.com/a b")
    assert not r.redirected






