from __future__ import annotations

import httpx

from src.commands.api import ApiClient


def _client(handler) -> ApiClient:
    return ApiClient(base_url="http://api.test", timeout=1, transport=httpx.MockTransport(handler))


def test_health_returns_the_envelope_data() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/health/check"
        return httpx.Response(200, json={"status": "success", "code": 200, "data": {"version": "1.2.3"}})

    assert _client(handler).health() == {"version": "1.2.3"}
