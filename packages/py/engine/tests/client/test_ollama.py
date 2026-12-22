from __future__ import annotations

from collections.abc import Callable

import httpx
import pytest
from sdk.provider import ProviderError

from engine.client import OllamaClient, OllamaError, OllamaUnreachable
from engine.provider.ollama import OllamaProvider
from tests.fixtures.dropped import dropped_body

URL = "http://ollama.test"


def _client(handler) -> OllamaClient:
    return OllamaClient(URL, transport=httpx.MockTransport(handler))


async def test_models_read_timeout_is_not_unreachable() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(OllamaError) as info:
        await _client(handler).models()
    assert not isinstance(info.value, OllamaUnreachable)


async def test_only_a_503_and_a_dropped_connection_are_temporary() -> None:
    # Bug caught: Ollama not running is retried (a long wait for nothing), a dropped stream is not, or its own
    # message reaches the screen with control characters.
    def answer(status: int, text: str, headers: dict[str, str] | None = None) -> Callable[..., httpx.Response]:
        return lambda request: httpx.Response(status, text=text, headers=headers)

    def broken(kind: type[httpx.HTTPError]) -> Callable[..., httpx.Response]:
        def handler(request: httpx.Request) -> httpx.Response:
            raise kind("boom")

        return handler

    busy, failed = '{"error": "busy"}', "Connection to Ollama failed: boom"
    closed: list[int] = []
    table: list[tuple[str, Callable[..., httpx.Response], str, bool, float | None]] = [
        ("503", answer(503, busy), "busy", True, None),
        ("retry-after", answer(503, busy, {"Retry-After": "7"}), "busy", True, 7.0),
        ("500", answer(500, '{"error": "\\u001b[31mbroke"}'), "\\x1b[31mbroke", False, None),
        ("429", answer(429, ""), "HTTP 429", False, None),
        ("lost", broken(httpx.ReadError), failed, True, None),
        ("disconnected", broken(httpx.RemoteProtocolError), failed, True, None),
        ("early close", answer(200, ""), "Ollama closed the stream early", True, None),
        ("error in stream", answer(200, busy), "busy", False, None),
        ("read timeout", broken(httpx.ReadTimeout), failed, False, None),
        ("refused", broken(httpx.ConnectError), f"Cannot reach Ollama at {URL}: boom", False, None),
        ("connect timeout", broken(httpx.ConnectTimeout), f"Cannot reach Ollama at {URL}: boom", False, None),
        ("404 dropped", dropped_body(404, closed), "HTTP 404", False, None),
        ("503 dropped", dropped_body(503, closed), "HTTP 503", True, None),
        ("503 timed out", dropped_body(503, closed, kind=httpx.ReadTimeout), "HTTP 503", True, None),
    ]
    wrong = []
    for name, handler, message, temporary, retry_after in table:
        events = [event async for event in OllamaProvider(_client(handler), "m", 1000).stream([], [])]
        if events != [ProviderError(message, temporary, retry_after)]:
            wrong.append((name, events))
    assert not wrong
    assert closed == [404, 503, 503]
