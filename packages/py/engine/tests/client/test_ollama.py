from __future__ import annotations

import httpx
import pytest

from engine.client import OllamaClient, OllamaError, OllamaUnreachable

URL = "http://ollama.test"


def _client(handler) -> OllamaClient:
    return OllamaClient(URL, transport=httpx.MockTransport(handler))


async def test_models_read_timeout_is_not_unreachable() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(OllamaError) as info:
        await _client(handler).models()
    assert not isinstance(info.value, OllamaUnreachable)
