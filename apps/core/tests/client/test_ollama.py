from __future__ import annotations

import json

import httpx
import pytest
from core.client import OllamaClient, OllamaError, OllamaUnreachable

URL = "http://ollama.test"


def _client(handler) -> OllamaClient:
    return OllamaClient(URL, transport=httpx.MockTransport(handler))


def _ndjson(*lines: dict) -> bytes:
    return "".join(json.dumps(line) + "\n" for line in lines).encode()


async def _collect(client: OllamaClient) -> list[dict]:
    return [chunk async for chunk in client.chat({"model": "m"})]


























async def test_models_read_timeout_is_not_unreachable() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(OllamaError) as info:
        await _client(handler).models()
    assert not isinstance(info.value, OllamaUnreachable)




# tags, show and the catalog
















@pytest.mark.parametrize(
    ("info", "expected"),
    [({"general.architecture": "qwen2", "qwen2.context_length": 32768, "llama.context_length": 1}, 32768)],
)
async def test_catalog_reads_the_context_length(info: dict, expected: int | None) -> None:
    from core.client.ollama import OllamaCatalog

    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"model_info": info})

    assert await OllamaCatalog(_client(handler)).context_length("m") == expected










