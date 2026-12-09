"""`DaemonClient` against answers of daemons of other versions (a stub transport, no socket)."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from src.client.daemon import DaemonClient, DaemonError


def _client(answer: object) -> DaemonClient:
    client = DaemonClient(Path("/nonexistent.sock"), "A")
    client._http = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=answer)), base_url="http://agent"
    )
    return client


async def test_models_detailed_accepts_an_older_daemons_plain_array() -> None:
    # Bug caught: a new client on a daemon that ignores `?detailed=1` (and answers the plain array) cannot list models.
    client = _client([{"name": "qwen3", "size": None, "parameters": None, "context_length": None}])
    try:
        assert await client.models_detailed() == ([{"name": "qwen3", "size": None, "parameters": None, "context_length": None}], [])
    finally:
        await client.aclose()


@pytest.mark.parametrize("answer", [["not an object"], {"models": "x", "failures": []}, "text"])
async def test_models_detailed_refuses_a_bad_shape(answer: object) -> None:
    client = _client(answer)
    try:
        with pytest.raises(DaemonError):
            await client.models_detailed()
    finally:
        await client.aclose()
