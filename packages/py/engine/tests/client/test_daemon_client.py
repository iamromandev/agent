"""`DaemonClient` against answers of daemons of other versions (a stub transport, no socket)."""

from __future__ import annotations

from pathlib import Path

import httpx

from engine.client.daemon import DaemonClient, DaemonError


def _client(answer: object) -> DaemonClient:
    client = DaemonClient(Path("/nonexistent.sock"), "A")
    client._http = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=answer)), base_url="http://agent"
    )
    return client


async def test_models_detailed_refuses_a_bad_shape() -> None:
    accepted = []
    for answer in (["not an object"], {"models": "x", "failures": []}, "text"):
        client = _client(answer)
        try:
            await client.models_detailed()
            accepted.append(answer)
        except DaemonError:
            pass
        finally:
            await client.aclose()
    assert not accepted, accepted
