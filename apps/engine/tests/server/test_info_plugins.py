"""The daemon's `info/plugins` route."""

from __future__ import annotations


async def test_the_daemon_serves_info_plugins(serve) -> None:
    served = await serve()
    client = served.client("A")
    session = (await served.open(client))["session_id"]
    response = await client.get(f"/v1/sessions/{session}/info/plugins")
    assert response.status_code == 200
    assert "--shared" in response.json()["lines"][0]["text"]
