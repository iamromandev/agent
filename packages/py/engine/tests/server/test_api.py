"""The daemon's HTTP API over a real Unix socket, driven with httpx against a daemon over a scripted provider."""

from __future__ import annotations

from sdk.provider import Done, TextDelta

REPLY = [TextDelta("ok"), Done(1, 1)]
SECRET = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"  # the shape of a GitHub token: redacted everywhere


async def test_hello_needs_no_client_and_every_response_names_the_protocol(serve) -> None:
    served = await serve()
    anon = served.client("A")
    del anon.headers["X-Agent-Client"]
    hello = await anon.get("/v1/hello")
    assert hello.status_code == 200 and hello.headers["x-agent-protocol"] == "1"
    assert hello.json()["v"] == 1 and hello.json()["workspace"] == str(served.workspace)
    missing = await anon.get("/v1/sessions")
    assert missing.status_code == 400 and missing.headers["x-agent-protocol"] == "1"
