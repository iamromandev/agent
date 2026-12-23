"""The daemon's HTTP API over a real Unix socket, driven with httpx against a daemon over a scripted provider."""

from __future__ import annotations

import json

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
    # a daemon session offers the web tools too (`web_search` only with a search URL)
    session_id = (await served.open(served.client("B")))["session_id"]
    names = {t.name for t in served.daemon.hosts[session_id].agent.tools}
    assert "web_fetch" in names and "web_search" not in names and "memory" in names  # and the memory tool, with its listing
    assert "ask_user" not in names  # no dialog in a daemon session
    listing = await served.client("B").get(f"/v1/sessions/{session_id}/info/memory")
    assert listing.status_code == 200 and "No memories." in json.dumps(listing.json())
    # the client learns from the commands answer that memory (and so `/memory`) is on in this daemon
    answer = await served.client("B").get("/v1/commands")
    assert answer.json()["memory"] is True
