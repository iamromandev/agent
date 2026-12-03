"""Custom commands in the daemon: the client sends `/name args`, the daemon expands it from its own loaded set."""

from __future__ import annotations

from pathlib import Path

import pytest
from core.engine.provider.base import Done, TextDelta

REPLY = [TextDelta("ok"), Done(1, 1)]


def _project_command(ws: Path) -> None:
    folder = ws / ".agent" / "commands"
    folder.mkdir(parents=True)
    (folder / "review.md").write_text("---\ndescription: Look it over\n---\nReview $ARGUMENTS\n")
    (folder / "empty.md").write_text("$ARGUMENTS")


async def _send(client, session_id: str, text: str) -> dict:
    sent = await client.post(f"/v1/sessions/{session_id}/messages", json={"text": text, "command": True})
    assert sent.status_code == 200, sent.text
    return sent.json()




@pytest.mark.parametrize("raw", ["/nope"])
async def test_an_unknown_name_is_refused_and_starts_no_turn(serve, raw) -> None:
    served = await serve([REPLY], setup=_project_command)
    client = served.client()
    session_id = (await served.open(client))["session_id"]
    got = await _send(client, session_id, raw)
    assert got["status"] == "refused" and "Unknown command" in got["reason"]
    assert served.provider.requests == []










