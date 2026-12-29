"""Custom commands in the daemon: the client sends `/name args`, the daemon expands it from its own loaded set."""

from __future__ import annotations

from pathlib import Path

import pytest
from sdk.provider import Done, TextDelta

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


async def test_the_usage_answer_has_the_same_fields_for_a_session_with_costs(serve) -> None:
    # Bug caught: `/usage` over the wire gains a field or a "Cost" line that other clients don't know.
    paid = [TextDelta("ok"), Done(1, 1, cost=0.25)]
    served = await serve([paid, paid])
    served.provider.reports_cost = True
    client = served.client()
    session_id = (await served.open(client))["session_id"]
    for model in ("fake", "other"):
        served.provider.model = model
        await client.post(f"/v1/sessions/{session_id}/messages", json={"text": "hi"})
        await served.daemon.host(session_id).idle()
    totals = served.daemon.host(session_id).agent.usage
    assert totals.cost is not None and totals.cost.amount == 0.5 and len(totals.by_model) == 2

    answer = (await client.get(f"/v1/sessions/{session_id}/info/usage")).json()

    assert set(answer) == {"usage"} and set(answer["usage"]) == {"lines", "models", "note", "empty"}
    assert [label for label, _ in answer["usage"]["lines"]] == [
        "Session", "Input tokens", "Output tokens", "Total", "Model calls", "Turns in context", "Model time",
        "Tokens/s (replies)", "Context",
    ]  # fmt: skip
    assert [len(row) for row in answer["usage"]["models"]] == [4, 4]
