"""`ask_user` in an editor: a form, and only a real answer counts."""

from __future__ import annotations

import asyncio
from pathlib import Path

from acp import RequestError
from sdk.testing.helpers import wait_until

from engine.testing.acp import call, reply
from engine.testing.fakes import Gate
from engine.tools.ask_user import DECLINED

SECRET = "ghp_1234567890abcdefghijklmnopqrstuvwxyzABCD"
FORMS = {"elicitation": {"form": {}}}


async def test_the_tool_is_offered_only_to_an_editor_that_shows_forms(acp_client, tmp_path: Path) -> None:
    # Bug caught: the model asks a question nobody can see, or an editor with links only (`url`) is sent a form.
    for i, capabilities in enumerate(({}, {"elicitation": {}}, {"elicitation": {"url": {}}}, FORMS)):
        h = acp_client()
        await h.start(**capabilities)
        await h.prompt(await h.open(tmp_path / f"{i}", [reply("ok")]))
        [(_, tools)] = h.providers[(tmp_path / f"{i}").resolve()].requests
        assert ("ask_user" in tools) is (capabilities is FORMS)


async def test_a_pick_or_a_typed_answer_counts_and_everything_else_is_a_skip(acp_client, tmp_path: Path) -> None:
    # Bug caught: a declined form gives its first option, a value that was never offered is taken as the answer, a
    # broken response ends the turn, or the question or the answer skips the redactor.
    cases = [
        ({"action": "accept", "content": {"choice": "Postgres"}}, "The user answered: Postgres"),
        ({"action": "accept", "content": {"choice": "SQLite", "answer": f" use {SECRET} "}}, "The user answered: use [redacted:github-token]"),
        ({"action": "accept", "content": {"choice": "Oracle"}}, DECLINED),
        ({"action": "accept", "content": {"answer": "  "}}, DECLINED),
        ({"action": "accept", "content": {"answer": {"no": "text"}}}, DECLINED),
        ({"action": "accept"}, DECLINED),
        ({"action": "decline", "content": {"choice": "Postgres"}}, DECLINED),
        ({"action": "cancel"}, DECLINED),
        (RequestError(-32603, "no"), DECLINED),
    ]
    h = acp_client()
    await h.start(**FORMS)
    h.replies = [answer for answer, _ in cases]
    questions = [call(str(i), "ask_user", question=f"Database {i} for {SECRET}?", options=["SQLite", "Postgres"]) for i in range(len(cases))]
    session_id = await h.open(tmp_path / "ws", [*questions, reply("ok")])
    assert await h.prompt(session_id) == "end_turn"
    asked, _ = h.providers[(tmp_path / "ws").resolve()].requests[-1]
    assert [m.content for m in asked if m.role == "tool"] == [result for _, result in cases]
    assert len(h.forms) == len(cases) and h.asks == []
    form = h.forms[0]
    assert (form["mode"], form["sessionId"], form["message"]) == ("form", session_id, "Database 0 for [redacted:github-token]?")
    assert form["toolCallId"] == h.updates("tool_call")[0]["toolCallId"]
    fields = form["requestedSchema"]["properties"]
    assert [o["title"] for o in fields["choice"]["oneOf"]] == ["SQLite", "Postgres"] and fields["answer"]["type"] == "string"
    assert not form["requestedSchema"].get("required")
    assert SECRET not in f"{h.messages}"


async def test_an_open_question_never_outlives_its_turn_or_its_session(acp_client, tmp_path: Path) -> None:
    # Bug caught: a cancel or a close waits for an answer that never comes.
    h = acp_client()
    await h.start(**FORMS)
    first, second = Gate(), Gate()
    h.replies = [first, second]
    question = call("q", "ask_user", question="Which one?")
    session_id = await h.open(tmp_path / "ws", [question, question, reply("ok")])
    turn = asyncio.create_task(h.prompt(session_id))
    await asyncio.wait_for(first.reached.wait(), 10)
    await h.cancel(session_id)
    assert await turn == "cancelled"
    await wait_until(lambda: any(m.get("method") == "$/cancel_request" for m in h.messages))  # the form is withdrawn
    turn = asyncio.create_task(h.prompt(session_id))
    await asyncio.wait_for(second.reached.wait(), 10)
    await h.request("session/close", sessionId=session_id)
    assert await turn == "cancelled" and not h.agent.live
