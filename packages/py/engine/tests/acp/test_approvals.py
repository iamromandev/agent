"""Approvals and modes in an editor: only an offered "allow" runs a call."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from acp import RequestError
from sdk.testing.helpers import wait_until

from engine.testing.acp import call, reply
from engine.testing.fakes import Gate


def options(ask: dict) -> list[tuple[str, str]]:
    return [(o["optionId"], o["kind"]) for o in ask["options"]]


async def test_allow_once_asks_again_and_always_does_not(acp_client, tmp_path: Path) -> None:
    # Bug caught: "once" is remembered, or "always" is taken as once; the question lacks the diff or the open call.
    h = acp_client()
    await h.start()
    h.answers = ["once", "always"]
    writes = [call(str(i), "write", path=f"{i}.txt", content=f"n {i}\n") for i in range(3)]
    session_id = await h.open(tmp_path / "ws", [*writes, reply("ok")])
    assert await h.prompt(session_id) == "end_turn"
    assert [(tmp_path / "ws" / f"{i}.txt").read_text() for i in range(3)] == ["n 0\n", "n 1\n", "n 2\n"]
    assert len(h.asks) == 2
    assert options(h.asks[0]) == [("once", "allow_once"), ("always", "allow_always"), ("deny", "reject_once")]
    asked = h.asks[0]["toolCall"]
    assert asked["toolCallId"] == h.updates("tool_call")[0]["toolCallId"]
    path = str((tmp_path / "ws" / "0.txt").resolve())
    assert asked["content"] == [{"type": "diff", "path": path, "newText": "n 0\n"}]


async def test_anything_but_an_offered_allow_leaves_the_file_unchanged(acp_client, tmp_path: Path) -> None:
    # Bug caught: a default or an unknown answer approves.
    answers = {
        "deny": "deny",
        "cancelled": {"outcome": "cancelled"},
        "unknown": "yes",
        "never-offered": "project",
        "unknown-outcome": {"outcome": "granted", "optionId": "once"},
        "error": RequestError(-32603, "no"),
    }
    h = acp_client()
    h.answers = list(answers.values())
    for name in answers:
        session_id = await h.open(tmp_path / name, [call("1", "write", path="x.txt", content="x"), reply("ok")])
        assert await h.prompt(session_id) == "end_turn", name
        assert not (tmp_path / name / "x.txt").exists(), name
        assert h.updates("tool_call_update", session_id=session_id)[-1]["status"] == "failed", name
    assert len(h.asks) == len(answers)


async def test_a_protected_read_offers_no_always_and_one_sent_anyway_denies(acp_client, tmp_path: Path) -> None:
    # Bug caught: an "always" the user was not offered approves, or leaves the question open for ever.
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".env").write_text("NAME=visible-value\n")
    h = acp_client()
    h.answers = ["always", "once"]
    session_id = await h.open(ws, [call("1", "read", path=".env"), call("2", "read", path=".env"), reply("ok")])
    assert await h.prompt(session_id) == "end_turn"
    assert [options(a) for a in h.asks] == [[("once", "allow_once"), ("deny", "reject_once")]] * 2
    assert str((ws / ".env").resolve()) in str(h.asks[0]["toolCall"]["content"])
    ended = h.updates("tool_call_update")
    assert [u["status"] for u in ended] == ["failed", "completed"]
    assert "visible-value" not in str(ended[0]) and "visible-value" in str(ended[1])


async def test_a_lost_connection_denies(acp_client, tmp_path: Path) -> None:
    # Bug caught: the approval of an editor that went away counts as given, or waits for ever.
    h = acp_client()
    gate = Gate()
    h.answers = [gate]
    session_id = await h.open(tmp_path / "ws", [call("1", "write", path="x.txt", content="x"), reply("ok")])
    turn = asyncio.create_task(h.prompt(session_id))
    await gate.reached.wait()
    await h.client.close()
    with pytest.raises(ConnectionError):
        await turn
    provider = h.providers[(tmp_path / "ws").resolve()]
    await wait_until(lambda: len(provider.requests) == 2)  # the turn went on, with the denial
    assert "denied" in provider.requests[1][0][-1].content and not (tmp_path / "ws" / "x.txt").exists()


async def test_a_subagents_approval_names_it_and_a_call_the_editor_knows(acp_client, tmp_path: Path) -> None:
    # Bug caught: a child's question points at the parent's `task` call, or does not say which subagent asks.
    ws = tmp_path / "ws"
    (ws / ".agent" / "agents").mkdir(parents=True)
    (ws / ".agent" / "agents" / "fixer.md").write_text("---\ndescription: fixes\ntools: write\n---\nFix it.\n")
    h = acp_client()
    h.answers = ["once"]
    task = call("t", "task", description="fix", prompt="p", agent="fixer")
    session_id = await h.open(ws, [task, call("c", "write", path="x.txt", content="x\n"), reply("fixed"), reply("ok")])
    assert await h.prompt(session_id) == "end_turn"
    parent, child = (u["toolCallId"] for u in h.updates("tool_call"))
    assert child == f"{parent}/1" == h.asks[0]["toolCall"]["toolCallId"]
    assert "fixer" in str(h.asks[0]["toolCall"]["content"])
    ends = {u["toolCallId"]: u for u in h.updates("tool_call_update")}
    assert ends[child]["status"] == "completed"
    assert any(c["type"] == "diff" for c in ends[parent]["content"])  # the change is part of the task call too


async def test_the_mode_decides_and_both_selectors_show_it(acp_client, tmp_path: Path) -> None:
    # Bug caught: a mode picked in the editor is shown but not applied, or the other selector keeps the old one.
    h = acp_client()
    folder = tmp_path / "ws"
    folder.mkdir()
    opened = await h.request("session/new", cwd=str(folder), mcpServers=[])
    session_id = opened["sessionId"]
    assert opened["modes"]["currentModeId"] == opened["configOptions"][0]["currentValue"] == "build"
    assert [m["id"] for m in opened["modes"]["availableModes"]] == ["build", "edits", "plan"]
    write = call("1", "write", path="x.txt", content="x")
    h.providers[folder.resolve()].script = [write, reply("no"), write, reply("yes")]

    await h.request("session/set_mode", sessionId=session_id, modeId="plan")
    await h.prompt(session_id)
    assert not (folder / "x.txt").exists()
    got = await h.request("session/set_config_option", sessionId=session_id, configId="mode", value="edits")
    assert got["configOptions"][0]["currentValue"] == "edits"
    await h.prompt(session_id)
    assert (folder / "x.txt").read_text() == "x" and h.asks == []
    assert [u["currentModeId"] for u in h.updates("current_mode_update")] == ["plan", "edits"]
    assert [u["configOptions"][0]["currentValue"] for u in h.updates("config_option_update")] == ["plan", "edits"]
    with pytest.raises(RequestError):
        await h.request("session/set_mode", sessionId=session_id, modeId="yolo")
