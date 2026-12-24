"""One secret planted everywhere the engine leaves text as it is: only the approval of what holds it shows it. The
model's live reply is not covered: it is sent as it arrives, as in the terminal app (`test_turns.py`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from acp import RequestError
from sdk.provider import ProviderError

from engine.testing.acp import call, reply

SECRET = "ghp_1234567890abcdefghijklmnopqrstuvwxyzABCD"


async def test_a_planted_secret_is_only_in_the_approval_of_what_holds_it(acp_client, tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    # Bug caught: a label, a diff, an applied new file, a todo item, a subagent's call or an error goes to the
    # editor (or the log) without the redactor, or an approval hides part of the command or file it asks about.
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "conf.txt").write_text(f"token {SECRET}\nname = a\n")
    h = acp_client()
    h.answers = ["once"] * 6
    script = [
        call("1", "read", path="conf.txt"),
        call(f"2{SECRET}", "bash", command=f"echo {SECRET}; exit 3"),
        call("3", "edit", path="conf.txt", old_string="name = a", new_string="name = b"),
        call("4", "write", path="new.txt", content=f"key {SECRET}\n"),
        call("5", "read", path=f"{SECRET}.txt"),
        call("6", "todo", items=[{"content": f"use {SECRET}", "status": "pending"}]),
        call("7", "task", description=f"check {SECRET}", prompt="p"),
        call("8", "grep", pattern=SECRET),
        reply("report"),
        reply("done"),
        [ProviderError(f"401 for {SECRET}")],
    ]
    session_id = await h.open(ws, script)
    assert await h.prompt(session_id) == "end_turn"
    with pytest.raises(RequestError, match="401 for"):
        await h.prompt(session_id)
    assert len(h.asks) == 3 and len(h.updates("tool_call")) == 7 and len(h.updates("plan")) == 1
    command, change, new_file = (ask["toolCall"] for ask in h.asks)
    assert f"echo {SECRET}; exit 3" in str(command["content"]) and f"key {SECRET}" in str(new_file["content"])
    assert SECRET not in f"{change}{command['title']}{new_file['title']}"
    for message in h.messages:
        if message.get("method") == "session/request_permission":
            tool_call = message["params"]["toolCall"]
            if tool_call["toolCallId"] in (command["toolCallId"], new_file["toolCallId"]):
                del tool_call["content"]
    everything = json.dumps(h.messages)
    assert everything.count("[redacted:github-token]") > 8
    assert SECRET not in everything
    out, err = capfd.readouterr()
    assert SECRET not in out + err
