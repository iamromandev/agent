"""Saved sessions in an editor: listing them, and opening one with or without its history."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path

import pytest
from acp import RequestError
from sdk.provider import Message, ToolCall

from engine.config import get_settings
from engine.session import FileRecorder, ToolMeta, new_ulid, sessions_root, workspace_dir
from engine.testing.acp import call, reply

SECRET = "ghp_1234567890abcdefghijklmnopqrstuvwxyzABCD"


def save(folder: Path, *messages: Message, at: int | None = None, meta: list[ToolMeta] | None = None) -> str:
    """A session of `folder` on disk, last changed at `at`; `meta` goes with its tool messages, in order."""
    folder.mkdir(parents=True, exist_ok=True)
    recorder = FileRecorder(workspace_dir(sessions_root(get_settings().sessions_dir), folder), folder, session_id=new_ulid())
    metas = iter(meta or ())
    for message in messages:
        recorder.message(message, next(metas, None) if message.role == "tool" else None)
    recorder.close()
    assert recorder.path is not None
    if at is not None:
        os.utime(recorder.path, (at, at))
    return recorder.session_id


async def test_the_sessions_of_a_folder_are_listed_newest_first_in_pages(
    acp_client, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: another folder's sessions are listed, a page repeats or skips one, an unknown cursor starts over, or
    # a title (which is the first message, cut) shows a secret or the part of one before the cut.
    ws = tmp_path / "ws"
    texts = {0: f"use {SECRET}", 1: f"please check whether this works {SECRET}"}
    ids = [save(ws, Message("user", texts.get(i, f"chat {i}")), at=1_700_000_000 + i) for i in range(51)]
    save(tmp_path / "other", Message("user", "elsewhere"))
    h = acp_client()
    first = await h.request("session/list", cwd=str(ws))
    assert [s["sessionId"] for s in first["sessions"]] == ids[:0:-1]
    newest = first["sessions"][0]
    assert (newest["title"], newest["cwd"]) == ("chat 50", str(ws)) and newest["updatedAt"].startswith("2023-11-14T")
    second = await h.request("session/list", cwd=str(ws), cursor=first["nextCursor"])
    assert [s["sessionId"] for s in second["sessions"]] == ids[:1] and "nextCursor" not in second
    assert "ghp_" not in f"{first}{second}" and "please check" in first["sessions"][-1]["title"]
    monkeypatch.chdir(ws)
    assert (await h.request("session/list"))["sessions"][0]["sessionId"] == ids[-1]
    for params in ({"cursor": "nope", "cwd": str(ws)}, {"cwd": "relative"}):
        with pytest.raises(RequestError) as refused:
            await h.request("session/list", **params)
        assert refused.value.code == -32602


async def test_load_replays_the_history_before_it_answers_and_resume_replays_nothing(acp_client, tmp_path: Path) -> None:
    # Bug caught: the replay comes out of order, after the response or with a secret an old file holds, its calls take
    # the ids of later live ones, resume replays too, or the model has lost the conversation.
    config = Path(os.environ["XDG_CONFIG_HOME"]) / "agent"
    config.mkdir(parents=True)
    hook = [{"command": f"cat > {tmp_path}/hook.json"}]
    (config / "settings.json").write_text(json.dumps({"hooks": {"SessionStart": hook}}))
    ws = tmp_path / "ws"
    history = [
        Message("user", f"look at {SECRET}"),
        Message("assistant", f"I run it with {SECRET}", [ToolCall("c", "bash", {"command": "x"})]),
        Message("tool", f"output {SECRET}", tool_call_id="c", name="bash"),
        Message("assistant", "it failed"),
    ]
    history += [  # a provider may use the same call id again
        Message("assistant", "", [ToolCall("c", "bash", {"command": "y"})]),
        Message("tool", "listed", tool_call_id="c", name="bash"),
    ]
    session_id = save(ws, *history, meta=[ToolMeta(f"bash echo {SECRET}", "exit 3"), ToolMeta("bash ls", "exit 0")])
    [saved] = sessions_root(get_settings().sessions_dir).rglob(f"{session_id}.jsonl")
    written = saved.read_bytes()
    (ws / "a.py").write_text("x = 1\n")
    h = acp_client()
    await h.start()

    got = await h.reopen(ws, session_id, [call("1", "read", path="a.py"), reply("more")])
    assert saved.read_bytes() == written
    assert got["modes"]["currentModeId"] == "build" and got["configOptions"][0]["id"] == "mode"
    response = next(i for i, m in enumerate(h.messages) if "modes" in (m.get("result") or {}))
    replay = [m["params"]["update"] for m in h.messages[:response] if m.get("method") == "session/update"]
    assert [u["sessionUpdate"] for u in replay] == ["user_message_chunk", "agent_message_chunk", "tool_call", "agent_message_chunk", "tool_call"]
    assert "look at [redacted" in replay[0]["content"]["text"] and "output [redacted" in f"{replay[2]['content']}"
    assert (replay[2]["status"], replay[2]["kind"], replay[3]["content"]["text"]) == ("failed", "execute", "it failed")
    assert (replay[4]["status"], replay[4]["title"]) == ("completed", "bash ls") and "echo" in replay[2]["title"]
    assert SECRET not in f"{h.messages}" and not h.updates("plan")  # no list, no plan

    assert await h.prompt(session_id, "go on") == "end_turn"
    asked, _ = h.providers[ws.resolve()].requests[0]
    assert [m.content for m in asked if m.role != "system"] == [*(m.content for m in history), "go on"]
    live = h.updates("tool_call")[-1]["toolCallId"]
    assert live != replay[2]["toolCallId"]
    assert json.loads((tmp_path / "hook.json").read_text())["source"] == "resume"

    await h.request("session/close", sessionId=session_id)
    before = len(h.messages)
    assert (await h.reopen(ws, session_id, [reply("again")], how="resume"))["modes"]["currentModeId"] == "build"
    assert await h.prompt(session_id, "and now") == "end_turn"
    chunks = [m for m in h.messages[before:] if "message_chunk" in f"{m}" or "'tool_call" in f"{m}"]
    assert [m["params"]["update"]["content"]["text"] for m in chunks] == ["again"]
    asked, _ = h.providers[ws.resolve()].requests[0]
    assert "it failed" in [m.content for m in asked] and "more" in [m.content for m in asked]


async def test_a_session_that_cannot_be_opened_is_refused_and_nothing_stays_behind(acp_client, tmp_path: Path) -> None:
    # Bug caught: a session of another folder, one that is open in a terminal or one already open in this process
    # (which shares its lock) is opened, so two chats write one file; or a refusal keeps the runtime or a lock.
    ws = tmp_path / "ws"
    elsewhere = save(tmp_path / "other", Message("user", "hi"))
    held = save(ws, Message("user", "hi"))
    folder = workspace_dir(sessions_root(get_settings().sessions_dir), ws)
    h = acp_client()
    mine = await h.open(ws, [reply("ok"), reply("still fine")])
    await h.prompt(mine)
    lock = folder / f"{held}.lock"
    with lock.open("w") as other_process:
        fcntl.flock(other_process, fcntl.LOCK_EX)
        for how in ("load", "resume"):
            for session_id, why in (
                (SECRET, "No saved session"),
                (elsewhere, "for this folder"),
                (held, "open in another agent process"),
                (mine, "already open"),
            ):
                closed = h.connector.kill_alls
                with pytest.raises(RequestError) as refused:
                    await h.request(f"session/{how}", sessionId=session_id, cwd=str(ws), mcpServers=[])
                assert why in f"{refused.value.data}" and SECRET not in f"{refused.value.data}"
                assert [s.id for s in h.agent.live] == [mine]
                assert h.connector.kill_alls == closed + (session_id == held)  # the only one that needed a runtime
    lock.unlink()
    assert [p.stem for p in folder.glob("*.lock")] == [mine]
    assert await h.prompt(mine) == "end_turn"
    await h.reopen(ws, held)  # free again
