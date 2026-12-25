"""A prompt from an editor: streaming, every way a turn ends, cancelling, plans, notices and closing."""

from __future__ import annotations

import asyncio
import base64
import json
import os
from pathlib import Path

import pytest
from acp import RequestError
from sdk.provider import ProviderError, TextDelta
from sdk.testing.helpers import assert_all_gone, wait_until

from engine.config import get_settings
from engine.events import Notice
from engine.host import session as host_session
from engine.session import sessions_root
from engine.testing.acp import call, reply
from engine.testing.fakes import Gate
from engine.testing.helpers import wait_for_pids


def global_hook(event: str, command: str) -> None:
    """A hook in the global settings, which need no trust: sessions opened from now on have it."""
    config = Path(os.environ["XDG_CONFIG_HOME"]) / "agent"
    config.mkdir(parents=True, exist_ok=True)
    (config / "settings.json").write_text(json.dumps({"hooks": {event: [{"command": command, "timeout": 60}]}}))


async def test_a_reply_arrives_in_pieces_and_the_response_comes_last(acp_client, tmp_path: Path) -> None:
    # Bug caught: the reply is sent whole at the end, the response overtakes the last pieces, or a piece is changed on
    # the way (redacting pieces garbles code and protects nothing).
    h = acp_client()
    await h.start()
    session_id = await h.open(tmp_path / "ws", [reply("one ", "PASSWORD=1&&./x ", "three")])
    assert await h.prompt(session_id) == "end_turn"
    chunks = h.updates("agent_message_chunk")
    assert [c["content"]["text"] for c in chunks] == ["one ", "PASSWORD=1&&./x ", "three"]
    assert len({c["messageId"] for c in chunks}) == 1
    assert h.messages[-1]["result"] == {"stopReason": "end_turn"}


async def test_every_way_a_turn_ends_has_its_stop_reason_or_error_after_the_last_update(
    acp_client, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: a failed or blocked turn is reported as finished, an outcome that is not acknowledged leaves the
    # session busy, a blocked prompt gives no reason in an editor without notices (or unrelated infos as its reason), or
    # a failure before the model got the prompt is called a refusal.
    monkeypatch.setenv("AGENT_MAX_STEPS", "1")
    get_settings.cache_clear()
    h = acp_client()
    await h.start(notices=False)

    limit = await h.open(tmp_path / "limit", [call("1", "glob", pattern="*"), reply("after")])
    assert await h.prompt(limit) == "max_turn_requests"
    assert h.messages[-1]["result"] == {"stopReason": "max_turn_requests"}
    assert await h.prompt(limit) == "end_turn"

    broken = await h.open(tmp_path / "broken", [[TextDelta("par"), ProviderError("model exploded")], reply("after")])
    with pytest.raises(RequestError, match=r"^model exploded$"):
        await h.prompt(broken)
    assert "error" in h.messages[-1] and "exploded" not in h.text(broken)  # said once
    assert await h.prompt(broken) == "end_turn"

    away = await h.open(tmp_path / "away", [reply("after")])
    provider = h.providers[(tmp_path / "away").resolve()]
    provider.check_result = "Cannot reach Ollama"
    with pytest.raises(RequestError, match=r"^Cannot reach Ollama$"):
        await h.prompt(away)
    provider.check_result = None
    assert await h.prompt(away) == "end_turn"

    unprepared = await h.open(tmp_path / "unprepared", [reply("after")])
    bus = next(s for s in h.agent.live if s.id == unprepared).host.bus
    loop = asyncio.get_running_loop()

    def unreadable(*args: object) -> None:  # in a thread
        loop.call_soon_threadsafe(bus.publish, Notice("info", "mcp files ready"))  # an info is not a hook's block
        raise RuntimeError("disk gone")

    with monkeypatch.context() as patch:
        patch.setattr(host_session, "expand_mentions", unreadable)
        with pytest.raises(RequestError, match="before it reached the model"):
            await h.prompt(unprepared)
    assert await h.prompt(unprepared) == "end_turn"

    wait = f"touch {tmp_path}/hooked; while [ ! -e {tmp_path}/go ]; do sleep 0.02; done"
    global_hook("UserPromptSubmit", f"{wait}; echo not today >&2; exit 2")
    blocked = await h.open(tmp_path / "blocked", [reply("after")])
    turn = asyncio.create_task(h.prompt(blocked))
    await wait_until((tmp_path / "hooked").exists)
    next(s for s in h.agent.live if s.id == blocked).host.bus.publish(Notice("info", "mcp files ready"))
    (tmp_path / "go").touch()
    assert await turn == "refusal"
    assert "not today" in h.text(blocked) and "mcp files" not in h.text(blocked)
    assert h.messages[-1]["result"] == {"stopReason": "refusal"}
    assert h.providers[(tmp_path / "blocked").resolve()].requests == []


async def test_a_cancel_ends_a_request_a_command_an_approval_and_a_start_hook(acp_client, tmp_path: Path) -> None:
    # Bug caught: a cancel leaves the command running, the call open or the approval waiting, or the session unusable.
    h = acp_client()
    await h.start()
    request, approval = Gate(), Gate()
    ws = tmp_path / "ws"
    sleep = f"echo $$ > {tmp_path}/pid; exec sleep 60"
    script = [[TextDelta("hm"), request], call("c", "bash", command=sleep), call("d", "write", path="x", content="x"), reply("fine")]
    session_id = await h.open(ws, script)
    await h.cancel(session_id)  # nothing runs: ignored

    turn = asyncio.create_task(h.prompt(session_id))
    await request.reached.wait()
    await h.cancel(session_id)
    assert await turn == "cancelled"

    h.answers = ["once", approval]
    turn = asyncio.create_task(h.prompt(session_id))
    pids = await wait_for_pids(tmp_path / "pid")
    await h.cancel(session_id)
    assert await turn == "cancelled"
    await assert_all_gone(*pids)
    assert h.updates("tool_call_update")[-1]["status"] == "failed"  # not left running

    turn = asyncio.create_task(h.prompt(session_id))
    await approval.reached.wait()
    await h.cancel(session_id)
    assert await turn == "cancelled"
    assert not (ws / "x").exists()
    assert await h.prompt(session_id) == "end_turn"

    h.providers[ws.resolve()].script = [[abandoned := Gate()], reply("fine")]
    turn = asyncio.create_task(h.prompt(session_id))
    await abandoned.reached.wait()
    turn.cancel()  # the client sends `$/cancel_request` for the prompt itself
    session = next(s for s in h.agent.live if s.id == session_id)
    await wait_until(lambda: not session.host.turn_active)
    assert await h.prompt(session_id) == "end_turn"

    global_hook("SessionStart", f"echo $$ > {tmp_path}/hook; exec sleep 60")
    starting = await h.open(tmp_path / "hooked", [reply("fine")])
    turn = asyncio.create_task(h.prompt(starting))
    pids = await wait_for_pids(tmp_path / "hook")
    await h.cancel(starting)
    assert await turn == "cancelled"
    await assert_all_gone(*pids)
    assert await h.prompt(starting) == "end_turn"


async def test_a_second_or_empty_prompt_is_refused_and_the_running_turn_goes_on(acp_client, tmp_path: Path) -> None:
    # Bug caught: a second prompt is queued into the running turn, so its request never gets an answer.
    h = acp_client()
    gate = Gate()
    session_id = await h.open(tmp_path / "ws", [[gate, *reply("done")]])
    with pytest.raises(RequestError):
        await h.prompt(session_id, "  ")
    turn = asyncio.create_task(h.prompt(session_id))
    await gate.reached.wait()
    with pytest.raises(RequestError) as refused:
        await h.prompt(session_id, "more")
    assert refused.value.code == -32600
    gate.release.set()
    assert await turn == "end_turn"
    assert len(h.providers[(tmp_path / "ws").resolve()].requests) == 1


async def test_each_todo_list_is_sent_as_a_whole_plan(acp_client, tmp_path: Path) -> None:
    # Bug caught: only the changed items are sent, which an editor shows as the whole plan, or a reopened chat shows none.
    h = acp_client()
    first = [{"content": "a", "status": "in_progress"}, {"content": "b", "status": "pending"}]
    second = [{"content": "a", "status": "done"}, {"content": "b", "status": "in_progress"}]
    session_id = await h.open(tmp_path / "ws", [call("1", "todo", items=first), call("2", "todo", items=second), reply("ok")])
    await h.prompt(session_id)
    shown = [[(e["content"], e["status"]) for e in plan["entries"]] for plan in h.updates("plan")]
    assert shown == [[("a", "in_progress"), ("b", "pending")], [("a", "completed"), ("b", "in_progress")]]
    for how in ("load", "resume"):
        await h.request("session/close", sessionId=session_id)
        before, sent = len(h.messages), len(h.updates("plan"))
        await h.reopen(tmp_path / "ws", session_id, how=how)
        await wait_until(lambda seen=sent: len(h.updates("plan")) > seen)
        [plan] = h.updates("plan")[sent:]
        assert [(e["content"], e["status"]) for e in plan["entries"]] == shown[-1]
        kinds = [m.get("params", {}).get("update", {}).get("sessionUpdate") for m in h.messages[before:]]
        assert "tool_call" not in kinds[kinds.index("plan") :]  # after the replayed history


async def test_a_retry_warning_is_a_notice_or_a_message_of_its_own(acp_client, tmp_path: Path) -> None:
    # Bug caught: an editor without notices never hears a warning, or it is glued to the reply.
    for notices in (True, False):
        h = acp_client()
        await h.start(notices=notices)
        script = [[ProviderError("busy", temporary=True)], reply("ok")]
        session_id = await h.open(tmp_path / f"ws{notices}", script)
        assert await h.prompt(session_id) == "end_turn"
        shown = [u for u in h.updates("notice") if "retrying" in u["title"]]
        chunks = h.updates("agent_message_chunk")
        assert (len(shown), len(chunks)) == ((1, 1) if notices else (0, 2))
        if notices:
            assert shown[0]["severity"] == "warning"
        else:
            assert "retrying" in chunks[0]["content"]["text"] and chunks[0]["messageId"] != chunks[1]["messageId"]


async def test_a_subagents_calls_show_under_the_task_call(acp_client, tmp_path: Path) -> None:
    # Bug caught: the child's calls are lost or appear as calls of the main agent, or the report replaces them.
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.py").write_text("x = 1\n")
    h = acp_client()
    script = [call("t", "task", description="look", prompt="p"), call("c", "read", path="a.py"), reply("report"), reply("ok")]
    session_id = await h.open(ws, script)
    await h.prompt(session_id)
    [started] = h.updates("tool_call")
    updates = h.updates("tool_call_update")
    assert {u["toolCallId"] for u in updates} == {started["toolCallId"]}
    texts = [[c["content"]["text"] for c in u["content"]] for u in updates]
    assert "… read a.py" in texts[0][0] and "✓ read a.py" in texts[1][0]
    assert "✓ read a.py" in texts[-1][0] and "report" in texts[-1][1] and updates[-1]["status"] == "completed"


async def test_closing_a_session_kills_its_command_and_frees_its_lock_and_the_other_goes_on(acp_client, tmp_path: Path) -> None:
    # Bug caught: a closed chat keeps its processes and its lock until the editor quits, or takes the others with it.
    h = acp_client()
    h.answers = ["once"]
    sleep = f"echo $$ > {tmp_path}/pid; exec sleep 60"
    session_id = await h.open(tmp_path / "a", [call("c", "bash", command=sleep)])
    other = await h.open(tmp_path / "b", [reply("still here")])
    turn = asyncio.create_task(h.prompt(session_id))
    pids = await wait_for_pids(tmp_path / "pid")
    locks = sessions_root(get_settings().sessions_dir)
    assert len(list(locks.rglob(f"{session_id}.lock"))) == 1
    await h.request("session/close", sessionId=session_id)
    assert await turn == "cancelled"
    await assert_all_gone(*pids)
    assert list(locks.rglob(f"{session_id}.lock")) == []
    with pytest.raises(RequestError):
        await h.prompt(session_id)
    assert await h.prompt(other) == "end_turn"
    assert h.text(other) == "still here"


async def test_an_image_reaches_a_vision_model_and_is_refused_for_another(acp_client, tmp_path: Path) -> None:
    # Bug caught: a pasted image is lost on the way, or a model that cannot see it gets the prompt and nobody is told.
    h = acp_client()
    await h.start()
    image = {"type": "image", "mimeType": "image/png", "data": base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 8).decode()}
    text = {"type": "text", "text": "what is this?"}
    for vision in (True, False):
        h.catalog.caps = {"fake": ("vision",) if vision else ("completion",)}
        ws = tmp_path / f"ws{vision}"
        session_id = await h.open(ws, [reply("a cat"), reply("a dog")])
        assert await h.prompt(session_id, [text, image]) == "end_turn"
        [(messages, _)] = h.providers[ws.resolve()].requests
        assert len(messages[-1].images) == vision
        said = [u for u in h.updates("notice", session_id=session_id) if "no vision" in u["title"]]
        assert len(said) == (not vision)
        if vision:
            assert await h.prompt(session_id, [image]) == "end_turn"
        else:
            with pytest.raises(RequestError) as refused:  # nothing would be left to send
                await h.prompt(session_id, [image])
            assert "cannot see images" in f"{refused.value.data}"
            assert await h.prompt(session_id) == "end_turn"
    session_id = await h.open(tmp_path / "down")
    h.catalog.fail = True  # nor can anyone say what the model sees: the provider's own problem is the error
    h.providers[(tmp_path / "down").resolve()].check_result = "Cannot reach Ollama"
    with pytest.raises(RequestError) as refused:
        await h.prompt(session_id, [image])
    assert "Cannot reach Ollama" in f"{refused.value}{refused.value.data}"
