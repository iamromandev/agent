"""The todo note and hook context: on a hosted provider they stay where they were sent, so each request extends the
last one (prompt caching); on Ollama they stand before the latest user message and are sent anew each time."""

from __future__ import annotations

import asyncio
import itertools
import json
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from sdk.provider import Done, Message, ProviderError, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from sdk.tools.base import ToolContext

from engine import retry
from engine.approval import Choice, Decision
from engine.client.openai import OpenAIClient
from engine.compaction import estimate_tokens, message_tokens
from engine.events import AgentEvent, Compacting, Notice, UsageUpdate
from engine.loop import Agent, Steered
from engine.provider.config import ProviderSpec
from engine.provider.openai import OpenAIProvider
from engine.provider.vision import VisionCheck
from engine.session import FileRecorder, NullRecorder
from engine.session.paths import workspace_dir
from engine.testing.fakes import Gate, RecordingApprover, ScriptedProvider
from engine.todo import NOTE_HEADER, TodoItem, render_note
from engine.tools import default_tools
from tests.fixtures.openai_server import Reply, serve_openai, status

Script = list[list[ProviderEvent | Gate]]
FINAL: list[ProviderEvent | Gate] = [TextDelta("ok"), Done(1, 1)]
OPEN = (TodoItem("fix it", "pending"),)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.txt").write_text("a long line of text\n" * 20)
    (root / "pic.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 8)
    return root.resolve()


def make(workspace: Path, provider: Any, **options: Any) -> Agent:
    return Agent(
        provider,
        default_tools(),
        RecordingApprover([Decision(Choice.ONCE)] * 10),
        ToolContext(workspace, 5.0),
        25,
        today=lambda: date(2026, 12, 23),
        recorder=options.pop("recorder", None) or NullRecorder(),
        **options,
    )


def scripted(workspace: Path, script: Script, **options: Any) -> tuple[Agent, ScriptedProvider]:
    provider = ScriptedProvider(script, context_window=100_000, notes_stay=True)
    return make(workspace, provider, **options), provider


def read_call(call_id: str) -> list[ProviderEvent | Gate]:
    return [ToolCallEvent(ToolCall(call_id, "read", {"path": "a.txt"})), Done(1, 1)]


def nothing(event: AgentEvent) -> None:
    pass


def shape(messages: Sequence[Message]) -> list[str]:
    """The conversation after the system prompt: a note as its hook text and/or `todo`, else the role."""
    out = []
    for m in messages[1:]:
        if m.role != "system":
            out.append(m.role)
            continue
        hook = m.content.split("[hook context]\n")[1].split("\n\n")[0] if "[hook context]" in m.content else ""
        out.append("+".join(part for part in (hook, "todo" if NOTE_HEADER in m.content else "") if part))
    return out


async def test_the_notes_end_the_request_and_stay_at_their_place(tmp_path: Path, workspace: Path) -> None:
    # Bug caught: a note stands before the question, moves or vanishes in the next request, is added again while the
    # list is unchanged, or is saved with the session.
    folder = tmp_path / "sessions"
    recorder = FileRecorder(workspace_dir(folder, workspace), workspace)
    agent, provider = scripted(workspace, [read_call("c1"), FINAL, FINAL], recorder=recorder)
    agent.todo_base = OPEN

    await agent.run_turn("go", nothing, context=["be kind"])
    await agent.run_turn("again", nothing)

    first, second, third = (request for request, _ in provider.requests)
    assert shape(first) == ["user", "be kind+todo"]
    assert second[: len(first)] == first and shape(second) == ["user", "be kind+todo", "assistant", "tool"]
    assert third[: len(second)] == second and shape(third)[4:] == ["assistant", "user", "todo"]
    agent.close()
    saved = "".join(p.read_text() for p in folder.rglob("*.jsonl"))
    assert "again" in saved and "be kind" not in saved and NOTE_HEADER not in saved
    assert all(m.role != "system" for m in agent.history)


async def test_a_failed_request_leaves_no_note_behind(workspace: Path) -> None:
    # Bug caught: the note of a request that failed is kept, so the next one holds it twice.
    agent, provider = scripted(workspace, [[ProviderError("boom")], FINAL])
    agent.todo_base = OPEN

    await agent.run_turn("go", nothing, context=["be kind"])
    await agent.run_turn("again", nothing)

    assert shape(provider.requests[1][0]) == ["user", "user", "be kind+todo"]


def marks(request: Sequence[Message]) -> list[int]:
    return [n for n, m in enumerate(request) if m.cache_end]


def size(request: Sequence[Message]) -> int:
    return sum(message_tokens(m) for m in request)


async def test_notes_follow_the_history_through_undo_a_summary_and_reset(workspace: Path) -> None:
    # Bug caught: a note of a dropped message is still sent, the estimate forgets the notes once the model's count is
    # gone, /compact keeps the notes of the kept turns, or a reset keeps the old marks.
    agent, provider = scripted(
        workspace,
        [read_call("c1"), FINAL, FINAL, FINAL, FINAL, [ProviderError("no summary")], [TextDelta("sum"), Done(1, 1)], FINAL, FINAL],
        compact_keep_turns=2,
    )
    agent.todo_base = OPEN
    await agent.run_turn("one", nothing, context=["h1"])
    await agent.run_turn("two", nothing, context=["h2"])
    await agent.run_turn("undone", nothing, context=["gone " * 10])
    await agent.undo(nothing)
    history_only = estimate_tokens(agent._system(agent.mode), agent.history, None, [t.spec() for t in agent.tools_for(agent.mode)])
    assert agent.estimate() > history_only + 40  # the two notes still in place
    await agent.run_turn("three", nothing, context=["h3 " * 700])
    before = shape(provider.requests[-1][0])
    assert not any("gone" in part for part in before)
    assert before[:2] == ["user", "h1+todo"] and before[-1].startswith("h3")

    await agent.compact(nothing)  # drops the notes and prunes `one`'s result; the summary fails
    await agent.compact(nothing)  # summarizes `one`
    await agent.run_turn("four", nothing)
    assert shape(provider.requests[-1][0]) == ["user", "user", "assistant", "user", "assistant", "user", "todo"]

    agent.reset(recorder=NullRecorder(), history=[Message("user", "old"), Message("assistant", "reply")] * 8)
    await agent.run_turn("fresh", nothing)
    request = provider.requests[-1][0]
    assert shape(request) == ["user", "assistant"] * 8 + ["user"]
    assert marks(request) == [0, len(request) - 1]


async def test_an_undo_forgets_the_length_of_the_removed_request(workspace: Path) -> None:
    # Bug caught: the next request is marked (or indexed past its end) by the length of a request that was undone.
    agent, provider = scripted(workspace, [FINAL] * 5)
    await agent.run_turn("one", nothing)
    await agent.run_turn("two", nothing, context=["h"])
    await agent.undo(nothing)
    await agent.run_turn("three", nothing)
    assert shape(provider.requests[-1][0]) == ["user", "assistant", "user"]

    await agent.run_turn("four", nothing)
    await agent.undo(nothing)
    await agent.run_turn("five", nothing, context=["h5"])
    request = provider.requests[-1][0]
    assert marks(request) == [0, len(request) - 1]


async def test_a_redo_puts_the_notes_of_the_redone_turns_back(workspace: Path) -> None:
    # Bug caught: /redo loses the turn's notes (or restores them out of order), so the next request no longer extends
    # the one from before the undo.
    agent, provider = scripted(workspace, [FINAL] * 4)
    agent.todo_base = OPEN
    for prompt, context in (("one", "h1"), ("two", "h2"), ("three", "h3")):
        await agent.run_turn(prompt, nothing, context=[context])
    last = provider.requests[-1][0]

    for step in (agent.undo, agent.redo, agent.undo, agent.undo, agent.redo, agent.redo):
        await step(nothing)
    await agent.run_turn("four", nothing)

    request = provider.requests[-1][0]
    assert request[: len(last)] == last and shape(request)[len(last) - 1 :] == ["assistant", "user", "todo"]


async def test_a_prune_after_the_notes_are_dropped_sends_the_list_once(workspace: Path) -> None:
    # Bug caught: the request after a prune is indexed past its end, keeps the old notes, or the model's count is thrown
    # away with them, so an over-full conversation is not pruned.
    big: list[ProviderEvent | Gate] = [TextDelta("ok"), Done(90_000, 1)]
    agent, provider = scripted(workspace, [read_call("c1"), FINAL, FINAL, FINAL, FINAL, big, FINAL], compact_keep_turns=1)
    agent.todo_base = OPEN
    for n in range(6):
        await agent.run_turn(f"turn {n}", nothing)

    request = provider.requests[-1][0]
    assert shape(request) == ["user", "assistant", "tool", *["assistant", "user"] * 5, "todo"]
    assert "[output pruned" in request[3].content
    assert marks(request) == [0, len(request) - 1]


async def test_dropping_the_notes_alone_leaves_the_saved_history_and_undo(tmp_path: Path, workspace: Path) -> None:
    # Bug caught: notes at the limit are kept, the drop writes a compaction record, clears /undo, talks to the user,
    # or the next request is marked by the length the dropped notes were part of.
    folder = tmp_path / "sessions"
    recorder = FileRecorder(workspace_dir(folder, workspace), workspace)
    near: list[ProviderEvent | Gate] = [ToolCallEvent(ToolCall("c1", "read", {"path": "a.txt"})), Done(80_500, 1)]
    agent, provider = scripted(workspace, [FINAL, near, FINAL], recorder=recorder)
    events: list[AgentEvent] = []

    await agent.run_turn("one", events.append)
    await agent.run_turn("two", events.append, context=["x" * 4000])

    request = provider.requests[-1][0]
    assert shape(request) == ["user", "assistant", "user", "assistant", "tool"]
    assert marks(request) == [0, len(request) - 1]
    assert not any(isinstance(e, Compacting | Notice) for e in events)
    assert [e.used < 80_000 for e in events if isinstance(e, UsageUpdate) and e.estimated] == [True]
    assert await agent.undo(nothing) == "two" and await agent.undo(nothing) == "one"
    agent.close()
    assert "compaction\"," not in "".join(p.read_text() for p in folder.rglob("*.jsonl"))


@pytest.mark.parametrize("long_turn", [False, True])
async def test_notes_never_fill_a_small_window(workspace: Path, long_turn: bool) -> None:
    # Bug caught: the notes of the kept turns, or of one long turn, are never removed and overflow the window.
    note = "x" * 4000
    calls: Script = [[ToolCallEvent(ToolCall(f"c{n}", "read", {"path": "a.txt"}))] for n in range(11)]
    provider = ScriptedProvider([*calls, [TextDelta("ok")]] if long_turn else [[TextDelta("ok")]] * 12, context_window=8192, notes_stay=True)
    agent = make(workspace, provider)
    events: list[AgentEvent] = []

    async def steer(emit: object) -> Steered:
        return Steered("more", "more", context=[note])

    for n in range(1 if long_turn else 12):
        await agent.run_turn(f"turn {n}", events.append, context=[note], steer=steer if long_turn else None)

    sizes = [size(request) for request, _ in provider.requests]
    assert len(sizes) == 12 and max(sizes) < 0.8 * 8192
    assert not any(isinstance(e, Notice) for e in events)


async def test_an_open_list_alone_is_not_moved_on_every_step_over_the_limit(workspace: Path) -> None:
    # Bug caught: a conversation that stays over the limit drops and re-adds the same list note before each request,
    # which frees nothing and breaks the cached prefix every time.
    def full(call_id: str) -> list[ProviderEvent | Gate]:
        return [ToolCallEvent(ToolCall(call_id, "read", {"path": "a.txt"})), Done(90_000, 1)]

    agent, provider = scripted(workspace, [full("c1"), full("c2"), FINAL])
    agent.todo_base = OPEN
    await agent.run_turn("go", nothing)

    for earlier, later in itertools.pairwise(request for request, _ in provider.requests):
        assert later[: len(earlier)] == earlier


async def test_a_summary_does_not_leave_a_note_between_a_call_and_its_result(workspace: Path) -> None:
    # Bug caught: the one note that was not dropped keeps its old position in the shorter history a summary leaves.
    call: list[ProviderEvent | Gate] = [ToolCallEvent(ToolCall("c1", "read", {"path": "a.txt"})), Done(90_000, 1)]
    agent, provider = scripted(workspace, [call, [TextDelta("sum"), Done(1, 1)], FINAL])
    old = [Message("user", "x" * 80_000), Message("assistant", "a"), Message("user", "mid"), Message("assistant", "b")]
    agent.reset(recorder=NullRecorder(), history=old, todos=OPEN)

    await agent.run_turn("go", nothing)

    request = provider.requests[-1][0]
    assert shape(request) == ["user", "user", "assistant", "user", "assistant", "tool", "todo"]
    assert marks(request) == [0, len(request) - 1]  # not the length of the request before the summary


@pytest.mark.parametrize("interrupted", [False, True])
async def test_the_estimate_counts_a_note_the_last_count_does_not_cover(workspace: Path, interrupted: bool) -> None:
    # Bug caught: the note of a cut reply is left out of the estimate until the next full reply, or dropping the notes
    # subtracts it from a count that never held it.
    gate = Gate()
    cut: list[ProviderEvent | Gate] = [TextDelta("part"), gate if interrupted else ProviderError("boom")]
    agent, provider = scripted(workspace, [[TextDelta("ok"), Done(5000, 1)], cut])
    await agent.run_turn("one", nothing, context=["h1 " * 700])

    turn = asyncio.create_task(agent.run_turn("two", nothing, context=["h2 " * 1300]))
    if interrupted:
        await gate.reached.wait()
        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn
    else:
        await turn

    covered, uncovered = (message_tokens(request[-1]) for request, _ in provider.requests)
    tail = sum(message_tokens(m) for m in agent.history[2:])
    assert agent.estimate() == 5001 + uncovered + tail
    await agent.undo(nothing)
    assert agent.estimate() == 5001
    await agent.redo(nothing)
    assert agent.estimate() == 5001 + uncovered + tail
    await agent.compact(nothing)  # drops the notes; nothing is old enough to prune or summarize
    assert agent.estimate() == 5001 - covered + tail


async def test_ollama_gets_the_list_before_the_latest_question_in_every_request(workspace: Path) -> None:
    # Bug caught: the hosted rule reaches Ollama: the note ends the request, is kept, is marked, the list is left out
    # of a later request, or the hook context is repeated.
    provider = ScriptedProvider([read_call("c1"), FINAL, FINAL], context_window=100_000)
    agent = make(workspace, provider)
    agent.todo_base = OPEN
    steered = [Steered("use b", "use b")]

    async def steer(emit: object) -> Steered | None:
        return steered.pop(0) if steered else None

    await agent.run_turn("go", nothing, context=["be kind"], steer=steer)
    await agent.run_turn("again", nothing)

    assert [shape(request) for request, _ in provider.requests] == [
        ["be kind+todo", "user"],
        ["user", "assistant", "tool", "todo", "user"],
        ["user", "assistant", "tool", "user", "assistant", "todo", "user"],
    ]
    assert not any(marks(request) for request, _ in provider.requests)


async def test_a_switch_between_the_two_kinds_leaves_no_note_of_the_other(workspace: Path) -> None:
    # Bug caught: a hosted note is sent to Ollama or comes back with /redo (on either side of a switch), the list is
    # missing or doubled after switching back, or the estimate still counts the notes that are no longer sent.
    first: list[ProviderEvent | Gate] = [TextDelta("ok"), Done(5000, 1)]
    agent, provider = scripted(workspace, [first, FINAL, FINAL, FINAL, FINAL, FINAL])
    agent.todo_base = OPEN

    def switch(notes_stay: bool) -> None:
        provider.notes_stay = notes_stay
        agent.model_switched("other", 100_000)

    await agent.run_turn("one", nothing, context=["h1 " * 700])
    sent = message_tokens(provider.requests[0][0][-1])
    listed = message_tokens(Message("system", render_note(OPEN)))
    switch(False)
    assert agent.estimate() == 5001 - sent + listed
    switch(True)

    await agent.run_turn("two", nothing, context=["h2"])
    await agent.undo(nothing)
    switch(False)
    await agent.redo(nothing)
    await agent.run_turn("three", nothing)
    assert shape(provider.requests[-1][0]) == ["user", "assistant", "user", "assistant", "todo", "user"]

    switch(True)
    await agent.run_turn("four", nothing)
    request = provider.requests[-1][0]
    assert shape(request) == [*["user", "assistant"] * 3, "user", "todo"]
    assert marks(request) == [0, len(request) - 1]

    await agent.run_turn("five", nothing, context=["h5"])
    await agent.undo(nothing)
    switch(False)
    switch(True)
    await agent.redo(nothing)
    await agent.run_turn("six", nothing)
    assert shape(provider.requests[-1][0]) == [*["user", "assistant"] * 5, "user", "todo"]

    # A switch while a request is in flight (the daemon's other session) keeps no note or mark of it.
    gate = Gate()
    provider.script[:] = [[gate, *FINAL], FINAL]
    turn = asyncio.create_task(agent.run_turn("seven", nothing, context=["h7"]))
    await gate.reached.wait()
    switch(True)
    gate.release.set()
    await turn
    await agent.run_turn("eight", nothing)
    request = provider.requests[-1][0]
    assert shape(request) == [*["user", "assistant"] * 7, "user", "todo"]
    assert marks(request) == [0, len(request) - 1]


def sse_reply(*calls: tuple[str, str, dict[str, object]], text: str = "") -> Reply:
    delta: dict[str, object] = {"content": text} if text else {}
    if calls:
        delta["tool_calls"] = [
            {"index": n, "id": i, "function": {"name": name, "arguments": json.dumps(args)}}
            for n, (i, name, args) in enumerate(calls)
        ]
    chunk = {"choices": [{"index": 0, "delta": delta}]}
    return Reply(body=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())


def plain(body: dict[str, Any]) -> list[dict[str, Any]]:
    """The wire messages without cache markers (a marked text is one text part where it was a plain string)."""
    out = []
    for message in body["messages"]:
        content = message.get("content")
        if isinstance(content, list):
            parts = [{k: v for k, v in part.items() if k != "cache_control"} for part in content]
            content = parts[0]["text"] if len(parts) == 1 and parts[0]["type"] == "text" else parts
        out.append({**message, "content": content})
    return out


def todo(status_: str) -> dict[str, object]:
    return {"items": [{"content": "fix it", "status": status_}]}


@pytest.mark.parametrize("base_url", ["", "https://openrouter.ai/api/v1"])
async def test_each_request_of_a_turn_is_an_exact_prefix_of_the_next(
    monkeypatch: pytest.MonkeyPatch, workspace: Path, base_url: str
) -> None:
    # Bug caught: a changed todo list, a steered message, tool images or a retry rewrites something already sent.
    async def no_wait(seconds: float) -> None:
        pass

    monkeypatch.setattr(retry, "_sleep", no_wait)
    replies = [
        sse_reply(("t1", "todo", todo("pending"))),
        sse_reply(("r1", "read", {"path": "pic.png"}), ("t2", "todo", todo("in_progress"))),
        status(429, {"error": {"message": "slow down"}}, (("retry-after", "0"),)),
        sse_reply(("r2", "read", {"path": "a.txt"})),
        sse_reply(text="done"),
    ]
    steered = [None, Steered("use b", "use b")]

    async def steer(emit: object) -> Steered | None:
        return steered.pop(0) if steered else None

    with serve_openai(chat=replies) as fake:
        spec = ProviderSpec("fake", fake.url)
        client = OpenAIClient(spec, {})
        check = VisionCheck(None)
        model = "anthropic/claude-x" if base_url else "m1"
        check.set(model, True)
        provider = OpenAIProvider(client, ProviderSpec("fake", base_url or fake.url), model, 100_000)
        agent = make(workspace, provider, vision=check)
        await agent.run_turn("go", nothing, context=["be kind"], steer=steer)
        await client.aclose()
        bodies = fake.chats()

    assert len(bodies) == 5 and bodies[2] == bodies[3]  # the retried request is the same one
    for earlier, later in itertools.pairwise(bodies):
        assert later["tools"] == earlier["tools"]
        assert plain(later)[: len(earlier["messages"])] == plain(earlier)
    last = plain(bodies[-1])
    assert sum(NOTE_HEADER in str(m["content"]) and m["role"] != "tool" for m in last) == 2  # the list changed once
    assert "image_url" in str(last) and "use b" in str(last)
    markers = [json.dumps(body).count("cache_control") for body in bodies]
    assert all(2 <= n <= 4 for n in markers) if base_url else not any(markers)
    if base_url:  # the system prompt and the last message
        assert all("cache_control" in str(body["messages"][n]) for body in bodies for n in (0, -1))


async def test_each_request_marks_where_its_reusable_prefixes_end(workspace: Path) -> None:
    # Bug caught: no marker at the end of the previous request (a reply with many calls misses the cache), a marker on
    # a message without text, the history's own message marked, or a marked summary request.
    agent, provider = scripted(
        workspace,
        [read_call("c1"), read_call("c2"), FINAL, [TextDelta("sum"), Done(1, 1)]],
        compact_keep_turns=1,
    )

    await agent.run_turn("go", nothing)
    agent.history.append(Message("user", "next"))
    await agent.compact(nothing)

    marked = [[n for n, m in enumerate(request) if m.cache_end] for request, _ in provider.requests]
    # system, user, (assistant without text), result, ...
    assert marked == [[0, 1], [0, 1, 3], [0, 3, 5], []]
    assert not any(m.cache_end for m in agent.history)
