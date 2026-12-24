"""A reasoning model's reasoning is sent back to it, unchanged, only while the request before it is unchanged, and
is never shown or saved. The real provider and loop against the fake server."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from sdk.provider import Done, Message, Reasoning, TextDelta, Thinking, ToolSpec

from engine import retry
from engine.client.openai import OpenAIClient
from engine.compaction import SUMMARY_PREFIX
from engine.events import AgentEvent, Notice, Phase, TurnEnded
from engine.export.document import build_document
from engine.hooks.config import DEFAULT_TIMEOUT, HookEntry
from engine.hooks.setup import Hooks
from engine.mode import Mode
from engine.provider.config import ModelOverride, ProviderSpec
from engine.provider.openai import OpenAIProvider
from engine.session import FileRecorder
from engine.session.paths import workspace_dir
from engine.session.timeline import MessageEntry
from engine.testing.fakes import FakeRunner, Gate, ScriptedProvider, ok_run
from engine.todo import NOTE_HEADER, TodoItem
from tests.export.test_document import info, timeline
from tests.fixtures.openai_server import Reply, serve_openai, status
from tests.test_request_notes import make, nothing

ROUTER, GATEWAY = "https://openrouter.ai/api/v1", "https://gateway.test/v1"
PIECES = [
    {"type": "reasoning.text", "text": "let me ", "index": 0},
    {"type": "reasoning.text", "text": "look", "signature": "sig-1", "index": 0},
]


def reply(*deltas: dict[str, Any], **kwargs: Any) -> Reply:
    body = b"".join(
        b"data: " + json.dumps({"choices": [{"index": 0, "delta": delta}]}).encode() + b"\n\n" for delta in deltas
    )
    return Reply(body=body if kwargs else body + b"data: [DONE]\n\n", **kwargs)


def think(*pieces: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"reasoning_details": [piece]} for piece in pieces]


def read(call_id: str, path: str = "a.txt") -> dict[str, Any]:
    function = {"name": "read", "arguments": json.dumps({"path": path})}
    return {"tool_calls": [{"index": 0, "id": call_id, "function": function}]}


def sent_back(body: dict[str, Any]) -> list[Any]:
    """The reasoning of each assistant message of a request that carries some, in order."""
    fields = ("reasoning_details", "reasoning_content", "reasoning")
    return [m[f] for m in body["messages"] if m["role"] == "assistant" for f in fields if f in m]


def provider_for(
    url: str, base_url: str = ROUTER, setting: bool | None = None, key: str = "", model: str = "m1"
) -> OpenAIProvider:
    client = OpenAIClient(ProviderSpec("fake", url, key_env="FAKE_KEY" if key else None), {"FAKE_KEY": key})
    models = {name: ModelOverride(reasoning=setting) for name in (model, "m2")}
    return OpenAIProvider(client, ProviderSpec("fake", base_url, models=models), model, 100_000)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.txt").write_text("a long line of text\n" * 20)
    return root.resolve()


async def test_reasoning_goes_back_unchanged_where_it_should(workspace: Path) -> None:
    # Bug caught: pieces are reordered, merged or lose their signature, a todo note or a moved cache marker drops valid
    # reasoning, or a server that did not ask for the field gets it.
    cases: list[tuple[str, bool | None, str, bool]] = [  # base URL, `reasoning` setting, field, sent back
        (ROUTER, None, "reasoning_details", True),
        (ROUTER, False, "reasoning_details", False),
        (ROUTER, None, "reasoning_content", False),
        (GATEWAY, None, "reasoning_content", False),
        (GATEWAY, None, "reasoning_details", False),
        (GATEWAY, True, "reasoning_content", True),
        (GATEWAY, True, "reasoning", True),
    ]
    todo = {"name": "todo", "arguments": json.dumps({"items": [{"content": "fix it", "status": "in_progress"}]})}
    for base_url, setting, name, back in cases:
        if name == "reasoning_details":
            deltas, value = think(*PIECES), PIECES
        else:
            deltas, value = [{name: "let me "}, {name: "look"}], "let me look"
        chat = [
            reply(*deltas, {"tool_calls": [{"index": 0, "id": "t1", "function": todo}]}),
            reply(*deltas, read("r1")),
            reply({"content": "done"}),
        ]
        with serve_openai(chat=chat) as fake:
            model = "anthropic/claude-x" if base_url == ROUTER else "m1"  # Claude: with cache markers that move
            agent = make(workspace, provider_for(fake.url, base_url, setting, model=model))
            agent.todo_base = (TodoItem("fix it", "pending"),)
            await agent.run_turn("go", nothing)
            bodies = fake.chats()

        expected = [[], [value], [value, value]] if back else [[], [], []]
        assert [sent_back(body) for body in bodies] == expected, (base_url, setting, name)


async def test_reasoning_is_dropped_once_something_before_it_changed_and_newer_is_kept(workspace: Path) -> None:
    # Bug caught: reasoning is returned after a mode change or a pruned result (a Claude model answers 400), or one
    # change also drops the reasoning made after it.
    first, second, third = ({**PIECES[1], "signature": f"sig-{n}"} for n in (1, 2, 3))
    chat = [
        reply(*think(first), read("r1")),
        reply({"content": "one"}),
        reply(*think(second), {"content": "two"}),
        reply(*think(third), {"content": "three"}),
        reply({"content": "four"}),
        status(400, {"error": {"message": "no summary"}}),
        reply({"content": "five"}),
    ]
    with serve_openai(chat=chat) as fake:
        agent = make(workspace, provider_for(fake.url), compact_keep_turns=2)
        await agent.run_turn("one", nothing)
        await agent.run_turn("two", nothing)
        agent.set_mode(Mode.PLAN)
        await agent.run_turn("three", nothing)
        await agent.run_turn("four", nothing)
        await agent.compact(nothing)  # prunes `one`'s result; the summary fails
        await agent.run_turn("five", nothing)
        bodies = fake.chats()

    assert sent_back(bodies[2]) == [[first]]
    assert sent_back(bodies[3]) == []  # the mode changed the system prompt
    assert sent_back(bodies[4]) == [[third]]
    assert "[output pruned" in json.dumps(bodies[-1]) and sent_back(bodies[-1]) == []

    # Plain text carries no signature: it goes back after the same change.
    with serve_openai(chat=[reply({"reasoning_content": "mine"}, {"content": "one"}), reply({"content": "two"})]) as fake:
        agent = make(workspace, provider_for(fake.url, GATEWAY, True))
        await agent.run_turn("one", nothing)
        agent.set_mode(Mode.PLAN)
        await agent.run_turn("two", nothing)
        assert sent_back(fake.chats()[1]) == ["mine"]

    # The same messages with other tools are another request: signed pieces stay out.
    spec = ToolSpec("read", "Read a file", {"type": "object"})
    with serve_openai(chat=[reply(*think(first), {"content": "one"}), *[reply({"content": "ok"})] * 2]) as fake:
        provider = provider_for(fake.url)
        asked = [Message("system", "s"), Message("user", "one")]
        done = [event async for event in provider.stream(asked, [spec])][-1]
        assert isinstance(done, Done)
        history = [*asked, Message("assistant", "one", reasoning=done.reasoning), Message("user", "two")]
        for tools in ([spec], []):
            async for _ in provider.stream(history, tools):
                pass
        assert [sent_back(body) for body in fake.chats()[1:]] == [[[first]], []]


async def test_reasoning_does_not_outlive_a_switch_and_undo_redo_and_resume_stay_valid(workspace: Path) -> None:
    # Bug caught: a switch leaves the reasoning in the history (and switching back returns it), /redo gives one model
    # the reasoning of another, /undo leaves it behind, or a resumed session can't ask.
    text = {"reasoning_content": "mine"}
    chat = [reply(text, {"content": "ok"}) for _ in range(2)] + [reply({"content": "ok"}) for _ in range(6)]
    with serve_openai(chat=chat) as fake:
        provider = provider_for(fake.url, GATEWAY, True)
        agent = make(workspace, provider)

        def switch(model: str) -> None:
            provider.switch(model, 100_000)
            agent.model_switched(model, 100_000)

        await agent.run_turn("one", nothing)
        switch("m2")
        switch("m1")
        await agent.run_turn("two", nothing)  # a reply with reasoning again
        await agent.run_turn("three", nothing)
        await agent.undo(nothing)
        await agent.undo(nothing)
        await agent.run_turn("four", nothing)
        agent.reset(recorder=agent.recorder, history=[Message(m.role, m.content) for m in agent.history])
        await agent.run_turn("resumed", nothing)
        bodies = fake.chats()

    assert [sent_back(body) for body in bodies] == [[], [], ["mine"], [], []]


async def test_redo_returns_reasoning_to_its_own_model_only(workspace: Path) -> None:
    # Bug caught: the redo stack still holds the reasoning after a switch and it goes to the new model.
    text = {"reasoning_content": "mine"}
    with serve_openai(chat=[reply(text, {"content": "ok"}), reply({"content": "ok"})]) as fake:
        provider = provider_for(fake.url, GATEWAY, True)
        agent = make(workspace, provider)
        await agent.run_turn("one", nothing)
        await agent.undo(nothing)
        provider.switch("m2", 100_000)
        agent.model_switched("m2", 100_000)
        await agent.redo(nothing)
        await agent.run_turn("two", nothing)
        bodies = fake.chats()

    assert agent.history[1].content == "ok" and sent_back(bodies[1]) == []


async def test_a_switch_while_a_reply_is_in_flight_keeps_none_of_its_reasoning(workspace: Path) -> None:
    # Bug caught: a reply that began before the daemon switched the model keeps its reasoning in the new history.
    gate = Gate()
    reasoning = Reasoning("reasoning_content", "old", "fake/m1", "")
    provider = ScriptedProvider([[Thinking(), gate, TextDelta("ok"), Done(1, 1, reasoning=reasoning)]])
    agent = make(workspace, provider)

    turn = asyncio.create_task(agent.run_turn("go", nothing))
    await gate.reached.wait()
    agent.model_switched("other", 100_000)
    gate.release.set()
    await turn

    assert agent.history[-1].content == "ok" and agent.history[-1].reasoning is None


async def test_a_failed_or_interrupted_attempts_reasoning_is_never_sent(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    # Bug caught: a dropped attempt's pieces are joined to the retried reply's, a drop after reasoning isn't retried,
    # or Esc while the model thinks leaves a message or a note behind.
    async def no_wait(seconds: float) -> None:
        pass

    monkeypatch.setattr(retry, "_sleep", no_wait)
    lost, kept = ({**PIECES[1], "signature": s} for s in ("lost", "kept"))
    chat = [
        reply(*think(lost), drop=True),
        reply(*think(kept), read("r1")),
        reply({"content": "done"}),
        reply(*think(lost), hang=True),
        reply({"content": "after"}),
    ]
    with serve_openai(chat=chat) as fake:
        agent = make(workspace, provider_for(fake.url))
        agent.todo_base = (TodoItem("fix it", "pending"),)
        await agent.run_turn("go", nothing)
        thinking = asyncio.Event()

        def watch(event: AgentEvent) -> None:
            if isinstance(event, Phase) and event.detail == "thinking":
                thinking.set()

        turn = asyncio.create_task(agent.run_turn("stop", watch))
        async with asyncio.timeout(5):  # only so that a missing status fails instead of hanging
            await thinking.wait()
        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn
        await agent.run_turn("again", nothing)
        bodies = fake.chats()

    assert sent_back(bodies[2]) == [[kept]] and sent_back(bodies[-1]) == [[kept]]
    assert "lost" not in json.dumps(bodies)
    since_esc = [m["content"] for m in bodies[-1]["messages"]]
    assert json.dumps(since_esc[since_esc.index("stop") :]).count(NOTE_HEADER.split("\n")[0]) == 1


async def test_reasoning_is_in_nothing_that_is_shown_or_saved(tmp_path: Path, workspace: Path) -> None:
    # Bug caught: the reasoning, or the key a server echoes in it, reaches the session file, an export, an event, a
    # hook's input or a repr; or it is scrubbed and so no longer valid.
    key = "sk-live-0123456789abcdef"
    piece = {"type": "reasoning.text", "text": f"MARKER {key}", "signature": "s"}
    chat = [reply(*think(piece), read("r1")), reply(*think(piece), {"content": "done"})]
    folder = tmp_path / "sessions"
    recorder = FileRecorder(workspace_dir(folder, workspace), workspace)
    runner = FakeRunner([ok_run(), ok_run(), ok_run()])
    hooks = Hooks([HookEntry(event, "*", "h", DEFAULT_TIMEOUT, "global") for event in ("PostToolUse", "Stop")], [], runner, lambda: True, workspace)
    events: list[AgentEvent] = []
    with serve_openai(chat=chat) as fake:
        provider = provider_for(fake.url, key=key)
        agent = make(workspace, provider, recorder=recorder, hooks=hooks)
        await agent.run_turn("go", events.append)
        bodies = fake.chats()
    agent.close()

    assert sent_back(bodies[1]) == [[piece]]  # unchanged: valid only as the server sent it
    saved = "".join(p.read_text() for p in folder.rglob("*.jsonl"))
    exported = repr(build_document(info(), timeline(*(MessageEntry(m, None) for m in agent.history)), False, lambda text: text))
    shown = repr([events, agent.history, runner.calls, [m.reasoning for m in agent.history]])
    assert "done" in saved and "done" in exported and runner.calls
    for text in (saved, exported, shown):
        assert "MARKER" not in text and key not in text


async def test_the_status_says_thinking_and_a_reply_of_only_reasoning_is_empty(workspace: Path) -> None:
    # Bug caught: the status stays on "waiting", "thinking" follows the text, or a reply with only reasoning is kept as
    # something to send back.
    chat = [
        reply(*think(*PIECES), {"content": "hi"}),
        reply(*think(*PIECES)),
        reply({"content": "next"}),
        reply({"content": "late"}, *think(*PIECES)),
    ]
    events: list[AgentEvent] = []
    with serve_openai(chat=chat) as fake:
        agent = make(workspace, provider_for(fake.url))
        await agent.run_turn("one", events.append)
        assert [(e.kind, e.detail) for e in events if isinstance(e, Phase)] == [
            ("waiting", ""),
            ("waiting", "thinking"),
            ("writing", ""),
        ]
        events.clear()
        await agent.run_turn("two", events.append)
        await agent.run_turn("three", nothing)
        bodies = fake.chats()
        late: list[AgentEvent] = []
        await agent.run_turn("four", late.append)

    assert [(e.kind, e.detail) for e in late if isinstance(e, Phase)] == [("waiting", ""), ("writing", "")]
    assert [e for e in events if isinstance(e, TurnEnded | Notice)] == [TurnEnded("done")]
    assert agent.history[3] == Message("assistant", "") and agent.history[3].reasoning is None
    assert sent_back(bodies[-1]) == [PIECES]


async def test_redo_returns_signed_reasoning_and_a_summary_drops_it(workspace: Path) -> None:
    # Bug caught: /redo restores a reply without its pieces, or after a summary pieces signed for the old history go
    # back (a Claude model answers 400).
    first, second, third = ({**PIECES[1], "signature": f"sig-{n}"} for n in (1, 2, 3))
    chat = [
        reply(*think(first), {"content": "one"}),
        reply(*think(second), {"content": "two"}),
        reply({"content": "the summary"}),
        reply(*think(third), {"content": "three"}),
        reply({"content": "four"}),
    ]
    with serve_openai(chat=chat) as fake:
        agent = make(workspace, provider_for(fake.url), compact_keep_turns=1)
        await agent.run_turn("one", nothing)
        await agent.undo(nothing)
        await agent.redo(nothing)
        await agent.run_turn("two", nothing)
        await agent.compact(nothing)
        await agent.run_turn("three", nothing)
        await agent.run_turn("four", nothing)
        bodies = fake.chats()

    assert sent_back(bodies[1]) == [[first]]
    assert agent.history[0].content == SUMMARY_PREFIX + "the summary"
    assert sent_back(bodies[3]) == []  # `one` is folded away, and `two`'s pieces answered the old history
    assert sent_back(bodies[4]) == [[third]]


async def test_reasoning_that_cannot_be_encoded_is_joined_or_not_kept() -> None:
    # Bug caught: a surrogate in the reasoning makes every later request fail to encode.
    halves = [{"reasoning_content": "a \ud83d"}, {"reasoning_content": "\ude00"}]
    cases: list[tuple[list[dict[str, Any]], Any]] = [
        (halves, "a \U0001f600"),
        ([{"reasoning_content": "a \ud83d"}], None),
        (think({"type": "reasoning.text", "text": "\ud83d"}, {"type": "reasoning.text", "text": "\ude00"}), None),
    ]
    for deltas, kept in cases:
        with serve_openai(chat=[reply(*deltas, {"content": "ok"})]) as fake:
            events = [event async for event in provider_for(fake.url, GATEWAY, True).stream([Message("user", "go")], [])]
        done = events[-1]
        assert isinstance(done, Done)
        assert (done.reasoning.value if done.reasoning else None) == kept, deltas
