"""SessionHost: the turn pipeline, its claims and the queue, with no UI (a test client pumps the bus)."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest
from sdk.provider import Done, Image, Message, ProviderError, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from sdk.tools.base import ToolContext

from engine import Agent
from engine.approval import Approver
from engine.events import Notice, ToolFinished
from engine.hooks.config import HookEntry
from engine.hooks.runner import HookRun, Runner
from engine.hooks.setup import Hooks
from engine.host.events import QueueChanged, TurnOutcome, UserEntry
from engine.host.session import SessionHost
from engine.instructions import config_dir
from engine.provider.windows import Windows
from engine.session import FileRecorder, SessionStore, sessions_root, workspace_dir
from engine.testing.fakes import FakeCatalog, Gate, ScriptedProvider, exit_run, ok_run
from engine.testing.helpers import assert_calls_answered
from engine.tools import default_tools

REPLY = [TextDelta("ok"), Done(1, 1)]
READ = ToolCallEvent(ToolCall("c1", "read", {"path": "a.txt"}))


class Client:
    """Draws nothing: it keeps every event, marks it handled, and can hold one kind of event to model a slow draw."""

    def __init__(self, host: SessionHost) -> None:
        self.host = host
        self.events: list[object] = []
        self.hold: type | None = None
        self.held = asyncio.Event()
        self.release = asyncio.Event()
        self.on_event: Callable[[object], None] | None = None
        self.sub = host.bus.subscribe(queue_size=0)
        self.task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        while True:
            _, event = await self.sub.queue.get()
            self.events.append(event)
            if self.on_event is not None:
                self.on_event(event)
            if self.hold is not None and isinstance(event, self.hold):
                self.held.set()
                await self.release.wait()
            if isinstance(event, TurnOutcome):
                self.host.outcome_applied(event.ack)  # applied: the host may start the next job
            self.sub.queue.task_done()

    def outcomes(self) -> list[TurnOutcome]:
        return [e for e in self.events if isinstance(e, TurnOutcome)]

    def notices(self) -> list[str]:
        return [e.text for e in self.events if isinstance(e, Notice)]


def _host(
    tmp_path: Path,
    script: list[list[ProviderEvent | Gate]],
    *,
    models: tuple[str, ...] = ("fake",),
    max_steps: int = 5,
    prompt_hook: Runner | None = None,
) -> SessionHost:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    root = ws.resolve()
    provider = ScriptedProvider(script, context_window=8192)
    sessions = sessions_root(None)
    hooks = None
    if prompt_hook is not None:
        hooks = Hooks([HookEntry("UserPromptSubmit", "x", None, 5.0, "global")], [], prompt_hook, lambda: True, root)

    def factory(approver: Approver) -> Agent:
        recorder = FileRecorder(workspace_dir(sessions, root), root)
        return Agent(provider, default_tools(), approver, ToolContext(root, 5.0), max_steps, recorder=recorder, hooks=hooks)

    return SessionHost(
        factory,
        provider,
        root,
        windows=Windows(8192, True),
        store=SessionStore(sessions, root),
        recorder_factory=lambda: FileRecorder(workspace_dir(sessions, root), root),
        catalog=FakeCatalog(list(models)),
    )


@pytest.fixture
async def made(tmp_path: Path):
    clients: list[Client] = []

    def build(script, **kw) -> tuple[SessionHost, Client]:
        host = _host(tmp_path, script, **kw)
        clients.append(Client(host))
        return host, clients[-1]

    yield build
    for client in clients:  # a turn a failed test left at a gate must not hang the end of its loop
        client.host.bus.unsubscribe(client.sub)
        await client.host.aclose()


async def test_new_session_is_refused_during_a_turn(made) -> None:
    gate = Gate()
    host, _ = made([[gate, *REPLY]])
    host.send("x")
    await asyncio.wait_for(gate.reached.wait(), 5)
    assert await host.new_session("/clear") == "busy — press Esc to interrupt, then /clear"
    gate.release.set()
    await host.idle()


async def test_init_names_only_the_agents_md_chain_as_loaded_parents(made) -> None:
    host, _ = made([])
    (host.workspace / "CLAUDE.md").write_text("claude rules")
    config_dir().mkdir(parents=True, exist_ok=True)
    (config_dir() / "AGENTS.md").write_text("global rules")
    assert "already loaded" not in host.init_prompt()


def _session_file(host: SessionHost) -> Path:
    recorder = host.agent.recorder
    assert isinstance(recorder, FileRecorder)
    assert recorder.path is not None
    return recorder.path


async def test_a_title_of_201_characters_is_refused_and_writes_nothing(made) -> None:
    host, _ = made([REPLY])
    host.send("why is test_capture failing")
    await host.idle()
    before = _session_file(host).read_bytes()

    assert host.rename("x" * 201) == [("warn", "/rename: a title may have at most 200 characters (got 201)")]

    assert _session_file(host).read_bytes() == before
    assert host.title == "why is test_capture failing"


async def test_fork_is_refused_while_a_turn_runs_and_a_failed_copy_keeps_the_original_session(made, monkeypatch) -> None:
    host, _ = made([REPLY])
    host.send("why is test_capture failing")
    await host.idle()
    original_id = host.session_id
    original_path = _session_file(host)
    before_bytes = original_path.read_bytes()
    before_names = sorted(p.name for p in original_path.parent.glob("*.jsonl"))

    with host.hold_claim_for_test("turn"):
        expected = host.busy_text("/fork")
        result = await host.fork()

    assert result.loaded is None
    assert result.notices == [("warn", expected)]
    assert host.session_id == original_id
    assert sorted(p.name for p in original_path.parent.glob("*.jsonl")) == before_names
    assert original_path.read_bytes() == before_bytes

    def broken(src: object, dst: object) -> None:
        raise OSError(28, "No space left on device")

    assert host.begin_switch()  # what the app does: hold the switch claim while the fork runs
    try:
        monkeypatch.setattr(os, "link", broken)
        result = await host.fork()
    finally:
        monkeypatch.undo()
        host.end_switch()

    assert result.loaded is None
    assert result.notices == [
        ("error", "Could not fork the session: the new session could not be written: No space left on device")
    ]
    assert host.session_id == original_id and host.title == "why is test_capture failing"
    assert [p.name for p in original_path.parent.iterdir() if p.name.startswith(".")] == []
    assert sorted(p.name for p in original_path.parent.glob("*.jsonl")) == before_names
    assert original_path.read_bytes() == before_bytes
    host.send("still here")  # the original session is still live and records into its own file
    await host.idle()
    assert '"content":"still here"' in original_path.read_text()


async def test_a_client_job_claim_refuses_messages_with_its_text_shows_in_the_snapshot_and_ends_as_a_workflow_outcome(made) -> None:
    from engine.server.snapshot import snapshot

    host, client = made([REPLY])
    host.begin_workflow()
    assert host.turn_active and host.workflow_active
    assert snapshot(host, seq=0, redact=str).claims.workflow_active
    result = host.send("hello")
    assert (result.status, result.reason) == ("refused", "a /tasks apply is running")
    host.end_turn()
    await host.idle()
    await asyncio.sleep(0)
    assert [o.kind for o in client.outcomes()] == ["workflow"]
    assert not host.turn_active and not host.workflow_active
    assert not snapshot(host, seq=0, redact=str).claims.workflow_active
    assert host.send("hello").status == "started"
    await host.idle()


# steering: a message sent while a turn runs


class PromptHook:
    """A UserPromptSubmit hook that spawns nothing: it blocks a prompt with "bad" in it, stops at `gate` for one with
    "slow", and adds context to every other."""

    def __init__(self) -> None:
        self.gate = Gate()

    async def run(
        self, command: str, stdin: bytes, timeout: float, env_extra: Mapping[str, str], *, event: str = ""
    ) -> HookRun:
        prompt = json.loads(stdin)["prompt"]
        if "bad" in prompt:
            return exit_run(2, "no bad words")
        if "slow" in prompt:
            self.gate.reached.set()
            await self.gate.release.wait()
        return ok_run(json.dumps({"context": f"the hook saw {prompt.split()[0]}"}))


def _requests(host: SessionHost) -> list[list[Message]]:
    provider = host.agent.provider
    assert isinstance(provider, ScriptedProvider)
    return [messages for messages, _ in provider.requests]


def _typed(messages: list[Message]) -> list[str]:
    return [m.content for m in messages if m.role == "user"]


async def _reached(gate: Gate) -> None:
    await asyncio.wait_for(gate.reached.wait(), 5)


async def test_messages_sent_mid_turn_join_the_next_request_as_one_with_their_file_and_hook_context(made) -> None:
    # Bug caught: only one of them is sent, a mention or a hook is skipped on this path, or the entry is drawn above
    # the call it came after.
    gate = Gate()
    host, client = made([[READ, gate, Done(1, 1)], REPLY], prompt_hook=PromptHook())
    (host.workspace / "a.txt").write_text("the file's text\n")
    host.send("go")
    await _reached(gate)
    host.send("look at @a.txt")
    host.send("then stop")
    gate.release.set()
    await host.idle()

    assert len(_requests(host)) == 2
    last = _requests(host)[1]
    assert_calls_answered(last)
    first, steered = _typed(last)
    assert first == "go" and steered.startswith("look at @a.txt\n\nthen stop") and "the file's text" in steered
    assert last[-1].content == steered and "the hook saw look" in last[-2].content
    drawn = [e for e in client.events if isinstance(e, QueueChanged | UserEntry | ToolFinished)][-3:]
    assert isinstance(drawn[0], ToolFinished)
    assert drawn[1:] == [QueueChanged(()), UserEntry("look at @a.txt\n\nthen stop", None, "local")]
    assert [o.restores for o in client.outcomes()] == [()]


@pytest.mark.parametrize("end", ["done", "error", "step_limit", "interrupted"])
async def test_a_message_the_turn_never_takes_starts_the_next_turn_or_goes_back(made, end: str) -> None:
    # Bug caught: a message added to a turn that makes no further request, so the model never answers it; or one that
    # was blocked earlier in the turn comes back after it, out of the order they were sent in.
    blocked, gate = Gate(), Gate()
    last = {"done": REPLY, "error": [ProviderError("no such model")]}.get(end, [READ, Done(1, 1)])
    script = [[READ, blocked, Done(1, 1)], [gate, *last], REPLY]
    host, client = made(script, max_steps=2 if end == "step_limit" else 5, prompt_hook=PromptHook())
    host.send("go")
    await _reached(blocked)
    host.send("bad idea")
    blocked.release.set()
    await _reached(gate)
    host.send("late")
    if end == "interrupted":
        host.interrupt()
    gate.release.set()
    await host.idle()

    outcome = client.outcomes()[0]
    assert (outcome.status, outcome.continued) == (end, end == "done")
    back = ["bad idea"] if end == "done" else ["bad idea", "late"]
    assert outcome.restores == tuple(("local", text) for text in back)
    assert _typed(host.agent.history) == (["go", "late"] if end == "done" else ["go"])


async def test_a_message_sent_while_another_is_prepared_waits_for_the_request_after_it(made) -> None:
    # Bug caught: taking the whole queue once the first is ready, so the one sent meanwhile is lost.
    gate, hook = Gate(), PromptHook()
    again = ToolCallEvent(ToolCall("c2", "read", {"path": "a.txt"}))
    host, client = made([[READ, gate, Done(1, 1)], [again, Done(1, 1)], REPLY], prompt_hook=hook)
    host.send("go")
    await _reached(gate)
    host.send("slow down")
    gate.release.set()
    await _reached(hook.gate)
    host.send("hurry")
    hook.gate.release.set()
    await host.idle()

    assert [_typed(r) for r in _requests(host)] == [["go"], ["go", "slow down"], ["go", "slow down", "hurry"]]
    assert [len(e.entries) for e in client.events if isinstance(e, QueueChanged)] == [1, 2, 1, 0]


@pytest.mark.parametrize("when", ["preparing", "delivered"])
async def test_esc_around_a_delivery_leaves_the_text_in_the_box_or_in_the_history(made, when: str) -> None:
    # Bug caught: an await between taking the message off the queue and recording it: an Esc there loses the text.
    gate, hook = Gate(), PromptHook()
    host, client = made([[READ, gate, Done(1, 1)], [Gate()]], prompt_hook=hook)
    returned: list[int] = []

    async def none(turn: int) -> tuple[list[Image], list[str]]:
        return [], []

    host.register_client("local", attachments=none, attachments_back=returned.append)
    host.send("go")
    await _reached(gate)
    host.send("slow down" if when == "preparing" else "hurry")
    if when == "delivered":
        client.on_event = lambda event: host.interrupt() if event == UserEntry("hurry", None, "local") else None
    gate.release.set()
    if when == "preparing":
        await _reached(hook.gate)
        host.interrupt()
    await asyncio.wait_for(host.idle(), 5)

    outcome = client.outcomes()[0]
    assert outcome.status == "interrupted" and not host.queue
    if when == "preparing":
        assert outcome.restores == (("local", "slow down"),) and _typed(host.agent.history) == ["go"] and returned == [1]
    else:
        assert outcome.restores == () and _typed(host.agent.history) == ["go", "hurry"] and returned == []


async def test_a_message_sent_during_init_or_compact_waits_for_its_end(made) -> None:
    # Bug caught: a message joins the `/init` turn, whose prompt is the app's own.
    gate, summary = Gate(), Gate()
    host, _ = made([[READ, gate, Done(1, 1)], REPLY, REPLY, REPLY, [summary, *REPLY], REPLY])
    host.send("the init prompt", init=True)
    await _reached(gate)
    host.send("after init")
    gate.release.set()
    await host.idle()

    assert [_typed(r) for r in _requests(host)[1:]] == [["the init prompt"], ["the init prompt", "after init"]]
    host.send("one more")
    await host.idle()
    assert host.compact().status == "started"
    await _reached(summary)
    host.send("after compact")
    summary.release.set()
    await host.idle()
    assert _typed(_requests(host)[-1])[-1] == "after compact" and not host.queue


@pytest.mark.parametrize("fails, another", [("blocked", True), ("error", False)])
async def test_a_message_that_cannot_be_prepared_goes_back_to_its_sender_when_the_turn_ends(
    made, fails: str, another: bool
) -> None:
    # Bug caught: the text is lost when a queued message starts the next turn, is merged into that turn, stops the
    # running one, or goes back to another client.
    first, second = Gate(), Gate()
    host, client = made([[READ, first, Done(1, 1)], [second, *REPLY], REPLY], prompt_hook=PromptHook())
    returned: list[int] = []

    async def unreadable(turn: int) -> tuple[list[Image], list[str]]:
        if fails == "error":
            raise RuntimeError("the clipboard [broke]")
        return [], []

    host.register_client("B", attachments=unreadable, attachments_back=returned.append)
    host.send("go", client="A")
    await _reached(first)
    host.send("bad idea" if fails == "blocked" else "fine", client="B")
    first.release.set()
    await _reached(second)
    assert any(("no bad words" if fails == "blocked" else "the clipboard") in n for n in client.notices())
    assert _typed(_requests(host)[1]) == ["go"] and not host.queue and returned == [1]
    if another:
        host.send("later", client="A")
    second.release.set()
    await host.idle()

    text = "bad idea" if fails == "blocked" else "fine"
    outcome = client.outcomes()[0]
    assert (outcome.status, outcome.continued) == ("done", another)
    assert outcome.restore_for("B") == text and outcome.restore_for("A") is None and outcome.queue_restore == text
    assert _typed(host.agent.history) == (["go", "later"] if another else ["go"])
    assert [o.restores for o in client.outcomes()[1:]] == ([()] if another else [])
