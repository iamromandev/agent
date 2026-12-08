"""SessionHost: the turn pipeline, its claims and the queue, with no UI (a test client pumps the bus)."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest
from sdk.provider import Done, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from sdk.tools.base import ToolContext
from src import Agent
from src.approval import Approver
from src.events import Notice
from src.host.events import TurnOutcome
from src.host.session import SessionHost
from src.session import FileRecorder, SessionError, SessionStore, sessions_root, workspace_dir
from src.testing.fakes import FakeCatalog, Gate, ScriptedProvider
from src.tools import default_tools

REPLY = [TextDelta("ok"), Done(1, 1)]


class Client:
    """Draws nothing: it keeps every event, marks it handled, and can hold one kind of event to model a slow draw."""

    def __init__(self, host: SessionHost) -> None:
        self.host = host
        self.events: list[object] = []
        self.hold: type | None = None
        self.held = asyncio.Event()
        self.release = asyncio.Event()
        self.sub = host.bus.subscribe(queue_size=0)
        self.task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        while True:
            _, event = await self.sub.queue.get()
            self.events.append(event)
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


def _host(tmp_path: Path, script: list[list[ProviderEvent | Gate]], *, models: tuple[str, ...] = ("fake",)) -> SessionHost:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    root = ws.resolve()
    provider = ScriptedProvider(script)
    sessions = sessions_root(None)

    def factory(approver: Approver) -> Agent:
        return Agent(provider, default_tools(), approver, ToolContext(root, 5.0), 5, recorder=FileRecorder(workspace_dir(sessions, root), root))

    return SessionHost(
        factory,
        provider,
        root,
        window_cap=8192,
        store=SessionStore(sessions, root),
        recorder_factory=lambda: FileRecorder(workspace_dir(sessions, root), root),
        catalog=FakeCatalog(list(models)),
    )


@pytest.fixture
def made(tmp_path: Path):
    def build(script, **kw) -> tuple[SessionHost, Client]:
        host = _host(tmp_path, script, **kw)
        return host, Client(host)

    return build


async def test_new_session_is_refused_during_a_turn(made) -> None:
    gate = Gate()
    host, _ = made([[gate, *REPLY]])
    host.send("x")
    await asyncio.wait_for(gate.reached.wait(), 5)
    assert await host.new_session("/clear") == "busy — press Esc to interrupt, then /clear"
    gate.release.set()
    await host.idle()


# --- /rename and /fork (R1 to R9, R12, NFR1, NFR2) ----------------------------------------------

TODO_TURN = [
    [ToolCallEvent(ToolCall("t1", "todo", {"items": [{"content": "write tests", "status": "in_progress"}]})), Done(10, 5)],
    [TextDelta("ok"), Done(1, 1)],
]


def _session_file(host: SessionHost) -> Path:
    recorder = host.agent.recorder
    assert isinstance(recorder, FileRecorder)
    assert recorder.path is not None
    return recorder.path


def _titles(path: Path) -> list[str]:
    records = [json.loads(line) for line in path.read_text().splitlines()]
    return [r["title"] for r in records if r["type"] == "title"]


def _fork(host: SessionHost):
    """What the app does: hold the switch claim while the fork runs."""

    async def run():
        assert host.begin_switch()
        try:
            return await host.fork()
        finally:
            host.end_switch()

    return run()


async def test_rename_on_a_new_session_says_it_has_no_title_yet(made) -> None:
    host, _ = made([REPLY])
    assert host.rename("") == [("info", "This session has no title yet (usage: /rename <title>)")]
    assert host.rename("   ") == [("info", "This session has no title yet (usage: /rename <title>)")]


async def test_rename_sets_the_title_that_a_bare_rename_then_shows(made) -> None:
    host, _ = made([REPLY])
    assert host.rename("a bug") == [("info", 'Renamed this session to "a bug"')]
    assert host.rename("") == [("info", 'This session is titled "a bug" (usage: /rename <new title>)')]


async def test_bare_rename_shows_the_automatic_title_of_a_saved_session(made) -> None:
    host, _ = made([REPLY])
    host.send("why is test_capture failing")
    await host.idle()
    assert host.rename("") == [
        ("info", 'This session is titled "why is test_capture failing" (usage: /rename <new title>)')
    ]


async def test_rename_collapses_the_title_and_writes_it_after_the_messages(made) -> None:
    host, _ = made([REPLY])
    host.send("why is test_capture failing")
    await host.idle()

    assert host.rename("  fix   the\nbug  ") == [("info", 'Renamed this session to "fix the bug"')]

    assert host.title == "fix the bug"
    assert _titles(_session_file(host))[-1] == "fix the bug"


async def test_a_title_of_201_characters_is_refused_and_writes_nothing(made) -> None:
    host, _ = made([REPLY])
    host.send("why is test_capture failing")
    await host.idle()
    before = _session_file(host).read_bytes()

    assert host.rename("x" * 201) == [("warn", "/rename: a title may have at most 200 characters (got 201)")]

    assert _session_file(host).read_bytes() == before
    assert host.title == "why is test_capture failing"


async def test_a_title_of_200_characters_is_accepted(made) -> None:
    host, _ = made([REPLY])
    assert host.rename("x" * 200) == [("info", f'Renamed this session to "{"x" * 200}"')]


async def test_a_title_kept_before_the_first_message_is_the_one_saved(made) -> None:
    host, _ = made([REPLY])
    host.rename("empty plan work")
    host.send("hello")
    await host.idle()

    assert _titles(_session_file(host)) == ["empty plan work"]
    assert host.title == "empty plan work"


async def test_a_failed_title_write_gives_an_error_and_keeps_the_old_title(made, monkeypatch) -> None:
    host, _ = made([REPLY])
    host.send("why is test_capture failing")
    await host.idle()
    assert host.rename("a bug") == [("info", 'Renamed this session to "a bug"')]

    def broken(fd: int, data: object) -> int:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "write", broken)
    notices = host.rename("payment capture bug")
    monkeypatch.undo()

    assert len(notices) == 1 and notices[0][0] == "error"
    assert notices[0][1].startswith("Could not rename the session: ")
    assert "No space left on device" in notices[0][1]
    assert host.title == "a bug"
    assert _titles(_session_file(host))[-1] == "a bug"


async def test_new_session_clears_the_title_and_opening_a_session_sets_it(made) -> None:
    host, _ = made([REPLY])
    host.send("why is test_capture failing")
    await host.idle()
    host.rename("a bug")
    old_id = host.session_id

    assert await host.new_session() is None
    assert host.title is None

    loaded = host.store.load(old_id)
    opened = await host.open_session(loaded.info)
    assert opened.loaded is not None
    assert host.title == "a bug"


async def test_fork_on_a_new_session_says_there_is_nothing_to_fork(made) -> None:
    host, _ = made([REPLY])
    result = await _fork(host)
    assert result.loaded is None
    assert result.notices == [("info", "Nothing to fork: this session has no messages yet")]


async def test_fork_copies_the_history_todos_and_usage_into_a_new_live_session(made) -> None:
    host, _ = made(TODO_TURN)
    host.send("why is test_capture failing")
    await host.idle()
    host.rename("payment capture bug")
    original_id = host.session_id
    original = host.store.load(original_id)
    assert original.todos and original.usage.by_model  # the parts the copy must carry over

    result = await _fork(host)

    assert result.loaded is not None
    assert result.notices == [("info", 'Forked "payment capture bug" into a new session (3 messages)')]
    assert result.loaded.history == original.history
    assert result.loaded.todos == original.todos
    assert result.loaded.usage == original.usage
    assert host.session_id != original_id
    assert host.session_id == result.loaded.info.id
    assert host.title == "payment capture bug (fork)"
    # the live agent, not only the loaded copy: dropping any of these from the reset would break the fork
    assert host.agent.history == original.history
    assert host.agent.tool_meta == original.tool_meta
    assert host.agent.usage == original.usage
    assert host.agent.todos == original.todos
    assert host.agent.undo_log.peek() is None  # the copy has no turns of its own yet
    directory = _session_file(host).parent
    assert not (directory / f"{original_id}.lock").exists()  # the original's lock was released
    assert (directory / f"{host.session_id}.lock").exists()  # the copy's recorder holds its lock


async def test_fork_keeps_the_model_and_records_the_next_message_in_the_copy_only(made) -> None:
    host, _ = made([REPLY, [TextDelta("more"), Done(1, 1)]])
    host.send("why is test_capture failing")
    await host.idle()
    host.rename("payment capture bug")
    original_path = _session_file(host)
    original_bytes = original_path.read_bytes()
    model = host.model

    result = await _fork(host)
    assert result.loaded is not None
    host.send("one more")
    await host.idle()

    assert host.model == model
    assert original_path.read_bytes() == original_bytes
    fork_text = result.loaded.info.path.read_text()
    assert '"content":"one more"' in fork_text
    assert '"content":"one more"' not in original_path.read_text()


async def test_a_failed_fork_copy_gives_an_error_and_keeps_the_original_session(made, monkeypatch) -> None:
    host, _ = made([REPLY, REPLY])
    host.send("why is test_capture failing")
    await host.idle()
    original_id = host.session_id
    original_path = _session_file(host)
    before_bytes = original_path.read_bytes()
    before_names = sorted(p.name for p in original_path.parent.glob("*.jsonl"))

    def broken(src: object, dst: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "link", broken)
    result = await _fork(host)
    monkeypatch.undo()

    assert result.loaded is None
    assert result.notices == [
        ("error", "Could not fork the session: the new session could not be written: No space left on device")
    ]
    assert host.session_id == original_id
    assert host.title == "why is test_capture failing"
    assert [p.name for p in original_path.parent.iterdir() if p.name.startswith(".")] == []
    assert sorted(p.name for p in original_path.parent.glob("*.jsonl")) == before_names
    assert original_path.read_bytes() == before_bytes

    host.send("still here")  # the original session is still live and records into its own file
    await host.idle()
    assert '"content":"still here"' in original_path.read_text()


async def test_fork_while_a_turn_runs_is_refused_and_writes_nothing(made) -> None:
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


async def test_a_fork_that_cannot_be_loaded_discards_the_copy(made, monkeypatch) -> None:
    host, _ = made([REPLY, REPLY])
    host.send("why is test_capture failing")
    await host.idle()
    original_id = host.session_id
    original_path = _session_file(host)
    before_bytes = original_path.read_bytes()
    before_names = sorted(p.name for p in original_path.parent.glob("*.jsonl"))

    def broken(self: SessionHost, store: SessionStore, session_id: str) -> None:
        raise SessionError("boom load")

    monkeypatch.setattr(SessionHost, "_load_and_lock", broken)
    result = await _fork(host)
    monkeypatch.undo()

    assert result.loaded is None
    assert result.notices == [("error", "Could not fork the session: boom load")]
    assert host.session_id == original_id
    assert sorted(p.name for p in original_path.parent.glob("*.jsonl")) == before_names  # the copy was discarded
    assert original_path.read_bytes() == before_bytes

    host.send("still here")
    await host.idle()
    assert '"content":"still here"' in original_path.read_text()
