"""SessionHost: the turn pipeline, its claims and the queue, with no UI (a test client pumps the bus)."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest
from sdk.provider import Done, ProviderEvent, TextDelta
from sdk.tools.base import ToolContext

from engine import Agent
from engine.approval import Approver
from engine.events import Notice
from engine.host.events import TurnOutcome
from engine.host.session import SessionHost
from engine.instructions import config_dir
from engine.session import FileRecorder, SessionStore, sessions_root, workspace_dir
from engine.testing.fakes import FakeCatalog, Gate, ScriptedProvider
from engine.tools import default_tools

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
