"""`agent --shared`: the app on a `RemotePort` to a daemon running in the test (AC5, AC7, AC12, AC14)."""

from __future__ import annotations

import asyncio
import contextlib
import os
import shlex
import signal
import sys
import tempfile
from pathlib import Path

import pytest
from engine.testing.daemon import data_home, serve
from engine.testing.fakes import Gate
from sdk.provider import Done, TextDelta, ToolCall, ToolCallEvent
from textual.widgets import Static

from src.ui import StartChoice
from src.ui.app import AgentApp
from src.ui.remote import NOT_SHARED, Reconnected, RemotePort
from src.ui.screens.usage import UsageScreen
from src.ui.widgets.chat_input import ChatInput
from src.ui.widgets.find_bar import FindBar
from src.ui.widgets.queue_panel import QueuePanel
from src.ui.widgets.status import StatusBar
from src.ui.widgets.transcript import NoticeEntry, UserEntry
from tests.ui.conftest import type_and_send, until

__all__ = ["data_home", "serve"]

REPLY = [TextDelta("ok"), Done(1, 1)]


def notices(app: AgentApp) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


async def _open(app: AgentApp, pilot) -> str:
    port = app.port
    assert isinstance(port, RemotePort)
    await until(pilot, lambda: bool(port.session_id) and not port.switching)
    return port.session_id


async def test_esc_interrupts_the_daemons_turn(serve) -> None:
    gate = Gate()
    served = await serve([[gate, *REPLY]])
    app = AgentApp(RemotePort(served.socket, served.workspace, client_id="A"))
    async with app.run_test() as pilot:
        session_id = await _open(app, pilot)
        await type_and_send(pilot, "slow")
        await asyncio.wait_for(gate.reached.wait(), 5)
        await pilot.press("escape")
        host = served.daemon.host(session_id)
        await until(pilot, lambda: not host.turn_active)
        await until(pilot, lambda: any("interrupted" in t for t in notices(app)))
        await pilot.press("ctrl+f")
        assert app.query_one(FindBar).display
        assert isinstance(app.port, RemotePort)
        await app._on_port_event(Reconnected(await app.port.switch_to(session_id)))  # the daemon's redraw
        assert not app.query_one(FindBar).display


async def _exited(app: AgentApp) -> None:
    async def wait() -> None:
        while app.return_code is None:
            await asyncio.sleep(0.01)

    await asyncio.wait_for(wait(), 5)


async def test_a_signal_quits_a_shared_client_and_leaves_no_editor_file_or_stopped_turn(
    serve, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: with no handler the signal kills `--shared` with the editor open, and its temp file stays (R12).
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    child = "import os, signal; os.kill(os.getppid(), signal.SIGHUP)"
    monkeypatch.setenv("VISUAL", shlex.join([sys.executable, "-c", child]))
    gate = Gate()
    served = await serve([[gate, *REPLY]])
    # A handler of this test stands where the default would kill the whole run.
    heard: list[int] = []
    before = {s: signal.signal(s, lambda n, _: heard.append(n)) for s in (signal.SIGTERM, signal.SIGHUP)}
    try:
        mine = {s: signal.getsignal(s) for s in before}
        app = AgentApp(RemotePort(served.socket, served.workspace, client_id="A"))
        async with app.run_test() as pilot:
            session_id = await _open(app, pilot)
            await type_and_send(pilot, "slow")
            await asyncio.wait_for(gate.reached.wait(), 5)
            os.kill(os.getpid(), signal.SIGTERM)
            await _exited(app)
        host = served.daemon.host(session_id)
        assert app.return_code == 128 + signal.SIGTERM and host.turn_active
        gate.release.set()

        app = AgentApp(RemotePort(served.socket, served.workspace, client_id="B"))
        app.suspend = contextlib.nullcontext  # ty: ignore[invalid-assignment]
        async with app.run_test() as pilot:
            await _open(app, pilot)
            await pilot.press("ctrl+g")
            await _exited(app)
        assert app.return_code == 128 + signal.SIGHUP
        assert list(scratch.iterdir()) == [] and heard == []
        assert {s: signal.getsignal(s) for s in before} == mine
    finally:
        for sig, previous in before.items():
            signal.signal(sig, previous)


async def test_an_image_paste_is_refused(serve) -> None:
    served = await serve()
    app = AgentApp(RemotePort(served.socket, served.workspace, client_id="A"))
    async with app.run_test() as pilot:
        await _open(app, pilot)
        app.query_one(ChatInput).post_message(ChatInput.PasteImage())
        await until(pilot, lambda: any("pasting images" in t and NOT_SHARED in t for t in notices(app)))


async def test_an_ask_that_arrives_while_quitting_is_left_for_the_other_clients(serve) -> None:
    from engine.approval import ApprovalRequest
    from engine.host.asks import AskEvent

    served = await serve()
    app = AgentApp(RemotePort(served.socket, served.workspace, client_id="A"))
    answered: list[str] = []
    async with app.run_test() as pilot:
        await _open(app, pilot)
        app.port.answer = lambda ask_id, answer: answered.append(ask_id) or "ok"  # ty: ignore[invalid-assignment]
        app._shutting_down = True
        app._on_ask(AskEvent("ASK1", "approval", ApprovalRequest("bash", "bash", None, True)))
        app._shutting_down = False
    assert answered == []


async def test_memory_is_listed_and_answered_in_shared_mode_only_when_the_daemon_has_it(serve, monkeypatch) -> None:
    # Bug caught: `/memory` always listed and intercepted with --shared, shadowing the daemon's custom `memory` command
    # (or answering from a daemon that has no memory).
    def custom(ws) -> None:
        (ws / ".agent" / "commands").mkdir(parents=True)
        (ws / ".agent" / "commands" / "memory.md").write_text("Say hi")

    monkeypatch.setenv("AGENT_MEMORY_SHARE", "0")
    served = await serve([REPLY], setup=custom)
    app = AgentApp(RemotePort(served.socket, served.workspace, client_id="A"))
    async with app.run_test() as pilot:
        await _open(app, pilot)
        await until(pilot, lambda: "memory" in app.commands.by_name)
        assert not app._memory_listed() and "/memory saved memories" not in app._help()
        await type_and_send(pilot, "/memory")
        await until(pilot, lambda: bool(served.provider.requests))  # the custom command ran as a prompt
        assert not any("memory is off" in t for t in notices(app))


READ = ToolCallEvent(ToolCall("c1", "read", {"path": "a.txt"}))


def _entries(app: AgentApp) -> list[str]:
    """The conversation as drawn: the text of each user entry, the kind of the others (notices left out)."""
    shown = [e for e in app.query("#transcript > *") if not isinstance(e, NoticeEntry)]
    return [e.text if isinstance(e, UserEntry) else type(e).__name__ for e in shown]


async def test_a_message_sent_mid_turn_is_drawn_and_undone_the_same_in_both_clients(serve) -> None:
    # Bug caught: another client starts a turn of its own at the steered entry, so `/undo` leaves half of the turn there.
    gate = Gate()
    served = await serve([[READ, gate, Done(1, 1)], REPLY])
    served.provider.switch("fake", 100_000)
    a = AgentApp(RemotePort(served.socket, served.workspace, client_id="A"))
    async with a.run_test() as pilot_a:
        session_id = await _open(a, pilot_a)
        b = AgentApp(RemotePort(served.socket, served.workspace, client_id="B"), start=StartChoice("resume", session_id))
        async with b.run_test() as pilot_b:
            await _open(b, pilot_b)
            await type_and_send(pilot_a, "go")
            await asyncio.wait_for(gate.reached.wait(), 5)
            await until(pilot_b, lambda: b.port.turn_active)
            await type_and_send(pilot_b, "more")
            await until(pilot_a, lambda: a.query_one(QueuePanel).plain == "more")
            gate.release.set()
            whole = ["go", "ToolEntry", "more", "AssistantEntry"]
            await until(pilot_a, lambda: _entries(a) == whole and not a.port.turn_active)
            await until(pilot_b, lambda: _entries(b) == whole and not b.port.turn_active)

            await type_and_send(pilot_a, "/undo")
            await until(pilot_a, lambda: _entries(a) == [] and a.query_one(ChatInput).text == "go\nmore")
            await until(pilot_b, lambda: _entries(b) == [])


async def test_a_held_message_waits_for_another_clients_turn_and_is_only_its_owners(serve) -> None:
    # Bug caught: A's held message joins the turn B started first, whether B's message was waiting or came in the
    # instant A's turn ended; it is stuck after that turn; or B sees it as its own (AC16).
    gates = [Gate() for _ in range(4)]
    served = await serve([[g, *REPLY] for g in gates] + [REPLY])
    a = AgentApp(RemotePort(served.socket, served.workspace, client_id="A"))
    async with a.run_test() as pilot_a:
        session_id = await _open(a, pilot_a)
        b = AgentApp(RemotePort(served.socket, served.workspace, client_id="B"), start=StartChoice("resume", session_id))
        async with b.run_test() as pilot_b:
            await _open(b, pilot_b)

            async def hold(text: str) -> None:
                a.query_one(ChatInput).load_text(text)
                await pilot_a.press("ctrl+n")
                await until(pilot_a, lambda: a.later.entries == (text,))

            await type_and_send(pilot_a, "go")
            await asyncio.wait_for(gates[0].reached.wait(), 5)
            await hold("mine")
            await type_and_send(pilot_b, "theirs")
            await until(pilot_a, lambda: a.query_one(QueuePanel).plain == "theirs\nafter this turn: mine")
            assert b.query_one(QueuePanel).plain == "theirs"
            gates[0].release.set()
            await asyncio.wait_for(gates[1].reached.wait(), 5)
            await until(pilot_a, lambda: "theirs" in _entries(a))
            assert a.later.entries == ("mine",) and "mine" not in _entries(b)
            gates[1].release.set()
            await asyncio.wait_for(gates[2].reached.wait(), 5)
            await until(pilot_b, lambda: _entries(b)[-1] == "mine")

            await hold("mine too")
            due: list[object] = []
            later = a.call_later
            a.call_later = lambda callback, *args, **kwargs: bool(due.append(callback)) or True  # ty: ignore[invalid-assignment]
            gates[2].release.set()
            await until(pilot_b, lambda: bool(due) and not b.port.turn_active)
            await type_and_send(pilot_b, "first")
            await asyncio.wait_for(gates[3].reached.wait(), 5)
            await until(pilot_a, lambda: "first" in _entries(a))
            a.call_later = later  # ty: ignore[invalid-assignment]
            later(due[0])  # ty: ignore[invalid-argument-type]
            await pilot_a.pause(0.1)
            assert a.later.entries == ("mine too",) and a.query_one(ChatInput).text == ""
            assert not a._later_due  # the end of that turn decides
            gates[3].release.set()
            await until(pilot_a, lambda: _entries(a)[-2:] == ["mine too", "AssistantEntry"] and not a.port.turn_active)
            messages = [e for e in _entries(b) if e != "AssistantEntry"]
            assert messages == ["go", "theirs", "mine", "first", "mine too"] and b.query_one(ChatInput).text == ""


@pytest.mark.parametrize("attached", ["mid-turn", "before the first message is drawn"])
async def test_a_client_that_attached_during_a_turn_never_drops_a_part_of_it(serve, attached: str) -> None:
    # Bug caught: a steered entry taken for the start of a turn by a client that did not see the turn begin, or that
    # client taking a turn whose first entry it did see for one it joined late.
    first, second, prompt = Gate(), Gate(), Gate()
    served = await serve([[READ, first, Done(1, 1)], [second, *REPLY]])
    served.provider.switch("fake", 100_000)
    a = AgentApp(RemotePort(served.socket, served.workspace, client_id="A"))
    async with a.run_test() as pilot_a:
        session_id = await _open(a, pilot_a)
        host = served.daemon.host(session_id)
        hooks = host.agent.prompt_hooks

        async def slow(text: str, emit):
            prompt.reached.set()
            await prompt.release.wait()
            return await hooks(text, emit)

        host.agent.prompt_hooks = slow
        await type_and_send(pilot_a, "go")
        await asyncio.wait_for(prompt.reached.wait(), 5)
        if attached == "mid-turn":
            prompt.release.set()
            await asyncio.wait_for(first.reached.wait(), 5)
        b = AgentApp(RemotePort(served.socket, served.workspace, client_id="B"), start=StartChoice("resume", session_id))
        async with b.run_test() as pilot_b:
            await _open(b, pilot_b)
            prompt.release.set()
            await until(pilot_b, lambda: "go" in _entries(b))
            await type_and_send(pilot_b, "more")
            first.release.set()
            second.release.set()
            await until(pilot_a, lambda: _entries(a)[-1:] == ["AssistantEntry"] and not a.port.turn_active)
            await until(pilot_b, lambda: _entries(b)[-1:] == ["AssistantEntry"] and not b.port.turn_active)
            before = _entries(b)
            assert before[0] == "go" and "more" in before

            await type_and_send(pilot_a, "/undo")
            await until(pilot_b, lambda: any("undone in another client" in t for t in notices(b)))
            assert _entries(b) == (before if attached == "mid-turn" else [])


async def test_a_shared_session_shows_no_cost_and_saves_it(serve) -> None:
    # Bug caught: `/usage` or the status line of `--shared` shows a cost the daemon never promised, or the amount is
    # missing when the session is opened without it.
    served = await serve([[TextDelta("ok"), Done(1, 1, cost=0.25)]])
    served.provider.reports_cost = True
    app = AgentApp(RemotePort(served.socket, served.workspace, client_id="A"))
    async with app.run_test() as pilot:
        host = served.daemon.host(await _open(app, pilot))
        await type_and_send(pilot, "hi")
        await until(pilot, lambda: host.agent.usage.calls == 1 and not app.query_one(StatusBar).busy)
        assert "$" not in app.query_one(StatusBar).line
        await type_and_send(pilot, "/usage")
        await until(pilot, lambda: isinstance(app.screen, UsageScreen))
        shown = str(app.screen.query_one("#usage", Static).render())
        assert "Total" in shown and "Cost" not in shown and "$" not in shown
        saved = host.store.load(host.session_id).usage.cost
        assert saved is not None and saved.amount == 0.25 and saved.known
