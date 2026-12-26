"""Messages held until the running turn ends (`/queue`, ctrl+n): sent one by one, or back in the box, never both."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from engine.client import clipboard
from engine.host.events import ModeChanged, TurnOutcome
from engine.host.queue import Queued
from engine.host.session import SendResult
from engine.testing.daemon import data_home, serve
from engine.testing.fakes import FakeCatalog, Gate
from sdk.provider import Done, ProviderError, TextDelta, ToolCall, ToolCallEvent
from sdk.testing.helpers import wait_until

from src.ui.app import AgentApp
from src.ui.remote import DaemonGone, Reconnected, RemotePort
from src.ui.widgets.attachment_panel import AttachmentPanel
from src.ui.widgets.chat_input import ChatInput
from src.ui.widgets.find_bar import FindBar
from src.ui.widgets.queue_panel import QueuePanel
from src.ui.widgets.status import StatusBar
from src.ui.widgets.transcript import NoticeEntry, Transcript, UserEntry
from tests.ui.conftest import AppFactory, reached, scripted, settled, type_and_send, until
from tests.ui.test_images import PNG
from tests.ui.test_scrolling import fill, following, shown

__all__ = ["data_home", "serve"]

REPLY = [TextDelta("ok"), Done(1, 1)]
READ = ToolCallEvent(ToolCall("c1", "read", {"path": "a.txt"}))


def _box(app: AgentApp) -> str:
    return app.query_one(ChatInput).text


def _panel(app: AgentApp) -> str:
    return app.query_one(QueuePanel).plain


def _sent(app: AgentApp) -> list[str]:
    return [e.text for e in app.query(UserEntry)]


def _notices(app: AgentApp) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


async def hold(pilot, text: str) -> None:
    """Type `text` in the empty box and hold it with the key."""
    app = pilot.app
    held = len(app.later.entries)
    app.query_one(ChatInput).load_text(text)
    await pilot.press("ctrl+n")
    await until(pilot, lambda: len(app.later.entries) == held + 1 and _box(app) == "")


async def test_held_messages_are_each_sent_as_their_own_turn_after_the_running_one(make_app: AppFactory) -> None:
    # Bug caught: a held message joins the turn, jumps the steered one, is merged with the next held one, or is stuck
    # after a turn or a `!command`.
    first, second = Gate(), Gate()
    app = make_app([[READ, first, Done(1, 1)], REPLY, [second, *REPLY], REPLY, REPLY, REPLY], context_window=20_000)
    async with app.run_test() as pilot:
        await settled(app)
        app.query_one(ChatInput).load_text("go")
        await pilot.press("ctrl+n")  # nothing runs: sent at once
        await reached(first)
        assert _sent(app) == ["go"] and _panel(app) == ""
        await hold(pilot, "one")
        await type_and_send(pilot, "/queue two")
        await type_and_send(pilot, "steer")
        await until(pilot, lambda: _panel(app) == "steer\nafter this turn: one\nafter this turn: two")
        first.release.set()
        await reached(second)
        assert _sent(app) == ["go", "steer", "one"] and _panel(app) == "after this turn: two"
        second.release.set()
        await until(pilot, lambda: len(scripted(app).requests) == 4)
        await settled(app)
        assert _sent(app) == ["go", "steer", "one", "two"] and _panel(app) == "" == _box(app)

        app.query_one(ChatInput).load_text("!sleep 0.3; false")  # recorded: its exit code does not matter
        await pilot.press("enter")
        await until(pilot, lambda: app.port.workflow_active)
        await hold(pilot, "after the command")
        await until(pilot, lambda: len(scripted(app).requests) == 5)
        await settled(app)
        assert _sent(app)[-2:] == ["!sleep 0.3; false", "after the command"]


async def test_a_held_message_sent_by_the_app_does_not_move_a_view_the_user_holds(make_app: AppFactory) -> None:
    # Bug caught: the app's own sending goes to the bottom like Enter does.
    app = make_app()
    async with app.run_test(size=(80, 24)) as pilot:
        await settled(app)
        transcript = app.query_one(Transcript)
        await fill(app)
        for finding in (False, True):
            gate = Gate()
            # taller than the rows the closing panel frees: its end is below the view
            scripted(app).script = [[gate, *REPLY], [TextDelta("a paragraph\n\n" * 8), Done(1, 1)]]
            await type_and_send(pilot, "go")
            await reached(gate)
            await hold(pilot, "later")
            await following(pilot, transcript)
            if finding:
                await pilot.press("ctrl+f")
            else:
                transcript.scroll_to(y=5, animate=False, immediate=True)
            await pilot.pause(0.2)
            before = shown(app)[:12]  # the rows above the panel that goes away
            gate.release.set()
            await until(pilot, lambda: _sent(app)[-1] == "later")
            await settled(app)
            await pilot.pause(0.2)
            assert shown(app)[:12] == before and transcript.below, finding
            assert app.query_one(FindBar).display is finding


@pytest.mark.parametrize("end", ["interrupt", "provider error"])
async def test_a_turn_that_does_not_end_well_gives_everything_back_in_order(make_app: AppFactory, end: str) -> None:
    # Bug caught: a held message is sent after a stopped turn, lost, or lands above the engine's text or below what
    # was typed since.
    gate = Gate()
    app = make_app([[gate, ProviderError("boom")], REPLY, REPLY], context_window=20_000)
    async with app.run_test() as pilot:
        await settled(app)
        await type_and_send(pilot, "go")
        await reached(gate)
        await hold(pilot, "one")
        await hold(pilot, "two")
        await type_and_send(pilot, "steer")
        await pilot.press(*"typed")
        if end == "interrupt":
            await pilot.press("escape")
        else:
            gate.release.set()
        await until(pilot, lambda: _box(app) != "typed")
        await settled(app)
        assert _box(app) == "steer\none\ntwo\ntyped" and _panel(app) == ""
        assert len(scripted(app).requests) == 1 and _sent(app) == ["go"]


async def test_bare_queue_takes_them_back_and_what_cannot_be_held_stays_in_the_box(
    make_app: AppFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: a command held as text, a pasted image sent with the wrong message, a refused text lost, or a held
    # message the history does not know.
    async def read(dest_dir: Path, timeout: float = 2.0) -> Path:
        path = dest_dir / "1.png"
        path.write_bytes(PNG)
        return path

    monkeypatch.setattr(clipboard, "read_clipboard_image", read)
    gate = Gate()
    vision = FakeCatalog(["fake"], capabilities={"fake": ("vision",)})
    app = make_app([[gate, *REPLY], REPLY], context_window=20_000, catalog=vision)
    async with app.run_test() as pilot:
        await settled(app)
        chat = app.query_one(ChatInput)
        await type_and_send(pilot, "go")
        await reached(gate)
        await type_and_send(pilot, "/queue")
        await until(pilot, lambda: any("usage: /queue" in t for t in _notices(app)))
        await hold(pilot, "one\nmore")
        await pilot.press("up")
        assert _box(app) == "one\nmore"  # recalled
        chat.clear()
        await hold(pilot, "two")
        await type_and_send(pilot, "/queue")
        await until(pilot, lambda: _box(app) == "one\nmore\ntwo")
        assert _panel(app) == "" and app.host.turn_active

        for text, key in (("/queue /undo", "enter"), ("/queue !ls", "enter"), ("/undo", "ctrl+n"), ("!ls", "ctrl+n")):
            chat.load_text(text)
            before = len(_notices(app))
            await pilot.press(key)
            await until(pilot, lambda n=before: len(_notices(app)) == n + 1)
            assert _box(app) == text and app.later.entries == ()
        chat.clear()
        await hold(pilot, "plain")
        await pilot.press("ctrl+v")
        await until(pilot, lambda: "[image" in app.query_one(AttachmentPanel).plain)
        chat.load_text("look at this")
        await pilot.press("ctrl+n")
        await until(pilot, lambda: _box(app) == "look at this" and "image" in _notices(app)[-1])
        assert app.later.entries == ("plain",)
        gate.release.set()
        await until(pilot, lambda: len(scripted(app).requests) == 2)
        await settled(app)
        assert _sent(app) == ["go", "plain"] and _box(app) == "look at this"
        assert "[image" in app.query_one(AttachmentPanel).plain  # it waits for the message it was pasted for


async def test_a_message_held_as_the_turn_ends_is_sent_and_an_escape_then_gives_it_back(
    make_app: AppFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: a message held between the turn's end and its outcome is stranded, or an Esc pressed there is lost
    # (the outcome already says `done`) and the message is sent anyway.
    gate = Gate()
    app = make_app([REPLY, REPLY, REPLY, [gate, *REPLY], REPLY], context_window=20_000)
    during: list[str] = []
    apply = app._apply_outcome

    def ending(outcome) -> None:
        if during:  # the claim is still held: the turn counts as running
            assert app.port.queueing and outcome.status == "done" and not outcome.interrupted_by
            app.later.add(during[0])
            if during.pop(0) == "stop":
                app.interrupt_turn()
        apply(outcome)

    monkeypatch.setattr(app, "_apply_outcome", ending)
    async with app.run_test() as pilot:
        await settled(app)
        during.append("at the end")
        await type_and_send(pilot, "go")
        await until(pilot, lambda: len(scripted(app).requests) == 2)
        await settled(app)
        assert _sent(app) == ["go", "at the end"] and app.later.entries == () and _box(app) == ""
        during.append("stop")
        await type_and_send(pilot, "again")
        await until(pilot, lambda: _box(app) == "stop")
        await settled(app)
        assert _sent(app)[-1] == "again" and app.later.entries == ()
        await pilot.press("enter")  # the Esc is over: what is held in a later turn is sent
        await reached(gate)
        await hold(pilot, "after")
        gate.release.set()
        await until(pilot, lambda: _sent(app)[-2:] == ["stop", "after"])
        await settled(app)
        assert _box(app) == "" and app.later.entries == ()


@pytest.mark.parametrize("end", ["escape", "refused"])
async def test_a_command_that_was_not_recorded_gives_the_held_messages_back_above_it(
    make_app: AppFactory, monkeypatch: pytest.MonkeyPatch, end: str
) -> None:
    # Bug caught: the command on top of the held text (Enter would run all of it in the shell), or a refused command
    # taken for a normal end and the held message sent.
    gate = Gate()

    async def shell(command: str, emit) -> None:
        gate.reached.set()
        await gate.release.wait()  # and records nothing

    app = make_app([REPLY])
    async with app.run_test() as pilot:
        await settled(app)
        monkeypatch.setattr(app.agent, "shell", shell)
        app.query_one(ChatInput).load_text("!make build")
        await pilot.press("enter")
        await reached(gate)
        await hold(pilot, "then update the README")
        await pilot.press(*"typed")
        if end == "escape":
            await pilot.press("escape")
        else:
            gate.release.set()
        await settled(app)
        await pilot.pause()
        assert _box(app) == "then update the README\n!make build\ntyped"
        assert app.later.entries == () and scripted(app).requests == [] and not app._job_failed


async def test_a_message_held_during_compact_or_init_is_sent_after_it(
    make_app: AppFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: only the end of a turn counts as a normal end.
    compacting, gate = Gate(), Gate()
    app = make_app([[*REPLY], [gate, *REPLY], REPLY], context_window=20_000)  # the first is for the held message

    async def compact(emit) -> None:
        compacting.reached.set()
        await compacting.release.wait()

    async with app.run_test() as pilot:
        await settled(app)
        monkeypatch.setattr(app.agent, "compact", compact)
        for command, running in (("/compact", compacting), ("/init", gate)):
            await type_and_send(pilot, command)
            await reached(running)
            await hold(pilot, f"after {command}")
            running.release.set()
            await until(pilot, lambda c=command: _sent(app)[-1:] == [f"after {c}"])
            await settled(app)
            assert _box(app) == "" and app.later.entries == ()


async def test_an_escape_counts_until_the_turn_that_goes_on_has_ended(
    make_app: AppFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: the Esc is forgotten when the outcome says the waiting message goes on as the next turn, or a held
    # message counts as due before that turn has run.
    early, first, second = Gate(), Gate(), Gate()
    script = [[early, *REPLY], REPLY, REPLY, [first, *REPLY], [second, *REPLY], REPLY]
    app = make_app(script, context_window=20_000)
    apply = app._apply_outcome
    due_after_continued: list[bool] = []  # checked below: the app shows an error raised here as a notice

    def ending(outcome) -> None:
        apply(outcome)
        if outcome.continued:
            due_after_continued.append(app._later_due)

    monkeypatch.setattr(app, "_apply_outcome", ending)
    async with app.run_test() as pilot:
        await settled(app)
        for gate in (early, first):  # without an Esc, then with one
            await type_and_send(pilot, "go")
            await reached(gate)
            await hold(pilot, "one")
            await type_and_send(pilot, "steer")
            await until(pilot, lambda: _panel(app).startswith("steer"))
            if gate is early:
                gate.release.set()
                await until(pilot, lambda: _sent(app) == ["go", "steer", "one"])
                await settled(app)
        app._later_stop = True  # an Esc that reached the session too late: it reports a normal end
        first.release.set()
        await reached(second)
        await until(pilot, lambda: _box(app) == "one")
        app.query_one(ChatInput).clear()
        await hold(pilot, "two")
        second.release.set()
        await until(pilot, lambda: _box(app) == "two")
        await settled(app)
        assert due_after_continued == [False, False] and _sent(app) == ["go", "steer", "one", "go", "steer"] and app.later.entries == ()


async def _shared(pilot) -> None:
    app = pilot.app
    await until(pilot, lambda: bool(app.port.session_id) and not app.port.switching)


@pytest.mark.parametrize("answer", ["accepted", "refused"])
async def test_what_happens_while_the_daemon_is_asked_keeps_each_message_in_one_place(serve, answer: str) -> None:
    # Bug caught: a held message being sent is also given back (twice), dropped before it was accepted, the ones behind
    # it are stuck because its turn ended before the answer came, or the box's text is lost.
    gate, asked, go_on = Gate(), asyncio.Event(), asyncio.Event()
    served = await serve([[gate, *REPLY], REPLY, REPLY, REPLY])
    app = AgentApp(RemotePort(served.socket, served.workspace, client_id="A"))
    async with app.run_test() as pilot:
        await _shared(pilot)
        send = app.port.send_message

        async def slow(text: str, **kwargs) -> SendResult:
            if text == "go" or go_on.is_set():
                return await send(text, **kwargs)
            result = await send(text, **kwargs) if answer == "accepted" else SendResult("refused", "no thanks")
            asked.set()
            await go_on.wait()
            if answer == "refused":
                raise RuntimeError("no thanks")
            return result

        app.port.send_message = slow  # ty: ignore[invalid-assignment]
        await type_and_send(pilot, "go")
        await asyncio.wait_for(gate.reached.wait(), 5)
        await hold(pilot, "one")
        await hold(pilot, "two")
        gate.release.set()
        # No `pilot` from here to the answer: it waits for the app, which waits for the daemon.
        await asyncio.wait_for(asked.wait(), 5)
        assert app.later.entries == ("one", "two")
        chat = app.query_one(ChatInput)
        chat.load_text("three")
        chat.action_queue_later()  # handled once the answer is there
        chat.load_text("typed")
        if answer == "accepted":
            await wait_until(lambda: app._later_due)  # its turn has ended already
            go_on.set()
            await until(pilot, lambda: _sent(app) == ["go", "one", "two", "three"] and not app.port.turn_active)
            assert app.later.entries == () and _box(app) == "typed"
        else:
            await app._on_port_event(TurnOutcome("turn", "interrupted", client="B", interrupted_by="B"))
            assert app.later.entries == ("one",) and _box(app) == "two\ntyped"
            go_on.set()
            await until(pilot, lambda: any("no thanks" in t for t in _notices(app)))
            await until(pilot, lambda: _sent(app) == ["go", "three"])  # nothing runs any more: sent like Enter
            assert app.later.entries == () and _box(app) == "one\ntwo\ntyped"


async def test_the_moment_between_the_end_and_the_sending_in_a_shared_session(serve) -> None:
    # Bug caught: while a held message is due, ctrl+c quits the app, Esc does nothing, the message joins the turn another
    # client's waiting one starts, or it is stuck when nothing tries again; a message is held during a session load or an
    # undo, whose end sends nothing; the busy light stays on for a turn that ended before the daemon's answer came.
    served = await serve([REPLY])
    app = AgentApp(RemotePort(served.socket, served.workspace, client_id="A"))
    async with app.run_test() as pilot:
        await _shared(pilot)
        port, chat = app.port, app.query_one(ChatInput)
        assert isinstance(port, RemotePort)
        for key in ("escape", "ctrl+c"):
            app.later.add("held")
            app._later_due = True
            await pilot.press(key)
            await pilot.pause()
            assert _box(app) == "held" and app.later.entries == () and app.return_code is None, key
            chat.clear()

        for state in ("loading", "undoing"):
            port._switching = state == "loading"
            port.undoing = port.turn_active = state == "undoing"
            chat.load_text(state)
            before = len(_notices(app))
            await pilot.press("ctrl+n")
            await until(pilot, lambda n=before: len(_notices(app)) == n + 1)
            assert _box(app) == state and app.later.entries == () and "busy" in _notices(app)[-1]
            port._switching = port.undoing = port.turn_active = False
        chat.clear()
        app._sent(SendResult("started"))
        assert not app.query_one(StatusBar).busy

        app.later.add("held")
        app._later_due = True
        port._queue = (Queued("theirs", "theirs", None, "B"),)
        await app._send_later()
        assert app.later.entries == ("held",) and not app._later_due and served.provider.requests == []
        port._queue = ()
        app._later_due = True
        await app._on_port_event(ModeChanged(port.mode))  # any event tries again
        await until(pilot, lambda: _sent(app) == ["held"] and not port.turn_active)


async def test_an_unclear_end_in_a_shared_session_gives_them_back(serve) -> None:
    # Bug caught: after a lost daemon, a redraw with nothing running or another session (open or loading), held messages
    # stay behind or are sent into a conversation they were not written for.
    gate = Gate()
    served = await serve([[gate, *REPLY]])
    app = AgentApp(RemotePort(served.socket, served.workspace, client_id="A"))
    async with app.run_test() as pilot:
        await _shared(pilot)
        port = app.port
        assert isinstance(port, RemotePort)
        session_id = port.session_id
        host = served.daemon.host(session_id)
        for how in ("gone", "reconnected", "reconnected to another turn", "opened", "loading", "/new"):
            app.query_one(ChatInput).clear()
            app.later.add("one")
            app.later.add("two")
            if how == "gone":
                await app._on_port_event(DaemonGone("no answer"))
                await until(pilot, lambda: len(app.screen_stack) == 2)
                app.pop_screen()
            elif how == "reconnected":
                await app._on_port_event(Reconnected(await port.switch_to(session_id)))
            elif how == "reconnected to another turn":
                host.send("theirs", client="B")
                await reached(gate)
                snapshot = await port.switch_to(session_id)
                assert port.queueing
                await app._on_port_event(Reconnected(snapshot))
            elif how == "opened":
                here = port.snapshot_session(await port.switch_to(session_id))
                assert await app._show_session(here.info)
            elif how == "loading":  # the session picker opened in the instant the turn ended
                assert port.begin_switch()
                app._later_due = True
                await app._send_later()
                port.end_switch()
                assert "a session is loading" in _notices(app)[-1]
            else:
                await app._command("/new")
            await pilot.pause()
            assert _box(app) == "one\ntwo" and app.later.entries == () and _panel(app) == "", how
            if how == "reconnected to another turn":
                gate.release.set()
                await until(pilot, lambda: not host.turn_active and not port.turn_active)
        assert len(served.provider.requests) == 1  # the other client's
