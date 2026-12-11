"""`agent --shared`: the app on a `RemotePort` to a daemon running in the test (AC5, AC7, AC12, AC14)."""

from __future__ import annotations

import asyncio

from engine.testing.daemon import data_home, serve
from engine.testing.fakes import Gate
from sdk.provider import Done, TextDelta

from src.ui.app import AgentApp
from src.ui.remote import NOT_SHARED, RemotePort
from src.ui.widgets.chat_input import ChatInput
from src.ui.widgets.transcript import NoticeEntry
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
