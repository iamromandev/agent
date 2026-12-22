"""`!cmd` in the TUI: runs without a model turn, shows one entry, is one /undo step, and is refused when it must be."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from engine.mcp.trust import TrustStore
from engine.permissions.setup import prepare
from engine.testing.daemon import data_home, serve
from engine.testing.fakes import Gate
from sdk.provider import Done, TextDelta
from textual.pilot import Pilot

from src.ui.app import HELP, AgentApp
from src.ui.remote import RemotePort
from src.ui.widgets.chat_input import PLACEHOLDER, ChatInput
from src.ui.widgets.status import StatusBar
from src.ui.widgets.transcript import NoticeEntry, ToolEntry, UserEntry
from tests.ui.conftest import AppFactory, scripted, settled, type_and_send, until

__all__ = ["data_home", "serve"]

REPLY = [TextDelta("ok"), Done(1, 1)]


@pytest.fixture(autouse=True)
def _posix_sh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHELL", "/bin/sh")


def _notices(app: AgentApp) -> list[str]:
    return [str(e.text) for e in app.query(NoticeEntry)]


def _history(app: AgentApp) -> list[str]:
    return [m.content for m in app.agent.history if m.role != "system"]


async def _send(pilot: Pilot, app: AgentApp, text: str, *, local: bool = True) -> None:
    if local:
        await settled(app)  # the session has finished loading
    app.query_one(ChatInput).load_text(text)  # `!` is not a key name for press()
    await pilot.press("enter")
    await pilot.pause()


async def test_a_bang_command_runs_without_a_model_turn_and_undo_gives_the_text_back(make_app: AppFactory) -> None:
    # Bug caught: `!cmd` sent to the model, no transcript entry, or /undo leaving the entry or losing the text.
    app = make_app([REPLY])
    async with app.run_test() as pilot:
        await _send(pilot, app, "!echo hi")
        await settled(app)

        assert _history(app) == ["I ran a shell command:\n$ echo hi\n(exit 0)\nhi"]
        assert scripted(app).requests == []
        assert [e.label for e in app.query(ToolEntry)] == ["$ echo hi"] and len(app.query(UserEntry)) == 1
        assert not app.query_one(StatusBar).busy and app.query_one(ChatInput).text == ""

        await type_and_send(pilot, "/undo")
        await settled(app)

        assert _history(app) == [] and len(app.query(UserEntry)) == 0 and len(app.query(ToolEntry)) == 0
        assert app.query_one(ChatInput).text == "!echo hi"


@pytest.mark.parametrize("text", ["!", "!   "])
async def test_a_bare_bang_does_nothing_and_keeps_the_input(make_app: AppFactory, text: str) -> None:
    # Bug caught: an empty command running, or the typed text being lost.
    app = make_app([REPLY])
    async with app.run_test() as pilot:
        await _send(pilot, app, text)
        await settled(app)

        assert _history(app) == [] and len(app.query(UserEntry)) == 0 and app.query_one(ChatInput).text == text


async def test_a_denied_bang_command_shows_the_deny_runs_nothing_and_keeps_the_text(
    make_app: AppFactory, tmp_path: Path
) -> None:
    # Bug caught: a deny rule not applying to `!cmd`, or the refused text vanishing from the box.
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"permissions": {"allow": [], "deny": ["bash(curl*)"]}}))
    rules = prepare(tmp_path.resolve(), settings, TrustStore(tmp_path / "trust.json")).rules
    app = make_app([REPLY], permissions=rules)
    async with app.run_test() as pilot:
        await _send(pilot, app, "!curl example.com")
        await settled(app)

        assert any("denied by rule" in n for n in _notices(app))
        assert _history(app) == [] and len(app.query(UserEntry)) == 0
        assert app.query_one(ChatInput).text == "!curl example.com"


async def test_a_bang_command_is_refused_while_a_turn_runs(make_app: AppFactory, tmp_path: Path) -> None:
    # Bug caught: `!cmd` starting beside a running turn (two jobs on one history).
    gate = Gate()
    app = make_app([[gate, *REPLY]])
    async with app.run_test() as pilot:
        await type_and_send(pilot, "slow")
        await until(pilot, lambda: gate.reached.is_set())
        await _send(pilot, app, f"!touch {tmp_path / 'late'}", local=False)  # a turn is running: nothing settles

        assert any("busy" in n for n in _notices(app)) and not (tmp_path / "late").exists()
        assert app.query_one(ChatInput).text.startswith("!touch")
        assert app.host.turn_active and not app.host.workflow_active  # the real turn's claim is intact
        gate.release.set()
        await settled(app)
        assert not app.host.turn_active and not app.query_one(StatusBar).busy


async def test_a_bang_command_is_refused_while_another_runs_or_a_session_loads(make_app: AppFactory, tmp_path: Path) -> None:
    # Bug caught: a second `!cmd` starting beside a running one (or during a switch), or its refusal releasing the claim.
    app = make_app([REPLY])
    async with app.run_test() as pilot:
        await _send(pilot, app, "!echo $$ > pid; sleep 30")
        await until(pilot, lambda: app.agent.busy)
        await _send(pilot, app, f"!touch {tmp_path / 'late'}", local=False)

        assert any("busy" in n or "running" in n for n in _notices(app)) and not (tmp_path / "late").exists()
        assert app.query_one(ChatInput).text.startswith("!touch")
        assert app.host.turn_active and app.host.workflow_active  # the first command's claim is intact
        await pilot.press("escape")
        await settled(app)

        assert app.host.begin_switch()  # a session is loading
        await _send(pilot, app, f"!touch {tmp_path / 'late'}", local=False)
        assert any("loading" in n for n in _notices(app)) and not (tmp_path / "late").exists()
        assert app.host.switching and app.query_one(ChatInput).text.startswith("!touch")
        app.host.end_switch()


async def test_esc_cancels_a_running_bang_command(make_app: AppFactory) -> None:
    # Bug caught: Esc not reaching a `!cmd`, so the process and the busy state stay.
    app = make_app([REPLY])
    async with app.run_test() as pilot:
        await _send(pilot, app, "!sleep 30")
        await until(pilot, lambda: app.agent.busy)
        await pilot.press("escape")
        await settled(app)

        assert "(cancelled)" in _history(app)[-1] and not app.agent.busy and not app.query_one(StatusBar).busy
        await type_and_send(pilot, "go on")  # a normal prompt still works
        await settled(app)
        assert _history(app)[-1] == "ok"


async def test_a_bang_command_in_a_shared_session_is_refused_and_nothing_is_sent(serve) -> None:
    # Bug caught: `!cmd` reaching the daemon (a wire-protocol change) or running locally in a shared session.
    served = await serve([REPLY])
    app = AgentApp(RemotePort(served.socket, served.workspace, client_id="A"))
    async with app.run_test() as pilot:
        port = app.port
        assert isinstance(port, RemotePort)
        await until(pilot, lambda: bool(port.session_id) and not port.switching)
        await _send(pilot, app, "!touch shared-made", local=False)

        assert any("local sessions" in n for n in _notices(app))
        assert app.query_one(ChatInput).text == "!touch shared-made"
        assert not (served.workspace / "shared-made").exists() and not served.daemon.host(port.session_id).agent.history


def test_the_placeholder_mentions_the_bang_prefix() -> None:
    # Bug caught: the feature being undiscoverable.
    assert "!" in PLACEHOLDER and "/redo" in PLACEHOLDER


def test_help_mentions_the_bang_command() -> None:
    # Bug caught: `!cmd` missing from /help (spec R21).
    assert "!cmd run a shell command" in HELP
