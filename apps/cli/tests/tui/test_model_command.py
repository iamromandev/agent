"""`/model <name>` in the TUI: the switch, the window, the busy rule, the saved choice and its trust, the session record."""

from __future__ import annotations

from pathlib import Path

from core.engine.mcp.trust import TrustStore, trust_store_path
from core.engine.permissions.setup import prepare
from core.engine.provider.base import Done, TextDelta
from core.testing.fakes import FakeCatalog, Gate
from src.tui.screens.permission_trust import PermissionTrustScreen
from src.tui.widgets.transcript import NoticeEntry

from tests.tui.conftest import AppFactory, reached, scripted, settled, type_and_send


def _notices(app) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


def _reply(text: str = "ok"):
    return [TextDelta(text), Done(1, 1)]


def _rules(tmp_path: Path):
    """The rules `src.tui.run` builds for the folder: the only ones that can save to its project file."""
    store = TrustStore(trust_store_path(name="permission-trust.json"))
    return prepare(tmp_path.resolve(), tmp_path / "none.json", store).rules


async def _switch(app, pilot, name: str) -> None:
    await type_and_send(pilot, f"/model {name}")
    await settled(app)
    await pilot.pause()


# --- the switch ----------------------------------------------------------------------------------




async def test_hostile_names_are_shown_escaped(make_app: AppFactory) -> None:
    hostile = "ev\x1b[2Jil‮"
    app = make_app(catalog=FakeCatalog(["fake", hostile]))
    async with app.run_test():
        await settled(app)
        for name in ("bad\x1b[31m", hostile):  # typed keys drop such characters: hand the command over as a paste would
            await app._command(f"/model {name}")
            await settled(app)

        text = "\n".join(_notices(app))
        assert "\x1b" not in text and "‮" not in text
        assert "bad\\x1b[31m" in text  # the typed name, in the error
        assert "ev\\x1b[2Jil\\u202e" in text  # the installed one, in the list and in the switch notice






async def test_a_switch_is_refused_while_a_turn_runs(make_app: AppFactory) -> None:
    gate = Gate()
    app = make_app([[gate, *_reply()]], catalog=FakeCatalog(["fake", "b"]))
    async with app.run_test() as pilot:
        await type_and_send(pilot, "go")
        await reached(gate)
        await type_and_send(pilot, "/model b")
        await pilot.pause()

        assert any("busy" in n for n in _notices(app))
        assert scripted(app).model == "fake"
        gate.release.set()
        await settled(app)
        assert scripted(app).model == "fake"


# --- saving the choice -------------------------------------------------------------------------






# --- the session record ------------------------------------------------------------------------


# --- the command itself ------------------------------------------------------------------------


# --- review fixes ------------------------------------------------------------------------------------


async def test_launch_notices_are_shown_as_info_lines_with_no_prompt(make_app: AppFactory) -> None:
    app = make_app(launch_notices=["Model z (from .agent/settings.json)"])
    async with app.run_test() as pilot:
        await settled(app)
        await pilot.pause()

        assert any(n.endswith("Model z (from .agent/settings.json)") for n in _notices(app))
        assert not isinstance(app.screen, PermissionTrustScreen)
