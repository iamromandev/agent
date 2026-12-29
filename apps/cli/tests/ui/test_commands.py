from __future__ import annotations

import ast
import inspect
import textwrap
from pathlib import Path

from engine.commands.builtins import BUILTINS
from engine.commands.loader import Command, Commands
from engine.mode import Mode
from engine.testing.fakes import Gate
from sdk.provider import Done, TextDelta, ToolCall, ToolCallEvent

from src.ui.app import AgentApp
from src.ui.widgets.status import StatusBar
from src.ui.widgets.transcript import NoticeEntry
from tests.ui.conftest import AppFactory, reached, scripted, settled, type_and_send, until


def _notices(app) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


def test_the_listed_built_in_commands_are_the_ones_the_app_handles() -> None:
    # Bug caught: a command is suggested and reserved but "unknown" when it is sent, or works but isn't suggested and
    # silently hides a custom command of its name.
    tree = ast.parse(textwrap.dedent(inspect.getsource(AgentApp._command)))
    cases = [case.pattern for match in ast.walk(tree) if isinstance(match, ast.Match) for case in match.cases]
    handled = {node.value for case in cases for node in ast.walk(case) if isinstance(node, ast.Constant)}
    assert handled == {f"/{name}" for name in BUILTINS}


async def test_a_mode_toggle_mid_turn_shows_next_request_until_it_applies(
    make_app: AppFactory, tmp_path: Path
) -> None:
    (tmp_path / "a.py").write_text("x\n")
    gate = Gate()
    read = ToolCallEvent(ToolCall("r1", "read", {"path": "a.py"}))
    app = make_app([[gate, read, Done(1, 1)], [TextDelta("second"), Done(1, 1)]])
    async with app.run_test() as pilot:
        status = app.query_one(StatusBar)
        await type_and_send(pilot, "go")
        await reached(gate)
        await pilot.press("tab", "tab")
        assert status.line.startswith("PLAN (next request)")
        assert app.agent.mode is Mode.PLAN

        gate.release.set()
        await settled(app)
        await pilot.pause()

        assert status.line.startswith("PLAN ·")
        first_tools, second_tools = (tools for _, tools in scripted(app).requests)
        assert "edit" in first_tools
        assert "edit" not in second_tools


# custom commands


def _commands(*commands: Command, warnings: tuple[str, ...] = ()) -> Commands:
    return Commands({c.name: c for c in commands}, warnings)


async def test_launch_warnings_about_commands_are_shown(make_app: AppFactory) -> None:
    app = make_app(commands=_commands(warnings=("a/b.md: not a valid command name",)))
    async with app.run_test() as pilot:
        await until(pilot, lambda: any("not a valid command name" in n for n in _notices(app)))
        assert any(n.startswith("⚠") for n in _notices(app))
