from __future__ import annotations

from pathlib import Path

from core.engine.commands.loader import Command, Commands
from core.engine.mode import Mode
from core.engine.provider.base import Done, TextDelta, ToolCall, ToolCallEvent
from core.testing.fakes import Gate
from src.tui.widgets.chat_input import ChatInput
from src.tui.widgets.queue_panel import QueuePanel
from src.tui.widgets.status import StatusBar
from src.tui.widgets.transcript import NoticeEntry

from tests.tui.conftest import AppFactory, reached, scripted, settled, type_and_send, until


def _notices(app) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


ROOT = Path(__file__).resolve().parents[3]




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

REPLY = [TextDelta("ok"), Done(1, 1)]


def _commands(*commands: Command, warnings: tuple[str, ...] = ()) -> Commands:
    return Commands({c.name: c for c in commands}, warnings)


async def test_a_custom_command_is_queued_while_a_turn_runs_and_runs_after_it(make_app: AppFactory) -> None:
    gate = Gate()
    app = make_app([[gate], REPLY], commands=_commands(Command("x", "Do X: $ARGUMENTS", None, "global")))
    async with app.run_test() as pilot:
        await type_and_send(pilot, "first")
        await reached(gate)
        await type_and_send(pilot, "/x now")
        await pilot.pause()

        assert not any("busy" in n for n in _notices(app))
        assert app.query_one(QueuePanel).plain == "/x now"
        assert app.query_one(ChatInput).text == ""
        gate.release.set()
        await settled(app)
        await pilot.pause()
        assert len(scripted(app).requests) == 2
        assert scripted(app).requests[1][0][-1].content == "Do X: now"






async def test_launch_warnings_about_commands_are_shown(make_app: AppFactory) -> None:
    app = make_app(commands=_commands(warnings=("a/b.md: not a valid command name",)))
    async with app.run_test() as pilot:
        await until(pilot, lambda: any("not a valid command name" in n for n in _notices(app)))
        assert any(n.startswith("⚠") for n in _notices(app))


