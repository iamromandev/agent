"""/usage in the app: the numbers, closing, arguments, during a turn, resume, escaping."""

from __future__ import annotations

from engine.testing.fakes import Gate
from sdk.provider import Done, ProviderError, TextDelta, ToolCall, ToolCallEvent
from textual.pilot import Pilot
from textual.widgets import Static

from src.ui import StartChoice
from src.ui.app import AgentApp
from src.ui.screens.usage import UsageScreen
from src.ui.widgets.chat_input import ChatInput
from src.ui.widgets.status import StatusBar
from src.ui.widgets.transcript import NoticeEntry
from tests.ui.conftest import AppFactory, reached, screen_text, scripted, settled, type_and_send, until


def reply(i: int = 100, o: int = 20, cost: float | None = None) -> list:
    return [TextDelta("ok"), Done(i, o, cost=cost)]


def _notices(app) -> list[str]:
    return [e.text.split(" ", 1)[1] if " " in e.text else e.text for e in app.query(NoticeEntry)]


def _shown(app) -> str:
    return app.screen.query_one("#usage", Static).render().plain  # type: ignore[union-attr]


async def test_an_empty_session_says_no_model_calls_yet(make_app: AppFactory) -> None:
    app = make_app([])
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/usage")
        await until(pilot, lambda: isinstance(app.screen, UsageScreen))
        assert "No model calls yet" in _shown(app)


def _cost(app: AgentApp) -> str:
    """What the status line shows between the context size and the folder."""
    line = app.screen_stack[0].query_one(StatusBar)
    assert f" · ctx {'~' if line.estimated else ''}{line.used} / {line.window} · {f'{line.cost} · ' if line.cost else ''}{line.workspace}" in line.line
    return line.cost


async def _command(pilot: Pilot, app: AgentApp, text: str) -> None:
    app.query_one(ChatInput).clear()  # an undo puts its prompt back
    await type_and_send(pilot, text)
    await settled(app)


async def test_the_cost_follows_the_session_through_a_stop_undo_new_and_a_resume(make_app: AppFactory) -> None:
    # Bug caught: a stopped reply isn't marked in one of the views, `/undo` gives money back, a new session starts with
    # the old total, a resumed one shows none, or a model's name is drawn as markup or control characters.
    gate = Gate()
    app = make_app([reply(cost=0.42), [TextDelta("par"), gate]])
    scripted(app).reports_cost = True
    async with app.run_test(size=(120, 40)) as pilot:
        assert _cost(app) == ""
        await _command(pilot, app, "one")
        assert _cost(app) == "$0.42"
        scripted(app).model = "\x1b[2J\u202e[red]other"
        await type_and_send(pilot, "two")
        await reached(gate)
        await pilot.press("escape")
        await until(pilot, lambda: _cost(app) == "$0.42+")
        await settled(app)

        await type_and_send(pilot, "/usage")
        await until(pilot, lambda: isinstance(app.screen, UsageScreen))
        assert "Cost                $0.4200+ (1 call without a known cost)\n" in _shown(app)
        assert "  fake  in 100 · out 20 · 1 calls · $0.4200\n" in _shown(app)
        assert "  \\x1b[2J\\u202e[red]other  in 0 · out 0 · 1 calls · unknown (1 call without a known cost)\n" in _shown(app)
        await pilot.press("escape")
        for command in ("/undo", "/redo"):
            await _command(pilot, app, command)
            assert _cost(app) == "$0.42+"
        await _command(pilot, app, "/new")
        assert _cost(app) == ""

    app = make_app(start=StartChoice("continue"))
    async with app.run_test() as pilot:
        await settled(app)
        assert _cost(app) == "$0.42+"


async def test_a_subagents_call_moves_the_total_and_not_the_context(make_app: AppFactory) -> None:
    # Bug caught: the total stands still until the subagent is done, or its context size replaces the parent's.
    first, gate = Gate(), Gate()
    call = [ToolCallEvent(ToolCall("t1", "task", {"description": "look", "prompt": "p"})), Done(10, 5, cost=0.1)]
    read = [first, ToolCallEvent(ToolCall("r1", "read", {"path": "a.txt"})), Done(300, 20, cost=0.2)]
    app = make_app([call, read, [gate, *reply(400, 30, 0.3)], reply(20, 1, 0.01)], task=True, context_window=100_000)
    scripted(app).reports_cost = True
    async with app.run_test() as pilot:
        await type_and_send(pilot, "go")
        await reached(first)
        await until(pilot, lambda: _cost(app) == "$0.10")  # the parent's events are handled: only the child's are left
        first.release.set()
        await reached(gate)
        await until(pilot, lambda: _cost(app) == "$0.30")
        assert app.query_one(StatusBar).used == 15
        gate.release.set()
        await settled(app)
        assert _cost(app) == "$0.61" and app.query_one(StatusBar).used == 21


async def test_a_summary_and_a_broken_attempt_are_in_the_total_as_they_end(make_app: AppFactory) -> None:
    # Bug caught: what `/compact` cost shows only after the next turn, or a broken attempt only when the retry ends.
    first, gate = Gate(), Gate()
    cut = ProviderError("connection to fake lost", temporary=True, charged=True)
    summary = [gate, TextDelta("short"), Done(50, 1, cost=0.03)]
    app = make_app([reply(cost=0.1), reply(cost=0.1), [first, cut], summary], context_window=100_000, compact_keep_turns=1)
    scripted(app).reports_cost = True
    async with app.run_test() as pilot:
        for command in ("one", "two"):
            await _command(pilot, app, command)
        await type_and_send(pilot, "/compact")
        await reached(first)
        await until(pilot, lambda: app.query_one(StatusBar).compacting)  # its event can't show what breaks after it
        assert _cost(app) == "$0.20"
        first.release.set()
        await reached(gate)
        await until(pilot, lambda: _cost(app) == "$0.20+")
        gate.release.set()
        await until(pilot, lambda: _cost(app) == "$0.23+")
        await settled(app)


async def test_the_whole_cost_fits_beside_a_long_model_name_at_80_columns(make_app: AppFactory) -> None:
    # Bug caught: the cost stands after the folder, or is cut off at the edge.
    model = "openrouter/anthropic/claude-opus-5.6"
    app = make_app([reply(150_000, 0, 0.42), [ProviderError("lost", charged=True)]], model=model, context_window=200_000)
    scripted(app).reports_cost = True
    async with app.run_test(size=(80, 24)) as pilot:
        await _command(pilot, app, "one")
        await _command(pilot, app, "two")
        assert f"BUILD · {model} · ctx 150000 / 200000 · $0.42+ " in screen_text(app)


async def test_no_cost_is_shown_for_a_provider_that_reports_none(make_app: AppFactory) -> None:
    # Bug caught: a local model's session shows $0, or a stopped reply of one an unknown cost.
    app = make_app([reply(), [TextDelta("par"), ProviderError("lost", charged=True)]])
    async with app.run_test() as pilot:
        await _command(pilot, app, "one")
        await _command(pilot, app, "two")
        assert _cost(app) == ""
        await type_and_send(pilot, "/usage")
        await until(pilot, lambda: isinstance(app.screen, UsageScreen))
        assert "Total               120" in _shown(app) and "Cost" not in _shown(app)
